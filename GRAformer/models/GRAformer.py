"""GRAformer: a gated residual attention transformer for multivariate time series forecasting.

Paper: https://www.sciencedirect.com/science/article/abs/pii/S0925231224002376

Every variable is cut into patches and encoded independently with shared weights. Two things
distinguish the encoder from a plain patch transformer:

* Gated residual attention: attention scores are accumulated from layer to layer, and the
  softmax-normalised weights are multiplied by a gate predicted from the query patch.
* Channel adaptation: the position embedding is learned per variable, so a small part of the
  parameters is channel-dependent while everything else is shared.

Shape symbols: B batch, C variables, L input length, H horizon, N patches, D model width.
"""
from typing import Optional, Tuple

import torch
from torch import Tensor, nn

from layers.PatchTST_layers import Transpose, series_decomp
from layers.RevIN import RevIN


class Model(nn.Module):
    """Forecaster, optionally splitting the input into a trend and a residual branch."""

    def __init__(self, configs):
        super().__init__()
        self.decomposition = configs.decomposition
        if self.decomposition:
            self.decomp_module = series_decomp(configs.kernel_size)
            self.model_trend = PatchForecaster(configs)
            self.model_res = PatchForecaster(configs)
        else:
            self.model = PatchForecaster(configs)

    def forward(self, x: Tensor) -> Tensor:  # [B, L, C] -> [B, H, C]
        if self.decomposition:
            residual, trend = self.decomp_module(x)
            return self.model_res(residual) + self.model_trend(trend)
        return self.model(x)


class PatchForecaster(nn.Module):
    """Normalise, patch, encode, project to the horizon, denormalise."""

    def __init__(self, configs):
        super().__init__()
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        patch_num = (configs.seq_len - configs.patch_len) // configs.stride + 1

        self.revin = configs.revin
        if self.revin:
            self.revin_layer = RevIN(configs.enc_in, affine=configs.affine,
                                     subtract_last=configs.subtract_last)

        self.padding_patch = configs.padding_patch
        if self.padding_patch == 'end':
            self.padding_patch_layer = nn.ReplicationPad1d((0, configs.stride))
            patch_num += 1

        self.backbone = PatchEncoder(n_vars=configs.enc_in, patch_num=patch_num, patch_len=configs.patch_len,
                                     n_layers=configs.e_layers, d_model=configs.d_model,
                                     n_heads=configs.n_heads, dropout=configs.dropout)
        self.head = ForecastHead(n_vars=configs.enc_in, in_features=configs.d_model * patch_num,
                                 horizon=configs.pred_len, individual=configs.individual,
                                 dropout=configs.head_dropout)

    def forward(self, x: Tensor) -> Tensor:  # [B, L, C] -> [B, H, C]
        if self.revin:
            x = self.revin_layer(x, 'norm')

        x = x.transpose(1, 2)  # [B, C, L]
        if self.padding_patch == 'end':
            x = self.padding_patch_layer(x)
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # [B, C, N, patch_len]

        y = self.head(self.backbone(patches)).transpose(1, 2)  # [B, H, C]
        return self.revin_layer(y, 'denorm') if self.revin else y


class PatchEncoder(nn.Module):
    """Embed the patches and run the encoder on each variable independently."""

    def __init__(self, n_vars: int, patch_num: int, patch_len: int, n_layers: int, d_model: int,
                 n_heads: int, dropout: float):
        super().__init__()
        self.W_P = nn.Linear(patch_len, d_model)
        self.W_pos = nn.Parameter(torch.empty(n_vars, patch_num, d_model).uniform_(-0.02, 0.02))
        self.dropout = nn.Dropout(dropout)
        self.encoder = Encoder(n_layers, d_model, n_heads, patch_num, dropout)

    def forward(self, patches: Tensor) -> Tensor:  # [B, C, N, patch_len] -> [B, C, N, D]
        x = self.W_P(patches) + self.W_pos
        z = self.encoder(self.dropout(x.flatten(0, 1)))  # variables are folded into the batch
        return z.view_as(x)


class Encoder(nn.Module):
    """Stack of layers that hand their raw attention scores on to the next layer."""

    def __init__(self, n_layers: int, d_model: int, n_heads: int, patch_num: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(EncoderLayer(d_model, n_heads, patch_num, dropout) for _ in range(n_layers))

    def forward(self, x: Tensor) -> Tensor:  # [B*C, N, D]
        scores = None
        for layer in self.layers:
            x, scores = layer(x, scores)
        return x


class EncoderLayer(nn.Module):
    """Gated residual attention followed by add & norm. There is no feed-forward block."""

    # Checkpoints written by earlier versions also contain a feed-forward block that was built but
    # never used, and a constant scaling factor. They have no effect on the output, so skip them.
    _LEGACY_KEYS = ('ff.', 'norm_ffn.', 'self_attn.sdp_attn.')

    def __init__(self, d_model: int, n_heads: int, patch_num: int, dropout: float):
        super().__init__()
        self.self_attn = GatedResidualAttention(d_model, n_heads, patch_num, dropout)
        self.dropout_attn = nn.Dropout(dropout)
        self.norm_attn = nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(d_model), Transpose(1, 2))

    def forward(self, x: Tensor, prev_scores: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        attended, scores = self.self_attn(x, prev_scores)
        return self.norm_attn(x + self.dropout_attn(attended)), scores

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        legacy = tuple(prefix + key for key in self._LEGACY_KEYS)
        for key in [key for key in state_dict if key.startswith(legacy)]:
            del state_dict[key]
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class GatedResidualAttention(nn.Module):
    """Multi-head self-attention with residual scores and a learned gate.

        S_l    = Q K^T / sqrt(d_k) + S_{l-1}
        output = (G * softmax(S_l)) V,    G = W_G x

    The gate holds one weight per (head, query patch, key patch) and is not normalised, so it can
    amplify, suppress or flip the contribution of a single patch.
    """

    def __init__(self, d_model: int, n_heads: int, patch_num: int, dropout: float):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f'd_model ({d_model}) must be divisible by n_heads ({n_heads})')
        self.n_heads = n_heads
        self.scale = (d_model // n_heads) ** -0.5

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.G_V = nn.Linear(d_model, n_heads * patch_num)
        self.to_out = nn.Sequential(nn.Linear(d_model, d_model), nn.Dropout(dropout))

    def _split_heads(self, x: Tensor) -> Tensor:  # [B*C, N, heads * dim] -> [B*C, heads, N, dim]
        return x.view(*x.shape[:2], self.n_heads, -1).transpose(1, 2)

    def forward(self, x: Tensor, prev_scores: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        query, key, value, gate = (self._split_heads(proj(x)) for proj in (self.W_Q, self.W_K, self.W_V, self.G_V))

        scores = query @ key.transpose(-2, -1) * self.scale  # [B*C, heads, N, N]
        if prev_scores is not None:
            scores = scores + prev_scores

        out = (gate * scores.softmax(dim=-1)) @ value  # [B*C, heads, N, dim]
        return self.to_out(out.transpose(1, 2).flatten(2)), scores


class ForecastHead(nn.Module):
    """Flatten the patches of a variable and project them to the forecast horizon."""

    def __init__(self, n_vars: int, in_features: int, horizon: int, individual: bool, dropout: float):
        super().__init__()
        self.individual = individual
        if individual:
            self.linears = nn.ModuleList(nn.Linear(in_features, horizon) for _ in range(n_vars))
        else:
            self.linear = nn.Linear(in_features, horizon)
        self.dropout = nn.Dropout(dropout)

    def forward(self, z: Tensor) -> Tensor:  # [B, C, N, D] -> [B, C, H]
        z = z.transpose(2, 3).flatten(2)  # [B, C, D * N]
        if self.individual:
            return torch.stack([self.dropout(linear(z[:, i])) for i, linear in enumerate(self.linears)], dim=1)
        return self.dropout(self.linear(z))
