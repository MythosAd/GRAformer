# Changelog / 更新说明

## 2026-12-23

A clean-up of the research code. The GRAformer architecture is unchanged. Trained for 3 epochs on ETTh1 from the same initial weights, the old and the new code give identical test predictions.

### Changed

- Rewrote the core files: `exp/exp_main.py` (860 → 202 lines), `models/GRAformer.py` (805 → 191), `data_provider/data_loader.py` (398 → 133).
- Batches are cut out of the series in one indexing step: loading is about 4 times faster on ETTh1 and Weather.
- `run_longExp.py` and the main models no longer need `einops` or `scikit-learn`.
- Added the files that were missing from the repository: `layers/Embed.py`, `layers/NormalizingFlow.py`, `models/Mlinear.py`, `scripts/`, `requirements.txt`.
- Removed 32 unused files, and the XGBoost/LightGBM experiments inside `exp_main.py`. They remain in the git history.
- Added the Apache 2.0 `LICENSE`. Removed the `llama` baseline and its two scripts, because its code came under GPL v3.

### Fixed

- The model name `GRUformer`, used by the scripts, was unknown. It is now an alias of `GRAformer`.
- GRAformer crashed with `--n_heads` greater than 1. Every head now has its own gate.
- Autoformer, Informer, Transformer and PatchNorm could not run.
- `--use_amp` trained without autocast, and `--use_gpu False` still used the GPU.
- Evaluating a saved model looked for `1.pth` instead of `checkpoint.pth`.
- `VAR.py`, `VAR_full.py` and `VAR_pytorch_GPU.py` printed MSE as MAE and MAE as MSE.

### Good to know

- Old GRAformer checkpoints still load. A feed-forward layer that was created but never used is gone, so the same seed now gives different initial weights.
- New defaults: `--root_path ./dataset/` and `--num_workers 0`.
- 28 scripts use a model called `PatchRnn`, which is not part of this repository. They are kept as a record of the hyperparameters and cannot be run.
- `VAR*.py` also need `statsmodels`; `deepAR.py` and `deepVar.py` need `gluonts`. These scripts were not re-run for this update.

---

## 2026-12-23（中文）

整理研究代码。GRAformer 的模型结构没有改变：在 ETTh1 上从相同初始权重训练 3 个 epoch，新旧代码的测试集预测完全相同。

### 改动

- 重写核心文件：`exp/exp_main.py`（860 → 202 行）、`models/GRAformer.py`（805 → 191 行）、`data_provider/data_loader.py`（398 → 133 行）。
- 整批数据一次索引取出，在 ETTh1 和 Weather 上加载速度约为原来的 4 倍。
- `run_longExp.py` 和主要模型不再依赖 `einops` 和 `scikit-learn`。
- 补上仓库里缺少的文件：`layers/Embed.py`、`layers/NormalizingFlow.py`、`models/Mlinear.py`、`scripts/`、`requirements.txt`。
- 删除 32 个没有用到的文件，以及 `exp_main.py` 里的 XGBoost/LightGBM 实验代码，需要时可从 git 历史找回。
- 新增 Apache 2.0 许可证 `LICENSE`。`llama` 基线的代码采用 GPL v3，因此连同它的两个脚本一起删除。

### 修复

- 脚本使用的模型名 `GRUformer` 无法识别，现在是 `GRAformer` 的别名。
- `--n_heads` 大于 1 时 GRAformer 会崩溃，现在每个头有自己的门控。
- Autoformer、Informer、Transformer、PatchNorm 无法运行。
- `--use_amp` 训练时没有启用 autocast；`--use_gpu False` 仍会使用 GPU。
- 评估已保存的模型时读取的是 `1.pth`，而不是 `checkpoint.pth`。
- `VAR.py`、`VAR_full.py`、`VAR_pytorch_GPU.py` 输出的 MSE 和 MAE 互相写反。

### 注意

- 旧的 GRAformer checkpoint 仍可加载。删除了一个创建后从未使用的前馈层，所以相同随机种子得到的初始权重与以前不同。
- 默认值有变：`--root_path ./dataset/`、`--num_workers 0`。
- 28 个脚本使用的 `PatchRnn` 模型不在本仓库中，保留它们只为记录超参数，无法运行。
- `VAR*.py` 还需要 `statsmodels`，`deepAR.py` 和 `deepVar.py` 需要 `gluonts`。这次更新没有重新运行这些脚本。
