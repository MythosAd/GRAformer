"""Training, evaluation and forecasting, shared by GRAformer and all baselines."""
import importlib
import os
import time
import warnings

import numpy as np
import torch
from torch import nn, optim
from torch.optim import lr_scheduler

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.metrics import metric
from utils.tools import EarlyStopping, adjust_learning_rate, test_params_flop, visual

warnings.filterwarnings('ignore')

# Each name is a module in models/ that defines a `Model` class.
MODELS = ('GRAformer', 'PatchTST', 'PatchNorm', 'Prompt_TST', 'llama',
          'Linear', 'DLinear', 'NLinear', 'Mlinear',
          'MTGNN', 'StemGNN', 'ADLGNN', 'LSTNET',
          'Autoformer', 'Informer', 'Transformer')
MODEL_ALIASES = {'GRUformer': 'GRAformer'}  # the working title, still used by scripts/GRUformer
ENCODER_DECODER_MODELS = ('Autoformer', 'Informer', 'Transformer')

OPTIMIZERS = {'Adam': optim.Adam, 'AdamW': optim.AdamW, 'SGD': optim.SGD}


class Exp_Main(Exp_Basic):
    def _build_model(self):
        name = MODEL_ALIASES.get(self.args.model, self.args.model)
        if name not in MODELS:
            raise ValueError(f"Unknown model '{name}', choose from: {', '.join(MODELS)}")
        # Import only the requested model, so that a baseline with a missing dependency cannot break the others.
        model = importlib.import_module(f'models.{name}').Model(self.args).float()

        if self.args.use_gpu and self.args.use_multi_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _checkpoint_path(self, setting):
        return os.path.join(self.args.checkpoints, setting, 'checkpoint.pth')

    def _load_checkpoint(self, setting):
        state = torch.load(self._checkpoint_path(setting), map_location=self.device)
        self.model.load_state_dict(state)

    def _run_model(self, batch_x, batch_y, x_mark, y_mark):
        with torch.autocast('cuda', enabled=self.args.use_amp and self.device.type == 'cuda'):
            if self.args.model in ENCODER_DECODER_MODELS:
                # The decoder sees the last known steps, followed by zeros for the horizon.
                horizon = batch_y.new_zeros(batch_y.shape[0], self.args.pred_len, batch_y.shape[2])
                decoder_input = torch.cat([batch_y[:, :self.args.label_len], horizon], dim=1)
                outputs = self.model(batch_x, x_mark, decoder_input, y_mark)
            else:
                outputs = self.model(batch_x)
        # Some models also return attention maps or a mixing weight.
        return outputs[0] if isinstance(outputs, tuple) else outputs

    def _to_device(self, batch):
        return [tensor.to(self.device) for tensor in batch]

    def _forecast(self, batch):
        """Return (prediction, truth) over the horizon, both [batch, pred_len, targets]."""
        batch = self._to_device(batch)
        first_target = -1 if self.args.features == 'MS' else 0
        prediction, truth = self._run_model(*batch), batch[1]
        return (prediction[:, -self.args.pred_len:, first_target:],
                truth[:, -self.args.pred_len:, first_target:])

    @torch.no_grad()
    def vali(self, loader, criterion):
        self.model.eval()
        losses = [criterion(*self._forecast(batch)) for batch in loader]
        self.model.train()
        return torch.stack(losses).mean().item()

    def train(self, setting):
        _, train_loader = self._get_data(flag='train')
        _, vali_loader = self._get_data(flag='val')
        _, test_loader = self._get_data(flag='test')

        checkpoint_dir = os.path.dirname(self._checkpoint_path(setting))
        os.makedirs(checkpoint_dir, exist_ok=True)

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        criterion = nn.MSELoss()
        optimizer = OPTIMIZERS[self.args.optim](self.model.parameters(), lr=self.args.learning_rate)
        scaler = torch.cuda.amp.GradScaler(enabled=self.args.use_amp and self.device.type == 'cuda')
        # Only lradj='TST' steps this scheduler, but creating it already lowers the learning rate of the
        # first epoch to max_lr / 25 and raises Adam's beta1 to 0.95. The published runs include that.
        scheduler = lr_scheduler.OneCycleLR(optimizer, max_lr=self.args.learning_rate,
                                            epochs=self.args.train_epochs, steps_per_epoch=train_steps,
                                            pct_start=self.args.pct_start)

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f'Model parameters: {n_params / 1e6:.3f}M ({n_params * 4 / 1024 ** 2:.2f} MB in float32)')

        for epoch in range(1, self.args.train_epochs + 1):
            self.model.train()
            losses = []
            epoch_start = log_start = time.time()

            for step, batch in enumerate(train_loader, start=1):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(*self._forecast(batch))
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                losses.append(loss.detach())  # .item() here would make the GPU wait on every step

                if self.args.lradj == 'TST':
                    scheduler.step()

                if step % 100 == 0:
                    print(f'\titers: {step}, epoch: {epoch} | loss: {loss.item():.7f}')
                    speed = (time.time() - log_start) / 100
                    steps_left = (self.args.train_epochs - epoch + 1) * train_steps - step
                    print(f'\tspeed: {speed:.4f}s/iter; left time: {speed * steps_left:.4f}s')
                    log_start = time.time()

            train_loss = torch.stack(losses).mean().item()
            print(f'Epoch: {epoch} cost time: {time.time() - epoch_start}')
            vali_loss = self.vali(vali_loader, criterion)
            test_loss = self.vali(test_loader, criterion)
            print(f'Epoch: {epoch}, Steps: {train_steps} | Train Loss: {train_loss:.7f} '
                  f'Vali Loss: {vali_loss:.7f} Test Loss: {test_loss:.7f}')

            early_stopping(vali_loss, self.model, checkpoint_dir)
            if early_stopping.early_stop:
                print('Early stopping')
                break

            if self.args.lradj == 'TST':
                print(f'Updating learning rate to {scheduler.get_last_lr()[0]}')
            else:
                adjust_learning_rate(optimizer, epoch, self.args)

        self._load_checkpoint(setting)
        return self.model

    @torch.no_grad()
    def test(self, setting, test=0):
        """Evaluate on the test split; `test=1` restores the checkpoint of an earlier run first."""
        if self.args.test_flop:
            test_params_flop(self.model, (self.args.seq_len, self.args.enc_in))
            return

        _, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self._load_checkpoint(setting)

        self.model.eval()
        predictions, truths, examples = [], [], []
        start = time.time()
        for step, batch in enumerate(test_loader):
            prediction, truth = (tensor.cpu().numpy() for tensor in self._forecast(batch))
            predictions.append(prediction)
            truths.append(truth)
            if step % 20 == 0:
                examples.append((step, batch[0][0, :, -1].numpy(), prediction[0, :, -1], truth[0, :, -1]))
        elapsed = time.time() - start
        print(f'test-- cost time: {elapsed}, batches: {len(predictions)}, '
              f'per batch: {elapsed * 1000 / len(predictions)}ms')

        plot_dir = os.path.join('./test_results', setting)
        os.makedirs(plot_dir, exist_ok=True)
        for step, history, prediction, truth in examples:
            visual(np.concatenate([history, truth]), np.concatenate([history, prediction]),
                   os.path.join(plot_dir, f'{step}.pdf'))

        predictions, truths = np.concatenate(predictions), np.concatenate(truths)
        mae, mse, _, _, _, rse, _ = metric(predictions, truths)
        summary = f'mse:{mse}, mae:{mae}, rse:{rse}'
        print(summary)
        with open('result.txt', 'a') as f:
            f.write(f'{setting}  \n{summary}\n\n')

        self._save_result(setting, 'pred.npy', predictions)

    @torch.no_grad()
    def predict(self, setting, load=False):
        """Forecast the `pred_len` steps after the end of the data file."""
        _, pred_loader = self._get_data(flag='pred')
        if load:
            self._load_checkpoint(setting)

        self.model.eval()
        predictions = [self._run_model(*self._to_device(batch)).cpu().numpy() for batch in pred_loader]
        self._save_result(setting, 'real_prediction.npy', np.concatenate(predictions))

    @staticmethod
    def _save_result(setting, file_name, array):
        folder = os.path.join('./results', setting)
        os.makedirs(folder, exist_ok=True)
        np.save(os.path.join(folder, file_name), array)
