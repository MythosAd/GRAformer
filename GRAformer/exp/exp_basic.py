import torch


class Exp_Basic:
    """Picks the device and puts the model on it."""

    def __init__(self, args):
        self.args = args
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError

    def _acquire_device(self):
        if self.args.use_gpu:
            print(f'Use GPU: cuda:{self.args.gpu}')
            return torch.device(f'cuda:{self.args.gpu}')
        print('Use CPU')
        return torch.device('cpu')
