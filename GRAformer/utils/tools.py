import matplotlib.pyplot as plt
import numpy as np
import torch

plt.switch_backend('agg')

# lradj -> factor on the base learning rate once the given epoch (counted from 1) is finished
LR_FACTORS = {
    'type1': lambda epoch: 0.5 ** (epoch - 1),
    'type3': lambda epoch: 1 if epoch < 3 else 0.9 ** (epoch - 3),
    'constant': lambda epoch: 1,
    '3': lambda epoch: 1 if epoch < 10 else 0.1,
    '4': lambda epoch: 1 if epoch < 15 else 0.1,
    '5': lambda epoch: 1 if epoch < 25 else 0.1,
    '6': lambda epoch: 1 if epoch < 5 else 0.1,
}
# lradj='type2' ignores the base learning rate and only changes it after these epochs
TYPE2_LR = {2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6, 10: 5e-7, 15: 1e-7, 20: 5e-8}


def adjust_learning_rate(optimizer, epoch, args):
    if args.lradj == 'type2':
        lr = TYPE2_LR.get(epoch)
        if lr is None:
            return
    else:
        lr = args.learning_rate * LR_FACTORS[args.lradj](epoch)

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    print(f'Updating learning rate to {lr}')


class EarlyStopping:
    """Keep the checkpoint with the lowest validation loss and stop after `patience` epochs without progress."""

    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.counter = 0
        self.early_stop = False
        self.val_loss_min = np.inf

    def __call__(self, val_loss, model, path):
        if val_loss > self.val_loss_min - self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            self.early_stop = self.counter >= self.patience
        else:
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), f'{path}/checkpoint.pth')
        self.val_loss_min = val_loss


def visual(true, preds=None, name='./pic/test.pdf'):
    """Plot the ground truth, optionally with the prediction, and save it to `name`."""
    figure = plt.figure()
    plt.plot(true, label='GroundTruth', linewidth=2)
    if preds is not None:
        plt.plot(preds, label='Prediction', linewidth=2)
    plt.legend()
    plt.savefig(name, bbox_inches='tight')
    plt.close(figure)


def test_params_flop(model, x_shape):
    """Print the parameter count and MACs of a model that takes a single [batch, *x_shape] input."""
    from ptflops import get_model_complexity_info

    n_params = sum(p.numel() for p in model.parameters())
    print(f'INFO: Trainable parameter count: {n_params / 1e6:.2f}M')
    macs, params = get_model_complexity_info(model, x_shape, as_strings=True, print_per_layer_stat=True)
    print(f'{"Computational complexity: ":<30}  {macs:<8}')
    print(f'{"Number of parameters: ":<30}  {params:<8}')


if __name__ == '__main__':  # plot one of the schedules above
    lradj = 'type3'
    epochs = range(1, 101)
    plt.plot(epochs, [1e-4 * LR_FACTORS[lradj](epoch) for epoch in epochs], label=lradj)
    plt.legend()
    plt.savefig(lradj)
