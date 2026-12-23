"""Train and evaluate one model on one dataset. See scripts/ for ready-made configurations."""
import argparse
import random

import numpy as np
import torch

from exp.exp_main import MODELS, OPTIMIZERS, Exp_Main


def str2bool(value):
    if value.lower() in ('1', 'true', 'yes'):
        return True
    if value.lower() in ('0', 'false', 'no'):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got '{value}'")


def parse_args():
    parser = argparse.ArgumentParser(description='GRAformer and baselines for long-term time series forecasting')

    # basic config
    parser.add_argument('--random_seed', type=int, default=2021, help='random seed')
    parser.add_argument('--is_training', type=int, required=True, help='1: train and test; 0: test a saved checkpoint')
    parser.add_argument('--model_id', type=str, required=True, help='name of the experiment')
    parser.add_argument('--model', type=str, required=True, help=f'options: [{", ".join(MODELS)}]')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--itr', type=int, default=2, help='how often to repeat the experiment')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
    parser.add_argument('--do_predict', action='store_true', help='also forecast beyond the end of the data')
    parser.add_argument('--test_flop', action='store_true', help='print parameters and MACs instead of testing')

    # data
    parser.add_argument('--data', type=str, required=True, help='options: [ETTh1, ETTh2, ETTm1, ETTm2, custom]')
    parser.add_argument('--root_path', type=str, default='./dataset/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M', choices=['M', 'S', 'MS'],
                        help='M: multivariate predict multivariate, S: univariate predict univariate, '
                             'MS: multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options: [s:secondly, t:minutely, h:hourly, d:daily, '
                             'b:business days, w:weekly, m:monthly], or more detailed like 15min or 3h')
    parser.add_argument('--embed', type=str, default='timeF', help='time features encoding: [timeF, fixed, learned]')
    parser.add_argument('--num_workers', type=int, default=0, help='data loader num workers')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')

    # GRAformer and the other patch-based models
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')
    parser.add_argument('--stride', type=int, default=8, help='stride')
    parser.add_argument('--padding_patch', default='end', help='None: None; end: padding on the end')
    parser.add_argument('--revin', type=int, default=1, help='RevIN; True 1 False 0')
    parser.add_argument('--affine', type=int, default=0, help='RevIN-affine; True 1 False 0')
    parser.add_argument('--subtract_last', type=int, default=0, help='0: subtract mean; 1: subtract last')
    parser.add_argument('--decomposition', type=int, default=0, help='decomposition; True 1 False 0')
    parser.add_argument('--kernel_size', type=int, default=25, help='decomposition-kernel')
    parser.add_argument('--individual', type=int, default=0, help='individual head; True 1 False 0')
    parser.add_argument('--fc_dropout', type=float, default=0.05, help='fully connected dropout')
    parser.add_argument('--head_dropout', type=float, default=0.0, help='head dropout')

    # Ablation switches of the prototype that preceded GRAformer. The scripts still pass them and they are
    # part of the run name, but only the Prompt_* models read any of them (mask_flag and pe_3d).
    parser.add_argument('--mask_flag', type=int, default=0, help='attention mask')
    parser.add_argument('--pe_3d', type=int, default=0, help='0: learnable, 1: 3d learnable, 2: RoPE')
    parser.add_argument('--gau', type=int, default=0, help='gated attention')
    parser.add_argument('--gb', type=int, default=0, help='1: gate over all variables, 0: gate per variable')
    parser.add_argument('--LEB', type=int, default=0, help='language embedding')
    parser.add_argument('--reluSquared', type=int, default=0, help='squared ReLU instead of softmax')
    parser.add_argument('--res_attention', type=int, default=1, help='residual attention')
    parser.add_argument('--rnn_matrix', type=int, default=0, help='recurrent attention bias')
    parser.add_argument('--ffn', type=int, default=1, help='feed-forward block')
    parser.add_argument('--resi_dual', type=int, default=0, help='dual norm')
    parser.add_argument('--norm', type=int, default=1, help='0: layer norm, 1: batch norm, 2: RMS norm')
    parser.add_argument('--qkv_bias', type=int, default=1, help='bias in the attention projections')
    parser.add_argument('--attention', type=int, default=0, help='attention variant: 0, 1, 2, 3')

    # transformer sizes, shared by most models
    parser.add_argument('--enc_in', type=int, default=7, help='number of input variables')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--dropout', type=float, default=0.05, help='dropout')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--embed_type', type=int, default=0,
                        help='0: default, 1: value + temporal + positional embedding, 2: value + temporal embedding, '
                             '3: value + positional embedding, 4: value embedding')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false', help='turn off distilling in the encoder')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in encoder')

    # optimization
    parser.add_argument('--optim', type=str, default='Adam', choices=list(OPTIMIZERS), help='optimizer')
    parser.add_argument('--train_epochs', type=int, default=100, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=128, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--loss', type=str, default='mse', help='loss function')
    parser.add_argument('--lradj', type=str, default='type3',
                        help='learning rate schedule: TST (one-cycle) or a key of utils.tools.LR_FACTORS')
    parser.add_argument('--pct_start', type=float, default=0.3, help='warm-up share of the one-cycle schedule')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision')

    # GPU
    parser.add_argument('--use_gpu', type=str2bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus')
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multiple gpus')

    args = parser.parse_args()
    args.use_gpu = args.use_gpu and torch.cuda.is_available()
    if args.use_gpu and args.use_multi_gpu:
        args.device_ids = [int(device) for device in args.devices.split(',')]
        args.gpu = args.device_ids[0]
    return args


def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_name(args, iteration):
    """Name of the checkpoint and result folders. Changing it orphans the results of earlier runs."""
    return (f'{args.model_id}_{args.model}_{args.data}_ft{args.features}_sl{args.seq_len}_ll{args.label_len}'
            f'_pl{args.pred_len}_dm{args.d_model}_nh{args.n_heads}_el{args.e_layers}_dl{args.d_layers}'
            f'_df{args.d_ff}_fc{args.factor}_eb{args.embed}_dt{args.distil}_{args.des}_{iteration}'
            f'_mf{args.mask_flag}_rs{args.res_attention}_3pe{args.pe_3d}_pad{args.padding_patch}_gau{args.gau}'
            f'_rnnM{args.rnn_matrix}_leb{args.LEB}_rsq{args.reluSquared}_ffn{args.ffn}_2nm{args.resi_dual}'
            f'_norm{args.norm}_bias{args.qkv_bias}_gb{args.gb}_{args.patch_len}_{args.stride}_{args.attention}')


def main():
    args = parse_args()
    fix_seed(args.random_seed)
    print('Args in experiment:')
    print(args)

    if not args.is_training:
        name = run_name(args, 0)
        print(f'>>>>>>>testing : {name}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
        Exp_Main(args).test(name, test=1)
        return

    for iteration in range(args.itr):
        name = run_name(args, iteration)
        exp = Exp_Main(args)
        print(f'>>>>>>>start training : {name}>>>>>>>>>>>>>>>>>>>>>>>>>>')
        exp.train(name)
        print(f'>>>>>>>testing : {name}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
        exp.test(name)
        if args.do_predict:
            print(f'>>>>>>>predicting : {name}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
            exp.predict(name, load=True)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
