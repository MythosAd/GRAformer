# GRAformer: A gated residual attention transformer for multivariate time series forecasting

### This is the official implementation of GRAformer: [A gated residual attention transformer for multivariate time series forecasting](https://www.sciencedirect.com/science/article/abs/pii/S0925231224002376).


See [CHANGELOG.md](CHANGELOG.md) for the latest changes (更新说明).

## Key Designs

:star: **Gated Residual Attention**: every series is segmented into patches that serve as input tokens. Attention scores are accumulated from layer to layer, and the normalised weights are multiplied by a gate predicted from the query patch:

```
S_l    = Q K^T / sqrt(d_k) + S_{l-1}
output = (G * softmax(S_l)) V,    G = W_G x
```

:star: **Channel Adaptation Infusion**: a small subset of the parameters, the position embedding, is learned per variable (channel-dependent), while all remaining parameters are shared by the variables (channel-independent).

The whole model is in [`GRAformer/models/GRAformer.py`](GRAformer/models/GRAformer.py), about 200 lines.

## Results

### Supervised Learning

GRAformer outshines the best results achieved by Transformer-based models, delivering an impressive overall 1.0% reduction in Mean Squared Error (MSE) and a 1% decrease in Mean Absolute Error (MAE). Remarkably, it also boasts twice the training speed compared to the fastest model PatchTST. Furthermore, GRAformer surpasses the performance of non-Transformer-based models like DLinear, MTGNN, AGLGNN, and DeepAR, solidifying its position as a standout in the field.

[//]: # (![alt text]&#40;https://github.com/yuqinie98/PatchTST/blob/main/pic/table3.png&#41;)




## Getting Started


All commands are run from the `GRAformer/` folder that contains `run_longExp.py`.

1. Install the requirements: ```pip install -r requirements.txt```

2. Download the datasets from [Autoformer](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy) and put the csv files into ```./dataset```.

3. Train and evaluate. ```./scripts/GRUformer``` holds the configurations for GRAformer (GRUformer was its working title), the other folders those of the baselines:

```
sh scripts/GRUformer/weather.sh
```

or call the entry point directly:

```
python run_longExp.py --is_training 1 --model GRAformer --model_id ETTh1_336_96 \
    --data ETTh1 --data_path ETTh1.csv --enc_in 7 --seq_len 336 --pred_len 96 \
    --e_layers 3 --n_heads 1 --d_model 32 --dropout 0.2 --patch_len 8 --stride 4 --padding_patch None \
    --batch_size 256 --itr 1
```

The metrics are appended to ```./result.txt```, predictions are written to ```./results/``` and checkpoints to ```./checkpoints/```. Add ```--is_training 0``` to evaluate a saved checkpoint again. You can adjust the hyperparameters to your needs (e.g. different patch lengths, look-back windows and prediction lengths).

### Project layout

```
GRAformer/
  run_longExp.py     entry point: arguments, training, testing
  exp/               training and evaluation loop
  data_provider/     sliding-window datasets and loaders
  models/            GRAformer.py and the baseline models
  layers/            building blocks shared by the models
  utils/             metrics, time features, early stopping, plotting
  scripts/           experiment configurations
```

## Acknowledgement

We appreciate the following github repo very much for the valuable code base and datasets:

https://github.com/cure-lab/LTSF-Linear

https://github.com/zhouhaoyi/Informer2020

https://github.com/thuml/Autoformer

https://github.com/MAZiqing/FEDformer

https://github.com/alipay/Pyraformer

https://github.com/ts-kim/RevIN

https://github.com/timeseriesAI/tsai

https://github.com/yuqinie98/PatchTST/
## Contact

If you have any questions or concerns, please contact me:  yangchengcao@whu.edu.cn or submit an issue

## Citation

If you find this repo useful in your research, please consider citing our paper as follows:

```
@article{yang2024graformer,
  title={GRAformer: A gated residual attention transformer for multivariate time series forecasting},
  author={Yang, Chengcao and Wang, Yutian and Yang, Bing and Chen, Jun},
  journal={Neurocomputing},
  volume={581},
  pages={127466},
  year={2024},
  publisher={Elsevier}
}
```

