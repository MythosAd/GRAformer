#!/bin/bash
#SBATCH --partition=a100x4

#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.error
if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi
seq_len=336
model_name=PatchRnn

root_path_name=./dataset/
data_path_name=weather.csv
model_id_name=weather
data_name=custom
time=`date +%Y%m%d-%H%M%S`
random_seed=2021
for pred_len in 96 192 336 720
do
  for pe_3d in 1
  do
    for qkv_bias in 0
      do
      python -u run_longExp.py \
        --random_seed $random_seed \
        --pe_3d $pe_3d \
        --gau 1\
        --gb 0 \
        --LEB 0 \
        --ffn 0 \
        --padding_patch None \
        --qkv_bias $qkv_bias \
        --reluSquared 0 \
        --norm 0 \
        --res_attention 0 \
        --is_training 1 \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id $model_id_name'_'$seq_len'_'$pred_len \
        --model $model_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --pred_len $pred_len \
        --enc_in 21 \
        --e_layers 3 \
        --n_heads 1 \
        --d_model 256 \
        --d_ff 256 \
        --dropout 0.15\
        --fc_dropout 0.15\
        --head_dropout 0\
        --patch_len 16\
        --stride 8\
        --des 'Exp' \
        --train_epochs 100\
        --patience 10\
        --itr 1 --batch_size 128 --learning_rate 0.0001 >logs/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len'_'$pe_3d'_'$qkv_bias'_'$time.log
      done
  done
done