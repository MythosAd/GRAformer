#!/bin/bash

#SBATCH --partition=a100x4

#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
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
data_path_name=traffic.csv
model_id_name=traffic
data_name=custom

random_seed=2021
for pred_len in 96
do
  for res_attention in 1 0
  do
    for qkv_bias in 0
      do
          for pe_3d in 0 1
          do
            for learning_rate in 0.0001
            do
              python -u run_longExp.py \
              --gau 1 \
              --gb 0 \
              --pe_3d $pe_3d \
              --norm 1 \
              --qkv_bias $qkv_bias \
              --res_attention $res_attention \
              --ffn 0 \
              --padding_patch None \
              --mask_flag 0 \
              --random_seed $random_seed \
              --is_training 1 \
              --root_path $root_path_name \
              --data_path $data_path_name \
              --model_id $model_id_name'_'$seq_len'_'$pred_len \
              --model $model_name \
              --data $data_name \
              --features M \
              --seq_len $seq_len \
              --pred_len $pred_len \
              --enc_in 862 \
              --e_layers 3 \
              --n_heads 1 \
              --d_model 128 \
              --d_ff 256 \
              --dropout 0.1\
              --fc_dropout 0.1\
              --head_dropout 0\
              --patch_len 16\
              --stride 8\
              --des 'Exp' \
              --train_epochs 120\
              --patience 10\
              --lradj 'TST'\
              --pct_start 0.2\
              --itr 1 --batch_size 24 --learning_rate $learning_rate >logs/LongForecasting/$model_name'_'$model_id_name'_lr_'$learning_rate.log
              done
          done
      done
  done
done