#!/bin/bash

#SBATCH --partition=gpu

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
data_path_name=ETTh1.csv
model_id_name=ETTh1
data_name=ETTh1
time=`date +%Y%m%d-%H%M%S`
random_seed=2021
for pred_len in 96 192 336 720
do
    python -u run_longExp.py \
      --gau 1 \
      --gb 0 \
      --res_attention 0 \
      --pe_3d 1 \
      --norm 1 \
      --qkv_bias 0 \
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
      --enc_in 7 \
      --e_layers 3 \
      --n_heads 1 \
      --d_model 32 \
      --d_ff 128 \
      --dropout 0.1\
      --fc_dropout 0.1\
      --head_dropout 0\
      --patch_len 8 \
      --stride 4 \
      --des 'Exp' \
      --lradj 'constant'\
      --train_epochs 100 \
      --patience 10 \
      --itr 1 --batch_size 128 --learning_rate 0.0001 >logs/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len'_new_model'$time.log
done

data_path_name=ETTh2.csv
model_id_name=ETTh2
data_name=ETTh2
for pred_len in 96 192 336 720
do
    python -u run_longExp.py \
      --gau 1 \
      --gb 0 \
      --pe_3d 1 \
      --norm 1 \
      --res_attention 0 \
      --qkv_bias 0 \
      --ffn 0 \
      --random_seed $random_seed \
      --padding_patch none \
      --mask_flag 0 \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 7 \
      --e_layers 3 \
      --n_heads 1 \
      --d_model 16 \
      --d_ff 128 \
      --dropout 0.3\
      --fc_dropout 0.3\
      --head_dropout 0\
      --patch_len 16\
      --stride 8\
      --des 'Exp' \
      --lradj 'constant'\
      --train_epochs 100\
      --patience 10 \
      --itr 1 --batch_size 128 --learning_rate 0.0001 >logs/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len'_new_model'$time.log
done