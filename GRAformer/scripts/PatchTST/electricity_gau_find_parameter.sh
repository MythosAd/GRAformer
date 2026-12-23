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
data_path_name=electricity.csv
model_id_name=Electricity
data_name=custom

random_seed=2021
for pe_3d in 0 1
do
for d_model in 128 256
  do
    for pred_len in 96 192 336 720
    do
        python -u run_longExp.py \
          --random_seed $random_seed \
          --is_training 1 \
          --gau 1\
          --pe_3d $pe_3d\
          --reluSquared 0 \
          --LEB 0 \
          --ffn 0 \
          --padding_patch None \
          --mask_flag 0 \
          --root_path $root_path_name \
          --data_path $data_path_name \
          --model_id $model_id_name'_'$seq_len'_'$pred_len \
          --model $model_name \
          --data $data_name \
          --features M \
          --seq_len $seq_len \
          --pred_len $pred_len \
          --enc_in 321 \
          --e_layers 3 \
          --n_heads 1 \
          --d_model $d_model \
          --d_ff 256 \
          --dropout 0.2\
          --fc_dropout 0.2\
          --head_dropout 0\
          --patch_len 16\
          --stride 8\
          --des 'Exp' \
          --train_epochs 100\
          --patience 10\
          --lradj 'TST'\
          --pct_start 0.2\
          --itr 1 --batch_size 32 --learning_rate 0.0001 >logs/LongForecasting/$d_model'_'$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log
    done
  done
done