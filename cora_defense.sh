#!/bin/bash
# PRAETORIAN defense on Cora — main-table setting.
# Runs all four attacks (DPGBA / UGBA / GTA / SBA) over the 5 pre-generated
# poisoned datasets in ./Cora/ (see scripts/download_datasets.sh).
# Results are appended to {ATTACK}_Cora_defense.log in the current directory.
#
# The exact arguments of the reported runs are recorded in the
# Namespace(...) header of results/main/*.log.

attacks=(DPGBA UGBA GTA SBA)
seed=1                  # training seed (UGBA used seed 58 in the paper run)
lr=0.001
mask_rate=0.1
num_layers=2
num_hidden=512
num_decoder_layers=1
k_hop=0                 # 0 = no top-k trigger-edge filtering
epochs=1500

for attack in "${attacks[@]}"; do
  for backdoor_file in ./Cora/*${attack}*train*; do
    python defense.py \
      --dataset cora \
      --encoder gat \
      --decoder gat \
      --seed $seed \
      --device 0 \
      --backdoor_train_file "$backdoor_file" \
      --use_cfg \
      --concat_hidden \
      --save_model \
      --lr $lr \
      --mask_rate $mask_rate \
      --num_layers $num_layers \
      --k_hop $k_hop \
      --max_epoch $epochs \
      --num_hidden $num_hidden \
      --num_decoder_layer $num_decoder_layers \
      --test_model GCN \
      --target_class 0 >> ${attack}_Cora_defense.log
  done
done
