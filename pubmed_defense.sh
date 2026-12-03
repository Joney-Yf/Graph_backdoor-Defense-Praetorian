#!/bin/bash
# PRAETORIAN defense on PubMed — main-table setting.
# Runs all four attacks (DPGBA / UGBA / GTA / SBA) over the 5 pre-generated
# poisoned datasets in ./Pubmed/ (see scripts/download_datasets.sh).
# Results are appended to {ATTACK}_Pubmed_defense.log in the current directory.
#
# The exact arguments of the reported runs are recorded in the
# Namespace(...) header of results/main/*.log.

attacks=(DPGBA UGBA GTA SBA)
seed=456                # training seed used for all reported PubMed runs
lr=0.001
mask_rate=0.1
num_layers=3
num_hidden=1024
num_decoder_layers=1
k_hop=0                 # 0 = no top-k trigger-edge filtering
epochs=1000

for attack in "${attacks[@]}"; do
  for backdoor_file in ./Pubmed/*${attack}*train*; do
    python defense.py \
      --dataset pubmed \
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
      --target_class 0 >> ${attack}_Pubmed_defense.log
  done
done
