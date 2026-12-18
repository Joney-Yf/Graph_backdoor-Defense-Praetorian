#!/bin/bash
# PRAETORIAN defense against the adaptive DPGBA attackers on Cora —
# "specific" (targeted trigger optimization) and "supervised" variants,
# each over the 5 pre-generated seeds in ./adaptive_attack/
# (see scripts/download_datasets.sh). Reported logs: results/adaptive_attacks/.
#
# Training seeds follow the reported runs: 0 for the specific attacker,
# 1 for the supervised attacker.

variants=(specific supervised)
lr=0.001
mask_rate=0.1
num_layers=2
num_hidden=512
num_decoder_layers=1
k_hop=0
epochs=1500
target_class=0

for variant in "${variants[@]}"; do
  seed=0
  if [ "$variant" = "supervised" ]; then seed=1; fi
  for backdoor_file in ./adaptive_attack/*DPGBA_${variant}*train*; do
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
      --target_class $target_class >> DPGBA_Cora_adaptive_${variant}_defense.log
  done
done
