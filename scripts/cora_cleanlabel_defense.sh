#!/bin/bash
# PRAETORIAN defense against clean-label attacks on Cora — main setting.
# The clean-label benchmarks put the poisoned nodes' labels in ./clean_label/
# (trigger sizes 1-5 and victim counts 10-160 are covered by the same files,
# per-run logs in results/clean_label/). "both" denotes the combined
# clean-label attacker; see the corresponding logs for its run settings.
cd "$(dirname "$0")/.."

attacks=(DPGBA UGBA)
seed=1
lr=0.001
mask_rate=0.1
num_layers=2
num_hidden=512
num_decoder_layers=1
k_hop=0
epochs=1500
target_class=0

for attack in "${attacks[@]}"; do
  for backdoor_file in ./clean_label/*${attack}*clean_label*train*; do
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
      --target_class $target_class >> ${attack}_Cora_clean_label_defense.log
  done
done
