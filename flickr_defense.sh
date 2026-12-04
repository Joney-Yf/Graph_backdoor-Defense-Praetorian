#!/bin/bash
# PRAETORIAN defense on Flickr — main-table setting.
# Uses the large-graph code variant (large_graphs/); see large_graphs/README.md.
# Runs all four attacks over the pre-generated poisoned datasets in ./Flickr/
# (see scripts/download_datasets.sh). Results are appended to
# {ATTACK}_flickr_defense.log at the repository root.

cd "$(dirname "$0")/large_graphs"

attacks=(DPGBA UGBA GTA SBA)
seed=456                # training seed (SBA used seed 123 in the paper run)
lr=0.0015
mask_rate=0.1
num_layers=2
num_hidden=1024
num_decoder_layers=1
k_hop=0
epochs=2000
target_class=6

for attack in "${attacks[@]}"; do
  for backdoor_file in ../Flickr/*${attack}*train*; do
    python defense.py \
      --dataset flickr \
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
      --target_class $target_class >> ../${attack}_flickr_defense.log
  done
done
