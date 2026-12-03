#!/bin/bash
# Hyperparameter study: sweep the top-k trigger-edge filtering (k_hop) on
# PubMed. Corresponding reported logs: results/filter_top_k/.

k_hops=(1 3 5 7 10 15)
seed=1
lr=0.001
mask_rate=0.1
num_layers=3
num_hidden=1024
num_decoder_layers=1
epochs=1000
attacks=(DPGBA UGBA GTA SBA)

for k_hop in "${k_hops[@]}"; do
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
        --target_class 0 >> ${attack}_Pubmed_filter_top_${k_hop}.log
    done
  done
done
