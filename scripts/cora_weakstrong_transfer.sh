#!/bin/bash
# PRAETORIAN under attacker transfer: train the defense against a weak
# SBA attacker (./weak_learn_strong_test/, low poison ratios 0.5/0.8 × 3/10
# victims, trigger size 5) and evaluate against the strong attacker.
# Reported log: results/transfer_weak_strong/SBA_weak_train_strong_test.log.

cd "$(dirname "$0")/.."

attack=SBA
seed=8
lr=0.001
mask_rate=0.1
num_layers=2
num_hidden=512
num_decoder_layers=1
k_hop=0
epochs=1500
target_class=1

for backdoor_file in ./weak_learn_strong_test/*${attack}*train*; do
  python defense.py \
    --score_transform exp \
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
    --target_class $target_class >> ${attack}_weak_train_strong_test.log
done
