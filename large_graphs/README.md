# Large-graph variant (Flickr & ogbn-arxiv)

This directory contains the code variant used for the **Flickr** and **ogbn-arxiv**
experiments reported in the paper. It is a snapshot of the internal revision the
large-graph runs were produced with: it extends the dataset loader with
`FlickrDataset` support, adds row feature normalization for large graphs, and
contains small implementation differences in the surrogate GCN unlearning step
and the GCN/GIN encoder layers.

The main repository code (`defense.py` at the root) is the version that produced
the Cora and PubMed results; keep using it for those datasets. For Flickr and
ogbn-arxiv, use `large_graphs/defense.py` via the root-level `flickr_defense.sh`
and `arxiv_defense.sh`.

## Layout

- `defense.py` — same CLI as the root version, imports redirected to `graphmae_large`
- `graphmae_large/` — self-contained backbone package (loader supports `flickr` + `ogbn-arxiv`)
- `benign_models/` — surrogate models revision used by the large-graph runs
- `configs.yml` — per-dataset configs (Flickr / ogbn-arxiv blocks differ from the root file)

## Per-node loss caches

Scoring every node of a large graph requires one forward pass per node, so the
reported runs reuse cached per-node losses. The caches for the reported runs
ship in `../results/loss_dicts/` and `defense.py` picks them up automatically
(watching the current directory first). If no cache exists for a given poisoned
dataset, the losses are computed from scratch and cached to
`loss_dict_{file}.pt.json` in the current directory for later reuse.

## Direct usage

Run from this directory (data archives unpacked at the repository root):

```bash
cd large_graphs
python defense.py --dataset flickr --encoder gat --decoder gat --seed 456 --device 0 \
  --backdoor_train_file ../Flickr/poison_DPGBA_train_Flickr_vs_node_160_seed_0_trigger_size_3.pt \
  --use_cfg --concat_hidden --lr 0.0015 --mask_rate 0.1 --num_layers 2 --num_hidden 1024 \
  --num_decoder_layer 1 --k_hop 0 --max_epoch 2000 --test_model GCN --target_class 6
```

The first run downloads the clean Flickr graph through the DGL loader and
ogbn-arxiv through the `ogb` package automatically.
