# PRAETORIAN

Official PyTorch/DGL implementation of

> **Trapping Attacker in Dilemma: Examining Internal Correlations and External Influences of Trigger for Defending GNN Backdoors**
> Fan Yang, Binyan Xu, Di Tang, Kehuan Zhang
> *Advances in Neural Information Processing Systems (NeurIPS 2026)*

**[[Paper (arXiv)]](https://arxiv.org/abs/2605.08278)** · [[OpenReview]](https://openreview.net/forum?id=7xWSWpsU5J) · [[NeurIPS 2026 page]](https://neurips.cc/virtual/2026/poster/155149)

This repository releases the **single-target-label** setting of the paper: the full PRAETORIAN defense pipeline, the poisoned benchmark datasets for four representative node-classification backdoor attacks (SBA, UGBA, GTA, DPGBA) on Cora, PubMed, Flickr and ogbn-arxiv, and the raw logs of the reported experiments.

## Overview

GNN backdoor defenses that inspect specific subgraph patterns or node features can be circumvented by adaptive attackers. PRAETORIAN instead targets *intrinsic requirements* of an effective GNN backdoor: flipping a victim node's prediction requires substantial influence, so an attacker must either inject many trigger nodes or rely on a small set of highly influential ones. PRAETORIAN

1. analyzes **internal correlations** within candidate trigger subgraphs to detect abnormally large injected structures, and
2. quantifies **external node influence** to identify triggers with disproportionate impact,

then removes the detected trigger structure and adversarially unlearns the victims during surrogate training. Across evaluations, PRAETORIAN reduces the average attack success rate (ASR) to **0.55%** with only a **0.68%** drop in clean accuracy (CA), while state-of-the-art defenses leave ASR ≥ 20% and a CA drop ≥ 3% under the same conditions; adaptive attackers are forced into an unfavorable efficacy–detectability trade-off (ASR ≥ 80% only with > 10% CA drop, or ASR capped at 18.1%).

The defense is built on a GraphMAE-style masked autoencoding backbone (GAT encoder/decoder with the scaled cosine error loss) whose per-node reconstruction losses expose both signals.

## News

- **[2026-12]** Added the clean-label and weak→strong transfer benchmarks with data and reproduction scripts.
- **[2026-12]** Unified the score transform to a polynomial form (`x**9`) that is numerically stable for all attacks, including adaptive ones; re-verified end-to-end against every released benchmark.
- **[2026-12]** Added the adaptive-attack benchmark (adaptive DPGBA, specific/supervised) with its reproduction script.
- **[2026-12]** v1.0.0 — full release of the single-label pipeline: defense & evaluation code, poisoned benchmark datasets (Cora, PubMed, Flickr & ogbn-arxiv), and curated experiment logs.

## Installation

```bash
git clone https://github.com/Joney-Yf/Graph_backdoor-Defense-Praetorian.git
cd Graph_backdoor-Defense-Praetorian
pip install -r requirements.txt
```

Requirements: Python ≥ 3.8 with a CUDA GPU. Core dependencies are `torch`, `dgl` (CUDA build) and `torch_geometric`. PRAETORIAN was tested with Python 3.8/3.9, PyTorch 1.12–1.13 and DGL 0.9.x on CUDA 11.x; see the [DGL docs](https://www.dgl.ai/pages/start.html) for the wheel matching your CUDA version. `deeprobust` and `torch_sparse` are only needed for the optional GNNGuard / RobustGCN baseline models.

The first run on each dataset downloads the clean Cora/PubMed citation graphs through the standard DGL dataset loader automatically.

## Datasets

The pre-generated poisoned benchmark datasets are distributed as release assets (they do not live in the git tree):

| Archive | Contents | Size |
|---|---|---|
| `praetorian_cora_datasets.tar.gz` | `Cora/` — 40 files, 4 attacks × 5 seeds × train/test | 76 MB |
| `praetorian_pubmed_datasets.tar.gz` | `Pubmed/` — 40 files, 4 attacks × 5 seeds × train/test | 340 MB |
| `praetorian_flickr_datasets.tar.gz` | `Flickr/` — 32 files, 4 attacks (victim counts 40/160, trigger size 3) | 1.2 GB |
| `praetorian_arxiv_datasets.tar.gz` | `arxiv/` — 16 files, 4 attacks × 2 seeds × train/test (565 victims) | 1.5 GB |
| `praetorian_adaptive_datasets.tar.gz` | `adaptive_attack/` — 20 files, adaptive DPGBA (specific / supervised) × seeds 0–4 × train/test, trigger size 3 | 40 MB |
| `praetorian_cleanlabel_datasets.tar.gz` | `clean_label*/` — 290 files, clean-label DPGBA/UGBA/combined attackers, trigger sizes 1–5, victim counts 10–160 | 511 MB |
| `praetorian_weakstrong_datasets.tar.gz` | `weak_learn_strong_test/` — 12 files, weak SBA attackers (poison ratios 0.5/0.8 × 3/10 victims, trigger size 5) | 15 MB |

File naming convention:

```
poison_{ATTACK}_{train|test}_{DATASET}_vs_node_{V}_seed_{S}.pt
```

- `ATTACK ∈ {SBA, UGBA, GTA, DPGBA}` — subgraph backdoor attack [Zhang *et al.*, 2021], UGBA [Dai *et al.*, 2024], GTA [Xi *et al.*, 2021], and the clean-label/label-conserving DPGBA variant
- `V` — number of victim nodes in the training graph (10 for Cora, 40 for PubMed, 40/160 for Flickr, 565 for ogbn-arxiv)
- `S` — data-generation seed (0–4 for Cora/PubMed; the Flickr and ogbn-arxiv sets ship the seeds used in the reported runs, some with an explicit `trigger_size_3` suffix)

Each `.pt` file is a tuple with the poisoned graph, features, labels, split indices and attack-node indices, produced under the attack protocols of the cited papers. Download and unpack with:

```bash
bash scripts/download_datasets.sh
```

which creates `./Cora/` and `./Pubmed/` at the repository root.

## Quick start

Defend against all four attacks on Cora (main-table setting; ~30–60 min per attack on a single GPU):

```bash
bash cora_defense.sh      # results are appended to {ATTACK}_Cora_defense.log
```

or on PubMed:

```bash
bash pubmed_defense.sh    # results are appended to {ATTACK}_Pubmed_defense.log
```

The large-graph benchmarks use the code variant in `large_graphs/` (see `large_graphs/README.md`):

```bash
bash flickr_defense.sh    # -> {ATTACK}_flickr_defense.log
bash arxiv_defense.sh     # -> {ATTACK}_arxiv_defense.log
```

Each run prints, for every seed:

- the victim/trigger detection precision and recall of both internal-correlation and external-influence rankings,
- attack success rate (ASR) and clean accuracy (CA) of a surrogate GCN trained on the poisoned graph **before** defense,
- ASR/CA **after** PRAETORIAN's adversarial unlearning and trigger-edge filtering.

Summarize a log into mean metrics with:

```bash
python ASR_CA_extract.py --log_file SBA_Cora_defense.log
```

`ASR_CA_extract_Intra.py` / `ASR_CA_extract_Eternal.py` parse the same logs but read the internal-only / external-only ranking sections (the component ablations). See `scripts/` for the top-k filtering sweep used in the hyperparameter study.

**Bimodal detection (variation).** The per-node loss distribution of a poisoned graph is bimodal — trigger and clean nodes form separate populations. Pass `--use_bimodal` (with `--bimodal_pct`, default 0.05, controlling the extreme-window fraction) for the bimodality-driven variant: anchor nodes are extracted by thresholding each view (`attr_loss` from below, `label_loss` from above) at the largest gap within its extreme window; anchors are then grouped by label and only groups with sufficient support (≥ 5 nodes) are retained as suspect populations. A single suspect population routes to the propagation-based victim/trigger selection (degree-normalized losses summed across the two views), while multiple suspect populations keep the union of the detected nodes as victims and triggers. The downstream defense (adversarial unlearning plus trigger-edge filtering) proceeds as usual.

The exact arguments of every reported run (including per-run training seeds) are recorded in the `Namespace(...)` header of the corresponding log under `results/`.

## Reproducibility notes

- The score expansion inside `victim_node_selection` defaults to a polynomial transform (`--score_transform poly`, `x**9`), which stays finite for every attack configuration. The earlier `exp`-based expansion (`sqrt(exp(x))**9`, `--score_transform exp`) amplifies score differences multiplicatively at any magnitude — the weak→strong transfer setting depends on this to fuse the marginal external signal, but the expansion overflows float32 once an adaptive attacker drives the combined score above ~19.6, collapsing the combined ranking. The reproduction scripts therefore use `poly` everywhere except `scripts/cora_weakstrong_transfer.sh`, which passes `exp` as in the reported runs. The logs under `results/` were produced across both expansions, so individual numbers from fresh runs may differ slightly — with the released code, the defense was re-verified end-to-end on every attack (main benchmarks, large graphs, both adaptive attackers, and the weak→strong transfer): ASR is reduced to ≤ 7% everywhere while clean accuracy is preserved.
- Per-node loss dumps of the reported runs are included in `results/loss_dicts/`.

## Reproducing the paper

| Experiment | Run | Logs |
|---|---|---|
| Main defense results | `cora_defense.sh`, `pubmed_defense.sh` | `results/main/` |
| Surrogate model variants (GCN/GIN) | `--test_model` | `results/surrogate_models/` |
| Unlearning / trigger-filtering components | — | `results/defense_components/` |
| Internal-only vs external-only vs fixed weights | — | `results/component_analysis/` |
| Baseline defenses & no-defense comparison | — | `results/baseline_comparison/` |
| Top-k filter sweep (`k_hop` ∈ {1,3,5,7,10,15}) | `scripts/pubmed_filter_topk_sweep.sh` | `results/filter_top_k/` |
| Clean-label attacks (trigger size / victim count) | `scripts/cora_cleanlabel_defense.sh` | `results/clean_label/` |
| Adaptive attacks (DPGBA specific / supervised) | `scripts/cora_adaptive_defense.sh` | `results/adaptive_attacks/` |
| Independent supplementary runs | — | `results/supplementary_runs/` |
| Weak-attacker → strong-attacker transfer | `scripts/cora_weakstrong_transfer.sh` | `results/transfer_weak_strong/` |
| Flickr & ogbn-arxiv (large-graph variant) | `flickr_defense.sh`, `arxiv_defense.sh` | `results/other_datasets/{flickr,ogbn_arxiv}/` (for ogbn-arxiv, the main-setting runs are the `*_unlearning_2.log` files; the other logs are ablations) |
| Per-node loss dumps (re-analyze rankings without retraining) | — | `results/loss_dicts/` |

## Repository structure

```
├── defense.py                  # PRAETORIAN: training, detection, unlearning, ASR/CA evaluation
├── ASR_CA_extract.py           # log parser (full method)
├── ASR_CA_extract_Intra.py     # log parser (internal correlation only)
├── ASR_CA_extract_Eternal.py   # log parser (external influence only)
├── cora_defense.sh             # one-command reproduction, Cora
├── pubmed_defense.sh           # one-command reproduction, PubMed
├── flickr_defense.sh           # one-command reproduction, Flickr (large-graph variant)
├── arxiv_defense.sh            # one-command reproduction, ogbn-arxiv (large-graph variant)
├── configs.yml                 # per-dataset GraphMAE hyperparameters
├── graphmae/                   # masked-autoencoding backbone (models, dataset loading)
├── benign_models/              # surrogate/baseline GNNs (GCN, GAT, GIN, SAGE, GNNGuard, RobustGCN) + GTA attack
├── large_graphs/               # code variant used for the Flickr & ogbn-arxiv runs
├── scripts/                    # dataset download & metric extraction helpers
├── results/                    # curated logs and per-node loss dumps of reported experiments
├── Cora/ · Pubmed/ · Flickr/ · arxiv/ · adaptive_attack/   # poisoned datasets (via scripts/download_datasets.sh)
└── utils.py
```

## Citation

If you find this useful, please cite:

```bibtex
@inproceedings{yang2026praetorian,
  title     = {Trapping Attacker in Dilemma: Examining Internal Correlations and External Influences of Trigger for Defending GNN Backdoors},
  author    = {Yang, Fan and Xu, Binyan and Tang, Di and Zhang, Kehuan},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## Acknowledgments

This implementation builds on [GraphMAE](https://github.com/THUDM/GraphMAE) (THUDM) for the self-supervised backbone, and evaluates against attack protocols and baselines from the SBA, UGBA, GTA and DPGBA attack papers, [GNNGuard](https://github.com/dswell/GNNGuard) and [DeepRobust](https://github.com/DSE-MSU/DeepRobust). We thank their authors for open-sourcing their work.

## License

This repository is released under the MIT License (see [LICENSE](LICENSE)), which retains the original THUDM/GraphMAE notice for the derived components. Third-party datasets, libraries, and implementations remain under their own licenses and terms.

### Third-party datasets and license / terms status

The following public datasets are used only for academic benchmarking and reproducibility. Please cite the original dataset papers/sources when using this repository.

| Dataset | Source used in this package | Citation / credit | License or terms status |
|---|---|---|---|
| Cora | LINQS citation-network benchmark, also available through common GNN dataset loaders | McCallum et al., *Automating the Construction of Internet Portals with Machine Learning*, 2000 | Publicly available; no explicit dataset license found in the original release metadata. Used as a standard academic benchmark with citation of the original source. |
| PubMed / PubMed Diabetes | LINQS PubMed Diabetes citation-network benchmark | Sen et al., *Collective Classification in Network Data*, 2008 | Publicly available; no explicit dataset license found in the original release metadata. Used as a standard academic benchmark with citation of the original source. |
| OGB-arxiv / ogbn-arxiv | Open Graph Benchmark node-property prediction dataset | Hu et al., *Open Graph Benchmark: Datasets for Machine Learning on Graphs*, 2021 | ODC-BY; users should follow the OGB terms and attribution requirements. |
| Flickr | GraphSAINT benchmark via DGL/PyG loaders | Zeng et al., *GraphSAINT*, 2020 | MIT-licensed repository; original Flickr content remains subject to its owners' licenses. |

### Dataset handling policy

- We use public benchmark data only for research and reproducibility.
- We do not claim ownership of third-party datasets.
- We do not use private, scraped, or human-subject data collected by the authors.
- For datasets whose original release does not clearly state a license, we report that status explicitly and rely on the original public benchmark source and academic citation practice.
- If redistribution terms are unclear for a downstream use case, download the dataset directly from the original source and comply with the original provider's terms.
