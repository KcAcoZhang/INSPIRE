# INSPIRE: Integrating Shared Patterns and Individual Evidence for Reasoning

Official PyTorch implementation and supplementary material for:

> **From Shared Patterns to Individual Evidence: Two-Stage Reasoning for Emerging Entities in Temporal Knowledge Graphs** (Submitted to VLDB 2027 Dec.)

> Jinchuan Zhang, Lei Gao, Hongyu Jiang, Chong Mu, Chenang Cai, and Ke Yan (Corresponding Author)

---

## Overview

Temporal knowledge graphs (TKGs) continually introduce *emerging entities* whose interaction histories evolve from zero-shot debuts into sparse, bursty few-shot trajectories. **INSPIRE** decouples shared structural pattern transfer from entity-specific posterior refinement across two chronological stages:

1. **Stage I — Availability-Aware Shared-Pattern Learning (`SharedPatternPredictor`, *INSPIRE w/o EA*)**:
   - Builds on an interaction-chain Transformer encoder, an EMA-updated discrete behavioral codebook, shared pattern transfer, and a ConvTransE full-catalog candidate decoder.
   - Integrates **Gated Memory Fusion (GMF)** and **Full-Catalog Readout (FCR)** over causal timestamp-boundary EMA entity memory, calibrating full-catalog candidate competition.
   - Applies coordinated **Query-Side Masking (QSM, rate $p_H$)** and **Catalog-Side Masking (CSM, rate $p_C$)** during training to align training dynamics with unseen-query and unseen-answer inference.

2. **Stage II — Correlated Individual Evidence Adaptation (`EvidenceAdapter`, *EA*)**:
   - Freezes the validation-selected Stage I predictor and external embeddings, adding only **197,507** inference parameters ($d_\theta = 768$) or **230,275** ($d_\theta = 1024$).
   - Combines a **Semantic Prior (SP)** from fixed entity text vectors with **Long-Range Evidence (LRE)** queues ($K=32$ distinct facts across the full revealed prefix) and **Correlated Evidence Weighting (CEW)** via Cholesky-solved generalized least squares ($C_e = I + \gamma H_e H_e^\top$, $\gamma = 0.5$) for translational Gaussian residual ranking ($\alpha > 0$).
   - Optimizes under **Debiased Balanced Supervision**: support-stratified cross-entropy, **Role-Balanced Supervision (RBS)** with **Co-Answer Set Supervision (CSS)**, training-only prior-odds debiasing ($\mathbf{b}_ {\mathrm{train}}$, discarded at evaluation), and soft gauge-fixing residual alignment ($ \lambda_{\mathrm{align}} = 0.2$).

3. **Role- and Cohort-Aware Evaluation**:
   - Evaluates raw, full-catalog bidirectional ranking decomposed into **Emerging**, **Answer-new**, **Query-new**, and **Both-new** endpoint roles, natural support strata ($0, 1, 2\text{--}5, 6\text{--}10, >10$), and longitudinal **emerging-answer cohort** query-micro and answer-entity macro MRR.

---

## Repository Structure

```text
INSPIRE/
├── main.py                  # Unified CLI entry point (predictor, adapter, evaluate, extract-text, build-history)
├── model.py                 # Stage I SharedPatternPredictor (GMF/FCR/QSM/CSM) & Stage II EvidenceAdapter (SP/LRE/CEW/RBS/CSS)
├── train.py                 # Stage I & Stage II training loops, validation selection, and chronological evaluation
├── data.py                  # Chronological TKG loader, on-demand one-hop history index, and stream runner
├── metrics.py               # Raw full-catalog ranking, endpoint-role breakdown, and emerging-answer cohort micro/macro MRR
├── utils.py                 # Deterministic seeding, JSON I/O, hashing, and BERT text embedding extractor
├── supplementary_tables.pdf # Complete supplementary experimental tables (full six-metric, paired, and efficiency tables)
├── requirements.txt         # Minimal Python dependencies
└── LICENSE                  # MIT License
```

---

## Requirements

- Python 3.8+
- PyTorch >= 2.0 (CUDA recommended; experiments were conducted on NVIDIA RTX 4090 GPUs)

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Datasets

Dataset files and precomputed entity embeddings are **not** included in this repository. All four TKG benchmarks (**ICEWS14**, **ICEWS18**, **ICEWS05-15**, and **GDELT**) and their evaluation splits follow **TransFIR** (ICLR 2026):

- **Official TransFIR Repository**: [https://github.com/zhaodazhuang2333/TransFIR](https://github.com/zhaodazhuang2333/TransFIR)
- **TransFIR Paper**: [https://arxiv.org/abs/2604.10164](https://arxiv.org/abs/2604.10164)

Download the benchmark files from the TransFIR repository and place them under `data/<DATASET>/`:

```text
data/
├── ICEWS14/
│   ├── entity2id.txt
│   ├── relation2id.txt
│   ├── train.txt
│   ├── valid.txt
│   ├── test.txt
│   └── ICEWS14_Bert_Entity_Embedding.npy
├── ICEWS18/
├── ICEWS05-15/
└── GDELT/
```

If `<DATASET>_Bert_Entity_Embedding.npy` is not yet generated, you can extract 768-dimensional BERT `[CLS]` entity embeddings directly from `entity2id.txt`:

```bash
python main.py extract-text --dataset ICEWS14 --bert-model bert-base-uncased --gpu 0
```

> **Note on history construction:** By default (`--history-backend ondemand`), INSPIRE constructs one-hop local interaction chains on demand directly from `train.txt`, `valid.txt`, and `test.txt` without requiring multi-gigabyte `.pkl` cache files.

---

## Hyperparameters

Dataset-specific Stage I hyperparameters (applied automatically by `main.py predictor` when omitted):

| Dataset | $d_\theta$ (`--hidden-dim`) | Layers (`--num-layers`) | Codes (`--num-codes`) | $L_{\max}$ (`--max-length`) | $p_H$ (`--qsm-rate`) | $p_C$ (`--csm-rate`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ICEWS14** | 768 | 3 | 50 | 30 | 0.20 | 0.50 |
| **ICEWS18** | 768 | 2 | 50 | 15 | 0.20 | 0.50 |
| **ICEWS05-15** | 1024 | 3 | 30 | 10 | 0.40 | 0.25 |
| **GDELT** | 768 | 3 | 100 | 30 | 0.20 | 0.00 |

Shared settings across all four datasets:
- **Stage I**: 8 attention heads, 14-snapshot local history window, dropout `0.1`, codebook weight $\beta = 0.1$, Adam (`lr=1e-4`, `weight_decay=1e-5`, max 1,000 epochs, patience 10).
- **Stage II (EA)**: latent dimension $D = 64$, evidence capacity $K = 32$, correlation strength $\gamma = 0.5$, positive scale $\alpha > 0$, unit age weights, soft residual alignment $\lambda_{\mathrm{align}} = 0.2$, AdamW (`lr=3e-4`, `weight_decay=1e-4`; training-only support bias `bias_lr=3e-3` with zero weight decay; max 50 epochs, patience 10).

---

## Quick Start & Reproduction

### 1. Train Stage I: Availability-Aware Shared-Pattern Predictor (*INSPIRE w/o EA*)

```bash
# ICEWS14 (automatically uses Table 2 defaults: d=768, layers=3, codes=50, L_max=30, p_H=0.2, p_C=0.5)
python main.py predictor --dataset ICEWS14 --gpu 0 --seed 42 --out outputs/ICEWS14/predictor

# ICEWS18 (d=768, layers=2, codes=50, L_max=15, p_H=0.2, p_C=0.5)
python main.py predictor --dataset ICEWS18 --gpu 0 --seed 42 --out outputs/ICEWS18/predictor

# ICEWS05-15 (d=1024, layers=3, codes=30, L_max=10, p_H=0.4, p_C=0.25)
python main.py predictor --dataset ICEWS05-15 --gpu 0 --seed 42 --out outputs/ICEWS05-15/predictor

# GDELT (d=768, layers=3, codes=100, L_max=30, p_H=0.2, p_C=0.0)
python main.py predictor --dataset GDELT --gpu 0 --seed 42 --out outputs/GDELT/predictor
```

Training writes `predictor.pt`, `embeddings.pt`, and `manifest.json` under `--out`.

### 2. Train Stage II: Individual Evidence Adaptation (*INSPIRE*)

Pass the Stage I `manifest.json` to train the frozen-backbone Stage II adapter:

```bash
python main.py adapter --dataset ICEWS14 --gpu 0 --seed 42 \
  --predictor-manifest outputs/ICEWS14/predictor/manifest.json \
  --out outputs/ICEWS14/inspire

python main.py adapter --dataset ICEWS18 --gpu 0 --seed 42 \
  --predictor-manifest outputs/ICEWS18/predictor/manifest.json \
  --out outputs/ICEWS18/inspire

python main.py adapter --dataset ICEWS05-15 --gpu 0 --seed 42 \
  --predictor-manifest outputs/ICEWS05-15/predictor/manifest.json \
  --out outputs/ICEWS05-15/inspire

python main.py adapter --dataset GDELT --gpu 0 --seed 42 \
  --predictor-manifest outputs/GDELT/predictor/manifest.json \
  --out outputs/GDELT/inspire
```

### 3. Standalone Evaluation

Evaluate either a Stage I predictor (*INSPIRE w/o EA*) or a complete Stage I + Stage II checkpoint (*INSPIRE*):

```bash
# Evaluate INSPIRE w/o EA
python main.py evaluate --dataset ICEWS14 --gpu 0 \
  --predictor-manifest outputs/ICEWS14/predictor/manifest.json \
  --out outputs/ICEWS14/eval_predictor

# Evaluate full INSPIRE
python main.py evaluate --dataset ICEWS14 --gpu 0 \
  --predictor-manifest outputs/ICEWS14/predictor/manifest.json \
  --adapter-checkpoint outputs/ICEWS14/inspire/adapter.pt \
  --out outputs/ICEWS14/eval_inspire
```

### 4. Ablation Studies

**Stage I ablations (Section 4.3):**

```bash
# w/o CSM
python main.py predictor --dataset ICEWS14 --csm-rate 0.0 --out outputs/ICEWS14/wo_csm

# w/o QSM+CSM
python main.py predictor --dataset ICEWS14 --qsm-rate 0.0 --csm-rate 0.0 --out outputs/ICEWS14/wo_qsm_csm

# w/o FCR+CSM (restrict memory readout to active query heads)
python main.py predictor --dataset ICEWS14 --readout-scope query_only --csm-rate 0.0 --out outputs/ICEWS14/wo_fcr_csm

# w/o GMF+QSM+CSM (disable gated memory fusion)
python main.py predictor --dataset ICEWS14 --readout-scope none --qsm-rate 0.0 --csm-rate 0.0 --out outputs/ICEWS14/wo_gmf
```

**Stage II ablations (Section 4.4):**

```bash
MANIFEST=outputs/ICEWS14/predictor/manifest.json

# w/o CEW (matched-marginal independent covariance (1+gamma)I)
python main.py adapter --dataset ICEWS14 --predictor-manifest "$MANIFEST" --disable-cew --out outputs/ICEWS14/wo_cew

# w/o LRE (14-snapshot evidence window)
python main.py adapter --dataset ICEWS14 --predictor-manifest "$MANIFEST" --disable-lre --out outputs/ICEWS14/wo_lre

# w/o CEW+LRE
python main.py adapter --dataset ICEWS14 --predictor-manifest "$MANIFEST" --disable-cew --disable-lre --out outputs/ICEWS14/wo_cew_lre

# w/o RBS (drop role-balanced branch)
python main.py adapter --dataset ICEWS14 --predictor-manifest "$MANIFEST" --disable-rbs --out outputs/ICEWS14/wo_rbs

# w/o CSS (replace co-answer set NLL with single-answer CE)
python main.py adapter --dataset ICEWS14 --predictor-manifest "$MANIFEST" --disable-css --out outputs/ICEWS14/wo_css
```

---

## Main Results

Emerging-entity link prediction (raw, full-catalog bidirectional ranking; seed 42):

| Method | ICEWS14 MRR | ICEWS18 MRR | ICEWS05-15 MRR | GDELT MRR |
| :--- | :---: | :---: | :---: | :---: |
| TransFIR* | 0.1618 | 0.1152 | 0.2123 | 0.0860 |
| AdaTKG* | 0.1684 | 0.1420 | 0.2216 | 0.0801 |
| **INSPIRE w/o EA** | 0.1918 | 0.1510 | 0.2389 | 0.1224 |
| **INSPIRE** | **0.2264** | **0.1877** | **0.2587** | **0.1623** |

Endpoint-role and emerging-answer cohort MRR of **INSPIRE**:

| Dataset | Answer-new | Query-new | Both-new | Cohort micro | Cohort macro |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ICEWS14** | 0.1679 | 0.2797 | 0.2677 | 0.1913 | 0.1228 |
| **ICEWS18** | 0.1291 | 0.2449 | 0.2122 | 0.1501 | 0.0963 |
| **ICEWS05-15** | 0.2114 | 0.3125 | 0.1094 | 0.2878 | 0.1581 |
| **GDELT** | 0.2176 | 0.1072 | 0.000134 | 0.1639 | 0.1272 |

Full six-metric tables, paired cross-stage ablations, calibration controls, and extended efficiency measurements are provided in [`supplementary_tables.pdf`](./supplementary_tables.pdf).

---

## Acknowledgments

Stage I builds upon the temporal inductive backbone and benchmark protocol introduced by [TransFIR](https://github.com/zhaodazhuang2333/TransFIR) (Zhao et al., ICLR 2026) and the event-updated entity memory mechanism of [AdaTKG](https://arxiv.org/abs/2605.07121) (Lee et al., 2026).

---

## Citation

If you find this code or paper useful in your research, please cite:

```bibtex
@article{zhang2026inspire,
  title   = {From Shared Patterns to Individual Evidence: Two-Stage Reasoning for Emerging Entities in Temporal Knowledge Graphs},
  author  = {Zhang, Jinchuan and Gao, Lei and Jiang, Hongyu and Mu, Chong and Cai, Chenang and Yan, Ke*},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](./LICENSE).
