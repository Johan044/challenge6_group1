# Challenge 6 — AutoEncoders & Representation Learning
## Transportation & Traffic Safety | NHTSA FARS 2024
**Group 1 | Machine Learning | Universidad Distrital Francisco José de Caldas**

---

## Overview

This repository contains the full pipeline for Challenge 6: anomaly detection and representation learning applied to the FARS 2024 National fatal crash dataset (36,297 records). Three unsupervised models are trained on the same preprocessed feature matrix from Challenge 5:

- **AutoEncoder (AE)** — reconstruction error as anomaly score
- **Variational AutoEncoder (VAE)** — probabilistic latent space + KL regularisation
- **Isolation Forest** — classical tree-based baseline

---

## Repository Structure

```
challenge-6_group1/
│
├── notebooks/
│   └── pipeline.ipynb          # Full experiment pipeline
│
├── data/
│   └── X_scaled.csv            # Preprocessed features from Challenge 5 (not tracked)
│
├── figures/
│   ├── fig_a_ae_training_loss.png
│   ├── fig_b_vae_training_loss.png
│   ├── fig_c_ae_error_histogram.png
│   ├── fig_d_tsne_vae_anomaly_score.png
│   ├── fig_e_umap_ae_cluster_labels.png
│   └── fig_f_ae_vs_if_scatter.png
│
├── results/
│   ├── ablation_ae_latent_dim.csv
│   ├── ablation_vae_beta.csv
│   ├── top50_anomalies_ae.csv
│   └── results_summary_table.csv
│
├── checkpoints/
│   ├── autoencoder_best.pt
│   └── vae_best.pt
│
├── pyproject.toml
├── CHECKLIST.md
└── README.md
```

---

## Setup

### Requirements
- Python 3.11+
- PyTorch 2.0+
- umap-learn

### Install

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac
pip install -e .
```

### Data

Download `X_scaled.csv` from the Challenge 5 processed outputs and place it in `data/`:

```
data/X_scaled.csv
```

Alternatively, re-run the Challenge 5 preprocessing pipeline to regenerate it from the FARS 2024 raw files available at:
https://www.nhtsa.gov/research-data/fatality-analysis-reporting-system-fars

---

## Run

```bash
# Activate environment
.venv\Scripts\activate

# Register Jupyter kernel
python -m ipykernel install --user --name=challenge6-group1

# Launch Jupyter
jupyter notebook notebooks/pipeline.ipynb
```

Run all cells in order (top to bottom). Total runtime: ~15–25 minutes on CPU.

---

## Key Results

| Model | Anomaly Rate | Spearman ρ vs IF | Silhouette |
|-------|:---:|:---:|:---:|
| AE (latent=16) | 5.04% | **0.906** | 0.706 |
| VAE (β=1, latent=16) | 4.99% | 0.613 | 0.449 |
| Isolation Forest | 4.93% | 1.000 | — |

**Key finding:** 9 of the top-10 AE anomalies are DBSCAN noise points from Challenge 5, confirming cross-paradigm convergence on the same atypical crash records.

---

## Random Seeds

All seeds are fixed for full reproducibility:
- Model training: 42, 7, 2025
- Train/test split: 42
- t-SNE / UMAP / subsampling: 42

---

## References

- Hinton & Salakhutdinov (2006) — AutoEncoders
- Kingma & Welling (2014) — Variational AutoEncoders
- Liu et al. (2008) — Isolation Forest
- van der Maaten & Hinton (2008) — t-SNE
- McInnes et al. (2018) — UMAP