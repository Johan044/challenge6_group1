# CHECKLIST.md — Challenge 6, Group 1

## Dataset
- **Name**: FARS 2024 National (Fatality Analysis Reporting System)
- **Source**: https://www.nhtsa.gov/research-data/fatality-analysis-reporting-system-fars
- **Records**: 36,297
- **Features**: 15 (same as Challenge 5: HOUR, DAY_WEEK, MONTH, FUNC_SYS, SP_JUR, RELJCT2, MAN_COLL, TYP_INT, num_vehicles, num_persons, avg_trav_sp, avg_age, num_fatalities, LATITUDE, LONGITUD)
- **Preprocessing**: identical to Challenge 5 (median imputation, StandardScaler)
- **Train / Test split**: 80/20 (29,037 train | 7,260 test)

---

## Model Architectures

### AutoEncoder (AE)
| Parameter | Value |
|-----------|-------|
| Architecture | 15 → 128 → 64 → **16** → 64 → 128 → 15 |
| Activation | ReLU (hidden layers), none (output) |
| Latent dimension | 16 |
| Epochs | 100 |
| Learning rate | 1e-3 |
| Optimizer | Adam |
| Loss | MSELoss |
| Batch size | 256 |
| Seeds | 42, 7, 2025 |

### Variational AutoEncoder (VAE)
| Parameter | Value |
|-----------|-------|
| Architecture | 15 → 128 → 64 → **16** (mu + logvar) → 64 → 128 → 15 |
| Activation | ReLU (hidden layers), none (output) |
| Latent dimension | 16 |
| Beta | 1.0 |
| Epochs | 100 |
| Learning rate | 1e-3 |
| Optimizer | Adam |
| Warm-up schedule | beta ramped from 0 to 1.0 over first 25 epochs |
| Seeds | 42, 7, 2025 |

### Isolation Forest (Baseline)
| Parameter | Value |
|-----------|-------|
| n_estimators | 200 |
| contamination | 0.05 |
| random_state | 42 |

---

## Anomaly Thresholds & Rates

| Model | Threshold | Strategy | Anomaly Rate |
|-------|:---:|:---:|:---:|
| AE (latent=16) | 0.00109 | P95 (train set) | 5.04% |
| AE (latent=16) | 0.00821 | P99 (train set) | 0.99% |
| AE (latent=16) | 0.01195 | 3σ  (train set) | 0.69% |
| VAE (β=1, latent=16) | 0.48596 | P95 (train set) | 4.99% |
| Isolation Forest | contamination=0.05 | Parameter | 4.93% |

---

## Detector Agreement (Spearman Rank Correlation)

| Detector Pair | Spearman ρ | p-value |
|:---:|:---:|:---:|
| AE vs Isolation Forest | **0.9057** | 0.00 |
| VAE vs Isolation Forest | 0.6130 | 0.00 |
| AE vs VAE | 0.6184 | 0.00 |

---

## Latent Space Quality (Silhouette Score)

Using Challenge 5 DBSCAN cluster labels as reference groups.

| Feature Space | Silhouette Score |
|:---:|:---:|
| Raw features (15-dim) | 0.7265 |
| AE latent space (16-dim) | 0.7061 |
| VAE latent space µ (16-dim) | 0.4491 |

---

## Ablation Results

### AE — Latent Dimension Ablation
| latent_dim | Mean MSE | Std MSE | P95 Threshold | Anomaly Rate |
|:---:|:---:|:---:|:---:|:---:|
| 8 | 0.01091 | 0.00096 | 0.03461 | 5.10% |
| **16** | **0.00064** | **0.00013** | **0.00109** | **5.04%** |
| 32 | 0.00034 | 0.00015 | 0.00065 | 5.04% |

### VAE — Beta Sweep
| beta | Mean MSE | Std MSE | Mean KLD | Anomaly Rate |
|:---:|:---:|:---:|:---:|:---:|
| 0.5 | 0.12975 | 0.00122 | 6.146 | 5.01% |
| **1.0** | **0.24421** | **0.00313** | **3.789** | **4.99%** |
| 4.0 | 0.60880 | 0.00544 | 0.686 | 5.03% |

---

## Random Seeds Used
- AE training: 42, 7, 2025
- VAE training: 42, 7, 2025
- Isolation Forest: 42
- Train/test split: 42
- t-SNE: 42
- UMAP: 42
- Visualisation subsample: 42

---

## Cross-Challenge Summary (max 200 words)

Challenge 6 revealed two findings that Challenges 2 and 5 could not provide. First, it quantified the *degree* of anomalousness: while DBSCAN (Challenge 5) assigned a binary noise label to approximately 127 records (0.35%), the AE provides a continuous reconstruction error score ranging from near-zero to 0.194, enabling anomalies to be ranked by severity. Second, it identified within-cluster outliers: sample 31247 belongs to DBSCAN Cluster 0 (daytime rural crashes) yet ranks 9th globally by AE error — a record DBSCAN would not flag but the AE does. The most significant finding is the convergence of three independent methods — DBSCAN, AE, and Isolation Forest — on the same anomalous records: 9 of the top-10 AE anomalies are DBSCAN noise points (ρ=0.906 between AE and IF). This cross-paradigm agreement provides strong evidence that these crashes represent genuinely exceptional real-world configurations. The VAE latent space (Silhouette=0.449) trades cluster preservation for smooth interpolation, making it complementary to rather than a replacement for the AE for anomaly detection on this dataset.