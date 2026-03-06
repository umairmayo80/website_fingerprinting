# Website Fingerprinting

A full end-to-end **Website Fingerprinting (WFP)** pipeline — from traffic collection to classifier evaluation — built in Python. The project demonstrates that an adversary observing only the *size and timing* of encrypted HTTPS packets can reliably identify which websites a user is visiting, without decrypting any payload.

---

## Table of Contents

1. [Overview](#overview)
2. [Project Structure](#project-structure)
3. [Requirements](#requirements)
4. [Installation](#installation)
5. [Dataset](#dataset)
6. [Feature Extraction](#feature-extraction)
7. [Models](#models)
8. [Experiment Results](#experiment-results)
9. [How to Run](#how-to-run)
10. [Discussion](#discussion)

---

## Overview

| Dimension | Detail |
|---|---|
| Signal | Encrypted HTTPS packets (TCP port 443) |
| Secret | Which website was visited |
| Features | Packet sizes & directions |
| Label space | 20 websites |
| Dataset size | 20 sites × 10 samples = **200 traces** |
| Cross-validation | Stratified 5-fold |

---

## Project Structure

```
website_fingerprinting/
├── config.py                  # All paths, hyperparameters, and settings
├── requirements.txt
├── collect/
│   ├── collect_traces.py      # tshark + Selenium traffic collection orchestrator
│   ├── pcap2csv_wf.py         # PCAP → CSV converter (scapy)
│   └── websites.txt           # 20 target sites and their labels
├── data/
│   ├── collection_log.csv     # Per-trace collection metadata
│   ├── pcap/                  # Raw packet captures (200 .pcap files)
│   ├── trace_csv/             # Converted traces (time, size, direction)
│   └── screenshots/           # Browser screenshots during collection
├── notebooks/
│   └── wf_notebook.ipynb      # Full EDA → feature demo → experiments
├── results/
│   ├── figures/               # Saved plots
│   └── tables/                # CSV results (all_models_results.csv, etc.)
└── src/
    ├── data_loader.py         # CSV dataset loading
    ├── feature_extraction.py  # LL-NB, VNG++, P-SVM, Jaccard pipelines
    ├── models.py              # All classifier definitions
    ├── training.py            # Cross-validation helpers
    ├── evaluation.py          # Metrics and results formatting
    └── utils.py               # Plotting and seed utilities
```

---

## Requirements

### System dependencies

| Dependency | Notes |
|---|---|
| **tshark ≥ 3.6** | `sudo apt install tshark`; user must be in the `wireshark` group: `sudo usermod -aG wireshark $USER` |
| **Google Chrome ≥ 112** | Stable channel; `chromedriver` is auto-managed by `webdriver-manager` |
| **Python 3.10** | Ubuntu 22.04 system default |

### Python packages

```
selenium>=4.10.0
webdriver-manager>=4.0.0
scapy>=2.5.0
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
scipy>=1.11.0
matplotlib>=3.7.0
seaborn>=0.12.0
xgboost>=1.7.0
joblib>=1.3.0
tqdm>=4.65.0
jupyter>=1.0.0
notebook>=7.0.0
ipykernel>=6.0.0
```

---

## Installation

```bash
# 1. Clone / enter the project
cd website_fingerprinting

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Install system dependency
sudo apt install tshark
sudo usermod -aG wireshark $USER   # then log out and back in
```

---

## Dataset

Traffic was collected from 20 popular websites across 7 categories using **tshark** (BPF filter `tcp port 443`) and **Selenium** (headless Chrome). Each of the 200 traces is stored as a CSV with columns `time`, `size`, `direction` (`+1` = outgoing, `−1` = incoming).

### Target websites

| Category | Labels |
|---|---|
| News | `bbc`, `cnn`, `nytimes`, `guardian`, `reuters` |
| Social | `reddit`, `twitter`, `linkedin` |
| Tech / Dev | `github`, `stackoverflow`, `wikipedia` |
| Shopping | `amazon`, `ebay` |
| Entertainment | `youtube`, `netflix`, `imdb` |
| Search | `google`, `bing` |
| Other | `espn`, `medium` |

### Collection methodology

| Item | Detail |
|---|---|
| Browser | Google Chrome ≥ 112 — `--headless=new` |
| QUIC | Disabled (`--disable-quic`) to force HTTPS over TCP |
| Session isolation | Fresh `tempfile.mkdtemp()` Chrome profile per sample |
| Packet filter | `tcp port 443` (tshark BPF) |
| Settle time | 3 s after `document.readyState == 'complete'` |
| Inter-sample pause | 5 s |

### Per-class trace statistics (mean over 10 samples)

| Website | Packets | Duration (s) | Mean pkt size (B) | % Outgoing |
|---|---:|---:|---:|---:|
| amazon | 804.1 | 3.90 | 1110.50 | 47% |
| bbc | 5841.1 | 10.21 | 924.05 | 48% |
| bing | 1838.2 | 4.35 | 1072.12 | 47% |
| cnn | 215.1 | 3.28 | 386.32 | 50% |
| ebay | 3213.3 | 6.49 | 1085.12 | 48% |
| espn | 4611.1 | 12.39 | 1094.76 | 47% |
| github | 3266.4 | 6.93 | 1604.09 | 44% |
| google | 1038.3 | 5.05 | 949.81 | 45% |
| guardian | 1254.2 | 4.49 | 1033.86 | 48% |
| imdb | 655.2 | 4.21 | 1042.00 | 48% |
| linkedin | 1157.6 | 4.53 | 1069.51 | 47% |
| medium | 337.6 | 3.52 | 593.50 | 47% |
| netflix | 2993.5 | 8.97 | 1418.50 | 48% |
| nytimes | 25944.2 | 30.81 | 1240.49 | 45% |
| reddit | 1211.1 | 5.42 | 1065.47 | 46% |
| reuters | 512.4 | 4.73 | 461.88 | 49% |
| stackoverflow | 300.7 | 3.32 | 600.98 | 47% |
| twitter | 3281.7 | 14.53 | 1642.29 | 44% |
| wikipedia | 476.3 | 5.19 | 782.89 | 49% |
| youtube | 3255.9 | 13.60 | 1203.35 | 42% |

---

## Feature Extraction

All feature extraction logic lives in [src/feature_extraction.py](src/feature_extraction.py).

| Method | Description | Feature dim |
|---|---|---:|
| **LL-NB** | Histogram of signed packet sizes rounded to 100 B (Liberatore & Levine) | 31 |
| **VNG++** | Burst byte histogram + trace duration + upstream/downstream totals | 164 |
| **P-SVM** | VNG++ burst histogram + 5 scalar traffic statistics (Panchenko et al.) | 86 |
| **Jaccard** | Set of unique signed-size values; classified by maximum Jaccard similarity | — |

---

## Models

All classifier definitions live in [src/models.py](src/models.py).

| Model | Backbone | Feature input |
|---|---|---|
| **LL-Jaccard** | Custom similarity-based classifier | Raw trace files |
| **LL-NB** | Gaussian Naïve Bayes | LL-NB histogram |
| **VNG++** | Gaussian Naïve Bayes | VNG++ histogram |
| **P-SVM (AdaBoost)** | AdaBoostClassifier | P-SVM histogram |
| **Random Forest** | `RandomForestClassifier` (300 trees) | P-SVM histogram |
| **XGBoost** | `XGBClassifier` | P-SVM histogram |
| **KNN** | `KNeighborsClassifier` (k=5) | P-SVM histogram |
| **Logistic Regression** | `LogisticRegression` (multinomial) | P-SVM histogram |

---

## Experiment Results

All experiments use **stratified 5-fold cross-validation** with random seed 42.

### Experiment 1 — Classic WFP Classifiers

| Model | Accuracy | Std | Macro F1 |
|---|---:|---:|---:|
| **LL-Jaccard** | **1.0000** | ±0.0000 | **1.0000** |
| LL-NB | 0.8950 | ±0.0292 | 0.8949 |
| VNG++ | 0.8550 | ±0.0765 | 0.8563 |
| P-SVM (AdaBoost) | 0.1500 | ±0.0418 | 0.1420 |

### Experiment 2 — Traditional ML Classifiers

| Model | Accuracy | Std | Macro F1 |
|---|---:|---:|---:|
| **Random Forest** | **0.9200** | ±0.0430 | **0.9185** |
| XGBoost | 0.8700 | ±0.0292 | 0.8717 |
| KNN | 0.8400 | ±0.0200 | 0.8349 |
| Logistic Regression | 0.6350 | ±0.0464 | 0.6253 |

### All-models summary

| Model | Accuracy | Std | Macro F1 |
|---|---:|---:|---:|
| LL-Jaccard | 1.000 | ±0.0000 | 1.0000 |
| Random Forest | 0.920 | ±0.0430 | 0.9185 |
| LL-NB | 0.895 | ±0.0292 | 0.8949 |
| XGBoost | 0.870 | ±0.0292 | 0.8717 |
| VNG++ | 0.855 | ±0.0765 | 0.8563 |
| KNN | 0.840 | ±0.0200 | 0.8349 |
| Logistic Regression | 0.635 | ±0.0464 | 0.6253 |
| P-SVM (AdaBoost) | 0.150 | ±0.0418 | 0.1420 |

Full per-model metrics are saved to [results/tables/all_models_results.csv](results/tables/all_models_results.csv).

---

## How to Run

### 1. Collect traffic (optional — data already included)

```bash
# Automated collection with Selenium + tshark
python collect/collect_traces.py

# Convert PCAPs to CSV traces
python collect/pcap2csv_wf.py
```

### 2. Run the notebook

```bash
source .venv/bin/activate
jupyter notebook notebooks/wf_notebook.ipynb
```

Run all cells in order (Kernel → Restart & Run All). Results and figures are saved automatically to `results/`.

---

## Discussion

### Key findings

1. **LL-Jaccard achieves perfect accuracy (100%).**  
   The set of unique signed packet sizes is highly discriminative for 20 sites with only 10 samples each — there is essentially no overlap between the Jaccard sets of different websites in this closed-world scenario.

2. **Random Forest is the strongest learned model (92.0%).**  
   Ensemble methods generalise well to the P-SVM feature space and are more robust than single-model classifiers.

3. **P-SVM (AdaBoost) underperforms (15.0%).**  
   AdaBoost struggles when the number of classes is large relative to the training size. Using an SVM or Random Forest over the same P-SVM features yields dramatically better results.

4. **QUIC/HTTP3 sites require `--disable-quic`.**  
   Sites such as Google and YouTube route traffic over QUIC (UDP). Without `--disable-quic`, their packets are invisible to the `tcp port 443` filter, producing near-empty traces.

5. **NYTimes generates far more packets than other sites (≈25,944 per trace)**, likely due to heavy CDN-delivered media assets loaded at parse time.

### Limitations

- **Closed-world only** — the classifier is not tested against unmonitored traffic.
- **Single network / single machine** — results may vary across ISPs or time of day.
- **No defence experiments** — defences such as BuFLO or WTF-PAD are not evaluated.
- **Small dataset** — 10 samples per site; a larger collection would improve reliability.
