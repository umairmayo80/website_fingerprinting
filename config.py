"""
config.py — Global configuration for website_fingerprinting.
Standalone project: all paths, hyperparameters, and settings live here.
"""

import sys
from pathlib import Path

# ── Reproducibility ────────────────────────────────────────────────────────
RANDOM_SEED: int = 42

# ── Project Paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.resolve()

# Raw pcap captures
PCAP_DIR = PROJECT_ROOT / "data" / "pcap"
# Converted CSV traces
TRACE_CSV_DIR = PROJECT_ROOT / "data" / "trace_csv"
# Collection log
COLLECTION_LOG = PROJECT_ROOT / "data" / "collection_log.csv"
# Screenshots saved during collection
SCREENSHOT_DIR = PROJECT_ROOT / "data" / "screenshots"
# Site list
WEBSITES_FILE = PROJECT_ROOT / "collect" / "websites.txt"

# ── Results ────────────────────────────────────────────────────────────────
RESULTS_DIR   = PROJECT_ROOT / "results"
FIGURES_DIR   = RESULTS_DIR / "figures"
TABLES_DIR    = RESULTS_DIR / "tables"

# ── Collection Parameters ──────────────────────────────────────────────────
N_SITES:   int = 20
N_SAMPLES: int = 10          # traces per site
PAGE_SETTLE_SECS: float = 3.0   # wait after readyState == 'complete'
INTER_SAMPLE_SECS: float = 5.0  # cooldown between samples
MIN_PACKETS: int = 10           # flag traces below this as suspect

# ── tshark / Network ──────────────────────────────────────────────────────
TSHARK_FILTER: str = "tcp port 443"   # HTTPS only; excludes DNS and QUIC

# ── Cross-Validation ─────────────────────────────────────────────────────
N_FOLDS: int = 5

# ── Feature Extraction Hyperparameters ────────────────────────────────────
LLNB_ROUNDING_PARAM: int = 100
LLNB_SIZE_RANGE: tuple = (-1500, 1501)

VNGPP_ROUNDING_PARAM: int = 5000
VNGPP_BURST_RANGE: tuple = (-400_000, 400_001)

PSVM_ROUNDING_PARAM: int = 5000
PSVM_BURST_RANGE: tuple = (-200_000, 200_001)

# ── Semantic Evaluation ───────────────────────────────────────────────────
SEMANTIC_STRATEGY: str = "sentence_transformers"
SENTENCE_TRANSFORMER_MODEL: str = "all-MiniLM-L6-v2"
SEMANTIC_VECTORS_DIR = RESULTS_DIR / "semantic_vectors"

# ── Doc2Vec Hyperparameters (fallback semantic strategy) ──────────────────
DOC2VEC_VECTOR_SIZE: int = 100
DOC2VEC_EPOCHS: int = 100
DOC2VEC_WINDOW: int = 5
DOC2VEC_MIN_COUNT: int = 1

# ── Deep Learning (optional) ──────────────────────────────────────────────
SEQUENCE_PAD_LEN: int = 1000   # max packets per trace for DL models

# ── Traditional ML Hyperparameters ────────────────────────────────────────
RF_N_ESTIMATORS: int = 300
KNN_K: int = 5
ADABOOST_N_ESTIMATORS: int = 200

# ── Create output directories on import ───────────────────────────────────
for _d in [PCAP_DIR, TRACE_CSV_DIR, FIGURES_DIR, TABLES_DIR, SEMANTIC_VECTORS_DIR, SCREENSHOT_DIR]:
    _d.mkdir(parents=True, exist_ok=True)
