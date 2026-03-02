"""
training.py — 5-fold StratifiedKFold training and evaluation for website fingerprinting.

Supports:
  - Sklearn classifiers (GaussianNB, SVC, AdaBoost, RF, XGBoost, KNN, LR)
  - Custom JaccardClassifier

All results are returned as structured dicts for downstream evaluation.
"""

import random
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sklearn.model_selection import StratifiedKFold

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.data_loader import load_dataset, load_trace, invert_label_map
from src.feature_extraction import (
    compute_features_batch,
    compute_psvm_feature,
)
from src.models import JaccardClassifier


# ── Seeding ────────────────────────────────────────────────────────────────

def set_global_seed(seed: int = config.RANDOM_SEED) -> None:
    """Set random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


# ── Sequence Preparation (DL) ─────────────────────────────────────────────

def load_trace_sequence(filepath: str, pad_len: int = config.SEQUENCE_PAD_LEN) -> np.ndarray:
    """
    Load a trace file and return a 2D array of shape (pad_len, 2):
        col 0 = size (normalised to [0,1] by /1500)
        col 1 = direction (+1 or -1)
    Truncated or zero-padded to `pad_len`.
    """
    df = load_trace(filepath)
    seq = np.zeros((pad_len, 2), dtype=np.float32)
    n = min(len(df), pad_len)
    if n > 0:
        seq[:n, 0] = df["size"].values[:n] / 1500.0   # normalise
        seq[:n, 1] = df["direction"].values[:n].astype(np.float32)
    return seq




# ── Sklearn Cross-Validation ───────────────────────────────────────────────

def cross_validate_sklearn(
    model_factory,            # callable() → sklearn estimator
    X: np.ndarray,            # feature matrix
    y: np.ndarray,            # integer labels
    n_folds: int = config.N_FOLDS,
    seed: int = config.RANDOM_SEED,
) -> Dict:
    """
    Standard StratifiedKFold CV for sklearn estimators.

    Returns dict with keys:
        fold_accuracies, mean_accuracy, std_accuracy
        all_true, all_pred  (for metric computation across all fold predictions)
    """
    set_global_seed(seed)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_accs = []
    all_true, all_pred = [], []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = model_factory()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = float(np.mean(preds == y_test))
        fold_accs.append(acc)
        all_true.extend(y_test.tolist())
        all_pred.extend(preds.tolist())

    return {
        "fold_accuracies": fold_accs,
        "mean_accuracy":   float(np.mean(fold_accs)),
        "std_accuracy":    float(np.std(fold_accs)),
        "all_true":        np.array(all_true),
        "all_pred":        np.array(all_pred),
    }


# ── Jaccard Cross-Validation ───────────────────────────────────────────────

def cross_validate_jaccard(
    filepaths: List[str],
    y: np.ndarray,
    n_folds: int = config.N_FOLDS,
    seed: int = config.RANDOM_SEED,
) -> Dict:
    """
    StratifiedKFold CV for the custom JaccardClassifier.
    X is file paths, not a numerical matrix.
    """
    set_global_seed(seed)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fps = np.array(filepaths)

    fold_accs = []
    all_true, all_pred = [], []

    for fold, (train_idx, test_idx) in enumerate(skf.split(fps, y)):
        train_fps = fps[train_idx].tolist()
        test_fps  = fps[test_idx].tolist()
        y_train   = y[train_idx]
        y_test    = y[test_idx]

        clf = JaccardClassifier()
        clf.fit(train_fps, y_train.tolist())
        preds = clf.predict(test_fps)

        acc = float(np.mean(preds == y_test))
        fold_accs.append(acc)
        all_true.extend(y_test.tolist())
        all_pred.extend(preds.tolist())

    return {
        "fold_accuracies": fold_accs,
        "mean_accuracy":   float(np.mean(fold_accs)),
        "std_accuracy":    float(np.std(fold_accs)),
        "all_true":        np.array(all_true),
        "all_pred":        np.array(all_pred),
    }

