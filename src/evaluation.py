"""
Module: src/evaluation.py
Leakage-free evaluation protocol (Full Test vs Unseen Test), per-class metrics,
Paired Bootstrap 95% CI, McNemar's test, and standardized JSON run logging.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

LABELS = [0, 1, 2]
NAMES = ["CLEAN", "OFFENSIVE", "HATE"]


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute Macro F1, Weighted F1, Accuracy, and per-class Precision/Recall/F1."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    out: Dict[str, float] = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    for idx, name in enumerate(NAMES):
        out[f"precision_{name}"] = float(prec[idx])
        out[f"recall_{name}"] = float(rec[idx])
        out[f"f1_{name}"] = float(f1[idx])
    return out


def evaluate_leakage_free(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    unseen_mask: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate predictions on both Full Test (6,680) and Unseen Test (5,796)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    unseen_mask = np.asarray(unseen_mask, dtype=bool)

    full_m = compute_classification_metrics(y_true, y_pred)
    unseen_m = compute_classification_metrics(y_true[unseen_mask], y_pred[unseen_mask])
    return {
        "n_full": int(len(y_true)),
        "n_unseen": int(unseen_mask.sum()),
        "full": full_m,
        "unseen": unseen_m,
        "delta_leakage": float(full_m["macro_f1"] - unseen_m["macro_f1"]),
    }


def paired_bootstrap_ci(
    y_true: np.ndarray,
    pred_baseline: np.ndarray,
    pred_proposed: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Paired Bootstrap significance test for Macro F1 difference (proposed - baseline).
    Returns observed delta, 95% confidence interval, and two-sided/one-sided p-value.
    """
    y_true = np.asarray(y_true, dtype=int)
    pred_baseline = np.asarray(pred_baseline, dtype=int)
    pred_proposed = np.asarray(pred_proposed, dtype=int)

    n = len(y_true)
    obs_base = float(f1_score(y_true, pred_baseline, average="macro", zero_division=0))
    obs_prop = float(f1_score(y_true, pred_proposed, average="macro", zero_division=0))
    obs_delta = obs_prop - obs_base

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        f_b = f1_score(y_true[idx], pred_baseline[idx], average="macro", zero_division=0)
        f_p = f1_score(y_true[idx], pred_proposed[idx], average="macro", zero_division=0)
        deltas[i] = f_p - f_b

    low, high = np.percentile(deltas, [2.5, 97.5])
    # One-sided p-value: probability proposed <= baseline
    p_one_sided = float(np.mean(deltas <= 0.0))
    return {
        "baseline_macro_f1": obs_base,
        "proposed_macro_f1": obs_prop,
        "delta_macro_f1": float(obs_delta),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_value_one_sided": p_one_sided,
        "significant_95": bool(low > 0.0),
    }


def mcnemar_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> Dict[str, float]:
    """Continuity-corrected McNemar chi-square test comparing two classifiers."""
    y_true = np.asarray(y_true, dtype=int)
    ok_a = np.asarray(pred_a, dtype=int) == y_true
    ok_b = np.asarray(pred_b, dtype=int) == y_true

    b = int(np.sum(ok_a & ~ok_b))  # A right, B wrong
    c = int(np.sum(~ok_a & ok_b))  # A wrong, B right
    if b + c == 0:
        return {"b_only_a_correct": b, "c_only_b_correct": c, "chi2": 0.0, "p_value": 1.0}

    chi2 = ((abs(b - c) - 1.0) ** 2) / (b + c)
    # Survival function for chi2(df=1) = erfc(sqrt(chi2 / 2))
    p_value = float(math.erfc(math.sqrt(chi2 / 2.0)))
    return {
        "b_only_a_correct": b,
        "c_only_b_correct": c,
        "chi2": float(chi2),
        "p_value": p_value,
    }


def save_run_record(out_path: str | Path, record: Dict[str, Any]) -> Path:
    """Write standardized experiment record JSON for automatic ablation aggregation."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
