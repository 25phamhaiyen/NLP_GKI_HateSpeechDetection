"""
Module: src/postprocessing.py
Post-hoc Macro-F1 Threshold / Class-Multiplier Optimization (Dev-only)
and Soft-Voting Probability Ensemble across backbones / seeds.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import f1_score


def softmax_np(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def apply_class_multipliers(logits: np.ndarray, multipliers: Sequence[float]) -> np.ndarray:
    """Predict argmax_k (m_k * P(y=k | x)) using locked Dev multipliers."""
    probs = softmax_np(logits)
    mult = np.asarray(multipliers, dtype=np.float64).reshape(1, -1)
    return (probs * mult).argmax(axis=-1)


def optimize_class_multipliers(
    dev_logits: np.ndarray,
    y_dev: np.ndarray,
    n_rounds: int = 4,
    grid_min: float = 0.4,
    grid_max: float = 2.5,
    grid_steps: int = 43,
) -> Dict[str, object]:
    """
    Coordinate Ascent on Dev probabilities to maximize Macro F1 directly.
    Class 0 (CLEAN) multiplier is anchored at 1.0; classes 1 (OFFENSIVE) and 2 (HATE)
    are tuned strictly on the Dev set, then locked before touching Test.
    """
    probs = softmax_np(dev_logits)
    y_dev = np.asarray(y_dev, dtype=int)

    raw_preds = probs.argmax(axis=-1)
    raw_f1 = float(f1_score(y_dev, raw_preds, average="macro", zero_division=0))

    best_mult = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    best_f1 = raw_f1
    grid = np.linspace(grid_min, grid_max, grid_steps)

    for _ in range(n_rounds):
        improved = False
        for c in (1, 2):
            cur_best_val = best_mult[c]
            for val in grid:
                cand = best_mult.copy()
                cand[c] = val
                preds = (probs * cand.reshape(1, -1)).argmax(axis=-1)
                score = float(f1_score(y_dev, preds, average="macro", zero_division=0))
                if score > best_f1 + 1e-6:
                    best_f1 = score
                    cur_best_val = float(val)
                    improved = True
            best_mult[c] = cur_best_val
        if not improved:
            break

    return {
        "multipliers": [round(float(x), 4) for x in best_mult],
        "dev_macro_f1_before": raw_f1,
        "dev_macro_f1_after": best_f1,
        "dev_gain": float(best_f1 - raw_f1),
    }


def soft_voting_ensemble(
    logits_list: Sequence[np.ndarray],
    weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """
    Weighted probability-level ensemble (returns log-probabilities usable as logits).
    """
    if not logits_list:
        raise ValueError("logits_list must be non-empty")
    probs_list = [softmax_np(lg) for lg in logits_list]
    if weights is None:
        w = np.ones(len(probs_list), dtype=np.float64) / len(probs_list)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()

    avg_probs = np.zeros_like(probs_list[0], dtype=np.float64)
    for weight, p in zip(w, probs_list):
        avg_probs += weight * p
    return np.log(np.clip(avg_probs, 1e-12, 1.0))
