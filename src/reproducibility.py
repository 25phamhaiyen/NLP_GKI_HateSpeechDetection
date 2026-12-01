"""
Module: src/reproducibility.py
Strict reproducibility controls, environment logging, and cross-device/precision
verification utilities for ViHSD experiments.
"""

from __future__ import annotations

import json
import os
import platform
import random
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from sklearn.metrics import f1_score


def enforce_reproducibility(seed: int = 42, strict_deterministic: bool = True) -> Dict[str, Any]:
    """
    Configure Python, NumPy, PyTorch, and CUDA/cuDNN for maximum reproducibility.
    Note: Bit-exact identity across DIFFERENT GPU architectures or CPU vs GPU is
    not guaranteed due to floating-point non-associativity and hardware kernel differences,
    which is why we log full hardware/software metadata and run multi-seed evaluation.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    if strict_deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if strict_deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass

    return {
        "seed": seed,
        "strict_deterministic": strict_deterministic,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }


def _pkg_ver(name: str) -> Optional[str]:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def collect_environment_info(extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Collect hardware, CUDA, Python, and library versions for reproducibility audit."""
    cuda_ok = torch.cuda.is_available()
    info: Dict[str, Any] = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": cuda_ok,
        "cuda_version": torch.version.cuda if cuda_ok else None,
        "cudnn_version": torch.backends.cudnn.version() if cuda_ok else None,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else "CPU",
        "gpu_vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if cuda_ok
            else 0.0
        ),
        "packages": {
            p: _pkg_ver(p)
            for p in ["transformers", "datasets", "accelerate", "scikit-learn", "numpy", "pandas", "pyvi", "safetensors"]
        },
        "deterministic_flags": {
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        },
    }
    if extra:
        info.update(extra)
    return info


def save_environment_info(path: str | Path, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    info = collect_environment_info(extra=extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


def compare_device_predictions(
    logits_a: np.ndarray,
    logits_b: np.ndarray,
    y_true: np.ndarray,
    label_a: str = "device_a",
    label_b: str = "device_b",
) -> Dict[str, Any]:
    """
    Quantify numerical and prediction differences between two devices or precisions
    (e.g., Colab GPU T4 fp16 vs CPU fp32, or GPU T4 fp16 vs GPU T4 fp32).
    """
    logits_a = np.asarray(logits_a, dtype=np.float64)
    logits_b = np.asarray(logits_b, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=int)

    pred_a = logits_a.argmax(axis=-1)
    pred_b = logits_b.argmax(axis=-1)

    abs_diff = np.abs(logits_a - logits_b)
    f1_a = float(f1_score(y_true, pred_a, average="macro", zero_division=0))
    f1_b = float(f1_score(y_true, pred_b, average="macro", zero_division=0))
    n_disagree = int((pred_a != pred_b).sum())

    return {
        "label_a": label_a,
        "label_b": label_b,
        "n_samples": int(len(y_true)),
        "max_abs_logit_diff": float(abs_diff.max()),
        "mean_abs_logit_diff": float(abs_diff.mean()),
        "prediction_agreement_pct": float(100.0 * (pred_a == pred_b).mean()),
        "n_disagreements": n_disagree,
        f"macro_f1_{label_a}": f1_a,
        f"macro_f1_{label_b}": f1_b,
        "delta_macro_f1": float(f1_a - f1_b),
    }
