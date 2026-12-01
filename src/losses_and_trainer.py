"""
Module: src/losses_and_trainer.py
Loss Engineering & Regularized Training for Imbalanced / Noisy-Label Hate Speech:
  - Sqrt-Weighted CrossEntropy (softened class weights)
  - Class-Balanced Focal Loss (Cui et al., CVPR 2019)
  - Optional R-Drop Regularization (Liang et al., NeurIPS 2021)
  - Standardized 8-10 Epoch Cosine LR + Early Stopping TrainingArguments
"""

from __future__ import annotations

import inspect
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.utils.class_weight import compute_class_weight
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments


def compute_class_weights(
    y_train: np.ndarray,
    mode: str = "sqrt",
    cb_beta: float = 0.9999,
) -> torch.Tensor:
    """
    Compute class weights for 3-class ViHSD:
      - 'balanced': standard inverse frequency (ratio ~12.4x for OFFENSIVE vs CLEAN)
      - 'sqrt': square-root softened inverse frequency (ratio ~3.5x; much smoother gradients)
      - 'effective': Class-Balanced effective number of samples (1 - beta) / (1 - beta^n_c)
    """
    y_train = np.asarray(y_train, dtype=int)
    classes = np.array([0, 1, 2])

    if mode == "balanced":
        w = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    elif mode == "sqrt":
        w = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
        w = np.sqrt(w)
        w = w / w.mean()
    elif mode == "effective":
        counts = np.array([(y_train == c).sum() for c in classes], dtype=np.float64)
        eff_num = 1.0 - np.power(cb_beta, counts)
        w = (1.0 - cb_beta) / np.maximum(eff_num, 1e-12)
        w = w / w.sum() * len(classes)
    else:
        raise ValueError(f"Unknown class weight mode: {mode}")

    return torch.tensor(w, dtype=torch.float32)


class ClassBalancedFocalLoss(nn.Module):
    """Class-Balanced Focal Loss with optional label smoothing."""

    def __init__(
        self,
        class_weights: torch.Tensor,
        gamma: float = 1.5,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights.float())
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        w = self.class_weights.to(logits.device, dtype=logits.dtype)
        ce_per_sample = F.cross_entropy(
            logits,
            targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        # True-class probability for focal modulating factor
        probs = F.softmax(logits, dim=-1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
        focal_factor = (1.0 - pt).pow(self.gamma)
        sample_weights = w[targets]
        return (sample_weights * focal_factor * ce_per_sample).mean()


class ViHSDTrainer(Trainer):
    """
    Custom Hugging Face Trainer supporting:
      - loss_type: 'ce' | 'weighted_ce' | 'sqrt_weighted_ce' | 'cb_focal'
      - rdrop_alpha: symmetric KL consistency weight (>0 enables R-Drop during training)
    """

    def __init__(
        self,
        loss_type: str = "cb_focal",
        class_weights: Optional[torch.Tensor] = None,
        focal_gamma: float = 1.5,
        label_smoothing: float = 0.05,
        rdrop_alpha: float = 0.0,
        *args,
        **kwargs,
    ) -> None:
        # Handle transformers 4.x (`tokenizer`) vs 5.x (`processing_class`) seamlessly
        trainer_sig = inspect.signature(Trainer.__init__).parameters
        if "tokenizer" in kwargs and "tokenizer" not in trainer_sig and "processing_class" in trainer_sig:
            kwargs["processing_class"] = kwargs.pop("tokenizer")
        elif "processing_class" in kwargs and "processing_class" not in trainer_sig and "tokenizer" in trainer_sig:
            kwargs["tokenizer"] = kwargs.pop("processing_class")

        super().__init__(*args, **kwargs)
        self.loss_type = loss_type
        self.class_weights = class_weights
        self.focal_gamma = float(focal_gamma)
        self.label_smoothing = float(label_smoothing)
        self.rdrop_alpha = float(rdrop_alpha)

        if self.loss_type == "cb_focal":
            if self.class_weights is None:
                raise ValueError("cb_focal requires class_weights")
            self._focal = ClassBalancedFocalLoss(
                class_weights=self.class_weights,
                gamma=self.focal_gamma,
                label_smoothing=self.label_smoothing,
            )
        else:
            self._focal = None

    def _compute_supervised_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "ce":
            return F.cross_entropy(logits, labels, label_smoothing=self.label_smoothing)
        if self.loss_type in ("weighted_ce", "sqrt_weighted_ce"):
            w = self.class_weights.to(logits.device, dtype=logits.dtype)
            return F.cross_entropy(logits, labels, weight=w, label_smoothing=self.label_smoothing)
        if self.loss_type == "cb_focal":
            return self._focal(logits, labels)
        raise ValueError(f"Unsupported loss_type: {self.loss_type}")

    @staticmethod
    def _symmetric_kl(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
        p_log = F.log_softmax(logits_p, dim=-1)
        q_log = F.log_softmax(logits_q, dim=-1)
        p_prob = p_log.exp()
        q_prob = q_log.exp()
        kl_pq = F.kl_div(p_log, q_prob, reduction="batchmean")
        kl_qp = F.kl_div(q_log, p_prob, reduction="batchmean")
        return 0.5 * (kl_pq + kl_qp)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}

        outputs1 = model(**model_inputs)
        logits1 = outputs1.logits

        if self.rdrop_alpha > 0.0 and model.training:
            outputs2 = model(**model_inputs)
            logits2 = outputs2.logits
            sup_loss = 0.5 * (
                self._compute_supervised_loss(logits1, labels)
                + self._compute_supervised_loss(logits2, labels)
            )
            kl_loss = self._symmetric_kl(logits1, logits2)
            loss = sup_loss + self.rdrop_alpha * kl_loss
        else:
            loss = self._compute_supervised_loss(logits1, labels)

        return (loss, outputs1) if return_outputs else loss


def build_training_args(
    output_dir: str,
    seed: int = 42,
    epochs: int = 8,
    lr: float = 1.5e-5,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
    train_batch_size: int = 16,
    eval_batch_size: int = 32,
    fp16: Optional[bool] = None,
    save_total_limit: int = 2,
) -> TrainingArguments:
    """
    Build version-safe Hugging Face TrainingArguments with Cosine LR schedule,
    epoch-level checkpointing, and best-model selection by Dev Macro F1.
    """
    if fp16 is None:
        fp16 = torch.cuda.is_available()

    sig = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in sig else "evaluation_strategy"

    kwargs = {
        "output_dir": str(output_dir),
        eval_key: "epoch",
        "save_strategy": "epoch",
        "logging_strategy": "epoch",
        "per_device_train_batch_size": train_batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "num_train_epochs": epochs,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "lr_scheduler_type": "cosine",
        "max_grad_norm": 1.0,
        "fp16": fp16,
        "seed": seed,
        "data_seed": seed,
        "save_total_limit": save_total_limit,
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "report_to": "none",
        "dataloader_num_workers": 0,
    }
    # transformers 4.x uses `warmup_ratio`; transformers 5.x removed `warmup_ratio` and accepts float ratio in `warmup_steps`
    if "warmup_ratio" in sig:
        kwargs["warmup_ratio"] = warmup_ratio
    elif "warmup_steps" in sig:
        kwargs["warmup_steps"] = float(warmup_ratio)

    if "save_safetensors" in sig:
        kwargs["save_safetensors"] = False

    # Filter defensively so unknown args never crash across transformers 4.x / 5.x
    safe_kwargs = {k: v for k, v in kwargs.items() if k in sig}
    return TrainingArguments(**safe_kwargs)



def get_early_stopping_callback(patience: int = 2) -> EarlyStoppingCallback:
    return EarlyStoppingCallback(early_stopping_patience=patience)
