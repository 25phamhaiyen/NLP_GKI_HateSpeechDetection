"""
Module: src/predict.py
Standalone inference & demo helper: loads a saved checkpoint bundle
(with optional post-hoc threshold multipliers) and predicts Vietnamese texts
without re-training.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.modeling import ViHSDMultiLayerMSDClassifier
from src.postprocessing import apply_class_multipliers, softmax_np
from src.preprocessing import NAMES, SocialPreprocessor


class ViHSDPredictor:
    """Reusable inference wrapper loading a saved ViHSD checkpoint bundle."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        teencode_path: Optional[str | Path] = None,
        use_pyvi: bool = True,
        max_length: int = 128,
        device: Optional[str] = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.checkpoint_dir), use_fast=False)
        if (self.checkpoint_dir / "custom_model_config.json").exists():
            self.model = ViHSDMultiLayerMSDClassifier.from_pretrained(
                self.checkpoint_dir, map_location=self.device
            )
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(str(self.checkpoint_dir))
        self.model.to(self.device)
        self.model.eval()

        thresh_file = self.checkpoint_dir / "threshold_config.json"
        if thresh_file.exists():
            cfg = json.loads(thresh_file.read_text(encoding="utf-8"))
            self.multipliers = cfg.get("multipliers", [1.0, 1.0, 1.0])
        else:
            self.multipliers = [1.0, 1.0, 1.0]

        self.preprocessor = SocialPreprocessor(
            teencode_path=teencode_path,
            normalize_elong=True,
            use_pyvi=use_pyvi,
        )

    @torch.no_grad()
    def predict(self, texts: List[str], batch_size: int = 32) -> List[Dict[str, object]]:
        processed = self.preprocessor.transform(texts)
        all_logits = []
        for i in range(0, len(processed), batch_size):
            batch_texts = processed[i : i + batch_size]
            enc = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.model(**enc).logits.detach().cpu().numpy()
            all_logits.append(logits)

        logits_arr = np.vstack(all_logits)
        probs = softmax_np(logits_arr)
        preds = apply_class_multipliers(logits_arr, self.multipliers)

        results = []
        for raw, proc, pred_id, prob_vec in zip(texts, processed, preds, probs):
            results.append(
                {
                    "text": raw,
                    "processed_text": proc,
                    "label_id": int(pred_id),
                    "label_name": NAMES[int(pred_id)],
                    "probabilities": {NAMES[k]: round(float(prob_vec[k]), 4) for k in range(3)},
                }
            )
        return results
