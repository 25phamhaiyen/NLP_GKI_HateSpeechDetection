"""
Module: src/modeling.py
Proposed Architecture for ViHSD:
  ViHSDMultiLayerMSDClassifier = Transformer Backbone (PhoBERT-v2 / ViSoBERT)
                                + Weighted 4-Layer Pooling
                                + Masked Attention + Mean Pooling
                                + 5-Branch Multi-Sample Dropout Head
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel
from transformers.modeling_outputs import SequenceClassifierOutput

LABELS = [0, 1, 2]
NAMES = ["CLEAN", "OFFENSIVE", "HATE"]


class WeightedLayerPooling(nn.Module):
    """Learnable softmax-weighted combination of the last K Transformer hidden layers."""

    def __init__(self, num_layers: int = 4) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))

    def forward(self, hidden_states: Sequence[torch.Tensor]) -> torch.Tensor:
        selected = torch.stack(hidden_states[-self.num_layers :], dim=0)  # [K, B, L, H]
        weights = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        return (weights * selected).sum(dim=0)  # [B, L, H]


class MaskedAttentionPooling(nn.Module):
    """Additive attention pooling over non-padding tokens."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        scores = self.attn(x).squeeze(-1)  # [B, L]
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask == 0, -1e4)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # [B, L, 1]
        return (weights * x).sum(dim=1)  # [B, H]


class ViHSDMultiLayerMSDClassifier(nn.Module):
    """
    Proposed Classification Architecture for Vietnamese Hate Speech Detection.
    Compatible with Hugging Face Trainer, save_pretrained, and from_pretrained.
    """

    def __init__(
        self,
        backbone_name: str = "vinai/phobert-base-v2",
        num_labels: int = 3,
        num_pool_layers: int = 4,
        msd_dropouts: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5),
        backbone_config: Optional[AutoConfig] = None,
        from_scratch_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_labels = num_labels
        self.num_pool_layers = num_pool_layers
        self.msd_dropouts = tuple(float(p) for p in msd_dropouts)

        if backbone_config is None:
            backbone_config = AutoConfig.from_pretrained(backbone_name)
        backbone_config.output_hidden_states = True
        backbone_config.num_labels = num_labels
        backbone_config.id2label = dict(enumerate(NAMES[:num_labels]))
        backbone_config.label2id = {n: i for i, n in enumerate(NAMES[:num_labels])}
        self.config = backbone_config

        if from_scratch_backbone:
            self.backbone = AutoModel.from_config(backbone_config)
        else:
            self.backbone = AutoModel.from_pretrained(backbone_name, config=backbone_config)

        h = backbone_config.hidden_size
        self.layer_pool = WeightedLayerPooling(num_layers=num_pool_layers)
        self.attn_pool = MaskedAttentionPooling(hidden_size=h)
        self.norm = nn.LayerNorm(h * 2)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in self.msd_dropouts])
        self.classifier = nn.Linear(h * 2, num_labels)

    def _mean_pool(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if attention_mask is None:
            return x.mean(dim=1)
        mask = attention_mask.unsqueeze(-1).type_as(x)
        return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> SequenceClassifierOutput:
        backbone_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "output_hidden_states": True,
            "return_dict": True,
        }
        if token_type_ids is not None and "token_type_ids" in self.backbone.forward.__code__.co_varnames:
            backbone_inputs["token_type_ids"] = token_type_ids

        outputs = self.backbone(**backbone_inputs)
        pooled_seq = self.layer_pool(outputs.hidden_states)
        attn_vec = self.attn_pool(pooled_seq, attention_mask)
        mean_vec = self._mean_pool(pooled_seq, attention_mask)

        feat = self.norm(torch.cat([attn_vec, mean_vec], dim=-1))
        logits = torch.stack([self.classifier(drop(feat)) for drop in self.dropouts], dim=0).mean(dim=0)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))

        return SequenceClassifierOutput(loss=loss, logits=logits)

    def save_pretrained(self, save_directory: str | Path) -> None:
        """Save custom architecture metadata, backbone config, and full state_dict."""
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.config.save_pretrained(str(save_dir))
        custom_meta = {
            "arch": "ViHSDMultiLayerMSDClassifier",
            "backbone_name": self.backbone_name,
            "num_labels": self.num_labels,
            "num_pool_layers": self.num_pool_layers,
            "msd_dropouts": list(self.msd_dropouts),
        }
        (save_dir / "custom_model_config.json").write_text(
            json.dumps(custom_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        torch.save(self.state_dict(), save_dir / "pytorch_model.bin")

    @classmethod
    def from_pretrained(
        cls,
        load_directory: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> "ViHSDMultiLayerMSDClassifier":
        """Reload saved ViHSDMultiLayerMSDClassifier checkpoint without internet access."""
        load_dir = Path(load_directory)
        custom_meta = json.loads((load_dir / "custom_model_config.json").read_text(encoding="utf-8"))
        backbone_config = AutoConfig.from_pretrained(str(load_dir))
        model = cls(
            backbone_name=custom_meta["backbone_name"],
            num_labels=custom_meta["num_labels"],
            num_pool_layers=custom_meta["num_pool_layers"],
            msd_dropouts=custom_meta["msd_dropouts"],
            backbone_config=backbone_config,
            from_scratch_backbone=True,
        )
        state = torch.load(load_dir / "pytorch_model.bin", map_location=map_location, weights_only=True)
        model.load_state_dict(state, strict=True)
        return model
