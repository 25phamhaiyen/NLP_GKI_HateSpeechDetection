"""
Module: src/checkpoint_utils.py
Persistent checkpoint saving, SHA256 integrity verification, ZIP bundling
(works with NO Google Drive), optional Hugging Face Hub upload, and resume support.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import torch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_latest_checkpoint(output_dir: str | Path) -> Optional[str]:
    """Return path to latest Hugging Face `checkpoint-*` subfolder for training resume."""
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return None
    ckpts = []
    for p in output_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            try:
                step = int(p.name.split("-")[-1])
                ckpts.append((step, p))
            except ValueError:
                continue
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return str(ckpts[-1][1])


def save_checkpoint_bundle(
    model: torch.nn.Module,
    tokenizer: Any,
    save_dir: str | Path,
    metadata: Dict[str, Any],
    threshold_config: Optional[Dict[str, Any]] = None,
    make_zip: bool = True,
    hf_repo_id: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Save complete reusable model checkpoint bundle:
      - Model weights & architecture config (supports both HF models and ViHSDMultiLayerMSDClassifier)
      - Tokenizer files
      - metadata.json (hyperparameters, metrics, environment)
      - threshold_config.json (optional post-processing class multipliers)
      - sha256_manifest.json (integrity hashes for every file)
      - Optional .zip bundle ready for immediate download from Colab (no Google Drive required)
      - Optional upload to Hugging Face Hub
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if hasattr(model, "save_pretrained"):
        model.save_pretrained(str(save_dir))
    else:
        torch.save(model.state_dict(), save_dir / "pytorch_model.bin")

    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(save_dir))

    (save_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if threshold_config is not None:
        (save_dir / "threshold_config.json").write_text(
            json.dumps(threshold_config, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    manifest: Dict[str, str] = {}
    for p in sorted(save_dir.rglob("*")):
        if p.is_file() and p.name != "sha256_manifest.json":
            manifest[str(p.relative_to(save_dir)).replace("\\", "/")] = sha256_file(p)
    (save_dir / "sha256_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    result: Dict[str, Any] = {
        "checkpoint_dir": str(save_dir.resolve()),
        "n_files": len(manifest) + 1,
        "zip_path": None,
        "hf_repo_id": None,
    }

    if make_zip:
        zip_base = save_dir.parent / f"{save_dir.name}_checkpoint"
        zip_path = shutil.make_archive(str(zip_base), "zip", str(save_dir))
        result["zip_path"] = str(Path(zip_path).resolve())

    if hf_repo_id:
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=hf_token)
            api.create_repo(repo_id=hf_repo_id, exist_ok=True, private=False)
            api.upload_folder(folder_path=str(save_dir), repo_id=hf_repo_id)
            result["hf_repo_id"] = hf_repo_id
        except Exception as exc:
            result["hf_upload_error"] = str(exc)

    return result


def verify_checkpoint_sha256(checkpoint_dir: str | Path) -> bool:
    """Verify every file in a saved checkpoint bundle matches sha256_manifest.json."""
    checkpoint_dir = Path(checkpoint_dir)
    manifest_path = checkpoint_dir / "sha256_manifest.json"
    if not manifest_path.exists():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel, expected in manifest.items():
        fpath = checkpoint_dir / rel
        if not fpath.exists() or sha256_file(fpath) != expected:
            return False
    return True
