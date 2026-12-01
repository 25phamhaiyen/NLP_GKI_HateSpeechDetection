"""
Module: src/build_ablation_report.py
Automatically aggregates standardized run JSON files from `reports/runs/*.json`
into `reports/comprehensive_ablation_summary.csv`, `.json`, and `ablation_table.md`.
Guarantees 100% consistency between executed notebooks and reported numbers (zero manual typing).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def aggregate_runs(runs_dir: str | Path = "reports/runs", out_dir: str | Path = "reports") -> pd.DataFrame:
    runs_dir = Path(runs_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(runs_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No run JSON files found in {runs_dir.resolve()}")

    records: List[Dict[str, Any]] = [json.loads(f.read_text(encoding="utf-8")) for f in files]

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[r["exp_id"]].append(r)

    rows = []
    for exp_id, items in sorted(grouped.items()):
        seeds = sorted(int(x["seed"]) for x in items)
        full_f1s = [x["full_test_metrics"]["macro_f1"] for x in items]
        unseen_f1s = [x["unseen_test_metrics"]["macro_f1"] for x in items]
        full_accs = [x["full_test_metrics"]["accuracy"] for x in items]
        off_f1s = [x["full_test_metrics"]["f1_OFFENSIVE"] for x in items]
        off_recs = [x["full_test_metrics"]["recall_OFFENSIVE"] for x in items]
        hate_f1s = [x["full_test_metrics"]["f1_HATE"] for x in items]
        dev_f1s = [x["dev_metrics"]["macro_f1"] for x in items]
        best_eps = [x.get("best_epoch", None) for x in items if x.get("best_epoch") is not None]

        sample = items[0]
        rows.append(
            {
                "exp_id": exp_id,
                "author": sample.get("author", ""),
                "backbone": sample.get("backbone", ""),
                "seeds": ",".join(map(str, seeds)),
                "n_seeds": len(seeds),
                "epochs_configured": sample.get("epochs_configured", ""),
                "best_epoch_mean": round(float(np.mean(best_eps)), 2) if best_eps else None,
                "preprocessing": sample.get("preprocessing", ""),
                "architecture": sample.get("architecture", ""),
                "loss_fn": sample.get("loss_fn", ""),
                "postprocessing": sample.get("postprocessing", "argmax"),
                "dev_macro_f1_mean": float(np.mean(dev_f1s)),
                "full_macro_f1_mean": float(np.mean(full_f1s)),
                "full_macro_f1_std": float(np.std(full_f1s, ddof=1)) if len(full_f1s) > 1 else 0.0,
                "unseen_macro_f1_mean": float(np.mean(unseen_f1s)),
                "unseen_macro_f1_std": float(np.std(unseen_f1s, ddof=1)) if len(unseen_f1s) > 1 else 0.0,
                "delta_leakage": float(np.mean(full_f1s) - np.mean(unseen_f1s)),
                "full_accuracy_mean": float(np.mean(full_accs)),
                "f1_offensive_mean": float(np.mean(off_f1s)),
                "recall_offensive_mean": float(np.mean(off_recs)),
                "f1_hate_mean": float(np.mean(hate_f1s)),
                "checkpoint_saved": bool(sample.get("checkpoint_uri")),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "comprehensive_ablation_summary.csv", index=False, encoding="utf-8-sig")
    (out_dir / "comprehensive_ablation_summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Render clean Markdown table
    md_lines = [
        "| Exp ID | Author | Backbone | Seeds | Best Ep | Full Macro F1 | Unseen Macro F1 | F1 Offensive | Recall Off | F1 Hate | Ckpt |",
        "|:---:|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in rows:
        f_str = (
            f"{r['full_macro_f1_mean']*100:.2f}% ± {r['full_macro_f1_std']*100:.2f}%"
            if r["n_seeds"] > 1
            else f"{r['full_macro_f1_mean']*100:.2f}%"
        )
        u_str = (
            f"{r['unseen_macro_f1_mean']*100:.2f}% ± {r['unseen_macro_f1_std']*100:.2f}%"
            if r["n_seeds"] > 1
            else f"{r['unseen_macro_f1_mean']*100:.2f}%"
        )
        md_lines.append(
            f"| **{r['exp_id']}** | {r['author']} | `{r['backbone']}` | {r['seeds']} | "
            f"{r['best_epoch_mean'] or '-'} | **{f_str}** | **{u_str}** | "
            f"{r['f1_offensive_mean']*100:.2f}% | {r['recall_offensive_mean']*100:.2f}% | "
            f"{r['f1_hate_mean']*100:.2f}% | {'✓' if r['checkpoint_saved'] else '✗'} |"
        )
    (out_dir / "ablation_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return df


if __name__ == "__main__":
    df = aggregate_runs()
    print(df[["exp_id", "n_seeds", "full_macro_f1_mean", "unseen_macro_f1_mean", "f1_offensive_mean"]])
