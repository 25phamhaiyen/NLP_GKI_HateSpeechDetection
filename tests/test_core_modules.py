"""
Unit tests verifying all core modules in `src/` run cleanly without internet access.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.build_ablation_report import aggregate_runs
from src.evaluation import (
    compute_classification_metrics,
    evaluate_leakage_free,
    mcnemar_test,
    paired_bootstrap_ci,
    save_run_record,
)
from src.postprocessing import (
    apply_class_multipliers,
    optimize_class_multipliers,
    soft_voting_ensemble,
)
from src.preprocessing import (
    SocialPreprocessor,
    audit_and_clean_train,
    compute_unseen_mask,
    load_vihsd_splits,
    normalize_elongation,
)


def test_preprocessing_and_data():
    df_train, df_dev, df_test = load_vihsd_splits(ROOT / "data" / "vihsd_pinned.zip")
    assert len(df_train) == 24048
    assert len(df_dev) == 2672
    assert len(df_test) == 6680

    unseen_mask = compute_unseen_mask(df_train, df_dev, df_test)
    assert int(unseen_mask.sum()) == 5796

    cleaned, stats = audit_and_clean_train(df_train, drop_empty=True, resolve_conflicts="drop_ambiguous")
    assert stats["empty_rows_found"] == 2
    assert stats["conflict_unique_texts"] == 131
    assert len(cleaned) < len(df_train)

    assert normalize_elongation("gìiiiiii nguuuu quáááá") == "gì ngu quá"

    prep = SocialPreprocessor(
        teencode_path=ROOT / "data" / "teencode_v2_vihsd.csv",
        normalize_elong=True,
        use_pyvi=False,
    )
    out = prep("dell hiểu kiểu gìiiii vcl <person> https://fb.com/x")
    assert "đéo" in out
    assert "vãi cả lồn" in out
    assert "USER" in out
    assert "URL" in out
    print("[PASS] test_preprocessing_and_data")


def test_evaluation_and_postprocessing():
    rng = np.random.default_rng(42)
    y_true = rng.choice([0, 1, 2], size=300, p=[0.8, 0.08, 0.12])
    logits = rng.normal(0, 1, size=(300, 3))
    logits[np.arange(300), y_true] += 1.2

    opt = optimize_class_multipliers(logits, y_true)
    assert len(opt["multipliers"]) == 3
    assert opt["dev_macro_f1_after"] >= opt["dev_macro_f1_before"]

    preds_raw = logits.argmax(axis=-1)
    preds_opt = apply_class_multipliers(logits, opt["multipliers"])

    unseen_mask = np.ones(300, dtype=bool)
    unseen_mask[:30] = False
    ev = evaluate_leakage_free(y_true, preds_opt, unseen_mask)
    assert ev["n_full"] == 300 and ev["n_unseen"] == 270

    boot = paired_bootstrap_ci(y_true, preds_raw, preds_opt, n_bootstrap=200, seed=42)
    assert "ci95_low" in boot and "ci95_high" in boot

    mcn = mcnemar_test(y_true, preds_raw, preds_opt)
    assert 0.0 <= mcn["p_value"] <= 1.0

    ens = soft_voting_ensemble([logits, logits * 0.8], weights=[0.6, 0.4])
    assert ens.shape == logits.shape
    print("[PASS] test_evaluation_and_postprocessing")


def test_ablation_aggregator():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        runs_dir = tmp_path / "runs"
        for seed, f1 in [(42, 0.70), (43, 0.72)]:
            save_run_record(
                runs_dir / f"E_TEST_s{seed}.json",
                {
                    "exp_id": "E_TEST",
                    "author": "Lam",
                    "backbone": "vinai/phobert-base-v2",
                    "seed": seed,
                    "epochs_configured": 8,
                    "best_epoch": 5,
                    "preprocessing": "teencode_v2",
                    "architecture": "MultiLayerMSD",
                    "loss_fn": "cb_focal",
                    "postprocessing": "dev_threshold",
                    "checkpoint_uri": "checkpoints/test.zip",
                    "dev_metrics": {"macro_f1": f1 + 0.01},
                    "full_test_metrics": {
                        "macro_f1": f1,
                        "accuracy": 0.88,
                        "f1_OFFENSIVE": 0.52,
                        "recall_OFFENSIVE": 0.55,
                        "f1_HATE": 0.65,
                    },
                    "unseen_test_metrics": {"macro_f1": f1 - 0.002},
                },
            )
        df = aggregate_runs(runs_dir, tmp_path / "out")
        assert len(df) == 1
        assert abs(df.iloc[0]["full_macro_f1_mean"] - 0.71) < 1e-6
        assert (tmp_path / "out" / "ablation_table.md").exists()
    print("[PASS] test_ablation_aggregator")


def test_torch_modules_if_installed():
    try:
        import torch
        from transformers import RobertaConfig
        from src.checkpoint_utils import save_checkpoint_bundle, verify_checkpoint_sha256
        from src.losses_and_trainer import ClassBalancedFocalLoss, compute_class_weights
        from src.modeling import ViHSDMultiLayerMSDClassifier
        from src.reproducibility import compare_device_predictions, enforce_reproducibility
    except ImportError as e:
        print(f"[SKIP] torch/transformers not installed locally ({e}); syntax check only.")
        return

    enforce_reproducibility(42, strict_deterministic=True)
    y = np.array([0] * 80 + [1] * 7 + [2] * 13)
    w_sqrt = compute_class_weights(y, mode="sqrt")
    w_eff = compute_class_weights(y, mode="effective")
    assert w_sqrt.shape == (3,) and w_eff.shape == (3,)

    tiny_cfg = RobertaConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    model = ViHSDMultiLayerMSDClassifier(
        backbone_name="tiny-test",
        num_labels=3,
        num_pool_layers=4,
        backbone_config=tiny_cfg,
        from_scratch_backbone=True,
    )
    input_ids = torch.randint(0, 256, (4, 16))
    attn_mask = torch.ones((4, 16), dtype=torch.long)
    labels = torch.tensor([0, 1, 2, 0])

    out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
    assert out.logits.shape == (4, 3)
    focal = ClassBalancedFocalLoss(w_eff, gamma=1.5)
    loss = focal(out.logits, labels)
    loss.backward()

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_dir = Path(tmp) / "tiny_ckpt"
        res = save_checkpoint_bundle(
            model=model,
            tokenizer=None,
            save_dir=ckpt_dir,
            metadata={"exp_id": "unit_test"},
            threshold_config={"multipliers": [1.0, 1.15, 1.05]},
            make_zip=True,
        )
        assert verify_checkpoint_sha256(ckpt_dir)
        assert Path(res["zip_path"]).exists()

        reloaded = ViHSDMultiLayerMSDClassifier.from_pretrained(ckpt_dir)
        reloaded.eval()
        model.eval()
        with torch.no_grad():
            l1 = model(input_ids=input_ids, attention_mask=attn_mask).logits.numpy()
            l2 = reloaded(input_ids=input_ids, attention_mask=attn_mask).logits.numpy()
        cmp_res = compare_device_predictions(l1, l2, labels.numpy(), "orig", "reloaded")
        assert cmp_res["max_abs_logit_diff"] < 1e-6
        assert cmp_res["prediction_agreement_pct"] == 100.0
    print("[PASS] test_torch_modules_if_installed")


if __name__ == "__main__":
    test_preprocessing_and_data()
    test_evaluation_and_postprocessing()
    test_ablation_aggregator()
    test_torch_modules_if_installed()
    print("ALL TESTS COMPLETED SUCCESSFULLY!")
