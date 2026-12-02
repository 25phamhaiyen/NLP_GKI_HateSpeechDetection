| Exp ID | Author | Backbone | Seeds | Best Ep | Full Macro F1 | Unseen Macro F1 | F1 Offensive | Recall Off | F1 Hate | Ckpt |
|:---:|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **E_DUNG_TC2** | Dung | `vinai/phobert-base-v2` | 42,43,44 | 4.33 | **66.82% ± 1.41%** | **66.55% ± 1.51%** | 43.69% | 0.00% | 62.74% | ✓ |
| **E_DUNG_TC2_DEDUP** | Dung | `vinai/phobert-base-v2` | 42 | 7.0 | **67.08%** | **66.77%** | 44.27% | 0.00% | 63.17% | ✓ |
| **E_FINAL_ENSEMBLE** | Lam+Dung+Yen | `PhoBERT-v2 (0.7) + ViSoBERT (0.3)` | 42 | - | **70.13%** | **69.93%** | 49.94% | 45.05% | 66.01% | ✓ |
| **E_FINAL_PHOBERT** | Lam+Dung+Yen | `vinai/phobert-base-v2` | 42,43,44 | 3.0 | **68.55% ± 0.86%** | **68.28% ± 0.70%** | 48.73% | 50.83% | 62.96% | ✓ |
| **E_FINAL_VISOBERT** | Lam+Dung+Yen | `uitnlp/visobert` | 42,43 | 7.5 | **65.54% ± 0.39%** | **65.43% ± 0.40%** | 44.61% | 45.05% | 58.42% | ✓ |
| **E_LAM_BASE** | Lam | `vinai/phobert-base-v2` | 42,43,44 | 5.67 | **66.40% ± 0.58%** | **66.33% ± 0.74%** | 43.00% | 0.00% | 62.32% | ✓ |
| **E_YEN_ARCH_CBFACAL** | Yen | `vinai/phobert-base-v2` | 42,43,44 | 3.0 | **68.72% ± 0.70%** | **68.43% ± 0.61%** | 48.25% | 52.70% | 64.26% | ✗ |
| **E_YEN_ARCH_CBFACAL_RDROP** | Yen | `vinai/phobert-base-v2` | 42 | 2.0 | **66.64%** | **66.47%** | 46.92% | 57.43% | 60.77% | ✗ |
| **E_YEN_ARCH_SQRT** | Yen | `vinai/phobert-base-v2` | 42 | 7.0 | **68.24%** | **67.98%** | 46.72% | 48.87% | 64.14% | ✗ |
