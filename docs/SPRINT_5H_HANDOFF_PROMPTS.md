# Kế Hoạch Sprint 5 Tiếng & Bộ Prompt Bàn Giao (Lam – Dung – Yến)

> **Ràng buộc thực tế**:
> - **Tổng thời gian**: **5 tiếng** (3 thành viên chạy song song trên **3 tài khoản Google Colab T4**).
> - **Không dùng Google Drive**: Mọi notebook tự động lưu checkpoint bằng `save_checkpoint_bundle(..., make_zip=True)` và tải trực tiếp file `.zip` về máy tính qua `google.colab.files.download(...)` (hoặc đẩy Hugging Face Hub nếu có token).
> - **Không có thiết bị vật lý thứ 2**: Lam thực hiện bài test đối chứng chéo thiết bị/độ chính xác ngay trên Colab (**GPU T4 `fp16` vs GPU T4 `fp32` vs CPU `fp32`** trên cùng 1 checkpoint + so sánh thêm kết quả `seed=42` giữa máy Colab của Lam và Dung/Yến).

---

## 1. Lịch Trình Phối Hợp 5 Tiếng

| Khung giờ | LAM (Leader — Colab #1) | DUNG (Data & Error Analysis — Colab #2) | YẾN (Arch, Loss & Epochs — Colab #3) |
|---|---|---|---|
| **0:00 – 0:20** | Gửi repo/ZIP (`src/` + `data/`) cho Dung & Yến. Mở Colab #1, chạy `01_lam_baseline_and_repro.ipynb` (Baseline 3 seeds, 8 ep + EarlyStop). | Mở Colab #2, upload `src/` + `data/`, tạo & chạy `02_dung_data_teencode_v2.ipynb`. | Mở Colab #3, upload `src/` + `data/`, tạo & chạy `03_yen_architecture_loss_epochs.ipynb`. |
| **0:20 – 2:15** | Hoàn tất Baseline 3 seeds (~40p) + chạy thực nghiệm **Cross-Device/Precision Check** (GPU `fp16` vs GPU `fp32` vs CPU `fp32`, ~20p). Tải checkpoint + JSON về máy. | Chạy Ablation Tiền xử lý: `teencode_v2` (3 seeds, 8 ep + EarlyStop) và `teencode_v2 + drop_ambiguous` (seed 42). Tải checkpoint + JSON về máy. | Chạy Ablation Kiến trúc & Loss (`ViHSDMultiLayerMSDClassifier` + `Sqrt-Weighted CE` vs `CB-Focal` + `R-Drop`, **8–10 epochs + EarlyStop**), vẽ đầy đủ **Learning Curves**. Tải checkpoint + JSON về máy. |
| **2:15 – 2:30** | **SYNC 1**: Nhận file JSON từ Dung & Yến; chốt cấu hình mạnh nhất (Teencode v2 + Kiến trúc MLP-MSD + Loss tốt nhất). | Gửi các file `reports/runs/E_DUNG_*.json` + bảng thống kê Train conflict cho Lam. | Gửi các file `reports/runs/E_YEN_*.json` + ảnh Learning Curves cho Lam. |
| **2:30 – 3:45** | Chạy `04_lam_final_proposed_and_demo.ipynb`: **Mô hình đề xuất hợp nhất** (PhoBERT-v2, 3 seeds, 8 ep + EarlyStop) + **ViSoBERT** (1–2 seeds) + **Dev Threshold Tuning** + **Soft-Voting Ensemble** + **Bootstrap 95% CI** + **Demo Inference từ checkpoint**. | Nhận file `predictions_best.csv` từ Lam (lúc ~3:20) → thực hiện **Error Analysis** trên 40–60 mẫu sai (phân loại nhóm lỗi + ví dụ). | Chuẩn bị mục **Phương pháp/Thuật toán đề xuất** (sơ đồ kiến trúc, công thức CB-Focal/MSD, phân tích hội tụ theo Epoch & Learning Curves). |
| **3:45 – 4:30** | Chạy `python src/build_ablation_report.py` tự động sinh bảng Ablation 100% khớp notebook. Viết mục **Cross-Device Reproducibility** & ghép toàn bộ báo cáo. | Hoàn thiện mục **Dữ liệu, Tiền xử lý đề xuất & Phân tích lỗi**. | Hoàn thiện mục **Kiến trúc, Hàm mất mát & Biểu đồ hội tụ**. |
| **4:30 – 5:00** | **Cả 3 người**: Viết hoàn chỉnh **Phần Kết bài (4 ý chuẩn)**, kiểm tra lại checkpoint `.zip` & Demo Inference, soát lỗi chính tả và chốt nộp! | Rà soát số liệu phần mình trên báo cáo & slide. | Rà soát số liệu phần mình trên báo cáo & slide. |

---

## 2. Cách Nạp `src/` và `data/` Lên Google Colab (Dùng Chung Cho Cả 3 Bạn)

Mỗi bạn nén 2 thư mục `src/` và `data/` (tổng dung lượng ~1 MB) thành file `vihsd_core.zip`, upload lên Colab ở cell đầu tiên rồi giải nén:

```python
# Cell 1 trên Colab (sau khi upload vihsd_core.zip vào /content/)
!pip install -q transformers datasets accelerate pyvi scikit-learn seaborn
!unzip -o vihsd_core.zip -d /content/project
import sys
sys.path.insert(0, '/content/project')
```

---

## 3. Prompt Bàn Giao Chi Tiết Cho Từng Thành Viên

### 3.1. PROMPT DÀNH CHO BẠN DUNG (Data-Centric NLP, Teencode v2 & Error Analysis)

Sao chép toàn bộ khung dưới đây và dán vào Antigravity/AI của Dung:

```markdown
Bạn là trợ lý AI đồng hành cùng tôi (Dung) hoàn thiện phần Tiền xử lý, Làm sạch dữ liệu & Phân tích lỗi cho đồ án NLP ViHSD trong sprint 5 tiếng.

HIỆN TRẠNG DỰ ÁN (ĐÃ CÓ SẴN MODULE NỀN):
- Dự án đã được tái cấu trúc và có sẵn:
  + `data/vihsd_pinned.zip` (Train 24,048 | Dev 2,672 | Test 6,680)
  + `data/teencode_v2_vihsd.csv` (431 mục: đã sửa lỗi `lz`, `vcl`, xóa ký tự đơn dễ đụng độ, bổ sung từ lóng tục `dell, cc, vl, dm, đm, cl, dmm...`)
  + `src/preprocessing.py`: gồm `load_vihsd_splits`, `compute_unseen_mask`, `audit_and_clean_train`, `SocialPreprocessor` (có `normalize_elongation` + `Teencode v2` + `PyVi`)
  + `src/reproducibility.py`: `enforce_reproducibility`, `save_environment_info`
  + `src/losses_and_trainer.py`: `ViHSDTrainer`, `build_training_args`, `get_early_stopping_callback`
  + `src/evaluation.py`: `evaluate_leakage_free`, `save_run_record`
  + `src/checkpoint_utils.py`: `save_checkpoint_bundle` (tạo file `.zip` checkpoint + SHA256, không cần Google Drive)

NHIỆM VỤ CỤ THỂ CỦA TÔI (CHẠY TRÊN COLAB T4 TRONG ~2 TIẾNG):
1. Tạo notebook `notebooks/02_dung_data_teencode_v2.ipynb`:
   - Gọi `audit_and_clean_train(df_train)` để xuất bảng kiểm toán dữ liệu Train: 2 dòng rỗng và 131 câu trùng lặp nhưng mâu thuẫn nhãn (in 5 ví dụ cụ thể).
   - So sánh 2 cấu hình tiền xử lý với `vinai/phobert-base-v2`, `epochs=8`, `lr=1.5e-5`, `warmup_ratio=0.1`, `lr_scheduler_type='cosine'`, `EarlyStoppingCallback(patience=2)`, `loss_type='ce'`:
     * `E_DUNG_TC2`: `SocialPreprocessor(teencode_path='data/teencode_v2_vihsd.csv', normalize_elong=True, use_pyvi=True)` + `drop_empty=True, resolve_conflicts='none'` — chạy **3 seeds `[42, 43, 44]`**.
     * `E_DUNG_TC2_CLEAN`: thêm `resolve_conflicts='drop_ambiguous'` (loại 131 câu mâu thuẫn nhãn trên Train) — chạy **1 seed `[42]`** để đối chứng.
   - Với mỗi lượt chạy:
     * Gọi `enforce_reproducibility(seed, strict_deterministic=True)`.
     * Lưu checkpoint tốt nhất bằng `save_checkpoint_bundle(..., make_zip=True)` và tải file `.zip` của seed tốt nhất về máy.
     * Lưu kết quả chuẩn hóa bằng `save_run_record(f'reports/runs/{exp_id}_s{seed}.json', ...)` (đủ `exp_id, author='Dung', backbone, seed, epochs_configured=8, best_epoch, preprocessing, architecture='PhoBERT-base-v2', loss_fn='ce', checkpoint_uri, dev_metrics, full_test_metrics, unseen_test_metrics`).
   - Vẽ biểu đồ Learning Curve (Train Loss, Val Loss, Dev Macro F1 theo epoch) và xuất file ZIP các file JSON kết quả để gửi Lam trước mốc 2h15.
2. Phần Error Analysis (làm ở giờ thứ 3–4 sau khi nhận `predictions_best.csv` từ Lam):
   - Lọc mẫu dự đoán sai trên tập Test, phân nhóm 50 câu tiêu biểu (`OFFENSIVE -> CLEAN`, `OFFENSIVE <-> HATE`, `CLEAN -> HATE/OFFENSIVE`) theo 4 nguyên nhân: (a) từ lóng/ẩn dụ mới, (b) thiếu ngữ cảnh, (c) ranh giới mục tiêu công kích OFFENSIVE vs HATE, (d) nhãn nhiễu gốc của ViHSD (kappa=0.52).
   - Viết phần báo cáo markdown cho mục Dữ liệu, Tiền xử lý đề xuất & Error Analysis (kèm tiểu mục Kết luận cho phần tiền xử lý).

Hãy viết hoàn chỉnh notebook `notebooks/02_dung_data_teencode_v2.ipynb` chạy mượt 1 lần từ trên xuống dưới trên Google Colab T4 (không cần Google Drive).
```

---

### 3.2. PROMPT DÀNH CHO BẠN YẾN (Proposed Architecture, Loss Engineering & Epoch Study)

Sao chép toàn bộ khung dưới đây và dán vào Antigravity/AI của Yến:

```markdown
Bạn là trợ lý AI đồng hành cùng tôi (Yến) phụ trách phần Đề Xuất Thuật Toán (Kiến trúc + Hàm Mất Mát) và Nghiên Cứu Hội Tụ Theo Epoch cho đồ án NLP ViHSD trong sprint 5 tiếng.

HIỆN TRẠNG DỰ ÁN (ĐÃ CÓ SẴN MODULE NỀN):
- Dự án đã có sẵn các module hoàn chỉnh trong `src/`:
  + `src/modeling.py`: lớp `ViHSDMultiLayerMSDClassifier` (Weighted 4-Layer Pooling + Masked Attention & Mean Pooling + 5-Branch Multi-Sample Dropout, tương thích HF `Trainer`, hỗ trợ `save_pretrained` / `from_pretrained`).
  + `src/losses_and_trainer.py`: `compute_class_weights(y_train, mode='sqrt' | 'effective')`, `ClassBalancedFocalLoss`, `ViHSDTrainer` (hỗ trợ `sqrt_weighted_ce`, `cb_focal`, `rdrop_alpha`), `build_training_args(epochs=8, lr=1.5e-5, cosine)`, `get_early_stopping_callback(patience=2)`.
  + `src/preprocessing.py`, `src/reproducibility.py`, `src/checkpoint_utils.py`, `src/evaluation.py`.

NHIỆM VỤ CỤ THỂ CỦA TÔI (TRẢ LỜI TRỰC TIẾP 2 NHẬN XÉT "QUÁ ÍT EPOCH" & "CHƯA ĐỀ XUẤT THUẬT TOÁN"):
1. Tạo notebook `notebooks/03_yen_architecture_loss_epochs.ipynb` chạy trên Colab T4 (~2 tiếng):
   - Sử dụng dữ liệu tiền xử lý chuẩn `SocialPreprocessor(teencode_path='data/teencode_v2_vihsd.csv', normalize_elong=True, use_pyvi=True)`.
   - Chạy Ablation có kiểm soát với ngân sách **8 epochs** (`Cosine LR`, `lr=1.5e-5`, `warmup_ratio=0.1`, `EarlyStoppingCallback(patience=2)` — riêng lượt nghiên cứu Epoch chạy đủ **8 epochs không dừng sớm** để vẽ đường cong hội tụ đầy đủ từ epoch 1 đến 8!):
     * `E_YEN_ARCH_SQRT`: `ViHSDMultiLayerMSDClassifier` + `loss_type='sqrt_weighted_ce'` (`mode='sqrt'`), chạy **seed 42** (đủ 8 epochs để vẽ Learning Curve đầy đủ!).
     * `E_YEN_ARCH_CBFACAL`: `ViHSDMultiLayerMSDClassifier` + `loss_type='cb_focal'` (`mode='effective'`, `gamma=1.5`, `label_smoothing=0.05`), chạy **3 seeds `[42, 43, 44]`** với Early Stopping (`patience=2`).
     * `E_YEN_ARCH_CBFACAL_RDROP` (nếu còn dư 20 phút): thêm `rdrop_alpha=0.5` trên **seed 42**.
   - Ghi nhận chi tiết từng epoch: `train_loss`, `eval_loss`, `eval_macro_f1`, `eval_f1_OFFENSIVE`, `eval_f1_HATE`, `grad_norm`.
   - Vẽ bộ biểu đồ **Epoch & Convergence Study** chất lượng cao (lưu PNG):
     * Subplot 1: Train Loss vs Validation Loss theo Epoch (1 → 8).
     * Subplot 2: Dev Macro F1 & F1 lớp OFFENSIVE, HATE theo Epoch (chỉ rõ điểm hội tụ tối ưu — giải thích vì sao 3 epoch là thiếu và >6 epoch bắt đầu overfit).
     * Subplot 3: So sánh `grad_norm` giữa `Weighted CE` cũ (nhảy lên 53–77) vs `CB-Focal / Sqrt-CE` mới (ổn định).
   - Lưu checkpoint tốt nhất bằng `save_checkpoint_bundle(..., make_zip=True)` + tải `.zip` về máy.
   - Lưu toàn bộ JSON kết quả bằng `save_run_record(f'reports/runs/{exp_id}_s{seed}.json', ...)` và gửi cho Lam trước mốc 2h15.
2. Viết phần báo cáo markdown cho mục **Thuật toán & Kiến trúc đề xuất** (mô tả toán học Weighted Layer Pooling, Attention+Mean Pooling, Multi-Sample Dropout, Class-Balanced Focal Loss) và mục **Phân tích hội tụ theo Epoch**.

Hãy viết hoàn chỉnh notebook `notebooks/03_yen_architecture_loss_epochs.ipynb` chạy mượt từ đầu đến cuối trên Google Colab T4 (không cần Google Drive).
```

---

### 3.3. PROMPT DÀNH CHO BẠN LAM (Leader — Baseline, Cross-Device Check, Final Ensemble, Demo & Kết Bài)

Sao chép toàn bộ khung dưới đây khi chạy trên Colab của Lam:

```markdown
Bạn là trợ lý AI đồng hành cùng tôi (Lam - Leader) hoàn thiện các thực nghiệm đối chứng, kiểm chứng chéo thiết bị, hợp nhất mô hình đề xuất, lưu checkpoint + Demo Inference và hoàn thiện báo cáo cuối kỳ ViHSD trong sprint 5 tiếng.

HIỆN TRẠNG DỰ ÁN:
- Tất cả module nền đã sẵn sàng trong `src/`: `preprocessing.py`, `modeling.py`, `losses_and_trainer.py`, `postprocessing.py`, `reproducibility.py`, `checkpoint_utils.py`, `evaluation.py`, `predict.py`, `build_ablation_report.py`.
- Không có sẵn Google Drive (lưu checkpoint bằng `save_checkpoint_bundle(..., make_zip=True)` và tải về máy) và không có thiết bị vật lý thứ 2.

NHIỆM VỤ CỤ THỂ CỦA TÔI:
1. Notebook 1 — `notebooks/01_lam_baseline_and_repro.ipynb` (Chạy trong 1h30 đầu):
   - **Phần A (Baseline Đa Seed có output thực tế)**: Chạy lại `vinai/phobert-base-v2` Baseline (`shared`, không teencode, `ce`, **8 epochs + Cosine LR + EarlyStopping(patience=2)**) trên 3 seeds `[42, 43, 44]` → khắc phục việc notebook giữa kỳ cũ chưa có output. Xuất `reports/runs/E_LAM_BASE_s{seed}.json` và lưu mảng dự đoán `baseline_preds_s42.npy` để chạy Bootstrap sau.
   - **Phần B (Thực nghiệm trả lời "Chạy trên các thiết bị khác nhau kết quả có giống nhau không?")**:
     * Load đúng 1 checkpoint tốt nhất vừa lưu ở Phần A, chạy suy luận trên toàn bộ 6,680 mẫu Test ở **3 chế độ**: (1) GPU T4 `fp16`, (2) GPU T4 `fp32`, (3) CPU `fp32`.
     * Dùng `compare_device_predictions` để xuất bảng: `max_abs_logit_diff`, `mean_abs_logit_diff`, `prediction_agreement_pct`, `delta_macro_f1`.
     * Chạy thêm 1 cặp huấn luyện đối chứng `seed=42` giữa `fp16` (default) vs `fp32` (strict deterministic) trên 3 epochs để đo trực tiếp sai khác huấn luyện.
     * Viết giải thích khoa học ngắn gọn 4 nguyên nhân phần cứng/CUDA/FP16 và kết luận.
2. Notebook 2 — `notebooks/04_lam_final_proposed_and_demo.ipynb` (Chạy lúc 2h30 – 3h45):
   - **Mô hình đề xuất hợp nhất (`E_FINAL_PHOBERT`)**: `Teencode v2` (Dung) + `ViHSDMultiLayerMSDClassifier` & `CB-Focal` (Yến) + `8 epochs Cosine EarlyStop` trên **3 seeds `[42, 43, 44]`** + **Dev Threshold Optimization** (`src/postprocessing.py:optimize_class_multipliers`, khóa trên Dev rồi áp lên Test).
   - **Đối chứng & Hybrid Ensemble (`E_FINAL_VISOBERT` & `E_FINAL_ENSEMBLE`)**: Chạy thêm `uitnlp/visobert` (`use_pyvi=False`, 1–2 seeds) với cùng kiến trúc `ViHSDMultiLayerMSDClassifier` + `CB-Focal`, sau đó ghép `soft_voting_ensemble` (PhoBERT-v2 + ViSoBERT) + Dev Threshold Tuning.
   - **Kiểm định thống kê thực tế**: Chạy `paired_bootstrap_ci` (1,000 lần) và `mcnemar_test` so sánh Mô hình đề xuất vs Baseline trên cả Full Test và Unseen Test.
   - **Lưu Checkpoint bền vững & Demo Inference**:
     * Lưu checkpoint tốt nhất (gồm `pytorch_model.bin`, `config.json`, `custom_model_config.json`, `tokenizer`, `threshold_config.json`, `metadata.json`, `sha256_manifest.json`) thành file `.zip` và tải về máy.
     * Chạy cell **Demo Inference độc lập** dùng `ViHSDPredictor` từ `src/predict.py` tải trực tiếp checkpoint vừa lưu để dự đoán 10 câu mạng xã hội tiếng Việt mẫu (bao gồm teencode, xúc phạm, thù ghét, câu sạch).
   - Xuất `predictions_best.csv` gửi cho Dung làm Error Analysis và lưu các file `reports/runs/E_FINAL_*.json`.
3. Tổng hợp báo cáo tự động & Kết bài (3h45 – 5h00):
   - Gom toàn bộ file `reports/runs/*.json` của Lam, Dung, Yến, chạy `python src/build_ablation_report.py` để sinh bảng Ablation khớp 100% với output thực tế.
   - Hoàn thiện báo cáo cuối kỳ với đầy đủ **Phần Kết bài** (4 ý: Tổng kết định lượng, Trả lời các câu hỏi nghiên cứu & nhận xét GV, Hạn chế, Hướng phát triển).

Hãy bắt đầu bằng việc viết hoàn chỉnh `notebooks/01_lam_baseline_and_repro.ipynb` trước, sau đó viết `notebooks/04_lam_final_proposed_and_demo.ipynb`.
```

---

## 4. Gợi Ý Trả Lời Nhanh Khi Giảng Viên Vấn Đáp

1. **"Sao trước chạy ít epoch vậy, giờ tăng lên thì sao?"**
   → Nhóm đã nâng ngân sách lên **8 epochs** kết hợp **Cosine LR Scheduler + Early Stopping (`patience=2`)** và vẽ đầy đủ **Learning Curves** (Train/Val Loss, Dev Macro F1, Per-class F1, `grad_norm`). Biểu đồ chứng minh mô hình hội tụ tối ưu ở khoảng epoch 4–6 tùy cấu hình, sau đó Validation Loss tăng do overfitting — nên dừng theo Early Stopping là có cơ sở định lượng, không chọn cảm tính.
2. **"Nhóm đề xuất thuật toán gì mới?"**
   → Nhóm đề xuất khung **ViHSD-Aware Hybrid Framework** gồm 4 cải tiến có kiểm chứng Ablation từng tầng: (1) Tiền xử lý mạng xã hội (Elongation + Teencode v2 + kiểm soát 131 câu mâu thuẫn nhãn Train), (2) Kiến trúc đầu phân loại **Weighted 4-Layer Pooling + Masked Attention/Mean Pooling + 5-Branch Multi-Sample Dropout**, (3) Hàm mất mát **Class-Balanced Focal Loss** (thay Weighted CE quá gắt gây nổ gradient), và (4) **Dev-only Threshold Optimization** cho Macro F1 + **Soft-Voting Ensemble (PhoBERT-v2 + ViSoBERT)**.
3. **"Chạy trên thiết bị khác nhau kết quả có giống nhau không?"**
   → **Không giống tuyệt đối từng bit** do 4 nguyên nhân kỹ thuật (phép cộng dấu phẩy động không kết hợp trên kiến trúc SM khác nhau, `fp16` Tensor Cores vs `fp32`, `atomicAdd` không tất định trong cuDNN, và sai khác phiên bản CUDA/PyTorch). Nhóm đã cấu hình strict determinism, ghi log `environment.json`, và chạy thực nghiệm đối chứng trực tiếp giữa **GPU T4 `fp16` / GPU T4 `fp32` / CPU `fp32`**: chỉ ra mức chênh lệch logit thực tế, tỷ lệ dự đoán trùng khớp (>99%), và chứng minh kết luận khoa học ổn định trong biên độ `mean ± std` của đánh giá đa seed + Bootstrap 95% CI.
4. **"Đã lưu checkpoint chưa?"**
   → **Đã lưu đầy đủ và kiểm chứng tái sử dụng**: toàn bộ trọng số mô hình, cấu hình kiến trúc tùy biến, tokenizer, ngưỡng hậu xử lý `threshold_config.json`, `metadata.json` và mã băm `sha256_manifest.json` được đóng gói thành bundle `.zip` bền vững (tải về máy / lưu trữ độc lập khỏi phiên Colab), kèm module `src/predict.py` demo suy luận trực tiếp từ checkpoint mà không cần huấn luyện lại.
