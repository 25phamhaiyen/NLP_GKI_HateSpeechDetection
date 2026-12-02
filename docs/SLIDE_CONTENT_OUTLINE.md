# Nội Dung Thiết Kế Slide Báo Cáo Cuối Kỳ NLP (13 Slides)
> **Đề tài**: Nhận diện ngôn từ thù ghét trên mạng xã hội tiếng Việt (ViHSD) bằng khung thuật toán **ViHSD-Aware Hybrid Framework**  
> **Nhóm thực hiện**: Nguyễn Tùng Lam (Leader) · Trần Thị Mỹ Dung · Nguyễn Thị Hải Yến  
> **Thời lượng thuyết trình gợi ý**: ~10–12 phút (mỗi slide ~45–60 giây)

---

## SLIDE 1 — TRANG BÌA *(Lam giới thiệu — 20s)*
- **Tiêu đề lớn**: NHẬN DIỆN NGÔN TỪ THÙ GHÉT TRÊN MẠNG XÃ HỘI TIẾNG VIỆT (ViHSD)
- **Tiêu đề phụ**: Cải tiến quy trình thực nghiệm & Đề xuất khung thuật toán lai **ViHSD-Aware Hybrid Framework**
- **Thông tin nhóm**:
  - Nguyễn Tùng Lam *(Leader — Reproducibility, Checkpoint, Ensemble & Kiểm thử dữ liệu mới)*
  - Trần Thị Mỹ Dung *(Data-Centric NLP, Teencode v2 & Error Analysis)*
  - Nguyễn Thị Hải Yến *(Kiến trúc đề xuất, Loss Engineering & Hội tụ Epoch)*
- **Môn học**: Xử lý Ngôn ngữ Tự nhiên (NLP)

---

## SLIDE 2 — BÀI TOÁN & CÁC VẤN ĐỀ TỒN ĐỌNG TỪ ĐỢT GIỮA KỲ *(Lam — 45s)*
- **Bài toán ViHSD** (Luu et al., 2021 — 33,400 bình luận): Phân loại 3 nhãn mất cân bằng nặng:
  - `CLEAN` (`82.7%`) · `HATE` (`10.6%`) · `OFFENSIVE` (`6.7%`)
  - Mốc bài báo gốc (`m-BERT cased`): **62.69%** Macro F1.
- **5 nhận xét trực tiếp từ giảng viên & lỗi tồn đọng ở bản giữa kỳ**:
  1. **Quá ít epoch**: Chỉ chạy cố định `3 epochs`, chưa thấy điểm hội tụ.
  2. **Chưa đề xuất thuật toán**: Chỉ gọi `PhoBERT` mặc định + `Weighted CE` cơ bản (gây nổ gradient `53–77`).
  3. **Chưa kiểm chứng tái lập xuyên thiết bị**: Chạy trên máy/GPU khác kết quả có giống nhau không?
  4. **Chưa lưu checkpoint bền vững**: Mất mô hình sau khi tắt Colab, chưa có demo suy luận.
  5. **Chưa có kết bài hoàn chỉnh** & còn lệch số liệu giữa notebook (`67.14%`) và báo cáo cũ.

> **Lời thoại gợi ý**: *"Từ 5 nhận xét rất sát của cô sau đợt giữa kỳ, nhóm đã rà soát lại toàn bộ mã nguồn, xây dựng lại hệ thống module hóa và nâng cấp toàn diện cả thuật toán lẫn quy trình đánh giá."*

---

## SLIDE 3 — SO SÁNH TỔNG QUAN: TRƯỚC (GIỮA KỲ) vs SAU CẢI TIẾN (CUỐI KỲ) *(Lam — 60s)*
*(Thiết kế dạng bảng 2 cột đối lập nổi bật — slide "ăn điểm" nhất!)*

| Hạng mục | Đợt Giữa Kỳ (Trước cải tiến) | Đợt Cuối Kỳ (Sau cải tiến) |
|---|---|---|
| **Số Epoch & Hội tụ** | Cố định `3 epochs`, chưa vẽ đường học | **8 epochs + Cosine LR + Early Stopping (`patience=2`)** + Learning Curves đầy đủ |
| **Thuật toán đề xuất** | Chỉ dùng PhoBERT linear head + `Weighted CE` (nổ `grad_norm` 53–77) | **ViHSD-Aware Hybrid Framework**: Teencode v2 + **Multi-Layer 4-Tầng + Attn/Mean + 5-MSD** + **CB-Focal Loss** + **Dev Threshold Tuning** + **Hybrid Ensemble (`PhoBERT-v2 + ViSoBERT`)** |
| **Tái lập xuyên thiết bị** | Chưa kiểm chứng | Kiểm chứng thực nghiệm **GPU `fp16` / GPU `fp32` / CPU `fp32`** (Inference khớp **100%**; Training `fp16` vs `fp32` lệch `0.90%`) |
| **Checkpoint & Demo** | Chưa lưu (mất khi tắt Colab) | Lưu trọn gói `.zip` + **SHA256** + Demo suy luận trực tiếp **10/10 câu mẫu** |
| **Kết quả thực tế (Full Test)** | `67.14% ± 0.66%` *(output NB cuối cũ)* | **🏆 `70.13%`** *(Accuracy `88.77%`, **+2.99%** so với giữa kỳ, **+3.73%** so với Baseline mới!)* |
| **Kết quả sạch (Unseen Test)** | `67.02% ± 0.68%` | **🏆 `69.93%`** *(Delta Leakage chỉ `+0.21%`)* |
| **Kiểm thử dữ liệu mới** | Chưa có | Đã kiểm chứng trên **`data.xlsx` (5,143 câu)** của cô (0% rò rỉ) |

---

## SLIDE 4 — TẦNG 1: KIỂM TOÁN DỮ LIỆU & TIỀN XỬ LÝ MẠNG XÃ HỘI *(Dung — 60s)*
- **Kiểm toán tập Train (`24,048` câu)**:
  - Phát hiện **`2` dòng rỗng** và **`131` câu trùng nội dung nhưng mâu thuẫn nhãn** (vd: `"Vl"` vừa bị gán `OFFENSIVE` vừa bị gán `CLEAN`).
- **Pipeline `SocialPreprocessor` + `teencode_v2_vihsd.csv` (`431` mục)**:
  - Rút gọn chữ kéo dài tiếng Việt: `gìiiiiii → gì`, `nguuuu → ngu`, `!!!!! → !!`.
  - Sửa lỗi từ điển cũ (`lz → lồn`, `vcl → vãi cả lồn`), bỏ từ 1 chữ cái dễ nhầm, bổ sung nhóm từ lóng chửi tục (`dell, cc, vl, dm, đm, cl, dmm...`).
  - Hỗ trợ 2 chế độ: tách từ `PyVi` cho PhoBERT và giữ subword thô cho ViSoBERT.
- **Kết quả Ablation (8 epochs + EarlyStop)**:
  - `E_DUNG_TC2` (3 seeds, giữ Train gốc): **66.82% ± 1.41%** Full *(đỉnh seed 43: **67.79%**)* — tăng so với Baseline `66.40%`.
  - `E_DUNG_TC2_DEDUP` (khử trùng Train còn 22,440 câu, seed 42): **67.08%** (thấp hơn giữ Train gốc cùng seed 42 là `67.46%` → giữ Train gốc bảo toàn phân bố tần suất thực tế).
- **Hình minh họa chèn vào slide**: `reports/figures/dung_learning_curves.png`

---

## SLIDE 5 — TẦNG 2 & 3: KIẾN TRÚC ĐỀ XUẤT & HÀM MẤT MÁT *(Yến — 60s)*
- **1. Kiến trúc phân loại đề xuất (`ViHSDMultiLayerMSDClassifier`)**:
  - **Weighted 4-Layer Pooling**: Học trọng số Softmax kết hợp 4 tầng ẩn cuối (`layers 9–12`) thay vì chỉ lấy `[CLS]` tầng cuối.
  - **Dual Pooling (`Masked Attention + Mean`)**: Chú ý vào từ khóa công kích cục bộ kết hợp ngữ cảnh toàn câu.
  - **5-Branch Multi-Sample Dropout (`p = 0.1..0.5`)**: Trung bình 5 nhánh dropout song song giúp giảm phương sai, chống overfitting trên nhãn nhiễu ($\kappa = 0.52$).
- **2. Hàm mất mát `Class-Balanced Focal Loss` (`β = 0.9999, γ = 1.5, ls = 0.05`)**:
  - Khắc phục hoàn toàn lỗi nổ gradient (`53–77`) của `Weighted CE` cũ (`ratio 12.4×`).
  - Đối chứng Ablation:
    - `Sqrt-Weighted CE` (seed 42): `68.24%`
    - `CB-Focal + R-Drop (0.5)`: `66.64%` *(quá gắt với câu ngắn → loại bỏ có cơ sở)*
    - **`CB-Focal` (3 seeds)**: **🏆 `68.72% ± 0.70%`** Full / **`68.43% ± 0.61%`** Unseen (**Recall `OFFENSIVE` vọt lên `52.70%`**!).

---

## SLIDE 6 — NGHIÊN CỨU HỘI TỤ THEO EPOCH *(Yến — 50s)*
*(Trả lời trực tiếp nhận xét **"quá ít epoch"** của giảng viên)*
- **Thiết lập**: Ngân sách **8 epochs**, `Cosine LR (1.5e-5)`, `warmup = 10%`, `EarlyStopping(patience=2)` theo `dev_macro_f1`. Riêng `E_YEN_ARCH_SQRT` chạy **đủ 8 epochs không dừng sớm** để quan sát trọn quỹ đạo.
- **Phát hiện từ đường học (Learning Curves)**:
  - **Baseline (`E_LAM_BASE`)** đạt đỉnh ở **Epoch 4, 5, 8** (TB `5.67` ep) và **ViSoBERT** cần tới **Epoch 7–8** → chứng minh dừng cứng ở `3 epochs` như giữa kỳ là **chưa hội tụ**.
  - **Kiến trúc đề xuất + `CB-Focal`** hội tụ nhanh và mượt hơn (đạt đỉnh ở **Epoch 3–4**, `grad_norm` ổn định thấp xuyên suốt quá trình học).
- **Hình minh họa chèn vào slide**: `reports/figures/yen_epoch_convergence_study.png` *(kèm thu nhỏ `reports/figures/baseline_learning_curves.png`)*.

---

## SLIDE 7 — TẦNG 4: TỐI ƯU NGƯỠNG HẬU XỬ LÝ & HYBRID ENSEMBLE *(Lam — 50s)*
- **Dev-only Class-Multiplier Optimization (`src/postprocessing.py`)**:
  - Tối ưu vector hệ số nhân $\mathbf{c}^* = (1.0, c_1, c_2)$ bằng Coordinate Ascent **chỉ trên tập Dev** để tối đa hóa trực tiếp Macro F1, sau đó khóa cứng áp lên Test.
- **Hybrid Soft-Voting Ensemble (`0.7 PhoBERT-v2 + 0.3 ViSoBERT`)**:
  - Kết hợp sức mạnh **ngữ pháp chuẩn / tách từ ghép** (`PhoBERT-v2`: `68.55%`) và **ngôn ngữ mạng xã hội / subword tự do** (`ViSoBERT`: `65.54%`).
  - **Bước nhảy vọt**: Đạt **🏆 `70.13%` Full Macro F1** (`88.77%` Accuracy) và **🏆 `69.93%` Unseen Macro F1** (`CLEAN 94.45%` · `OFFENSIVE 49.94%` · `HATE 66.01%`).

---

## SLIDE 8 — BẢNG TỔNG HỢP ABLATION STUDY TOÀN DỰ ÁN *(Lam — 50s)*
*(100% sinh tự động từ `src/build_ablation_report.py` — khớp tuyệt đối với notebook)*

| Phiên bản thực nghiệm | Seeds | Best Ep | Full Macro F1 | Unseen Macro F1 | F1 Offensive | F1 Hate |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Paper Baseline (`m-BERT cased`) | 4 | 4 | 62.69% | — | — | — |
| `E_LAM_BASE` (PhoBERT Baseline) | 3 | 5.67 | 66.40% ± 0.58% | 66.33% ± 0.74% | 43.00% | 62.32% |
| `E_DUNG_TC2` (+ Teencode v2) | 3 | 4.33 | 66.82% ± 1.41% | 66.55% ± 1.51% | 43.69% | 62.74% |
| `E_YEN_ARCH_CBFACAL` (+ MSD + CB-Focal) | 3 | 3.0 | 68.72% ± 0.70% | 68.43% ± 0.61% | 48.25% | 64.26% |
| `E_FINAL_PHOBERT` (Hợp nhất PhoBERT) | 3 | 3.0 | 68.55% ± 0.86% | 68.28% ± 0.70% | 48.73% | 62.96% |
| `E_FINAL_VISOBERT` (Đối chứng ViSoBERT) | 2 | 7.5 | 65.54% ± 0.39% | 65.43% ± 0.40% | 44.61% | 58.42% |
| **`E_FINAL_ENSEMBLE` (0.7 Pho + 0.3 ViSo)** 🏆 | **Ens** | **—** | **70.13%** 🏆 | **69.93%** 🏆 | **49.94%** 🏆 | **66.01%** 🏆 |

- **Hình minh họa chèn cạnh bảng**: `reports/figures/final_cm_and_curves.png`

---

## SLIDE 9 — KIỂM CHỨNG TÁI LẬP XUYÊN THIẾT BỊ & ĐỘ CHÍNH XÁC *(Lam — 50s)*
*(Trả lời trực tiếp câu hỏi **"Chạy trên thiết bị khác nhau kết quả có giống nhau không?"**)*
- **1. Suy luận (Inference) từ cùng 1 checkpoint trên 6,680 mẫu Test**:
  - `GPU T4 (fp16)` vs `GPU T4 (fp32)` vs `CPU (fp32)`: **Khớp 100.00% nhãn dự đoán (`0` câu khác, `Δ F1 = 0.0000%`)**! Thời gian: `6.2s` vs `21.7s` vs `850.5s`.
- **2. Huấn luyện (Training) cùng `seed=42` (3 epochs)**:
  - `train_fp16` (`67.67%`) vs `train_fp32_strict_det` (`66.76%`): **Khớp `97.17%` (`189` câu khác, `Δ F1 = +0.90%`)**.
- **Kết luận khoa học**: Không giống tuyệt đối từng bit khi huấn luyện trên phần cứng/độ chính xác khác nhau (do phép cộng dấu phẩy động không kết hợp, `fp16` vs `fp32`, `atomicAdd` cuDNN, phiên bản CUDA/PyTorch) → **Đánh giá đa seed (`Mean ± Std`) là bắt buộc** để đảm bảo độ tin cậy khoa học.

---

## SLIDE 10 — LƯU TRỮ CHECKPOINT BỀN VỮNG & DEMO SUY LUẬN *(Lam — 45s)*
*(Trả lời trực tiếp câu hỏi **"Đã lưu checkpoint chưa?"**)*
- **Đóng gói chuẩn (`src/checkpoint_utils.py`)**: Lưu đầy đủ `pytorch_model.bin`, `config.json`, `custom_model_config.json`, `tokenizer`, `threshold_config.json`, `metadata.json` và **`sha256_manifest.json`** thành file `.zip` bền vững trên máy & Google Drive.
- **Demo suy luận độc lập (`ViHSDPredictor` — không cần train lại)**:
  - `"Bài viết này phân tích rất hay..."` → **`CLEAN` (`97.96%`)**
  - `"dell hiểu kiểu gìiiii luôn vcl"` → *tiền xử lý:* `"đéo hiểu kiểu gì luôn vãi cả lồn"` → **`OFFENSIVE` (`94.39%`)**
  - `"thằng <person> đúng là đồ súc vật vô nhân tính"` → **`HATE` (`93.48%`)**
  - `"đcm bọn lừa đảo bán hàng kém chất lượng"` → **`HATE` (`74.17%`)**

---

## SLIDE 11 — PHÂN TÍCH LỖI (ERROR ANALYSIS 50 MẪU) *(Dung — 50s)*
- Trên `6,680` câu Test, `E_FINAL_ENSEMBLE` chỉ sai **`750` câu (`11.23%`)**.
- **Phân loại 50 mẫu lỗi phân tầng theo 4 nhóm nguyên nhân**:
  1. **(c) Ranh giới mục tiêu công kích (`OFFENSIVE` ↔ `HATE`) — `40.0%` (`20/50`)**: Vd `"Dm . Đlq tao fan mình Hiếu nhé"` (`OFFENSIVE → HATE`).
  2. **(a) Từ lóng / teencode / biến thể mới — `20.0%` (`10/50`)**: Vd `"K phải khen chứ phim dỡ vkl"` (`OFFENSIVE → CLEAN`).
  3. **(b) Thiếu ngữ cảnh hội thoại / mỉa mai — `20.0%` (`10/50`)**: Vd `"Miện giống lôm trâu"` (`OFFENSIVE → CLEAN`).
  4. **(d) Nhãn nhiễu / mơ hồ gốc của ViHSD ($\kappa = 0.52$) — `20.0%` (`10/50`)**: Vd `"Bao nhiêu tiền đem cho con đi định cư bên mẽo cả rồi"` (`OFFENSIVE → CLEAN`).
- **Hình minh họa chèn vào slide**: `reports/figures/error_confusion_matrix.png`

---

## SLIDE 12 — KIỂM THỬ TỔNG QUÁT HÓA TRÊN BỘ DỮ LIỆU MỚI CỦA GIẢNG VIÊN *(Lam — 50s)*
- **Bộ dữ liệu mới**: `5,143` câu (`CLEAN 77.87%`, `OFFENSIVE 12.76%`, `HATE 9.37%`) + `teencode.xlsx` (`763` mục) → chia lại **70/10/20** với **0% rò rỉ dữ liệu**.
- **Kết quả đối chứng trên tập Test mới**:
  - **Zero-Shot** *(checkpoint ViHSD)*: `60.67%` Macro F1 (`84.77%` Acc) → thể hiện rõ **Domain & Label-Distribution Shift** (tỷ lệ `OFFENSIVE` của bộ mới gấp ~2× ViHSD).
  - **Re-trained**: Baseline `73.58%` vs Proposed Argmax `73.42%` (`McNemar p = 0.897`), nhưng **Proposed nâng `F1 HATE` (lớp hiếm nhất của bộ mới) từ `63.33%` lên `67.34%` (+4.01%)** — xác nhận đúng bản chất của `Class-Balanced Focal Loss`!
- **Hình minh họa chèn vào slide**: `reports/figures/external_results_cm_and_curves.png`

---

## SLIDE 13 — KẾT LUẬN, HẠN CHẾ & HƯỚNG PHÁT TRIỂN *(Cả nhóm — 45s)*
*(Giải quyết triệt để nhận xét **"chưa có kết bài"**)*
- **1. Kết luận chính**:
  - Khắc phục trọn vẹn **5/5 nhận xét giữa kỳ** của giảng viên.
  - Khung thuật toán đề xuất **ViHSD-Aware Hybrid Framework** đẩy Macro F1 vượt mốc 70% (**`70.13%` Full / `69.93%` Unseen**, tăng **`+3.73%`** so với Baseline và **`+7.44%`** so với bài báo gốc), đồng thời chứng minh khả năng kéo lớp thiểu số trên bộ dữ liệu mới (`HATE +4.01%`).
- **2. Hạn chế (Limitations)**:
  - Nhiễu nhãn tự nhiên của dữ liệu ($\kappa = 0.52$), chưa có ngữ cảnh bài đăng cha (khó bắt mỉa mai/ẩn dụ), chi phí suy luận Ensemble gấp đôi mô hình đơn, và `Dev Threshold Tuning` nhạy khi tập Dev nhỏ.
- **3. Hướng phát triển (Future Work)**:
  - Fine-tune LLM tiếng Việt nhẹ bằng **QLoRA** (Vistral/Qwen2.5-7B), tích hợp **ngữ cảnh hội thoại**, và **Knowledge Distillation + Explainable AI** (hiển thị trọng số Attention cho người kiểm duyệt).
- **Cảm ơn giảng viên & Q&A!**
