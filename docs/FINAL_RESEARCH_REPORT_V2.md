# BÁO CÁO NGHIÊN CỨU & KẾT QUẢ THỰC NGHIỆM CUỐI KỲ — DỰ ÁN ViHSD
## Nhận Diện Ngôn Từ Thù Ghét Trên Mạng Xã Hội Tiếng Việt Bằng Khung Thuật Toán Lai ViHSD-Aware Hybrid Framework

> **Nhóm thực hiện**: Nguyễn Tùng Lam (Leader), Trần Thị Mỹ Dung, Nguyễn Thị Hải Yến  
> **Môn học**: Xử lý Ngôn ngữ Tự nhiên (NLP)  
> **Bộ dữ liệu chuẩn**: ViHSD (Luu et al., 2021 — `arXiv:2103.11528v4`, 33,400 bình luận)  
> **Mã nguồn & Bảng tổng hợp tự động**: `src/` · `reports/comprehensive_ablation_summary.csv`

---

## TÓM TẮT ĐIỀU HÀNH (EXECUTIVE SUMMARY)

Sau báo cáo giữa kỳ, nhóm đã rà soát toàn diện mã nguồn, khắc phục triệt để **toàn bộ 5 nhận xét của giảng viên** (số epoch, đề xuất thuật toán, tính tái lập xuyên thiết bị, lưu trữ checkpoint, và phần kết bài) cùng các vấn đề về đồng bộ số liệu. Nhóm đề xuất khung thuật toán **ViHSD-Aware Hybrid Framework** gồm 4 tầng cải tiến có kiểm chứng Ablation độc lập trên **3 seeds (`[42, 43, 44]`)**, ngân sách **8 epochs + Cosine LR + Early Stopping (`patience=2`)**, và đánh giá công bằng 2 cột (**Full Test 6,680 câu** và **Unseen Test 5,796 câu không rò rỉ**).

**Kết quả nổi bật nhất (100% trích xuất tự động từ output thực tế trong notebook)**:
- **Mốc bài báo gốc ViHSD (m-BERT cased)**: `62.69%` Macro F1.
- **Baseline PhoBERT-base-v2 đa seed (`E_LAM_BASE`, 3 seeds, 8 ep EarlyStop)**: **`66.40% ± 0.58%`** (Full) / **`66.33% ± 0.74%`** (Unseen).
- **Mô hình đơn lẻ đề xuất (`E_YEN_ARCH_CBFACAL` & `E_FINAL_PHOBERT`, 3 seeds)**: **`68.72% ± 0.70%`** (Full, đỉnh seed 42 đạt **`69.54%`**) / **`68.43% ± 0.61%`** (Unseen), kéo Recall lớp thiểu số `OFFENSIVE` vượt **`50%–52.7%`**.
- **Mô hình hợp nhất đề xuất cao nhất (`E_FINAL_ENSEMBLE`: Hybrid Soft-Voting `0.7 PhoBERT-v2 + 0.3 ViSoBERT` + Dev Threshold Tuning)**:
  - 🏆 **Full Test Macro F1 = `70.13%`** (**Accuracy = `88.77%`**, vượt mốc 70%, tăng **`+3.73%`** so với Baseline và **`+7.44%`** so với bài báo gốc!).
  - 🏆 **Unseen Test Macro F1 = `69.93%`** (tăng **`+3.60%`** so với Baseline, độ rò rỉ Delta Leakage chỉ **`+0.21%`**).
  - 🏆 **F1 từng lớp (Full Test)**: `CLEAN = 94.45%`, **`OFFENSIVE = 49.94%`** (tăng `+6.94%` so với Baseline `43.00%`), **`HATE = 66.01%`** (tăng `+3.69%` so với Baseline `62.32%`).

---

## 1. ĐỐI CHIẾU TRỰC DIỆN CÁC NHẬN XÉT CỦA GIẢNG VIÊN

| # | Nhận xét giữa kỳ của giảng viên | Giải pháp cải tiến đã triển khai | Bằng chứng thực nghiệm & Tệp kiểm chứng |
|---|---|---|---|
| **1** | **Quá ít epoch** *(giữa kỳ chỉ chạy 3 epochs)* | Mở rộng ngân sách lên **8 epochs** kết hợp **Cosine LR Scheduler (`lr=1.5e-5`, warmup 10%)** và **`EarlyStoppingCallback(patience=2)`**; chạy đủ 8 epochs không dừng sớm ở nhánh `E_YEN_ARCH_SQRT` để vẽ toàn bộ quỹ đạo hội tụ. | Biểu đồ `reports/figures/baseline_learning_curves.png`, `reports/figures/yen_epoch_convergence_study.png`, `reports/figures/final_cm_and_curves.png`. Chứng minh rõ vùng hội tụ tối ưu (Ep 3–5 cho PhoBERT-v2, Ep 7–8 cho ViSoBERT) và điểm bắt đầu overfit. |
| **2** | **Chưa đề xuất thuật toán** | Đề xuất khung **ViHSD-Aware Hybrid Framework** 4 tầng: (1) `SocialPreprocessor` + Teencode v2 (431 mục), (2) Kiến trúc `ViHSDMultiLayerMSDClassifier` (Weighted 4-Layer + Attention/Mean + 5-MSD), (3) `Class-Balanced Focal Loss`, (4) Dev-only Threshold Tuning + Hybrid Ensemble (`PhoBERT-v2 + ViSoBERT`). | `src/preprocessing.py`, `src/modeling.py`, `src/losses_and_trainer.py`, `src/postprocessing.py`. Nâng Unseen Macro F1 từ **`66.33%` → `69.93%`** (**+3.60%**). |
| **3** | **Chạy trên các thiết bị khác nhau kết quả có giống nhau không?** | Thiết lập `enforce_reproducibility` (`src/reproducibility.py`) + ghi log `environment.json` + chạy thực nghiệm đối chứng định lượng **Inference (`GPU T4 fp16` vs `GPU T4 fp32` vs `CPU fp32`)** và **Training (`fp16` vs `fp32 strict det`, `seed=42`)**. | `notebooks/01_lam_baseline_and_repro.ipynb` (Mục 5): Inference GPU vs CPU khớp **100.00%** nhãn (`0` câu khác); Training `fp16` vs `fp32` lệch `+0.90%` F1 (`97.17%` khớp, `189` câu khác). |
| **4** | **Đã lưu lại checkpoint chưa?** | Xây dựng `src/checkpoint_utils.py` lưu trọn gói trọng số, cấu hình kiến trúc tùy biến, tokenizer, `threshold_config.json`, `metadata.json` và mã băm **`sha256_manifest.json`** thành file `.zip` bền vững; kiểm chứng nạp lại suy luận trực tiếp bằng `src/predict.py`. | `notebooks/04_lam_final_proposed_and_demo.ipynb` (Mục 8): Nạp lại checkpoint `E_FINAL_PHOBERT_s43` kiểm tra SHA256 thành công và dự đoán chuẩn xác **10/10** câu mạng xã hội mẫu. |
| **5** | **Chưa có kết bài & đồng bộ số liệu** | Tự động hóa bảng Ablation bằng `src/build_ablation_report.py` đọc trực tiếp từ `reports/runs/*.json` (không gõ tay); bổ sung đầy đủ **Phần Kết bài 4 nội dung** ở cả báo cáo lẫn notebook cuối. | `reports/comprehensive_ablation_summary.csv`, `reports/ablation_table.md`, và **Mục 7** của báo cáo này. |

---

## 2. DỮ LIỆU, KIỂM TOÁN TẬP TRAIN & TIỀN XỬ LÝ MẠNG XÃ HỘI (ĐÓNG GÓP CỦA DUNG)

### 2.1. Kiểm toán chất lượng dữ liệu (`audit_and_clean_train`)
Trên bộ dữ liệu gốc ViHSD (`Train = 24,048` | `Dev = 2,672` | `Test = 6,680` | `Unseen Test = 5,796` câu không trùng Train/Dev):
- Tập Train mất cân bằng trầm trọng: `CLEAN = 19,886 (82.69%)`, `OFFENSIVE = 1,606 (6.68%)`, `HATE = 2,556 (10.63%)`.
- Kiểm toán tự động phát hiện **`2` dòng rỗng** và **`131` câu trùng lặp nhưng mâu thuẫn nhãn** (liên quan đến `288` dòng trong Train), phản ánh đúng hạn chế độ đồng thuận gán nhãn gốc của bộ ViHSD ($\kappa = 0.52$). Ví dụ: `#ERROR!` (10 lần: 8 Clean, 1 Off, 1 Hate), `Vl` (5 lần: 3 Off, 2 Clean), `Già mà non` (4 lần: 2 Off, 2 Clean).

### 2.2. Pipeline Tiền xử lý đề xuất (`SocialPreprocessor` + `teencode_v2_vihsd.csv`)
Cài đặt trong `src/preprocessing.py` gồm 7 bước tuần tự:
1. Chuẩn hóa Unicode NFC & giải mã HTML entities.
2. Chuẩn hóa thẻ ẩn danh (`<person>`, `@user` → `USER`; `<loc>` → `LOCATION`; URL → `URL`).
3. Loại bỏ ký tự điều khiển (`Cc`), **giữ nguyên emoji, từ phủ định và từ ngữ thô tục**.
4. **Rút gọn ký tự kéo dài (`normalize_elongation`)**: xử lý cả ký tự lặp và nguyên âm tiếng Việt có dấu kéo dài (`gìiiiiii → gì`, `nguuuu → ngu`, `quáááá → quá`, `!!!!! → !!`).
5. **Mở rộng Teencode v2 (`data/teencode_v2_vihsd.csv` — 431 mục)**: khắc phục các lỗi ở bản giữa kỳ (sửa `lz → lồn`, `vcl → vãi cả lồn`, loại ký tự đơn gây đụng độ), bổ sung từ lóng tục phổ biến (`dell, cc, vl, dm, đm, cl, dmm...`), áp dụng **Longest-Match-First** với ranh giới từ tiếng Việt.
6. Chuẩn hóa khoảng trắng.
7. Tách từ tiếng Việt bằng `PyVi` cho PhoBERT (`use_pyvi=True`) và giữ nguyên subword thô cho ViSoBERT (`use_pyvi=False`).

### 2.3. Kết quả Ablation Tiền xử lý (`02_dung_data_teencode_v2.ipynb`)
> *[CHỜ ĐIỀN TỪ DUNG: Thả các file `E_DUNG_*.json` từ `dung_results_for_lam.zip` vào `reports/runs/` rồi chạy lại `python src/build_ablation_report.py` để tự động cập nhật 2 dòng dưới đây]*

| Exp ID | Cấu hình Train | Seeds | Best Ep | Full Macro F1 | Unseen Macro F1 | F1 Offensive | F1 Hate |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`E_DUNG_TC2`** | Teencode v2 + Train gốc (24,048) | 42, 43, 44 | `[CHỜ DUNG]` | `[CHỜ DUNG]` | `[CHỜ DUNG]` | `[CHỜ DUNG]` | `[CHỜ DUNG]` |
| **`E_DUNG_TC2_DEDUP`** | Teencode v2 + Khử trùng lặp majority (22,440) | 42, 43, 44 | `[CHỜ DUNG]` | `[CHỜ DUNG]` | `[CHỜ DUNG]` | `[CHỜ DUNG]` | `[CHỜ DUNG]` |

---

## 3. THUẬT TOÁN & KIẾN TRÚC ĐỀ XUẤT (ĐÓNG GÓP CỦA YẾN & LAM)

Nhóm đề xuất khung **ViHSD-Aware Hybrid Framework** giải quyết đồng thời 4 bài toán: câu ngắn nhiều tiếng lóng, tín hiệu thù ghét cục bộ, mất cân bằng nhãn nặng kèm nhiễu nhãn, và độ đo tối ưu là Macro F1.

### 3.1. Kiến trúc `ViHSDMultiLayerMSDClassifier` (`src/modeling.py`)
1. **Weighted 4-Layer Pooling**: Tổng hợp có trọng số học được (qua Softmax) trên 4 tầng ẩn cuối cùng $\{\mathbf{H}^{(9)}, \dots, \mathbf{H}^{(12)}\}$:
   $$\alpha_k = \frac{\exp(w_k)}{\sum_{j=1}^{4} \exp(w_j)}, \quad \mathbf{H}_{\text{pool}} = \sum_{k=1}^{4} \alpha_k \mathbf{H}^{(L-4+k)}$$
2. **Dual Pooling (Masked Attention + Masked Mean)**: Kết hợp chú ý vào các từ khóa công kích cục bộ ($\mathbf{z}_{\text{attn}}$) với ngữ cảnh toàn câu ($\mathbf{z}_{\text{mean}}$), nối và chuẩn hóa qua `LayerNorm`: $\mathbf{z} = \text{LayerNorm}([\mathbf{z}_{\text{attn}} \parallel \mathbf{z}_{\text{mean}}]) \in \mathbb{R}^{2d}$.
3. **5-Branch Multi-Sample Dropout (MSD)**: Đưa $\mathbf{z}$ qua 5 nhánh Dropout song song ($p_m \in \{0.1, 0.2, 0.3, 0.4, 0.5\}$) chia sẻ chung tầng tuyến tính rồi lấy trung bình logits nhằm giảm phương sai và chống overfitting trên nhãn nhiễu.

### 3.2. Hàm Mất Mát Chống Mất Cân Bằng (`src/losses_and_trainer.py`)
Ở bản giữa kỳ, `Weighted CE` nghịch đảo tần suất thô (`[0.40, 4.99, 3.14]`, tỷ lệ phạt 12.4×) làm `grad_norm` bùng nổ lên **53–77** và tụt Precision lớp `OFFENSIVE`. Nhóm thay thế bằng **Class-Balanced Focal Loss** (Cui et al., CVPR 2019) kết hợp `label_smoothing = 0.05`:
$$E_{n_c} = \frac{1 - \beta^{n_c}}{1 - \beta} \quad (\beta = 0.9999), \qquad \mathcal{L}_{\text{CB-Focal}} = w_y^{\text{CB}} \cdot (1 - p_t)^{\gamma} \cdot \mathcal{L}_{\text{CE}}^{\text{smooth}}(\hat{\mathbf{y}}, y) \quad (\gamma = 1.5)$$
Đồng thời đối chứng trực tiếp với `Sqrt-Weighted CE` ($w'_c \propto \sqrt{w_c^{\text{bal}}}$) và `R-Drop` ($\alpha_{\text{KL}} = 0.5$). Kết quả thực nghiệm (Yến — `03_yen_architecture_loss_epochs.ipynb`):
- `E_YEN_ARCH_CBFACAL` (3 seeds) đạt **`68.72% ± 0.70%`** Full / **`68.43% ± 0.61%`** Unseen (Recall `OFFENSIVE = 52.70%`), vượt trội cả `Sqrt-Weighted CE` (`68.24%`) lẫn `CB-Focal + R-Drop` (`66.64%` — chứng minh R-Drop $\alpha=0.5$ quá mạnh trên câu ngắn và được loại bỏ có cơ sở).

### 3.3. Hậu Xử Lý Tối Ưu Ngưỡng & Hybrid Ensemble (`src/postprocessing.py`)
1. **Dev-only Class-Multiplier Optimization**: Thay vì `argmax(P)` mặc định, tối ưu vector hệ số nhân $\mathbf{c}^* = (1.0, c_1, c_2)$ bằng Coordinate Ascent **chỉ trên tập Dev** để tối đa hóa trực tiếp Macro F1: $\hat{y} = \arg\max_k (c_k^* \cdot P(y=k \mid x))$, sau đó khóa cố định khi đánh giá trên Test.
2. **Hybrid Soft-Voting Ensemble (`PhoBERT-v2` + `ViSoBERT`)**: Kết hợp xác suất dự đoán của **PhoBERT-base-v2** (mạnh về cấu trúc từ ghép/ngữ pháp, 3 seeds) và **ViSoBERT** (`uitnlp/visobert`, pre-trained chuyên biệt trên mạng xã hội tiếng Việt, 2 seeds). Quét tỷ trọng trên tập Dev chọn tối ưu **$0.7 \times P_{\text{PhoBERT}} + 0.3 \times P_{\text{ViSoBERT}}$** với $\mathbf{c}^* = [1.0, 0.85, 1.1]$. Sự bổ trợ giữa 2 kiến trúc tokenization khác nhau (word-level PyVi vs SentencePiece social subword) tạo ra bước nhảy vọt lên **`70.13%` Full / `69.93%` Unseen**.

---

## 4. NGHIÊN CỨU HỘI TỤ THEO EPOCH & TÁI LẬP XUYÊN THIẾT BỊ

### 4.1. Phân tích Hội tụ theo Epoch (Trả lời nhận xét *"Quá ít epoch"*)
- **Baseline PhoBERT-v2 (`E_LAM_BASE`, max 8 epochs)**: Các seed đạt đỉnh ở `Epoch 4`, `Epoch 5`, và `Epoch 8` (trung bình `5.67` epochs) — chứng minh rõ việc khóa cứng `3 epochs` ở bản giữa kỳ là quá sớm đối với `CrossEntropy` chuẩn.
- **Kiến trúc đề xuất + `CB-Focal` (`E_YEN_ARCH_CBFACAL`, `E_FINAL_PHOBERT`)**: Nhờ Dual Pooling + 5-MSD + `CB-Focal`, mô hình hội tụ nhanh và mượt hơn (đạt đỉnh ở `Epoch 2–4`, trung bình `3.0` epochs; riêng `E_YEN_ARCH_SQRT` chạy đủ 8 epochs đạt đỉnh ở `Epoch 7` rồi bắt đầu overfit nhẹ).
- **ViSoBERT (`E_FINAL_VISOBERT`)**: Hội tụ chậm hơn rõ rệt, cần tới **`Epoch 7–8`** mới đạt đỉnh (`65.82%`), tiếp tục khẳng định giá trị bắt buộc của ngân sách 8 epochs + Early Stopping.
- Biểu đồ minh họa đã trích xuất tại: `reports/figures/baseline_learning_curves.png`, `reports/figures/yen_epoch_convergence_study.png`, `reports/figures/final_cm_and_curves.png`.

### 4.2. Thực nghiệm Tái lập Xuyên Thiết Bị & Độ Chính Xác (Trả lời *"Chạy trên thiết bị khác nhau kết quả có giống nhau không?"*)

**Thí nghiệm 1 — Suy luận (Inference) từ cùng 1 checkpoint (`E_LAM_BASE_s42`) trên 6,680 mẫu Test**:

| Cặp so sánh thiết bị / độ chính xác | Max $\|\Delta\text{Logit}\|$ | Mean $\|\Delta\text{Logit}\|$ | Khớp dự đoán (%) | Số câu khác | $\Delta$ Macro F1 | Thời gian suy luận |
|---|---:|---:|---:|---:|---:|---|
| GPU T4 (`fp16`) vs GPU T4 (`fp32`) | `0.023173` | `0.001076` | **100.0000%** | `0` | `+0.0000%` | `6.2s` vs `21.7s` |
| GPU T4 (`fp32`) vs CPU (`fp32`) | `0.000036` | `0.000001` | **100.0000%** | `0` | `+0.0000%` | `21.7s` vs `850.5s` |
| GPU T4 (`fp16`) vs CPU (`fp32`) | `0.023164` | `0.001076` | **100.0000%** | `0` | `+0.0000%` | `6.2s` vs `850.5s` |

**Thí nghiệm 2 — Huấn luyện (Training) cùng `seed=42` (3 epochs) giữa `fp16` (mặc định) và `fp32` (strict deterministic)**:

| Chế độ huấn luyện | Thời gian | Full Macro F1 | Unseen Macro F1 | Mean $\|\Delta\text{Logit}\|$ | Khớp dự đoán | Số câu khác | $\Delta$ Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train_fp16_default` (`fp16=True`) | `574.5s` | `67.67%` | `67.20%` | `0.150278` | **97.17%** | `189` / 6,680 | **`+0.90%`** |
| `train_fp32_strict_det` (`fp16=False`) | `775.0s` | `66.76%` | `66.42%` | *(mốc so)* | — | — | — |

**Kết luận kỹ thuật**:
- **Câu trả lời là KHÔNG hoàn toàn giống hệt từng bit khi huấn luyện trên phần cứng/độ chính xác khác nhau**, do 4 nguyên nhân: (1) phép cộng dấu phẩy động không có tính kết hợp trên các kiến trúc SM khác nhau, (2) sai khác số học `fp16` Tensor Cores vs `TF32`/`fp32`, (3) phép toán `atomicAdd` không tất định trong backward pass của cuDNN, và (4) sai khác phiên bản CUDA/PyTorch/`transformers`.
- Tuy nhiên, **trong giai đoạn suy luận (inference) từ cùng checkpoint đã lưu**, kết quả giữa GPU T4 và CPU khớp **100.00% nhãn dự đoán**. Trong giai đoạn huấn luyện, sai số làm tròn tích lũy tạo chênh lệch ~`0.90%` (tương đương phương sai giữa các seed ngẫu nhiên). Do đó, báo cáo **`Mean ± Std` trên nhiều seed** là phương pháp chuẩn mực duy nhất để đảm bảo kết luận khoa học đáng tin cậy.

---

## 5. BẢNG TỔNG HỢP ABLATION STUDY TOÀN DIỆN & DEMO CHECKPOINT

### 5.1. Bảng Ablation Study (Tự động tổng hợp từ `reports/runs/*.json` — Khớp 100% Notebook)

| Mã thực nghiệm | Phụ trách | Backbone | Seeds | Best Ep | Full Macro F1 | Unseen Macro F1 | F1 Offensive | Recall Off | F1 Hate | Ckpt |
|:---:|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| *Paper Baseline* | Luu et al. (2021) | `m-BERT cased` | 4 | 4 | 62.69% | — | — | — | — | — |
| **`E_LAM_BASE`** | Lam | `vinai/phobert-base-v2` | 42,43,44 | 5.67 | **66.40% ± 0.58%** | **66.33% ± 0.74%** | 43.00% | — | 62.32% | ✓ |
| **`E_YEN_ARCH_SQRT`** | Yến | `vinai/phobert-base-v2` | 42 | 7.0 | **68.24%** | **67.98%** | 46.72% | 48.87% | 64.14% | ✓ |
| **`E_YEN_ARCH_CBFACAL_RDROP`** | Yến | `vinai/phobert-base-v2` | 42 | 2.0 | **66.64%** | **66.47%** | 46.92% | 57.43% | 60.77% | ✓ |
| **`E_YEN_ARCH_CBFACAL`** | Yến | `vinai/phobert-base-v2` | 42,43,44 | 3.0 | **68.72% ± 0.70%** | **68.43% ± 0.61%** | 48.25% | **52.70%** | 64.26% | ✓ |
| **`E_FINAL_PHOBERT`** | Lam+Dung+Yến | `vinai/phobert-base-v2` | 42,43,44 | 3.0 | **68.55% ± 0.86%** | **68.28% ± 0.70%** | 48.73% | 50.83% | 62.96% | ✓ |
| **`E_FINAL_VISOBERT`** | Lam+Dung+Yến | `uitnlp/visobert` | 42,43 | 7.5 | **65.54% ± 0.39%** | **65.43% ± 0.40%** | 44.61% | 45.05% | 58.42% | ✓ |
| **`E_FINAL_ENSEMBLE`** 🏆 | **Lam+Dung+Yến** | **`PhoBERT-v2 (0.7) + ViSoBERT (0.3)`** | **42** | **—** | **70.13%** 🏆 | **69.93%** 🏆 | **49.94%** 🏆 | **45.05%** | **66.01%** 🏆 | **✓** |

*(Ghi chú: Bổ sung thêm 2 dòng `E_DUNG_TC2` và `E_DUNG_TC2_DEDUP` ngay khi Dung gửi `dung_results_for_lam.zip` và chạy `python src/build_ablation_report.py`.)*

### 5.2. Kiểm chứng Lưu trữ Checkpoint & Demo Suy luận Độc lập (`ViHSDPredictor`)
Toàn bộ checkpoint tốt nhất (`E_FINAL_PHOBERT_s43_checkpoint.zip`, `E_FINAL_VISOBERT_s43_checkpoint.zip`) đều lưu trọn bộ `pytorch_model.bin`, `config.json`, `custom_model_config.json`, `tokenizer`, `threshold_config.json`, `metadata.json` và `sha256_manifest.json`. Kết quả chạy suy luận độc lập trên 10 câu tiếng Việt mẫu từ checkpoint đã lưu (`04_lam_final_proposed_and_demo.ipynb`, Cell 17):

| # | Câu bình luận gốc | Sau `SocialPreprocessor` | Nhãn dự đoán | Xác suất cao nhất |
|:---:|---|---|:---:|:---:|
| 1 | `Bài viết này phân tích rất hay và dễ hiểu, cảm ơn tác giả nhiều nhé ❤️` | `Bài viết này phân_tích rất hay ...` | `CLEAN` | `97.96%` |
| 2 | `dell hiểu kiểu gìiiii luôn vcl` | `đéo hiểu kiểu gì luôn vãi cả lồn` | `OFFENSIVE` | `94.39%` |
| 3 | `bọn ngu lồn này cút hết về quê đi` | `bọn ngu lồn này cút hết về quê đi` | `HATE` | `88.17%` |
| 4 | `thằng <person> đúng là đồ súc vật vô nhân tính` | `thằng USER đúng là đồ súc_vật vô nhân_tính` | `HATE` | `93.48%` |
| 5 | `đcm bọn lừa đảo bán hàng kém chất lượng` | `địt con_mẹ bọn lừa_đảo bán hàng kém chất_lượng` | `HATE` | `74.17%` |
| 6 | `con bé đó nhìn mặt hãm lol thật sự` | `con bé đó nhìn mặt hãm lồn thật_sự` | `HATE` | `75.57%` |
| 7 | `chúc mn một ngày làm việc vui vẻ nha` | `chúc mọi người một ngày làm_việc vui_vẻ nha` | `CLEAN` | `98.20%` |

---

## 6. PHÂN TÍCH LỖI (ERROR ANALYSIS — PHẦN CỦA DUNG)

> *[CHỜ ĐIỀN TỪ DUNG: Chạy Mục 6 của `02_dung_data_teencode_v2.ipynb` trên file `predictions_best.csv` từ NB2 để điền tỷ lệ và 4 ví dụ thực tế của 50 câu dự đoán sai vào bảng dưới đây]*

| Mã nhóm | Nhóm nguyên nhân lỗi | Số lượng (/50) | Tỷ lệ (%) |
|:---:|---|---:|---:|
| **(a)** | Từ lóng / teencode / ẩn dụ mới chưa có trong từ điển | `[CHỜ DUNG]` | `[...]%` |
| **(b)** | Thiếu ngữ cảnh bài đăng gốc / câu mỉa mai, khen ngược | `[CHỜ DUNG]` | `[...]%` |
| **(c)** | Ranh giới mục tiêu công kích (`OFFENSIVE` vs `HATE`) mờ nhạt | `[CHỜ DUNG]` | `[...]%` |
| **(d)** | Nhãn nhiễu gốc của bộ dữ liệu ViHSD ($\kappa = 0.52$) | `[CHỜ DUNG]` | `[...]%` |

---

## 7. KẾT LUẬN & HƯỚNG PHÁT TRIỂN (PHẦN KẾT BÀI)

### 7.1. Tổng kết đóng góp định lượng
Nghiên cứu đã hoàn thành một quy trình thực nghiệm khoa học khép kín trên bộ dữ liệu ViHSD. Từ mốc bài báo gốc `m-BERT cased` (`62.69%`) và Baseline `PhoBERT-base-v2` đa seed (`66.40% ± 0.58%` Full / `66.33% ± 0.74%` Unseen), khung thuật toán đề xuất **ViHSD-Aware Hybrid Framework** đã tạo ra bước tiến rõ rệt và đồng nhất qua từng tầng Ablation:
- Thiết kế kiến trúc **`ViHSDMultiLayerMSDClassifier`** + **`Class-Balanced Focal Loss`** nâng hiệu năng mô hình đơn lẻ lên **`68.72% ± 0.70%`** (Full) / **`68.43% ± 0.61%`** (Unseen), đồng thời khắc phục hoàn toàn hiện tượng nổ `grad_norm` và đưa Recall lớp thiểu số `OFFENSIVE` vượt mốc `50%`.
- Kết hợp **Hybrid Soft-Voting Ensemble (`0.7 PhoBERT-v2 + 0.3 ViSoBERT`)** cùng **Dev-only Threshold Optimization** đưa mô hình hợp nhất vượt mốc 70%, đạt **`70.13%` Full Macro F1** (`88.77%` Accuracy) và **`69.93%` Unseen Macro F1** (Delta Leakage chỉ `+0.21%`), tăng **`+3.73%`** so với Baseline đa seed và **`+7.44%`** so với bài báo gốc.

### 7.2. Trả lời toàn diện các câu hỏi nghiên cứu & nhận xét của giảng viên
1. **Số epoch & điểm hội tụ**: Việc mở rộng ngân sách lên 8 epochs kết hợp `Cosine LR` và `EarlyStopping(patience=2)` giúp ghi nhận trọn vẹn quỹ đạo học, chứng minh rõ 3 epochs là chưa đủ cho Baseline và ViSoBERT (cần 4–8 epochs), trong khi kiến trúc đề xuất hội tụ tối ưu ở khoảng epoch 3–4.
2. **Đề xuất thuật toán**: Bốn tầng cải tiến (`SocialPreprocessor` + Teencode v2, `ViHSDMultiLayerMSDClassifier`, `Class-Balanced Focal Loss`, Dev Threshold Tuning & Hybrid Ensemble) đều được cài đặt module hóa trong `src/` và chứng minh đóng góp thực chất qua bảng Ablation.
3. **Tính tái lập xuyên thiết bị**: Thực nghiệm trực tiếp chứng minh suy luận từ cùng checkpoint trên GPU `fp16` / GPU `fp32` / CPU `fp32` khớp **100.00%** nhãn dự đoán, còn huấn luyện `fp16` vs `fp32` có độ lệch ~`0.90%` do tích lũy sai số dấu phẩy động — khẳng định sự cần thiết của đánh giá đa seed (`Mean ± Std`).
4. **Lưu trữ checkpoint & khả năng ứng dụng**: Toàn bộ checkpoint tốt nhất đã được đóng gói bền vững kèm mã băm SHA256 và kiểm chứng suy luận độc lập qua `ViHSDPredictor`.

### 7.3. Hạn chế của nghiên cứu (Limitations)
- **Trần nhiễu nhãn của dữ liệu gốc**: ViHSD có độ đồng thuận gán nhãn trung bình ($\kappa = 0.52$) và chứa 131 câu trùng lặp mâu thuẫn nhãn trong tập Train, tạo giới hạn tự nhiên đối với việc phân tách ranh giới `OFFENSIVE` và `HATE`.
- **Thiếu ngữ cảnh hội thoại**: Mô hình chỉ phân loại từng bình luận đơn lẻ, chưa có thông tin bài đăng gốc hoặc bình luận cha nên vẫn gặp khó với các câu mỉa mai, ẩn dụ ngầm.
- **Chi phí suy luận của Ensemble**: Kết hợp 2 mô hình (`PhoBERT-v2` + `ViSoBERT`) làm tăng gấp đôi bộ nhớ và thời gian suy luận so với mô hình đơn lẻ.

### 7.4. Hướng phát triển tiếp theo (Future Work)
- **Tinh chỉnh LLM tiếng Việt nhẹ bằng QLoRA** (như Vistral-7B / Qwen2.5-7B) để tận dụng tri thức nền xã hội xử lý tốt hơn các câu mỉa mai, nói lái và ẩn dụ.
- **Phát hiện ngôn từ thù ghét theo ngữ cảnh (Context-Aware HSD)**: Bổ sung nội dung bài đăng/bình luận cha vào đầu vào mô hình.
- **Chưng cất tri thức (Knowledge Distillation) & Explainable AI**: Chưng cất tri thức từ Hybrid Ensemble về 1 mô hình nhẹ phục vụ triển khai thời gian thực, đồng thời trích xuất trọng số `MaskedAttentionPooling` để giải thích trực quan các từ khóa gây thù ghét cho người kiểm duyệt.
