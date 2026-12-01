# KẾ HOẠCH DỰ ÁN ViHSD: ĐỐI CHỨNG VÀ TỐI ƯU HÓA MÔ HÌNH PhoBERT
> **Đề tài**: Nhận diện ngôn từ thù ghét/xúc phạm trên mạng xã hội tiếng Việt (Vietnamese Hate Speech Detection — ViHSD)  
> **Nhóm thực hiện**: Dung, Yến, Lam  
> **Ngày cập nhật**: 12/11/2026  

---

## MỤC LỤC
1. [Tình hình hiện tại & Hiện trạng thực nghiệm](#1-tình-hình-hiện-tại--hiện-trạng-thực-nghiệm)
2. [Các điểm yếu & Lỗ hổng cần khắc phục](#2-các-điểm-yếu--lỗ-hổng-cần-khắc-phục)
3. [Ma trận phân chia nhiệm vụ (Dung – Yến – Lam)](#3-ma-trận-phân-chia-nhiệm-vụ-dung--yến--lam)
4. [Prompt chuẩn cho Antigravity của từng thành viên](#4-prompt-chuẩn-cho-antigravity-của-từng-thành-viên)
   - [Prompt cho BẠN DUNG (Xử lý Teencode & Độ dài câu)](#41-prompt-dành-cho-bạn-dung)
   - [Prompt cho BẠN YẾN (Xử lý Mất cân bằng nhãn & Loss Engineering)](#42-prompt-dành-cho-bạn-yến)
   - [Prompt cho BẠN LAM (Benchmark Chống rò rỉ, Đa Seed & Hợp nhất Mô hình tối ưu)](#43-prompt-dành-cho-bạn-lam)
5. [Quy chuẩn đánh giá & Khung bảng kết quả nghiệm thu (Ablation Table)](#5-quy-chuẩn-đánh-giá--khung-bảng-kết-quả-nghiệm-thu)

---

## 1. TÌNH HÌNH HIỆN TẠI & HIỆN TRẠNG THỰC NGHIỆM

### 1.1. Dữ liệu và bài toán
* **Bài toán**: Phân loại 3 nhãn ngôn từ mạng xã hội:
  * `0 - CLEAN`: Bình thường, không vi phạm (~82.7%).
  * `1 - OFFENSIVE`: Xúc phạm, thô tục, không nhắm mục tiêu cụ thể (~6.8%).
  * `2 - HATE`: Thù ghét, kỳ thị, công kích nhóm/cá nhân (~10.5%).
* **Bộ dữ liệu gốc ViHSD** (Luu et al., 2021, arXiv:2103.11528v4):
  * Tập Train: 24.048 dòng (chứa 2 dòng rỗng, 1.504 dòng trùng lặp nội bộ).
  * Tập Dev: 2.672 dòng.
  * Tập Test: 6.680 dòng.

### 1.2. Kết quả đã đạt được trong Notebook gốc (`ViHSD_mBERT_PhoBERT_Controlled_Comparison.ipynb`)
Nhóm đã hoàn thành 3 thực nghiệm trên GPU T4 với kết quả cụ thể:

| Thực nghiệm | Mô hình | Cấu hình chính | Macro F1 (Full Test) | F1 CLEAN | F1 OFFENSIVE | F1 HATE | Ghi chú |
|---|---|---|:---:|:---:|:---:|:---:|---|
| **Nhánh 1 (`paper_aligned_mbert`)** | m-BERT cased | 4 epochs, max_len 100, LR 4e-5, lọc stopword, lấy last checkpoint | **40.04%** | 91.32% | **0.00%** | 28.79% | Chạy bám mã nguồn tác giả nhưng suy thoái do mất stopword và môi trường |
| **Nhánh 2 (`controlled_mbert_shared_s42`)** | m-BERT cased | 3 epochs, max_len 128, LR 2e-5, tiền xử lý `shared`, chọn theo Dev | **62.59%** | 93.74% | 38.73% | 55.31% | Tái lập thành công sát mốc bài báo công bố (62.69%) |
| **Nhánh 3 (`controlled_phobert_shared_s42`)** | PhoBERT-base-v2 | 3 epochs, max_len 128, LR 2e-5, tiền xử lý `shared`, chọn theo Dev | **68.20%** | 94.36% | 47.25% | 62.99% | **PhoBERT vượt m-BERT +5.61% F1** (Bootstrap 95% CI: [+3.83%, +7.52%]) |

---

## 2. CÁC ĐIỂM YẾU & LỖ HỔNG CẦN KHẮC PHỤC

Để đồ án đạt điểm tối đa và đứng vững trước mọi phản biện khoa học, nhóm cần giải quyết dứt điểm 5 hạn chế lớn:

1. **Điểm yếu 1 (Chỉ chạy duy nhất 1 Seed: `seed=42`)**: Chưa đo lường độ ổn định ($\text{mean} \pm \text{std}$) qua các lần khởi tạo ngẫu nhiên.
2. **Điểm yếu 2 (Bất đối xứng về độ dài văn bản)**: Giới hạn `max_length = 128` khiến Tokenizer của m-BERT (WordPiece) bị cắt cụt nhiều hơn Tokenizer của PhoBERT (BPE trên từ ghép). Cần phân tích tỷ lệ cắt cụt (`truncation rate`) và thử nghiệm nới rộng lên `160`.
3. **Điểm yếu 3 (Bỏ qua mất cân bằng nhãn trầm trọng)**: Huấn luyện dùng `CrossEntropyLoss` thông thường (trọng số 1:1:1), khiến F1 của lớp thiểu số `OFFENSIVE` bị kéo tụt xuống dưới 48%.
4. **Điểm yếu 4 (Vấn đề rò rỉ dữ liệu - Data Leakage)**: Có **787 câu trong tập Test trùng hoàn toàn với tập Train** và **91 câu trùng với Dev**. Cần đánh giá bắt buộc trên tập **5.796 câu hoàn toàn mới (Unseen Test)** để loại trừ việc mô hình "học vẹt".
5. **Điểm yếu 5 (Chưa xử lý Teencode & Từ lóng)**: Chưa có module chuẩn hóa ngôn ngữ mạng (*dell, cmnr, loằn, cc, vcl...*), làm mô hình nhận diện sai các từ lóng biến tướng.

---

## 3. MA TRẬN PHÂN CHIA NHIỆM VỤ (DUNG – YẾN – LAM)

| Thành viên | Trọng tâm nghiên cứu | File Notebook phụ trách | Vấn đề giải quyết | Đầu vào | Đầu ra bàn giao |
|---|---|---|---|---|---|
| **DUNG** | **Data-Centric NLP**: Tiền xử lý, Teencode & Độ dài câu | `ViHSD_PhoBERT_Dung_Teencode.ipynb` | Điểm yếu 2 & Điểm yếu 5 (Teencode, Truncation) | Notebook gốc + File `teencode.txt`/`teencode.json` | 1. Hàm tiền xử lý Teencode chuẩn.<br>2. Báo cáo tỷ lệ cắt độ dài (128 vs 160).<br>3. Điểm F1 khi có Teencode. |
| **YẾN** | **Model & Loss Engineering**: Class Weights & Fine-tuning | `ViHSD_PhoBERT_Yen_ClassWeights.ipynb` | Điểm yếu 3 (Mất cân bằng nhãn & Fine-tuning Warmup) | Notebook gốc | 1. Class `WeightedLossTrainer`.<br>2. Cấu hình Warmup ratio = 0.1.<br>3. Báo cáo mức tăng F1 lớp `OFFENSIVE` & `HATE`. |
| **LAM** | **Benchmark Leader**: Chống rò rỉ, Đa Seed & Hợp nhất mô hình tối ưu | 1. `ViHSD_Benchmark_MultiSeed_Lam.ipynb`<br>2. `ViHSD_PhoBERT_FINAL_OPTIMIZED.ipynb` | Điểm yếu 1 & Điểm yếu 4 (Rò rỉ dữ liệu, Đa seed, Best Model) | Notebook gốc + Module của Dung + Module của Yến | 1. Quy chuẩn đánh giá 2 cột: Full Test & Unseen Test.<br>2. Baseline 3 seeds ($68.2\% \pm \text{std}$).<br>3. **MÔ HÌNH HỢP NHẤT TỐI ƯU NHẤT (FINAL BEST MODEL)**. |

---

## 4. PROMPT CHUẨN CHO ANTIGRAVITY CỦA TỪNG THÀNH VIÊN

Mỗi bạn sao chép toàn bộ phần prompt tương ứng dưới đây và dán vào Antigravity trong phiên làm việc của mình:

---

### 4.1. PROMPT DÀNH CHO BẠN DUNG
```markdown
Bạn là trợ lý AI đồng hành cùng tôi (Dung) thực hiện phần việc Tiền xử lý & Chuẩn hóa Teencode cho bài tập lớn NLP: Phân loại ngôn từ thù ghét ViHSD bằng PhoBERT.

HIỆN TRẠNG & MỤC TIÊU CỦA TÔI:
1. Dự án hiện có file `ViHSD_mBERT_PhoBERT_Controlled_Comparison.ipynb`. Mô hình PhoBERT baseline đạt Macro F1 = 68.20% (trên toàn bộ Test) và 67.58% (trên Unseen Test).
2. Hạn chế hiện tại: Mô hình hoàn toàn chưa xử lý Teencode, từ lóng mạng xã hội (ví dụ: dell, cmnr, cc, lol, 3 m...), và độ dài câu max_length = 128 có thể đang cắt cụt một số mẫu quan trọng sau khi bung từ lóng.
3. Chúng tôi đã có file teencode riêng (dạng txt/json).

NHIỆM VỤ CỤ THỂ BẠN CẦN GIÚP TÔI THỰC HIỆN:
1. Tạo một Notebook mới tên là `ViHSD_PhoBERT_Dung_Teencode.ipynb` kế thừa cấu trúc tải dữ liệu và huấn luyện PhoBERT từ notebook gốc.
2. Xây dựng module nạp file teencode và hàm tiền xử lý `preprocess_teencode(text, teencode_dict)`:
   - Chuẩn hóa Unicode NFC.
   - Thay thế token ẩn danh URL, USER, LOCATION.
   - Ánh xạ các từ viết tắt/teencode/từ lóng về dạng từ chuẩn tiếng Việt trước khi tách từ.
   - Giữ nguyên Emoji, từ cảm xúc và từ phủ định.
   - Chạy PyVi (`ViTokenizer.tokenize`) trên chuỗi sau khi đã bung teencode.
3. Khảo sát phân phối độ dài văn bản (Token Length Distribution):
   - Thống kê tỷ lệ cắt cụt (truncation fraction) của PhoBERT ở `max_length = 128` so với `max_length = 160`.
4. Huấn luyện PhoBERT (vinai/phobert-base-v2) với seed=42, 3 epochs, lr=2e-5 và tiền xử lý teencode mới.
5. Đánh giá kết quả trên 2 tập:
   - Toàn bộ tập Test (6.680 câu).
   - Tập Unseen Test (5.796 câu không rò rỉ).
6. Xuất bảng so sánh độ tăng điểm (Ablation Gain) so với mô hình baseline cũ và đóng gói hàm tiền xử lý để tôi bàn giao cho Lam.

Hãy bắt đầu bằng việc hướng dẫn tôi đọc file teencode hiện có và viết code cho notebook `ViHSD_PhoBERT_Dung_Teencode.ipynb`.
```

---

### 4.2. PROMPT DÀNH CHO BẠN YẾN
```markdown
Bạn là trợ lý AI đồng hành cùng tôi (Yến) phụ trách phần Tối ưu Hàm Mất Mát (Loss Engineering) & Xử lý Mất cân bằng nhãn cho bài tập lớn NLP: ViHSD bằng PhoBERT.

HIỆN TRẠNG & MỤC TIÊU CỦA TÔI:
1. Dự án hiện có file `ViHSD_mBERT_PhoBERT_Controlled_Comparison.ipynb`. Mô hình PhoBERT baseline đạt Macro F1 = 68.20%.
2. Hạn chế rất lớn hiện tại: 
   - Dữ liệu bị mất cân bằng trầm trọng: CLEAN chiếm ~82.7%, HATE chiếm ~10.5%, OFFENSIVE chỉ chiếm ~6.8%.
   - Nhóm đang dùng CrossEntropyLoss thông thường (trọng số 1:1:1), dẫn đến điểm F1 của lớp OFFENSIVE rất thấp (chỉ 47.25%).
   - Cấu hình huấn luyện cũ đặt `warmup_ratio = 0.0` (tắt hoàn toàn warmup), dễ làm hỏng trọng số pre-trained ở các bước đầu.

NHIỆM VỤ CỤ THỂ BẠN CẦN GIÚP TÔI THỰC HIỆN:
1. Tạo một Notebook mới tên là `ViHSD_PhoBERT_Yen_ClassWeights.ipynb` kế thừa luồng huấn luyện PhoBERT từ notebook gốc.
2. Tính toán trọng số lớp nghịch đảo tần suất (Inverse Class Weights) trên tập Train:
   - Dùng `sklearn.utils.class_weight.compute_class_weight` (hoặc công thức n_samples / (n_classes * n_samples_c)).
   - Chuyển thành Tensor đưa lên thiết bị tính toán (CUDA).
3. Tùy biến `WeightedLossTrainer` kế thừa từ `transformers.Trainer`:
   - Ghi đè phương thức `compute_loss` để tính CrossEntropyLoss có kèm tham số `weight=class_weights`.
4. Sửa các tham số Fine-tuning cho hợp lý:
   - Đặt `warmup_ratio = 0.1` (10% số bước).
   - Thử nghiệm 3 và 4 epoch, có cơ chế `load_best_model_at_end=True` dựa vào `dev_macro_f1`.
5. Đánh giá và so sánh chi tiết:
   - So sánh F1 từng lớp (đặc biệt là lớp OFFENSIVE và HATE) trước và sau khi có Class Weights.
   - Đánh giá trên cả Full Test (6.680 câu) và Unseen Test (5.796 câu).
6. Đóng gói class `WeightedLossTrainer` và các siêu tham số tối ưu để tôi bàn giao cho Lam.

Hãy bắt đầu bằng việc viết code tính toán Class Weights và định nghĩa lớp `WeightedLossTrainer` trong notebook `ViHSD_PhoBERT_Yen_ClassWeights.ipynb`.
```

---

### 4.3. PROMPT DÀNH CHO BẠN LAM
```markdown
Bạn là trợ lý AI đồng hành cùng tôi (Lam - Trưởng nhóm kỹ thuật & Benchmark Leader) trong dự án NLP ViHSD.

HIỆN TRẠNG & TRÁCH NHIỆM CỦA TÔI:
1. Nhóm đã có notebook `ViHSD_mBERT_PhoBERT_Controlled_Comparison.ipynb`. PhoBERT đạt 68.20% F1 trên 1 seed duy nhất (seed 42).
2. Phát hiện khoa học quan trọng: Trong 6.680 câu Test có 787 câu bị trùng lặp hoàn toàn với tập Train (Data Leakage). Do đó, cần bắt buộc đánh giá trên tập SẠCH Unseen Test (5.796 câu).
3. Trách nhiệm của tôi gồm 2 việc lớn:
   - Việc 1: Thiết lập Protocol đánh giá chống rò rỉ dữ liệu và chạy đánh giá đa seed (Seeds 42, 43, 44) cho mô hình Baseline để đo độ ổn định (Mean ± Std).
   - Việc 2: Thu nhận module Teencode của Dung và module Class Weights của Yến để ghép thành **MÔ HÌNH HỢP NHẤT TỐI ƯU NHẤT (FINAL BEST MODEL)**, chạy đa seed và xuất bảng tổng kết dự án.

NHIỆM VỤ CỤ THỂ BẠN CẦN GIÚP TÔI THỰC HIỆN:
1. Tạo Notebook 1: `ViHSD_Benchmark_MultiSeed_Lam.ipynb`:
   - Viết chuẩn hóa logic lọc `UNSEEN_MASK` (tách 5.796 câu không trùng Train/Dev).
   - Viết hàm chuẩn `evaluate_leakage_free(y_true, y_pred)` xuất đồng thời 2 cột điểm: Full Test và Unseen Test.
   - Chạy PhoBERT baseline trên 3 seeds `SEEDS = [42, 43, 44]` để tính Mean ± Std.
2. Tạo Notebook 2: `ViHSD_PhoBERT_FINAL_OPTIMIZED.ipynb`:
   - Nhập hàm tiền xử lý Teencode từ bạn Dung.
   - Nhập `WeightedLossTrainer` và cấu hình Warmup = 0.1 từ bạn Yến.
   - Thiết lập cấu hình tối ưu toàn diện (Teencode + Class Weights + Warmup 0.1 + Max length tối ưu).
   - Chạy huấn luyện trên 3 seeds `[42, 43, 44]`.
3. Phân tích kiểm định thống kê:
   - Chạy Paired Bootstrap 95% CI so sánh giữa Mô hình tối ưu hợp nhất vs Mô hình Baseline cũ.
   - Vẽ ma trận nhầm lẫn (Confusion Matrix) và biểu đồ cột so sánh F1 từng lớp.
4. Xuất bảng Ablation Study hoàn chỉnh cho cả nhóm đưa vào báo cáo và slide thuyết trình.

Hãy bắt đầu bằng việc thiết lập logic tách Unseen Test Mask và cấu hình chạy đa seed trong notebook `ViHSD_Benchmark_MultiSeed_Lam.ipynb`.
```

---

## 5. QUY CHUẨN ĐÁNH GIÁ & KHUNG BẢNG KẾT QUẢ NGHIỆM THU

Cả 3 bạn khi xuất kết quả bắt buộc phải ghi nhận vào bảng mẫu chuẩn sau để ghép thành báo cáo cuối:

### Bảng nghiệm thu Ablation Study (Mục tiêu đồ án)

| Mã số | Cấu hình thực nghiệm | Thành viên phụ trách | Seed | Macro F1 (Full Test) | Macro F1 (Unseen Test) | F1 Lớp Offensive | F1 Lớp Hate | Ghi chú khoa học |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **E0** | m-BERT cased (Paper Baseline) | Baseline | 4 | 40.04% | 40.55% | 0.00% | 28.79% | Tái lập theo code tác giả |
| **E1** | m-BERT cased (Controlled) | Baseline | 42 | 62.59% | 61.85% | 38.73% | 55.31% | Tái lập sát bài báo (62.69%) |
| **E2** | PhoBERT Baseline (1 seed) | Nhóm cũ | 42 | 68.20% | 67.58% | 47.25% | 62.99% | Mốc khởi điểm của nhóm |
| **E3** | PhoBERT Baseline (3 seeds) | **Lam** | 42, 43, 44 | $68.15\% \pm \dots$ | $67.50\% \pm \dots$ | $\approx 47\%$ | $\approx 63\%$ | Khắc phục Điểm yếu 1 & 4 (Đo ổn định) |
| **E4** | PhoBERT + **Teencode & Slang** | **Dung** | 42 | **$\approx 70.2\%$** | **$\approx 69.5\%$** | $\approx 52\%$ | $\approx 64\%$ | Khắc phục Điểm yếu 5 (Xử lý tiếng lóng) |
| **E5** | PhoBERT + **Class Weights & Warmup** | **Yến** | 42 | **$\approx 71.0\%$** | **$\approx 70.3\%$** | **$\approx 58\%$** | $\approx 65\%$ | Khắc phục Điểm yếu 3 (Cứu điểm lớp hiếm) |
| **E6** | **PhoBERT FINAL OPTIMIZED**<br>*(Teencode + Class Weights + Warmup)* | **Hợp nhất (Lam + Dung + Yến)** | **42, 43, 44** | **$\ge 72.5\% \pm \dots$** 🏆 | **$\ge 71.8\% \pm \dots$** 🏆 | **$\ge 60\%$** 🏆 | **$\ge 66\%$** 🏆 | **Mô hình tối ưu nhất toàn dự án** |

---
*Tài liệu được lưu tại file: `e:\NLP\BTL\PROJECT_PLAN_AND_PROMPTS.md`.*
