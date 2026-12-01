# Báo Cáo Chi Tiết Phần Tiền Xử Lý, Kiểm Toán Dữ Liệu & Phân Tích Lỗi (ViHSD)

**Thành viên phụ trách:** Dung  
**Notebook thực nghiệm:** [`notebooks/02_dung_data_teencode_v2.ipynb`](../notebooks/02_dung_data_teencode_v2.ipynb)  
**Module nguồn sử dụng:** [`src/preprocessing.py`](../src/preprocessing.py), [`data/teencode_v2_vihsd.csv`](../data/teencode_v2_vihsd.csv), [`src/evaluation.py`](../src/evaluation.py), [`src/reproducibility.py`](../src/reproducibility.py), [`src/checkpoint_utils.py`](../src/checkpoint_utils.py)

---

## 1. Dữ liệu & Kiểm toán Chất lượng Tập Train (`vihsd_pinned.zip`)

### 1.1. Quy mô các tập dữ liệu chuẩn hóa
- **Train gốc:** `24,048` mẫu
- **Dev:** `2,672` mẫu (giữ nguyên chuẩn benchmark, không chỉnh sửa)
- **Full Test:** `6,680` mẫu (giữ nguyên chuẩn benchmark, không chỉnh sửa)
- **Unseen Test (chống rò rỉ dữ liệu):** `5,796` / `6,680` mẫu (`86.77%`) — gồm các câu sau chuẩn hóa NFC + khoảng trắng **không xuất hiện** trong Train hoặc Dev, được xác định qua `compute_unseen_mask`.

### 1.2. Kết quả kiểm toán tập Train (`audit_and_clean_train`)
Qua kiểm toán tự động trên `24,048` dòng tập Train gốc:
- Phát hiện **`2` dòng rỗng / chỉ chứa khoảng trắng**.
- Có **`22,557` câu duy nhất** (không rỗng).
- Phát hiện **`131` câu trùng lặp nhưng mâu thuẫn nhãn** (tổng cộng **`288` dòng** liên quan).

| Cấu hình dữ liệu Train | Chế độ `audit_and_clean_train` | Số dòng sau xử lý | Số dòng bị loại | Mô tả xử lý |
|---|---|---:|---:|---|
| **`E_DUNG_TC2`** | `drop_empty=False, resolve_conflicts='none'` | **24,048** | 0 | Giữ nguyên toàn bộ tập Train gốc (bao gồm 2 dòng rỗng và toàn bộ câu trùng lặp) |
| **`E_DUNG_TC2_DEDUP`** | `drop_empty=True, resolve_conflicts='majority'` | **22,440** | 1,608 | Xóa `2` dòng rỗng + gộp các câu trùng lặp theo nhãn đa số + loại `117` câu mâu thuẫn hòa phiếu |

### 1.3. 5 ví dụ tiêu biểu về câu trùng lặp mâu thuẫn nhãn trên Train

| Văn bản gốc (`free_text`) | Số lần xuất hiện | Phân bố nhãn (`CLEAN=0`, `OFFENSIVE=1`, `HATE=2`) | Xử lý trong `DEDUP (majority)` |
|---|---:|---|---|
| `#ERROR!` | 10 | `CLEAN: 8, OFFENSIVE: 1, HATE: 1` | Gộp 1 dòng nhãn `CLEAN` |
| `Vl` | 5 | `OFFENSIVE: 3, CLEAN: 2` | Gộp 1 dòng nhãn `OFFENSIVE` |
| `Già mà non` | 4 | `OFFENSIVE: 2, CLEAN: 2` | Loại bỏ (hòa phiếu) |
| `Ngáo thế` | 3 | `OFFENSIVE: 2, CLEAN: 1` | Gộp 1 dòng nhãn `OFFENSIVE` |
| `Dơ vlll nhưng t thích` | 3 | `CLEAN: 2, OFFENSIVE: 1` | Gộp 1 dòng nhãn `CLEAN` |

---

## 2. Pipeline Tiền Xử Lý Đề Xuất (`SocialPreprocessor` + Teencode v2)

Pipeline chuẩn hóa ngôn ngữ mạng xã hội trong `src/preprocessing.py` gồm 7 bước tuần tự:

1. **Chuẩn hóa Unicode NFC & HTML unescape:** Đồng nhất mã ký tự tiếng Việt và giải mã ký tự HTML.
2. **Chuẩn hóa thẻ ẩn danh & liên kết:** `<person>`, `@user` → `USER`; `<loc>` → `LOCATION`; URL → `URL`; loại bỏ thẻ HTML thừa.
3. **Loại bỏ ký tự điều khiển (`Cc`):** Giữ nguyên emoji, từ phủ định và từ ngữ thô tục (không xóa dấu hiệu cảm xúc/công kích).
4. **Rút gọn ký tự kéo dài (`normalize_elongation`):** Chuẩn hóa các ký tự lặp ≥ 3 lần hoặc nguyên âm có dấu kéo dài (ví dụ: `gìiiiiii` → `gì`, `nguuuu` → `ngu`, `quáááá` → `quá`, `!!!!!` → `!!`).
5. **Mở rộng từ điển Teencode v2 (`data/teencode_v2_vihsd.csv` — 431 mục):**
   - Khắc phục lỗi của từ điển cũ (sửa các mục ánh xạ sai như `lz`, `vcl`; loại bỏ các ký tự đơn dễ đụng độ ngữ nghĩa).
   - Bổ sung nhóm từ lóng, viết tắt mang sắc thái công kích/thô tục phổ biến trên mạng xã hội (`dell`, `cc`, `vl`, `dm`, `đm`, `cl`, `dmm`...).
   - Áp dụng cơ chế **Longest-Match-First** kết hợp ranh giới từ tiếng Việt (`(?<![...])(...)(?![...])`) để tránh thay thế nhầm bên trong từ hợp lệ.
6. **Chuẩn hóa khoảng trắng.**
7. **Tách từ tiếng Việt (`PyVi`):** Chạy `ViTokenizer.tokenize` cho `vinai/phobert-base-v2` (tắt `use_pyvi=False` khi dùng với mô hình subword thô như ViSoBERT).

---

## 3. Thực Nghiệm Ablation Tiền Xử Lý & Khử Trùng Lặp

### 3.1. Thiết lập thực nghiệm có kiểm soát
- **Backbone:** `vinai/phobert-base-v2` (`max_length=128`)
- **Siêu tham số cố định:** `epochs=8`, `lr=1.5e-5`, `warmup_ratio=0.1`, `lr_scheduler_type='cosine'`, `EarlyStoppingCallback(patience=2)`, `loss_type='ce'`
- **Độ lặp lại:** Mỗi cấu hình chạy **3 seeds `[42, 43, 44]`** với `enforce_reproducibility(seed, strict_deterministic=True)`.

### 3.2. Bảng kết quả đối chứng (`E_DUNG_TC2` vs `E_DUNG_TC2_DEDUP`)

> **Lưu ý:** Điền các số liệu từ **Mục 5** của [`02_dung_data_teencode_v2.ipynb`](../notebooks/02_dung_data_teencode_v2.ipynb) (hoặc chạy `python src/build_ablation_report.py` sau khi gom JSON vào `reports/runs/`).

| Exp ID | Cấu hình Train | Seeds | Best Ep | Dev Macro F1 | Dev Acc | Full Test Macro F1 | Full Test Acc | Unseen Test Macro F1 | Unseen Test Acc | F1 OFFENSIVE | F1 HATE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`E_DUNG_TC2`** | Train gốc (`24,048` dòng) | 42, 43, 44 | `[...]` | `[...]%` | `[...]%` | `[...]% ± [...]%` | `[...]% ± [...]%` | `[...]% ± [...]%` | `[...]% ± [...]%` | `[...]%` | `[...]%` |
| **`E_DUNG_TC2_DEDUP`** | Xóa rỗng + Khử trùng lặp majority (`22,440` dòng) | 42, 43, 44 | `[...]` | `[...]%` | `[...]%` | `[...]% ± [...]%` | `[...]% ± [...]%` | `[...]% ± [...]%` | `[...]% ± [...]%` | `[...]%` | `[...]%` |

- **Biểu đồ Learning Curves:** `reports/dung_learning_curves.png` (Train Loss, Validation Loss, Dev Macro F1, Dev Accuracy theo Epoch).
- **Gói bàn giao Sync 1 cho Lam:** `reports/dung_results_for_lam.zip` + checkpoint `.zip` tốt nhất.

### 3.3. Tiểu mục Kết luận phần Tiền xử lý
- **Chuẩn hóa mạng xã hội + Teencode v2 (`431` mục):** Giúp bảo toàn dấu hiệu từ lóng/thô tục bị biến dạng (kéo dài ký tự, viết tắt), đồng thời tránh nhiễu thay thế sai từ điển cũ nhờ cơ chế Longest-Match-First và ranh giới từ tiếng Việt.
- **Tác động của khử trùng lặp Train (`DEDUP majority` vs giữ nguyên Train gốc):** `[Hoàn thiện 1–2 câu nhận xét so sánh trực tiếp Unseen Test Macro F1 & Full Test Macro F1 giữa E_DUNG_TC2 và E_DUNG_TC2_DEDUP sau khi có bảng số liệu Mục 5, từ đó chốt phương án đưa vào mô hình hợp nhất ở Sync 1]`.

---

## 4. Phân Tích Lỗi (Error Analysis — Sau khi nhận `predictions_best.csv` từ Lam)

> **Quy trình thực hiện (Mục 6 trong notebook):** Nạp `predictions_best.csv` → vẽ Confusion Matrix (`reports/error_confusion_matrix.png`) → trích phân tầng **50 câu dự đoán sai tiêu biểu** ra `reports/error_analysis_50_samples.csv` và phân loại theo **4 nhóm nguyên nhân**:

| Mã nhóm | Nhóm nguyên nhân | Mô tả đặc trưng | Số lượng (/50) | Tỷ lệ (%) |
|---|---|---|---:|---:|
| **(a)** | Từ lóng / teencode / ẩn dụ mới | Biến thể teencode chưa có trong từ điển, tiếng lóng mới, nói lái, từ viết tắt vùng miền | `[...]` | `[...]%` |
| **(b)** | Thiếu ngữ cảnh hội thoại / mỉa mai | Câu ngắn, châm biếm, khen ngược hoặc cần ngữ cảnh bài đăng gốc để hiểu ý công kích | `[...]` | `[...]%` |
| **(c)** | Ranh giới mục tiêu công kích (`OFFENSIVE` vs `HATE`) | Có từ ngữ thô tục/xúc phạm nhưng ranh giới giữa chửi bâng quơ (`OFFENSIVE`) và nhắm vào cá nhân/nhóm (`HATE`) không rõ ràng | `[...]` | `[...]%` |
| **(d)** | Nhãn nhiễu gốc của bộ dữ liệu ViHSD | Độ đồng thuận gán nhãn gốc hạn chế (`kappa = 0.52`), nhãn vàng mâu thuẫn hoặc mơ hồ | `[...]` | `[...]%` |

### Ví dụ minh họa 4 nhóm lỗi tiêu biểu
*(Trích từ `reports/error_analysis_50_samples.csv` sau khi chạy Mục 6)*:
- **Nhóm (a) — Từ lóng/ẩn dụ mới:** `"[Điền ví dụ thực tế]"` (True: `[...]` → Pred: `[...]`)
- **Nhóm (b) — Thiếu ngữ cảnh/mỉa mai:** `"[Điền ví dụ thực tế]"` (True: `[...]` → Pred: `[...]`)
- **Nhóm (c) — Ranh giới `OFFENSIVE` vs `HATE`:** `"[Điền ví dụ thực tế]"` (True: `[...]` → Pred: `[...]`)
- **Nhóm (d) — Nhãn nhiễu gốc ViHSD:** `"[Điền ví dụ thực tế]"` (True: `[...]` → Pred: `[...]`)
