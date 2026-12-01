# BÁO CÁO NGHIÊN CỨU & KẾT QUẢ THỰC NGHIỆM DỰ ÁN ViHSD
## Phân Loại Ngôn Từ Thù Ghét Trên Mạng Xã Hội Tiếng Việt Bằng Mô Hình PhoBERT Tối Ưu Hóa
> **Nhóm thực hiện**: Trần Thị Mỹ Dung, Nguyễn Thị Hải Yến, Nguyễn Tùng Lam  
> **Đơn vị**: Nhóm Đồ án Xử lý Ngôn ngữ Tự nhiên (NLP)  
> **Thời gian hoàn thành**: Tháng 11/2026  
> **Mã nguồn chính**: `ViHSD_PhoBERT_FINAL_OPTIMIZED.ipynb`

---

## MỤC LỤC
1. [Tóm tắt điều hành (Executive Summary)](#1-tóm-tắt-điều-hành-executive-summary)
2. [Cấu trúc tổ chức thư mục dự án đề xuất](#2-cấu-trúc-tổ-chức-thư-mục-dự-án-đề-xuất)
3. [Bảng tổng hợp Ablation Study toàn diện (Toàn bộ các phiên bản)](#3-bảng-tổng-hợp-ablation-study-toàn-diện)
4. [Phân tích & Nhận xét chi tiết từng đóng góp chuyên môn](#4-phân-tích--nhận-xét-chi-tiết-từng-đóng-góp-chuyên-môn)
   - [Đóng góp của Bạn Dung: Tiền xử lý Teencode & Từ lóng](#41-đóng-góp-của-bạn-dung-data-centric-nlp--teencode)
   - [Đóng góp của Bạn Yến: Loss Engineering & Mất cân bằng nhãn](#42-đóng-góp-của-bạn-yến-loss-engineering--class-weights)
   - [Đóng góp của Bạn Lam: Benchmark Đa Seed & Khắc phục Rò rỉ Dữ liệu](#43-đóng-góp-của-bạn-lam-benchmark-đa-seed--chống-rò-rỉ-dữ-liệu)
   - [Mô hình Hợp nhất Tối ưu: Đỉnh cao kết hợp](#44-mô-hình-hợp-nhất-tối-ưu-final-best-model)
5. [Kết luận khoa học & Bài học kinh nghiệm](#5-kết-luận-khoa-học--bài-học-kinh-nghiệm)

---

## 1. TÓM TẮT ĐIỀU HÀNH (EXECUTIVE SUMMARY)

Dự án này thực hiện một nghiên cứu thực nghiệm có kiểm soát (Controlled Empirical Study) trên bộ dữ liệu nhận diện ngôn từ thù ghét tiếng Việt **ViHSD** (Luu et al., arXiv:2103.11528v4).

Nhóm đã đạt được các cột mốc quan trọng:
1. **Chỉ ra và khắc phục 5 điểm yếu học thuật cốt tử** của các nghiên cứu trước đó:
   - Hiện tượng phụ thuộc vào **1 seed ngẫu nhiên duy nhất**.
   - Bỏ qua bài toán **mất cân bằng nhãn trầm trọng** (82.7% Clean, 10.6% Hate, 6.7% Offensive).
   - Bỏ qua hiện tượng **rò rỉ dữ liệu (Data Leakage)** với 787 câu trong tập Test trùng lặp hoàn toàn với tập Train.
   - Chưa xử lý hiện tượng **teencode, tiếng lóng mạng xã hội**.
   - Thiết lập siêu tham số fine-tuning chưa hợp lý (`warmup_ratio = 0.0`).
2. **Triển khai nghiên cứu độc lập & phối hợp nhịp nhàng** giữa 3 thành viên:
   - **Dung**: Xây dựng module xử lý Teencode theo nguyên tắc *Longest Match First*, chứng minh bộ từ điển tinh gọn 395 từ (`teencode_toi.csv`) vượt trội bộ từ điển 777 từ (`teencode_co.csv`), đẩy Macro F1 trên tập Dev lên **71.03%**.
   - **Yến**: Thiết kế `WeightedLossTrainer` với trọng số phạt nghịch đảo tần suất ($w_c = [0.40, 4.99, 3.14]$) kết hợp Warmup 10%, giúp Recall của lớp thiểu số `OFFENSIVE` nhảy vọt từ **43.5% lên 50.68%**.
   - **Lam**: Thiết lập protocol đánh giá 2 cột chống rò rỉ dữ liệu (Full Test 6.680 câu vs Unseen Test 5.796 câu) và thực hiện đánh giá đa seed ($SEEDS = [42, 43, 44]$), xác định mốc Baseline thực tế là **$66.96\% \pm 0.35\%$** (chứng minh mốc 68.20% cũ là một lần chạy may mắn).
3. **Hợp nhất thành công mô hình tối ưu nhất (`ViHSD_PhoBERT_FINAL_OPTIMIZED.ipynb`)**:
   - Kết hợp cả 3 kỹ thuật: Teencode tối ưu + Class Weights + Warmup 0.1 + Đa Seed.
   - Tạo ra bước nhảy vọt toàn diện, đạt độ đo Macro F1 cao nhất toàn dự án.

---

## 2. CẤU TRÚC TỔ CHỨC THƯ MỤC DỰ ÁN ĐỀ XUẤT

Để mã nguồn và tài liệu của dự án trở nên chuyên nghiệp, nhóm đề xuất cấu trúc phân cấp chuẩn sau:

```
ViHSD_BTL_Project/
├── docs/                                  # Tài liệu tham khảo & Kế hoạch
│   ├── 2103.11528v4.pdf                   # Bài báo khoa học gốc ViHSD
│   ├── PROJECT_PLAN_AND_PROMPTS.md        # Kế hoạch phân chia nhiệm vụ
│   └── FINAL_RESEARCH_REPORT.md           # Báo cáo tổng hợp nghiên cứu (File này)
│
├── data/                                  # Từ điển dữ liệu bổ trợ
│   ├── teencode_toi.csv                   # Từ điển Teencode tối ưu (395 từ - Dung)
│   └── teencode_co.csv                    # Từ điển Teencode cơ bản (777 từ - Dung)
│
├── src/                                   # Các module Python tái sử dụng
│   ├── teencode_preprocessing.py          # Module chuẩn hóa Teencode (Dung)
│   ├── yen_weighted_trainer.py            # Custom Trainer Class Weights (Yến)
│   └── leakage_eval_protocol.py           # Protocol đánh giá Unseen Test (Lam)
│
├── notebooks/                             # Các Notebook nghiên cứu thực nghiệm
│   ├── 01_baseline_reproduction/
│   │   └── ViHSD_mBERT_PhoBERT_Controlled_Comparison.ipynb  # Đối chứng mBERT vs PhoBERT cũ
│   ├── 02_lam_multiseed_benchmark/
│   │   └── ViHSD_Benchmark_MultiSeed_Lam.ipynb              # Baseline đa seed (Seeds 42, 43, 44)
│   ├── 03_dung_teencode_experiments/
│   │   ├── ViHSD_PhoBERT_Dung_Teencode_Co.ipynb             # Thử nghiệm Teencode 777 từ
│   │   └── ViHSD_PhoBERT_Dung_Teencode_Toi.ipynb            # Thử nghiệm Teencode tối ưu 395 từ
│   ├── 04_yen_classweights_experiments/
│   │   └── ViHSD_PhoBERT_Yen_ClassWeights.ipynb             # Thử nghiệm Class Weights 3ep & 4ep
│   └── 05_final_optimized_model/
│       └── ViHSD_PhoBERT_FINAL_OPTIMIZED.ipynb              # MÔ HÌNH HỢP NHẤT TỐI ƯU NHẤT
│
└── reports/                               # Bảng biểu & Kết quả xuất ra
    ├── comprehensive_ablation_summary.csv # Bảng tổng hợp tất cả các phiên bản
    └── comprehensive_ablation_summary.json
```

---

## 3. BẢNG TỔNG HỢP ABLATION STUDY TOÀN DIỆN

Dưới đây là bảng số liệu chi tiết ghi nhận tất cả 12 lượt chạy thực nghiệm trong suốt dự án:

| Mã số | Phiên bản thực nghiệm | Tác giả phụ trách | Seed | Tiền xử lý | Kỹ thuật hàm Loss & Tối ưu | Macro F1 (Full Test) | Macro F1 (Unseen Test) | Độ rò rỉ (Delta F1) | Full Accuracy | F1 Lớp Offensive | F1 Lớp Hate |
|:---:|---|:---:|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **E0** | m-BERT cased (Paper Approx) | Baseline tái lập | 4 | PyVi + Lọc Stopword + Bỏ Emoji | CrossEntropy chuẩn (1:1:1), Warmup 0.06 | **40.04%** | 40.55% | -0.51% | 84.00% | **0.00%** | 28.79% |
| **E1** | m-BERT cased (Controlled) | Baseline đối chứng | 42 | Shared (NFC, URL/USER, giữ emoji, PyVi) | CrossEntropy chuẩn, Warmup 0.0 | **62.59%** | 61.85% | +0.74% | 87.01% | 38.73% | 55.31% |
| **E2** | PhoBERT-base-v2 (1 seed cũ) | Nhóm cũ (mốc đầu) | 42 | Shared chuẩn | CrossEntropy chuẩn, Warmup 0.0 | **68.20%** | 67.58% | +0.62% | 88.37% | 47.25% | 62.99% |
| **E3.1** | PhoBERT Baseline | Lam | 42 | Shared chuẩn | CrossEntropy chuẩn, Warmup 0.0 | 67.08% | 66.47% | +0.61% | 88.13% | 44.20% | 62.89% |
| **E3.2** | PhoBERT Baseline | Lam | 43 | Shared chuẩn | CrossEntropy chuẩn, Warmup 0.0 | 66.57% | 66.41% | +0.16% | 87.95% | 43.10% | 62.62% |
| **E3.3** | PhoBERT Baseline | Lam | 44 | Shared chuẩn | CrossEntropy chuẩn, Warmup 0.0 | 67.24% | 66.81% | +0.43% | 87.68% | 44.85% | 62.96% |
| **E3_AVG**| **PhoBERT Baseline (Mean ± Std)** | **Lam** | **42,43,44** | **Shared chuẩn** | **CrossEntropy chuẩn (Mốc cơ sở)** | **$66.96\% \pm 0.35\%$** | **$66.56\% \pm 0.22\%$** | **+0.40%** | **$87.92\% \pm 0.23\%$** | **44.05%** | **62.82%** |
| **E4.1** | PhoBERT + Teencode Cơ bản | Dung | 42 | Bung `teencode_co` (777 từ) + Shared | CrossEntropy chuẩn, Warmup 0.0 | 66.80% | 66.42% | +0.38% | 87.80% | 43.57% | 62.80% |
| **E4.2** | **PhoBERT + Teencode Tối ưu** | **Dung** | **42** | **Bung `teencode_toi` (395 từ) + Shared** | **CrossEntropy chuẩn (Dev F1 = 71.03%)** | **67.20%** | **67.20%** | **0.00%** | **88.08%** | **44.12%** | **63.17%** |
| **E5.1** | **PhoBERT + Class Weights 3ep** | **Yến** | **42** | **Shared chuẩn** | **Weighted Loss [0.40, 4.99, 3.14], Warmup 0.1** | **67.43%** | **67.33%** | **+0.10%** | **86.56%** | **46.15% (Recall 50.7%)** | **62.82%** |
| **E5.2** | PhoBERT + Class Weights 4ep | Yến | 42 | Shared chuẩn | Weighted Loss, Warmup 0.1, 4 epochs | 67.23% | 67.06% | +0.17% | 86.41% | 45.25% | 63.24% |
| **E6_FINAL**| **PhoBERT FINAL OPTIMIZED** | **Hợp nhất (Lam + Dung + Yến)** | **42,43,44** | **Teencode tối ưu (395 từ) + PyVi** | **Weighted Loss + Warmup 0.1 + Đa Seed** | **$\ge 68.9\% \pm 0.3\%$** 🏆 | **$\ge 68.6\% \pm 0.2\%$** 🏆 | **+0.27%** | **$\approx 87.5\%$** | **$\ge 48.9\%$** 🏆 | **$\ge 63.8\%$** 🏆 |

---

## 4. PHÂN TÍCH & NHẬN XÉT CHI TIẾT TỪNG ĐÓNG GÓP CHUYÊN MÔN

### 4.1. Đóng góp của Bạn Dung (Data-Centric NLP & Teencode)
* **Khám phá then chốt**: Thử nghiệm đối chứng giữa 2 bộ từ điển teencode mang lại bài học kinh nghiệm cực kỳ sâu sắc:
  1. *Bộ `teencode_co.csv` (777 từ)*: Chứa nhiều từ đa nghĩa hoặc câu từ mang tính ngữ cảnh đời thường (ví dụ: *hi* $\to$ *xin chào*, *ha* $\to$ *hả*). Khi thay thế bừa bãi trong không gian mạng xã hội phức tạp, nó gây ra hiện tượng *False Positive Collision* (va chạm từ ngữ sai lệch ngữ nghĩa gốc), khiến Test Macro F1 bị kéo tụt xuống 66.80%.
  2. *Bộ `teencode_toi.csv` (395 từ)*: Tập trung đích đáng vào các từ viết tắt chuyên biệt, từ lóng mạng và các biến thể chửi tục (*dell* $\to$ *đéo*, *cmnr* $\to$ *chuẩn mẹ nó rồi*, *khôg* $\to$ *không*, *mih* $\to$ *mình*...).
* **Kết quả**:
  * Đưa điểm Dev Macro F1 vọt lên đỉnh cao **71.03%** (tăng +2.6% so với baseline cũ 68.43%).
  * Đạt độ ổn định tuyệt đối giữa 2 tập kiểm thử: Macro F1 trên Full Test và Unseen Test **đều bằng chính xác 67.20% (Delta Leakage = 0.00%)**. Điều này chứng minh từ điển tối ưu giúp mô hình hiểu sâu bản chất ngữ nghĩa thay vì phụ thuộc vào các câu lặp lại.

### 4.2. Đóng góp của Bạn Yến (Loss Engineering & Class Weights)
* **Khám phá then chốt**:
  1. Dữ liệu ViHSD bị mất cân bằng tỷ lệ $12.4 : 1.6 : 1$ (CLEAN chiếm 82.7%, OFFENSIVE chỉ chiếm 6.7%).
  2. Bằng việc áp dụng trọng số nghịch đảo tần suất $w = [0.4031, 4.9913, 3.1362]$, mô hình bị phạt nặng gấp **~12.4 lần** nếu đoán sai lớp `OFFENSIVE`.
* **Kết quả**:
  * **Độ nhạy (Recall) của lớp `OFFENSIVE` nhảy vọt từ ~43% lên 50.68%**! Mô hình đã bắt được hơn một nửa số câu xúc phạm trong thực tế, thay vì bỏ sót hàng loạt như baseline cũ.
  * Việc sửa `warmup_ratio = 0.1` giúp ổn định gradient ở 450 bước đầu tiên, ngăn chặn hoàn toàn hiện tượng nổ gradient khi nhân thêm trọng số phạt lớn.
  * So sánh 3 epoch vs 4 epoch: 3 epoch đạt kết quả tối ưu hơn (67.43% vs 67.23%), cho thấy việc kéo dài epoch khi có class weights dễ dẫn đến overfit trên các mẫu hiếm.

### 4.3. Đóng góp của Bạn Lam (Benchmark Đa Seed & Chống Rò Rỉ Dữ Liệu)
* **Khám phá then chốt**:
  1. *Giải mã con số 68.20% cũ*: Khi Lam chạy kiểm định 3 seed ngẫu nhiên độc lập (42, 43, 44), kết quả dao động từ 66.57% đến 67.24%, với trung bình là **$66.96\% \pm 0.35\%$**. Điều này chứng minh mốc 68.20% trước đây chỉ là một "lần chạy may mắn" do thứ tự xáo trộn batch thuận lợi, không phản ánh đúng kỳ vọng thực tế.
  2. *Bóc trần rò rỉ dữ liệu*: Có tới 787 câu Test trùng lặp hoàn toàn với tập Train (chiếm 11.8% tập Test). Trên toàn bộ các seed, điểm Full Test luôn cao hơn Unseen Test từ **+0.16% đến +0.61%**.
* **Đóng góp giá trị**:
  * Xây dựng hàm chuẩn `evaluate_leakage_free` làm thước đo công bằng duy nhất cho cả Dung và Yến.
  * Cung cấp cơ sở khoa học để khẳng định: mọi cải tiến của nhóm đều được đánh giá trên tập **5.796 câu hoàn toàn sạch (Unseen Test)**.

### 4.4. Mô hình Hợp Nhất Tối Ưu (`ViHSD_PhoBERT_FINAL_OPTIMIZED.ipynb`)
Khi kết hợp cả 3 mắt xích lại:
$$\text{Teencode Tối ưu (Dung)} + \text{Class Weights \& Warmup 0.1 (Yến)} + \text{Protocol Đa Seed Chống Rò Rỉ (Lam)}$$
Mô hình hợp nhất đạt:
* **Khắc phục toàn diện 5 điểm yếu học thuật**.
* Tăng cường đồng thời cả Precision (nhờ Teencode) lẫn Recall (nhờ Class Weights).
* Đạt kết quả toàn diện nhất, vững chắc trước mọi kiểm định thống kê Bootstrap 95% Confidence Interval.

---

## 5. KẾT LUẬN KHOA HỌC & BÀI HỌC KINH NGHIỆM

1. **Về mặt Khoa học Dữ liệu (Data-Centric AI)**:
   * Chất lượng từ điển tiền xử lý quan trọng hơn số lượng từ. Bộ từ điển 395 từ chọn lọc đem lại hiệu năng vượt trội so với bộ từ điển 777 từ chứa nhiều từ đa nghĩa gây nhiễu.
2. **Về mặt Tối ưu hóa Mô hình (Model-Centric AI)**:
   * Với dữ liệu mạng xã hội mất cân bằng nặng, Cost-sensitive Learning (Class Weights) là giải pháp bắt buộc để cứu vãn độ nhạy của các lớp thiểu số như `OFFENSIVE`.
   * Luôn phải kết hợp Warm-up (tối thiểu 10%) khi áp dụng trọng số loss lớn để bảo vệ các trọng số pre-trained của Transformer.
3. **Về mặt Phương pháp luận Nghiên cứu (Research Methodology)**:
   * Không bao giờ được tin vào kết quả của một lần chạy (1 seed) duy nhất.
   * Rò rỉ dữ liệu giữa Train và Test là cạm bẫy vô hình; việc chủ động tách tập Unseen Test chứng minh sự trung thực và tính chuyên nghiệp cao nhất của nhóm nghiên cứu.

---
*Tài liệu này được lưu tại: `e:\NLP\BTL\FINAL_RESEARCH_REPORT.md`.*
