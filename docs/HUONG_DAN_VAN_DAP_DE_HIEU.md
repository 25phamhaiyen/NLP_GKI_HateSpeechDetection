# Cẩm Nang Ôn Thi & Vấn Đáp Cuối Kỳ NLP (Bản Siêu Dễ Hiểu)
> **Dành riêng cho**: **Lam – Dung – Yến**  
> **Mục tiêu**: Dù chưa từng học sâu về Machine Learning, đọc xong file này trong 10 phút là cả 3 bạn hiểu trọn vẹn bài làm, nắm chắc mọi khái niệm (*epoch, checkpoint, loss, seed, macro F1...*) và trả lời tự tin mọi câu hỏi xoáy của cô!

---

## PHẦN 1: TỪ ĐIỂN HỌC MÁY BẰNG VÍ DỤ "ĐI HỌC & ĐI THI"

Hãy tưởng tượng **mô hình AI (PhoBERT / ViSoBERT)** giống như **một học sinh** đang ôn thi môn **"Phân loại bình luận mạng xã hội thành 3 loại: `CLEAN` (sạch), `OFFENSIVE` (xúc phạm bâng quơ), `HATE` (thù ghét nhắm vào cá nhân/nhóm)"**.

| Khái niệm AI | Nghĩa đời thường cực dễ hiểu | Áp dụng trong bài của nhóm mình |
|---|---|---|
| **Train / Dev / Test** | • **Train** = Sách giáo khoa để học.<br>• **Dev** = Đề thi thử để tự kiểm tra xem học tới đâu.<br>• **Test** = Đề thi thật cuối kỳ (chỉ mở ra chấm 1 lần cuối, không được nhìn trước khi học). | Bộ ViHSD có `24,048` câu Train, `2,672` câu Dev, `6,680` câu Test. |
| **Data Leakage & Unseen Test** | **Lộ đề!** Trong đề thi thật (`Test`) bị dính câu giống hệt trong sách giáo khoa (`Train`). Học sinh chỉ cần học vẹt là làm đúng. | Nhóm phát hiện `787` câu Test bị trùng với Train/Dev → Nhóm lọc riêng ra **`5,796` câu hoàn toàn mới (`Unseen Test`)** để chấm công bằng, chứng minh AI hiểu thật chứ không học vẹt! |
| **Epoch** | **1 Epoch = Học sinh đọc hết 1 lượt toàn bộ sách giáo khoa (Train).** | • **Ít epoch quá (3 lượt như giữa kỳ)**: Học chưa kịp thấm (*Underfitting*).<br>• **Nhiều epoch quá (20 lượt)**: Học vẹt từng chữ trong sách, gặp câu mới ngoài đời bị sai (*Overfitting*).<br>• Nhóm nâng lên **tối đa 8 epochs** để xem rõ học sinh tiến bộ tới đâu. |
| **Early Stopping & Learning Curve** | **Biết điểm dừng thông minh.** Sau mỗi lượt đọc sách (1 epoch), cho làm đề thi thử (`Dev`). Nếu **2 lượt liên tiếp** (`patience=2`) điểm thi thử không tăng nữa → **Dừng ngay!** Đường vẽ điểm số qua từng epoch gọi là **Learning Curve (Đường học)**. | Trả lời thẳng nhận xét *"quá ít epoch"* của cô: Nhóm cho chạy tối đa 8 epochs + Early Stopping + vẽ biểu đồ chứng minh rõ mô hình đạt đỉnh ở epoch mấy rồi mới dừng, không chọn bừa số 3 nữa! |
| **Checkpoint** | **File "Save Game"!** Khi chơi game đánh trùm hay lúc học sinh đạt điểm thi thử (`Dev`) cao nhất, mình bấm lưu toàn bộ "bộ não" (trọng số) của AI ra ổ cứng. | Đợt giữa kỳ nhóm chạy xong trên Colab là bị mất sạch (chưa lưu). Đợt này nhóm đã **lưu thành file `.zip` (`E_FINAL_PHOBERT_s43_checkpoint.zip`)** kèm mã kiểm tra **SHA256** (giống mã vạch chống hỏng file). Lúc bảo vệ chỉ cần nạp file này lên là dự đoán được ngay trong vài giây, không cần train lại! |
| **Seed & Đa Seed (`42, 43, 44`)** | **Độ may rủi.** Mỗi lần xáo trộn thứ tự bài tập khác nhau (gọi là 1 `seed`), điểm thi có thể chênh nhau một chút. | Nếu chỉ chạy 1 lần (1 seed) mà được điểm cao, cô sẽ nghi là "ăn may". Nhóm chạy **3 lần độc lập (`seed 42, 43, 44`)** rồi báo cáo **Trung bình ± Độ lệch chuẩn (`Mean ± Std`)** để chứng minh kết quả ổn định thật sự. |
| **Accuracy vs Macro F1** | • **Accuracy**: Tỷ lệ làm đúng tổng thể. Nhưng sách giáo khoa có tới **82.7% câu CLEAN**, nên một học sinh "lười" cứ nhắm mắt khoanh toàn `CLEAN` cũng được **82.7% Accuracy**!<br>• **Macro F1**: Điểm trung bình cộng công bằng của cả 3 môn (`CLEAN`, `OFFENSIVE`, `HATE`). Bỏ rơi lớp `OFFENSIVE` là điểm Macro F1 tụt thê thảm ngay! | Vì dữ liệu mất cân bằng nặng (`82.7%` / `6.7%` / `10.6%`), nhóm bắt buộc dùng **Macro F1** làm thước đo chính. |
| **Precision & Recall** | • **Recall (Độ nhạy)**: Trong 100 câu chửi thật ngoài đời, AI bắt được bao nhiêu câu? *(Không bỏ sót)*<br>• **Precision (Độ chuẩn)**: Trong 100 câu AI hô là chửi, có bao nhiêu câu chửi thật? *(Không bắt oan người tốt)*<br>• **F1**: Trung bình điều hòa của 2 chỉ số trên (cả 2 đều phải cao thì F1 mới cao). | Nhóm cố gắng kéo Recall lớp `OFFENSIVE` từ ~43% lên >50% mà vẫn giữ Precision ổn định để không bắt oan câu `CLEAN`. |
| **Loss Function (Hàm mất mát)** | **Thang điểm phạt khi làm sai.**<br>• `CrossEntropy` thường: Sai câu `CLEAN` hay `OFFENSIVE` đều phạt như nhau → AI lười, bỏ qua lớp `OFFENSIVE` ít gặp.<br>• `Weighted CE` (giữa kỳ): Phạt sai `OFFENSIVE` gấp **12.4 lần** → Quá gắt! Học sinh bị "hoảng loạn" (`grad_norm` nhảy vọt lên 53–77), thấy hơi lạ là đoán bừa `OFFENSIVE`.<br>• **`Class-Balanced Focal Loss` (mới đề xuất)**: Phạt mềm mại hơn theo công thức *Effective Samples* và **tập trung phạt vào những câu khó**, ít quan tâm các câu `CLEAN` quá dễ. | Giúp AI học mượt, không bị nổ gradient và kéo F1 lớp thiểu số tăng vọt! |
| **Backbone (`PhoBERT-v2` & `ViSoBERT`)** | **Nền tảng tiếng Việt có sẵn.** Thay vì dạy 1 đứa trẻ tập đọc tiếng Việt từ bảng chữ cái, mình thuê sẵn sinh viên giỏi tiếng Việt (`PhoBERT-v2` giỏi ngữ pháp/từ ghép; `ViSoBERT` đọc nhiều mạng xã hội/tiếng lóng) rồi chỉ dạy thêm cách nhận diện ngôn từ thù ghét (*Fine-tuning*). | Kết hợp cả 2 "chuyên gia" này giúp bù trừ điểm yếu cho nhau! |
| **Kiến trúc đề xuất (`Multi-Layer Pooling + MSD`)** | • Mặc định, PhoBERT có 12 tầng suy nghĩ nhưng chỉ lấy đúng 1 mẩu kết quả ở tầng cuối thứ 12 (`[CLS]`).<br>• **Cải tiến của nhóm**: Lấy kết hợp có trọng số **4 tầng cuối (tầng 9–12)**, dùng **Attention Pooling** (tự tô đậm những từ khóa chửi bới quan trọng trong câu) + **Mean Pooling** (hiểu ý cả câu), rồi đưa qua **5 nhánh Dropout song song (`Multi-Sample Dropout`)** — giống như nhờ **5 giám khảo chấm độc lập rồi lấy điểm trung bình** để giảm sai số! | Đây chính là **đóng góp thuật toán về kiến trúc** trả lời trực tiếp nhận xét *"chưa đề xuất thuật toán"* của cô. |
| **Dev Threshold Tuning (Tối ưu ngưỡng)** | Mặc định AI thấy lớp nào xác suất cao nhất thì chọn (`argmax`). Nhưng với dữ liệu lệch, có thể chỉnh nhẹ "ngưỡng ưu tiên" $(c_0, c_1, c_2)$ **chỉ trên đề thi thử Dev**, rồi khóa cứng áp sang đề thi thật Test để tối ưu trực tiếp Macro F1. | Tầng hậu xử lý thông minh, không cần train lại mô hình. |
| **Soft-Voting Ensemble (Lai mô hình)** | Hỏi ý kiến cả 2 chuyên gia **PhoBERT-v2 (trọng số 70%)** và **ViSoBERT (trọng số 30%)**, cộng xác suất dự đoán lại rồi mới ra quyết định cuối cùng. | Đẩy điểm dự án **vượt mốc 70%** (`70.13%` Full / `69.93%` Unseen)! |
| **Zero-Shot & Domain Shift** | **Zero-Shot**: Lấy học sinh chỉ ôn đề Facebook (`ViHSD`) mang đi thi thẳng bộ đề mới của cô (`data.xlsx`) mà không cho ôn lại.<br>**Domain Shift**: Sự khác biệt về chủ đề/tỷ lệ nhãn giữa 2 bộ đề (bộ của cô có `OFFENSIVE` nhiều gấp đôi `ViHSD`). | Giải thích tại sao Zero-Shot đạt `60.67%`, còn khi cho ôn lại (re-train) trên bộ của cô thì vọt lên `73.4%–73.6%`! |

---

## PHẦN 2: CÂU CHUYỆN 3 THÀNH VIÊN ĐÃ LÀM GÌ & KẾT QUẢ RA SAO?

Nhóm cải tiến bài làm theo **4 tầng thuật toán** (`ViHSD-Aware Hybrid Framework`) với sự phân công rạch ròi:

### 1. Phần của DUNG — Làm sạch dữ liệu, Tiền xử lý Teencode v2 & Phân tích lỗi
- **File phụ trách**: `data/teencode_v2_vihsd.csv`, `src/preprocessing.py`, `notebooks/02_dung_data_teencode_v2.ipynb`.
- **Đã làm gì?**:
  1. **Kiểm toán tập Train**: Phát hiện trong `24,048` câu Train có **2 câu rỗng** và **131 câu trùng nội dung nhưng bị gán nhãn mâu thuẫn nhau** (ví dụ cùng chữ `"Vl"` lúc thì gán `OFFENSIVE`, lúc lại gán `CLEAN` — chứng tỏ bản thân dữ liệu gốc có nhiễu nhãn $\kappa = 0.52$).
  2. **Nâng cấp bộ tiền xử lý mạng xã hội (`SocialPreprocessor`)**:
     - Rút gọn chữ kéo dài (`gìiiiiii → gì`, `nguuuu → ngu`, `!!!!! → !!`).
     - Nâng cấp từ điển `teencode_v2_vihsd.csv` (**431 từ**): sửa lỗi dịch sai ở giữa kỳ (`lz → lồn`, `vcl → vãi cả lồn`), bỏ từ 1 chữ cái dễ gây nhầm, bổ sung nhóm từ chửi tục viết tắt (`dell, cc, vl, dm, đm, cl, dmm...`).
  3. **Chạy thực nghiệm đối chứng**:
     - `E_DUNG_TC2` (Teencode v2 + giữ Train gốc, 3 seeds): **`66.82% ± 1.41%`** Full (tăng so với Baseline `66.40%`, đỉnh seed 43 đạt **`67.79%`**).
     - `E_DUNG_TC2_DEDUP` (khử trùng lặp Train còn 22,440 câu, seed 42): **`67.08%`** (thấp hơn giữ Train gốc cùng seed 42 là `67.46%` → chứng minh nên giữ Train gốc để không mất phân bố tần suất thực tế).
  4. **Phân tích lỗi (Error Analysis)** trên 50 mẫu sai của mô hình tốt nhất: chỉ ra **40%** lỗi nằm ở ranh giới mờ giữa `OFFENSIVE` và `HATE`, **20%** do thiếu ngữ cảnh/mỉa mai, **20%** do từ lóng mới, **20%** do nhiễu nhãn gốc ViHSD.

### 2. Phần của YẾN — Đề xuất Kiến trúc mới, Hàm mất mát & Chứng minh Hội tụ theo Epoch
- **File phụ trách**: `src/modeling.py`, `src/losses_and_trainer.py`, `notebooks/03_yen_architecture_loss_epochs.ipynb`.
- **Đã làm gì?**:
  1. **Thiết kế kiến trúc phân loại mới `ViHSDMultiLayerMSDClassifier`**: Kết hợp 4 tầng ẩn cuối + Attention/Mean Pooling + 5 nhánh Multi-Sample Dropout (thay vì dùng đầu linear mặc định của PhoBERT).
  2. **Thay hàm mất mát**: Bỏ `Weighted CE` quá gắt (gây nổ gradient `53–77` ở giữa kỳ), thử nghiệm so sánh 3 thuật toán:
     - `Sqrt-Weighted CE` (chạy đủ **8 epochs không dừng sớm** để vẽ trọn vẹn đường học): **`68.24%`** Full / `67.98%` Unseen (đạt đỉnh ở Epoch 7).
     - **`Class-Balanced Focal Loss`** (3 seeds `[42, 43, 44]`): đạt **`68.72% ± 0.70%`** Full (đỉnh seed 42 lên tới **`69.50%`**!) / **`68.43% ± 0.61%`** Unseen, kéo Recall `OFFENSIVE` lên **`52.70%`**!
     - `CB-Focal + R-Drop (0.5)`: tụt xuống `66.64%` → chứng minh R-Drop quá mạnh với câu ngắn, loại bỏ có cơ sở khoa học.
  3. **Vẽ bộ biểu đồ Learning Curves 8 Epochs** (`yen_epoch_convergence_study.png`): chứng minh rõ 3 epoch là chưa hội tụ hết, vùng hội tụ tối ưu là Epoch 3–7 tùy hàm loss, và gradient đã ổn định hoàn toàn.

### 3. Phần của LAM (Leader) — Hạ tầng Reproducibility, Lưu Checkpoint, Hợp nhất Ensemble, Demo & Kiểm thử bộ dữ liệu của cô
- **File phụ trách**: `src/reproducibility.py`, `src/checkpoint_utils.py`, `src/postprocessing.py`, `src/predict.py`, `src/build_ablation_report.py`, và 3 notebook `01`, `04`, `05`.
- **Đã làm gì?**:
  1. **Chạy lại Baseline đa seed có output thật (`NB01`)**: `PhoBERT-v2` Baseline (3 seeds, 8 epochs EarlyStop) đạt **`66.40% ± 0.58%`** Full / **`66.33% ± 0.74%`** Unseen (đỉnh ở Epoch 4–8).
  2. **Thực nghiệm kiểm chứng chéo thiết bị (`NB01`)** trả lời câu hỏi *"chạy thiết bị khác nhau có giống nhau không?"*:
     - **Suy luận (Inference)** từ cùng 1 checkpoint trên GPU `fp16` / GPU `fp32` / CPU `fp32`: **khớp 100.00% nhãn dự đoán (0 câu khác!)**.
     - **Huấn luyện (Training)** cùng `seed=42` giữa `fp16` vs `fp32`: lệch **`+0.90%` F1** (`97.17%` khớp, `189` câu khác) do tích lũy sai số dấu phẩy động.
  3. **Hợp nhất mô hình đề xuất & Lai đa mô hình (`NB04`)**:
     - Ghép Teencode v2 (Dung) + Multi-Layer MSD & CB-Focal (Yến) + Dev Threshold Tuning cho **PhoBERT-v2** (`68.55% ± 0.86%`, đỉnh `69.54%`) và **ViSoBERT** (`65.54%`, cần 7–8 epochs).
     - Tạo **Hybrid Soft-Voting Ensemble (`0.7 PhoBERT-v2 + 0.3 ViSoBERT`)**: đạt kỷ lục **🏆 `70.13%` Full Macro F1** (`88.77%` Accuracy) và **🏆 `69.93%` Unseen Macro F1** (vượt Baseline **`+3.73%`** và vượt bài báo gốc **`+7.44%`**!).
  4. **Lưu bền vững Checkpoint + Demo sống**: Lưu `E_FINAL_PHOBERT_s43_checkpoint.zip` kèm SHA256 và demo suy luận trực tiếp **10/10 câu mẫu tiếng Việt** cực chuẩn qua `ViHSDPredictor`.
  5. **Kiểm thử trên bộ dữ liệu mới của cô (`NB05` — 5,143 câu, chia 70/10/20 không rò rỉ)**:
     - **Zero-Shot** (dùng thẳng checkpoint ViHSD): `60.67%` Macro F1 (`84.77%` Acc).
     - **Huấn luyện lại trên bộ của cô**: Baseline `73.58%` vs Proposed Argmax `73.42%` (tương đương tổng thể, `McNemar p = 0.897`), **nhưng Proposed kéo lớp hiếm nhất của bộ cô là `HATE` tăng vọt `+4.01%` (`63.33% → 67.34%`)**!

---

## PHẦN 3: 6 CON SỐ "VÀNG" CẢ 3 BẠN CHỈ CẦN NHỚ LÒNG BÀN TAY

1. **Mốc bài báo gốc ViHSD (m-BERT)**: **`62.69%`**
2. **Mốc Baseline nhóm (PhoBERT-v2, 3 seeds)**: **`66.40%`** (Full) / **`66.33%`** (Unseen)
3. **Mô hình đơn lẻ đề xuất (Multi-Layer MSD + CB-Focal, 3 seeds)**: **`68.72%`** (Full, đỉnh **`69.54%`**) / **`68.43%`** (Unseen)
4. **Mô hình lai cao nhất (`0.7 PhoBERT-v2 + 0.3 ViSoBERT`)**: **🏆 `70.13%`** (Full, Acc `88.77%`) / **🏆 `69.93%`** (Unseen) — **tăng `+3.73%` so với Baseline!**
5. **Chéo thiết bị (GPU vs CPU)**: Suy luận khớp **`100%`**; huấn luyện `fp16` vs `fp32` lệch **`0.90%`**.
6. **Bộ dữ liệu mới của cô (5,143 câu)**: Zero-Shot **`60.67%`**; Re-train **`73.42%`** (Proposed kéo lớp hiếm nhất `HATE` tăng **`+4.01%`** lên **`67.34%`**!).

---

## PHẦN 4: 8 CÂU HỎI "TỦ" CÔ CHẮC CHẮN HỎI & CÁCH TRẢ LỜI GHI ĐIỂM TUYỆT ĐỐI

### Câu 1: *"Sao giữa kỳ chạy có 3 epoch, giờ nhóm sửa thế nào?"*
> **Trả lời (Yến / Lam)**: Dạ, giữa kỳ nhóm để cứng 3 epoch nên chưa biết mô hình đã học xong chưa. Lần này nhóm nâng ngân sách lên **8 epochs**, dùng **Cosine Learning Rate** kết hợp **Early Stopping (`patience=2`)** (tự dừng nếu 2 lượt liên tiếp điểm thi thử Dev không tăng) và vẽ đầy đủ **Learning Curves**. Kết quả cho thấy Baseline và ViSoBERT cần tới **4–8 epochs** mới đạt đỉnh (chứng minh 3 epoch cũ là quá ít), còn kiến trúc đề xuất nhờ gom 4 tầng + CB-Focal nên hội tụ nhanh và mượt ở khoảng **epoch 3–4**.

### Câu 2: *"Nhóm đã đề xuất thuật toán gì mới chưa hay vẫn chỉ gọi PhoBERT có sẵn?"*
> **Trả lời (Yến / Lam)**: Dạ nhóm đã đề xuất khung thuật toán **ViHSD-Aware Hybrid Framework** gồm 4 cải tiến cài đặt riêng trong `src/`:
> 1. Tiền xử lý chuyên biệt mạng xã hội (`SocialPreprocessor` + `teencode_v2` 431 từ + rút gọn chữ kéo dài).
> 2. Kiến trúc đầu phân loại **`ViHSDMultiLayerMSDClassifier`**: tổng hợp có trọng số 4 tầng ẩn cuối + Attention/Mean Pooling + 5 nhánh Multi-Sample Dropout (thay cho linear head mặc định).
> 3. Hàm mất mát **`Class-Balanced Focal Loss`** (khắc phục hiện tượng nổ gradient của Weighted CE cũ).
> 4. Hậu xử lý **Dev Threshold Tuning** tối ưu trực tiếp Macro F1 + **Hybrid Ensemble (`0.7 PhoBERT-v2 + 0.3 ViSoBERT`)**, giúp tăng Macro F1 từ `66.40%` lên **`70.13%`**!

### Câu 3: *"Chạy code của nhóm trên máy khác / thiết bị khác kết quả có giống nhau không?"*
> **Trả lời (Lam)**: Dạ **không giống tuyệt đối từng bit khi huấn luyện**, nhưng **khớp 100% nhãn khi suy luận từ cùng checkpoint**. Nhóm đã làm thực nghiệm kiểm chứng trực tiếp ở Notebook 01:
> - **Khi suy luận (Inference)** từ cùng 1 checkpoint trên GPU T4 `fp16`, GPU T4 `fp32` và CPU `fp32`: tỷ lệ khớp nhãn đạt **100.00% (0 câu khác)**.
> - **Khi huấn luyện (Training)** cùng `seed=42` giữa `fp16` và `fp32`: chênh lệch **`0.90%`** Macro F1 (`97.17%` câu giống nhau) do 4 nguyên nhân kỹ thuật: phép cộng dấu phẩy động không kết hợp trên phần cứng khác nhau, sai số làm tròn `fp16` vs `fp32`, phép toán `atomicAdd` không tất định trên GPU, và khác phiên bản CUDA/PyTorch. Vì vậy nhóm luôn đánh giá trên **3 seeds (`Mean ± Std`)** để đảm bảo kết luận ổn định.

### Câu 4: *"Nhóm đã lưu lại checkpoint chưa? Demo thử cho cô xem?"*
> **Trả lời (Lam)**: Dạ rồi ạ! Nhóm đã viết module `src/checkpoint_utils.py` lưu trọn gói trọng số mô hình, cấu hình kiến trúc, tokenizer, ngưỡng hậu xử lý `threshold_config.json` và mã kiểm tra toàn vẹn **`sha256_manifest.json`** thành file `E_FINAL_PHOBERT_s43_checkpoint.zip` (lưu sẵn trên máy và Google Drive). Nhóm cũng đã viết `src/predict.py` nạp lại checkpoint để demo suy luận trực tiếp **10/10 câu mạng xã hội mẫu** ở Mục 8 Notebook 04 mà không cần huấn luyện lại.

### Câu 5: *"Tại sao có 2 cột điểm Full Test và Unseen Test?"*
> **Trả lời (Lam / Dung)**: Dạ khi kiểm tra dữ liệu gốc ViHSD, nhóm phát hiện có **787 câu trong tập Test bị trùng hoàn toàn với Train/Dev** (lộ đề). Nếu chỉ chấm trên Full Test (6,680 câu) thì có thể bị ảo điểm do học vẹt. Nên nhóm tách riêng **5,796 câu hoàn toàn mới (`Unseen Test`)** để chấm song song. Mô hình cuối của nhóm đạt `70.13%` trên Full và `69.93%` trên Unseen (chênh lệch chỉ `0.21%`), chứng tỏ mô hình hiểu ngữ nghĩa thật sự!

### Câu 6: *"Tại sao từ điển Teencode ít từ hơn lại tốt hơn, và tại sao không xóa hết câu trùng trong Train?"*
> **Trả lời (Dung)**:
> - Với từ điển Teencode, chất lượng quan trọng hơn số lượng: từ điển quá rộng chứa nhiều từ đa nghĩa (như `hi → xin chào`, `ha → hả`) sẽ dịch sai ngữ cảnh. Bộ `teencode_v2` (431 từ) tập trung sửa các từ lóng chửi tục (`dell, vcl, lz, dm...`) kết hợp rút gọn ký tự kéo dài nên giúp F1 tăng ổn định.
> - Với 1,504 câu trùng trong Train, nhóm đã chạy đối chứng (`E_DUNG_TC2_DEDUP`, seed 42): khi xóa trùng thì F1 giảm nhẹ (`67.46% → 67.08%`) do làm mất phân bố tần suất tự nhiên của các bình luận ngắn hay lặp lại trên mạng xã hội, nên nhóm giữ nguyên Train (chỉ xóa 2 dòng rỗng).

### Câu 7: *"Tại sao ghép ViSoBERT (`65.54%`) thấp hơn PhoBERT (`68.55%`) mà Ensemble lại vọt lên `70.13%`?"*
> **Trả lời (Lam)**: Dạ vì 2 mô hình có **cách đọc tiếng Việt bổ trợ nhau**: PhoBERT tách từ ghép bằng PyVi (mạnh về ngữ pháp chuẩn), còn ViSoBERT dùng SentencePiece pre-trained trên mạng xã hội (nhạy với tiếng lóng, cấu trúc tự do). Khi 2 "chuyên gia" có góc nhìn khác nhau cùng bỏ phiếu với tỷ trọng `70% PhoBERT + 30% ViSoBERT`, những câu 1 mô hình đoán nhầm sẽ được mô hình kia kéo lại đúng, tạo bước nhảy lên `70.13%`!

### Câu 8: *"Chạy thử trên bộ dữ liệu `data.xlsx` mới của cô thì kết quả thế nào, rút ra được gì?"*
> **Trả lời (Lam)**: Dạ nhóm đã chia lại `5,143` câu theo tỷ lệ `70/10/20` với **0% rò rỉ dữ liệu** và chạy 2 chế độ:
> - **Zero-Shot** (dùng thẳng checkpoint ViHSD chưa học lại): đạt `60.67%` Macro F1 (`84.77%` Acc), tụt ở lớp `OFFENSIVE` do **Domain Shift** (tỷ lệ `OFFENSIVE` ở bộ của cô là `12.76%`, gấp gần 2 lần ViHSD `6.68%`).
> - **Huấn luyện lại trên bộ của cô**: Baseline đạt `73.58%`, Proposed Argmax đạt `73.42%` (tương đương tổng thể trên 1 seed, `p = 0.897`), nhưng điểm rất hay là **Proposed kéo lớp thiểu số nhất của bộ cô là `HATE (9.37%)` tăng vọt `+4.01%` (từ `63.33%` lên `67.34%`)** — khớp hoàn toàn với cơ chế của `Class-Balanced Focal Loss`! Đồng thời cũng rút ra bài học: với tập Dev nhỏ (~514 câu), không nên chỉnh ngưỡng hậu xử lý vì dễ nhiễu, cứ dùng Argmax trực tiếp.
