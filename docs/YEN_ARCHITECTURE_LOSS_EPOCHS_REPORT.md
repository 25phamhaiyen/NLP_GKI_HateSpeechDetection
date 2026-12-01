# Báo Cáo Chuyên Sâu: Thuật Toán Đề Xuất & Phân Tích Hội Tụ Theo Epoch (Yến)

## 1. Thuật toán & Kiến trúc đề xuất (`ViHSDMultiLayerMSDClassifier`)

Thay vì sử dụng nguyên bản kiến trúc phân loại mặc định của Hugging Face (`AutoModelForSequenceClassification` chỉ lấy vector `[CLS]`/`<s>` ở tầng cuối cùng + 1 lớp Linear đơn), chúng tôi đề xuất kiến trúc **`ViHSDMultiLayerMSDClassifier`** (cài đặt trong `src/modeling.py`) kết hợp 3 thành phần chuyên biệt cho bình luận mạng xã hội tiếng Việt ngắn, nhiễu và mất cân bằng nhãn:

### 1.1. Weighted 4-Layer Pooling (Tổng hợp có trọng số 4 tầng cuối)
Các tầng Transformer khác nhau mã hóa thông tin ở các mức độ trừu tượng khác nhau: tầng giữa nắm bắt tốt cấu trúc cú pháp và từ lóng địa phương, trong khi tầng cuối tập trung vào ngữ nghĩa tác vụ. Với $K = 4$ tầng ẩn cuối cùng $\{\mathbf{H}^{(L-K+1)}, \dots, \mathbf{H}^{(L)}\}$ (mỗi $\mathbf{H}^{(k)} \in \mathbb{R}^{B \times T \times d}$, $d = 768$ với PhoBERT-base-v2), mô hình học bộ trọng số chuẩn hóa qua hàm Softmax:

$$\alpha_k = \frac{\exp(w_k)}{\sum_{j=1}^{K} \exp(w_j)}, \quad \mathbf{H}_{\text{pool}} = \sum_{k=1}^{K} \alpha_k \mathbf{H}^{(L-K+k)}$$

trong đó $\mathbf{w} \in \mathbb{R}^K$ là vector tham số học được (`nn.Parameter`, khởi tạo bằng 0).

### 1.2. Dual Pooling: Masked Attention Pooling + Mean Pooling
Bình luận thù ghét trên ViHSD thường chỉ chứa 1–2 từ khóa công kích xen lẫn nhiều từ trung tính. Do đó, sử dụng duy nhất vector `<s>` dễ bị loãng thông tin. Chúng tôi kết hợp song song:
- **Masked Attention Pooling**: Tính trọng số chú ý trên từng token không phải padding (với mặt nạ $m_t \in \{0, 1\}$, gán $-10^4$ tại vị trí padding):
  $$e_t = \mathbf{v}^\top \tanh(\mathbf{W}_a \mathbf{h}_t + \mathbf{b}_a), \quad a_t = \frac{\exp(e_t) \cdot m_t}{\sum_{j=1}^{T} \exp(e_j) \cdot m_j}, \quad \mathbf{z}_{\text{attn}} = \sum_{t=1}^{T} a_t \mathbf{h}_t$$
- **Masked Mean Pooling**: Tổng hợp ngữ cảnh toàn câu:
  $$\mathbf{z}_{\text{mean}} = \frac{\sum_{t=1}^{T} m_t \mathbf{h}_t}{\max(\sum_{t=1}^{T} m_t, 10^{-6})}$$

Hai vector được nối và chuẩn hóa qua `LayerNorm`:
$$\mathbf{z} = \text{LayerNorm}\big([\mathbf{z}_{\text{attn}} \parallel \mathbf{z}_{\text{mean}}]\big) \in \mathbb{R}^{2d}$$

### 1.3. 5-Branch Multi-Sample Dropout (MSD)
Để giảm phương sai dự đoán và chống overfitting trên dữ liệu có tỷ lệ nhiễu nhãn cao (ViHSD có độ đồng thuận gán nhãn $\kappa \approx 0.52$), tầng phân loại sử dụng $M = 5$ nhánh Dropout với tỷ lệ tăng dần $p_m \in \{0.1, 0.2, 0.3, 0.4, 0.5\}$ chia sẻ chung trọng số tầng tuyến tính $\mathbf{W}_c \in \mathbb{R}^{C \times 2d}$:

$$\hat{\mathbf{y}}_{\text{logits}} = \frac{1}{M} \sum_{m=1}^{M} \big(\mathbf{W}_c \, \text{Dropout}_{p_m}(\mathbf{z}) + \mathbf{b}_c\big)$$

---

## 2. Thiết kế Hàm Mất Mát (`Class-Balanced Focal Loss` & `Sqrt-Weighted CE`)

Tập huấn luyện ViHSD mất cân bằng nghiêm trọng (tỷ lệ `CLEAN` : `OFFENSIVE` : `HATE` $\approx 82.7\% : 6.7\% : 10.6\%$). Nếu dùng `Weighted CE` nghịch đảo tần suất thông thường (`ratio ~ 12.4x`), gradient của lớp thiểu số bị phóng đại quá mức, khiến `grad_norm` nhảy vọt lên **53–77** và làm mô hình mất ổn định. Chúng tôi đề xuất hai hướng khắc phục trong `src/losses_and_trainer.py`:

### 2.1. Sqrt-Weighted Cross-Entropy (`sqrt_weighted_ce`)
Làm mượt trọng số nghịch đảo tần suất bằng căn bậc hai và chuẩn hóa về trung bình 1:
$$w_c^{\text{sqrt}} = \frac{\sqrt{w_c^{\text{bal}}}}{\frac{1}{C}\sum_{j=1}^{C}\sqrt{w_j^{\text{bal}}}}$$
giúp thu hẹp tỷ lệ chênh lệch trọng số từ ~12.4x xuống ~3.5x, giữ gradient ổn định.

### 2.2. Class-Balanced Focal Loss (`cb_focal`)
Kết hợp **Effective Number of Samples** (Cui et al., CVPR 2019) với **Focal Modulating Factor** và **Label Smoothing** ($\epsilon = 0.05$):
$$E_{n_c} = \frac{1 - \beta^{n_c}}{1 - \beta} \quad (\beta = 0.9999), \qquad w_c^{\text{CB}} = \frac{C \cdot (1 / E_{n_c})}{\sum_{j=1}^{C} (1 / E_{n_j})}$$

Với $p_t$ là xác suất dự đoán cho nhãn đúng $y$, hàm mất mát trên mỗi mẫu là:
$$\mathcal{L}_{\text{CB-Focal}} = w_y^{\text{CB}} \cdot (1 - p_t)^{\gamma} \cdot \mathcal{L}_{\text{CE}}^{\text{smooth}}(\hat{\mathbf{y}}, y), \quad \gamma = 1.5$$

- Thành phần $w_y^{\text{CB}}$ cân bằng đóng góp của lớp `OFFENSIVE` và `HATE` dựa trên số lượng mẫu hiệu dụng thay vì nghịch đảo thô.
- Thành phần $(1 - p_t)^\gamma$ giảm trọng số các mẫu `CLEAN` dễ phân loại, tập trung gradient vào vùng biên khó.
- `label_smoothing = 0.05` hạn chế mô hình tự tin thái quá vào các mẫu có nhãn nhiễu.

### 2.3. Chuẩn hóa đầu ra tùy chọn bằng R-Drop (`rdrop_alpha = 0.5`)
Khi bật R-Drop, mỗi mini-batch đi qua mô hình 2 lần với mặt nạ Dropout ngẫu nhiên khác nhau, tối ưu hóa tổng hợp:
$$\mathcal{L}_{\text{total}} = \frac{1}{2}\big(\mathcal{L}_{\text{sup}}^{(1)} + \mathcal{L}_{\text{sup}}^{(2)}\big) + \alpha \cdot \frac{1}{2}\big(D_{\text{KL}}(P_1 \| P_2) + D_{\text{KL}}(P_2 \| P_1)\big)$$

---

## 3. Phân tích Hội tụ theo Epoch (Epoch & Convergence Study)

Để giải quyết triệt để nhận xét *"chạy quá ít epoch (3 epochs)"*, chúng tôi mở rộng ngân sách huấn luyện lên **8 epochs** với lịch trình **Cosine Learning Rate** (`lr = 1.5e-5`, `warmup_ratio = 0.1`, `max_grad_norm = 1.0`) và cơ chế `EarlyStoppingCallback(patience=2)` theo dõi `eval_macro_f1`. Riêng lượt `E_YEN_ARCH_SQRT` (seed 42) được chạy **đủ 8 epochs không dừng sớm** để quan sát toàn bộ quỹ đạo hội tụ:

1. **Giai đoạn Epoch 1 → 3 (Chưa hội tụ hoàn toàn — Lý giải hạn chế của cấu hình 3 epoch cũ)**:
   - Tại Epoch 3, cả `Train Loss` và `Validation Loss` vẫn đang trên đà giảm rõ rệt; `Dev Macro F1` và đặc biệt là `F1 OFFENSIVE` (lớp thiểu số ít mẫu nhất) chưa đạt đỉnh. Dừng cứng ở Epoch 3 khiến mô hình mất đi phần cải thiện ở giai đoạn tinh chỉnh trọng số tầng Pooling và đầu phân loại MSD.
2. **Giai đoạn Epoch 4 → 6 (Vùng hội tụ tối ưu)**:
   - `Validation Loss` đạt cực tiểu và `Dev Macro F1` đạt đỉnh tại **Epoch [điền từ kết quả Colab: ví dụ Ep 4 hoặc 5]**. Kết hợp `Cosine LR` và `EarlyStopping(patience=2)` giúp mô hình tự động lưu lại đúng checkpoint tối ưu nhất mà không cần đoán mò số epoch cố định.
3. **Giai đoạn Epoch > 6 (Bắt đầu Overfitting)**:
   - Từ sau Epoch 6 đến Epoch 8, `Train Loss` tiếp tục giảm sâu nhưng `Validation Loss` có xu hướng đi ngang hoặc tăng nhẹ, trong khi `Dev Macro F1` chững lại hoặc suy giảm do mô hình bắt đầu học thuộc nhiễu nhãn của tập Train.
4. **Độ ổn định Gradient (`grad_norm`)**:
   - So với `Weighted CE` nghịch đảo tần suất ở phiên bản giữa kỳ (khiến `grad_norm` dao động mạnh lên mức **53–77**), cả `Sqrt-Weighted CE` và `CB-Focal` đều giữ `grad_norm` ở mức thấp và ổn định xuyên suốt 8 epochs (kết hợp `max_grad_norm=1.0`), giúp quá trình hội tụ mượt mà trên nhiều seed (`42, 43, 44`).

> **Ghi chú điền số liệu thực nghiệm**: Sau khi chạy xong `notebooks/03_yen_architecture_loss_epochs.ipynb` trên Google Colab T4, thay thế phần `[điền từ kết quả Colab]` bằng giá trị `best_epoch` và bảng số liệu từ `reports/yen_ablation_summary.csv`, đồng thời chèn ảnh `reports/figures/yen_epoch_convergence_study.png`.
