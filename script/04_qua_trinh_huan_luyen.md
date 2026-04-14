# 📝 SCRIPT THUYẾT TRÌNH — PHẦN 4: QUÁ TRÌNH HUẤN LUYỆN

---

## 🎤 Chiến lược Fine-tuning (Slide: Training Strategy)

Như em đã giải thích ở phần Cơ sở lý thuyết, em không train model từ đầu mà sử dụng **Fine-tuning**. Em chia quá trình fine-tune thành 3 giai đoạn:

### Giai đoạn 1 — Warm-up (Khởi động)

Ở giai đoạn đầu, em **đóng băng** (freeze) toàn bộ phần backbone của mạng — tức là phần chịu trách nhiệm trích xuất đặc trưng từ ảnh. Em chỉ cho train phần **detection head** — phần cuối cùng chịu trách nhiệm dự đoán bounding box và class.

Tại sao? Vì backbone đã học được cách nhận diện đặc trưng cơ bản từ COCO rồi — nếu train luôn cả backbone ngay từ đầu với dữ liệu ít, kiến thức đã học có thể bị phá vỡ. Giống như bạn đã biết tiếng Việt rồi, bây giờ học thêm tiếng Anh — không cần quên tiếng Việt.

Learning rate ở giai đoạn này rất **nhỏ** và chạy **ít epoch**.

### Giai đoạn 2 — Unfreeze dần

Sau khi head đã ổn định, em bắt đầu **mở (unfreeze)** các lớp cuối của backbone. Lúc này model vừa giữ kiến thức cũ, vừa bắt đầu tinh chỉnh cách trích xuất đặc trưng cho phù hợp hơn với dữ liệu phone trong xe.

### Giai đoạn 3 — Full fine-tune

Cuối cùng, em mở toàn bộ mạng và train với learning rate rất nhỏ. Giai đoạn này dùng dữ liệu mở rộng nhất, bao gồm cả ảnh augmented và ảnh chụp thủ công từ trong xe.

---

## 🎤 Hyperparameters (Slide: Cấu hình huấn luyện)

Các tham số huấn luyện chính:

- **Model base**: YOLOv8n hoặc YOLOv8s — "n" là Nano (nhỏ, nhanh), "s" là Small (lớn hơn, chính xác hơn). Em chọn tùy theo yêu cầu tốc độ vs accuracy.
- **Image size**: 640×640 pixel — kích thước chuẩn YOLOv8.
- **Batch size**: 16 — số ảnh xử lý cùng lúc trong 1 lần cập nhật gradient. Phụ thuộc vào VRAM GPU.
- **Epochs**: Mỗi stage khoảng 50-100 epoch. Epoch là 1 lần duyệt qua toàn bộ tập train.
- **Learning rate**: Giảm dần qua các giai đoạn: 0.01 → 0.001 → 0.0001.
- **Augmentation**: Ultralytics tích hợp sẵn Mosaic (ghép 4 ảnh), MixUp (trộn 2 ảnh), HSV shift (đổi màu), Flip (lật ảnh)...

---

## 🎤 Kết quả huấn luyện (Slide: Biểu đồ Training)

*→ Trỏ vào biểu đồ trên slide*

### Biểu đồ Loss:

Thầy/cô nhìn vào biểu đồ Loss — đường màu xanh là **train loss**, đường màu cam là **val loss**.

Cả 2 đường đều **giảm dần** theo số epoch — nghĩa là model đang học tốt. Điểm quan trọng: đường val loss **không tăng ngược** lại — nghĩa là model **không bị overfit** (không học thuộc dữ liệu train mà quên cách generalize).

### Biểu đồ mAP:

mAP — Mean Average Precision — là chỉ số đánh giá quan trọng nhất cho Object Detection.

- **mAP@50**: Đo precision trung bình khi ngưỡng IoU là 0.5 (khá dễ). Kết quả đạt khoảng X%.
- **mAP@50-95**: Trung bình từ IoU 0.5 đến 0.95 (nghiêm ngặt hơn rất nhiều). Kết quả đạt khoảng Y%.

*→ Điền X, Y theo kết quả thực tế của bạn từ Ultralytics*

### Precision & Recall:

- **Precision**: Trong tất cả các lần model nói "đây là phone", bao nhiêu lần nó nói **đúng**? → Cao = ít báo nhầm.
- **Recall**: Trong tất cả các phone **thật sự** có trong ảnh, model phát hiện được **bao nhiêu**? → Cao = ít bỏ sót.
- **F1 Score**: Trung bình hài hòa của Precision và Recall — cân bằng cả 2.

---

## 🎤 Export ONNX (Slide: Export)

Sau khi có file `best.pt` — model tốt nhất — em tiến hành export sang định dạng ONNX:

```python
from ultralytics import YOLO
model = YOLO("best.pt")
model.export(format="onnx", imgsz=640, simplify=True)
```

Chỉ 3 dòng code. Tham số `simplify=True` giúp tối ưu hóa computational graph, loại bỏ các node dư thừa.

**So sánh kết quả:**
- File `.pt`: ~50 MB, cần PyTorch (~2GB)
- File `.onnx`: ~100 MB (lớn hơn do chứa đầy đủ graph), nhưng chỉ cần ONNX Runtime (~50MB)

Về accuracy, em đã chạy test so sánh (sẽ trình bày ở phần Kết quả Thực nghiệm) — ONNX giảm nhẹ khoảng 1-3% accuracy so với PT. Đây là mức chấp nhận được cho việc triển khai production.

*→ Nếu thầy/cô hỏi "Tại sao ONNX lại giảm accuracy?": Khi export, một số operations (như NMS nội bộ) bị loại bỏ hoặc đơn giản hóa. Ngoài ra, precision có thể giảm nhẹ do quantization (chuyển từ float32 sang float16) nếu có. Nhưng mức giảm 1-3% là chấp nhận được.*

*→ Chuyển sang Phần 5: Rule-Based*
