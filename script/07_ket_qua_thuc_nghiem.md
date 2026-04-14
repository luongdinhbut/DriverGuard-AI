# 📝 SCRIPT THUYẾT TRÌNH — PHẦN 7: KẾT QUẢ THỰC NGHIỆM

---

## 🎤 Mở đầu phần 7

Phần này em trình bày kết quả đánh giá hệ thống bằng các chỉ số định lượng và minh họa trực quan.

---

## 🎤 7.1 So sánh PT vs ONNX (Slide: Biểu đồ Precision/Recall/F1)

Em đã chạy cả 2 model — `best.pt` và `best.onnx` — trên **cùng 1 tập ảnh test** có ground truth đã gán nhãn. Mỗi ảnh, hệ thống detect phone rồi so sánh bounding box dự đoán với bounding box thật (ground truth) bằng chỉ số **IoU** (Intersection over Union).

Nếu IoU ≥ 0.5 → detect **đúng** (True Positive).

### Giải thích 3 chỉ số:

**Precision** — "Model nói CÓ phone, bao nhiêu lần đúng?"

Ví dụ: Model detect phone 100 lần, trong đó 90 lần đúng thật, 10 lần báo nhầm.
→ Precision = 90/100 = **90%**

Precision cao = ít **báo nhầm** (false positive thấp).

**Recall** — "Trong tất cả phone thật sự có, model thấy được bao nhiêu?"

Ví dụ: Tập test có 100 ảnh chứa phone. Model phát hiện được 85 ảnh, bỏ sót 15 ảnh.
→ Recall = 85/100 = **85%**

Recall cao = ít **bỏ sót** (false negative thấp).

**F1-Score** — Trung bình hài hòa của Precision và Recall:
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

F1 cân bằng cả 2 — tránh trường hợp model có Precision cao (ít báo nhầm) nhưng Recall thấp (bỏ sót nhiều), hoặc ngược lại.

*→ Trỏ vào biểu đồ:*

Thầy/cô có thể thấy, best.pt và best.onnx cho kết quả **gần tương đương**. ONNX có thể giảm nhẹ 1-3% — đây là mức chấp nhận được khi đổi lại việc triển khai nhẹ hơn rất nhiều.

---

## 🎤 7.1b Confusion Matrix (Slide: Ma trận nhầm lẫn)

*→ Trỏ vào 2 heatmap:*

Đây là **Confusion Matrix** — ma trận nhầm lẫn — cho từng model.

Ma trận 2×2 với 2 class: **Background** (không có phone) và **Phone** (có phone).

Giải thích từng ô:

| | Predicted: Background | Predicted: Phone |
|---|---|---|
| **Actual: Background** | **TN** ✅ Không có phone, model không báo | **FP** ❌ Không có phone, model báo nhầm |
| **Actual: Phone** | **FN** ❌ Có phone thật, model bỏ sót | **TP** ✅ Có phone thật, model phát hiện đúng |

Chúng ta muốn:
- **TP cao** → phát hiện nhiều phone thật
- **TN cao** → không báo nhầm khi không có phone
- **FP thấp** → ít báo nhầm
- **FN thấp** → ít bỏ sót

Nhìn vào ma trận, thầy/cô có thể thấy phần lớn giá trị tập trung ở **đường chéo** (TN và TP) — nghĩa là model phân loại tốt.

---

## 🎤 7.2 Hiệu năng — Latency & FPS (Slide: Latency)

*→ Trỏ vào biểu đồ latency:*

Biểu đồ này cho thấy **thời gian xử lý** (tính bằng mili-giây) của từng module trong pipeline.

### Giải thích từng cột:

- **YOLO**: Module nặng nhất, chiếm phần lớn thời gian (~60-100ms trên CPU). Đây là bước chạy deep learning inference nặng nhất.
- **Face**: ~20-35ms — MediaPipe Face khá nhẹ.
- **Hand**: ~15-25ms — MediaPipe Hand nhẹ nhất.
- **Feature + Risk + Temporal**: ~0.1ms — gần như tức thời vì chỉ là tính toán số học đơn giản, không có neural network.

### So sánh chế độ:

| Chế độ | Tổng latency | FPS | Giải thích |
|--------|-------------|-----|------------|
| Sequential (PT) | ~135ms | ~7 FPS | YOLO + Face + Hand chạy lần lượt |
| Concurrent (PT) | ~100ms | ~10 FPS | 3 module chạy song song |
| Concurrent (ONNX) | ~70ms | ~14 FPS | ONNX nhanh hơn PT |

**Real-time threshold**: Thông thường, 10+ FPS được coi là đủ để xử lý real-time cho bài toán này (không cần 30 FPS vì hành vi tài xế thay đổi chậm, không phải game). Hệ thống đạt **10-14 FPS trên CPU** — đáp ứng yêu cầu.

*→ Nếu thầy/cô hỏi "Có thể nhanh hơn không?": Có, bằng cách dùng GPU (CUDA cho YOLO) hoặc TensorRT. Em đã thiết kế ONNX backend có khả năng tự detect GPU — nếu máy có CUDA, sẽ tự động dùng CUDAExecutionProvider.*

---

## 🎤 7.3 Temporal Smoothing (Slide: Raw vs Smoothed)

*→ Trỏ vào biểu đồ đường:*

Biểu đồ này là minh chứng quan trọng nhất cho hiệu quả của **Temporal Filter**.

**Đường xám nét đứt** (Raw): Kết quả phân loại **trực tiếp** từ Risk Engine cho mỗi frame. Thầy/cô có thể thấy nó **nhảy loạn xạ** — frame 1 là Level 2, frame 2 nhảy xuống 0, frame 3 lại lên 3... Nếu hiển thị trực tiếp cho người dùng, alert sẽ nhấp nháy liên tục.

**Đường xanh nét đậm** (Smoothed): Kết quả **sau** Temporal Filter. Mượt mà, ổn định. Khi tài xế cầm phone, đường ổn định ở Level 2-3. Khi tài xế bỏ phone, đường drop nhanh về 0 (nhờ Fast-drop).

**Kết luận**: Temporal Filter thành công trong việc:
1. **Loại bỏ nhiễu** — các peak ngắn bị bọc trơn
2. **Giữ tín hiệu thật** — khi hành vi kéo dài, level ổn định
3. **Drop nhanh** — khi hành vi kết thúc, không lag

---

## 🎤 7.4 Demo trực quan (Slide: Screenshots / Video)

*→ Chiếu video demo hoặc show screenshots:*

Em xin demo hệ thống trên video thực tế. Thầy/cô chú ý các thành phần trên màn hình:

### Overlay hiển thị:

**Góc trên**: Thanh thông tin nền đen bán trong suốt:
- Dòng 1: Risk Level + Label (ví dụ: "Risk: 3 | distracted")
- Dòng 2: Severity + Duration (ví dụ: "0.75 | Dur: 7.2s")
- Dòng 3: FPS + Face detected (Y/N) + Hands detected (số lượng)
- Dòng 4: Yaw + Pitch + Looking direction
- Dòng 5: Latency breakdown (YOLO: 80ms, Face: 25ms, Hand: 20ms)

**Trên frame**:
- **Hình chữ nhật** xung quanh phone — màu thay đổi theo risk level (xanh → vàng → cam → đỏ)
- **Chấm tròn** cyan tại tâm mặt + chữ "face"
- **Chấm tròn** vàng tại 2 tai + chữ "L", "R"
- **Mũi tên** từ tâm mặt ra ngoài — chỉ hướng nhìn. Mũi tên xanh = nhìn đường, mũi tên đỏ = không nhìn đường.
- **Hình chữ nhật** magenta quanh mỗi bàn tay + chữ "hand-Left/Right"

### Các kịch bản demo:

*→ Chiếu lần lượt từng đoạn video:*

**Đoạn 1**: Lái bình thường → Overlay xanh lá, "Risk: 0 | safe", mũi tên thẳng.

**Đoạn 2**: Cầm phone nhưng vẫn nhìn đường → Overlay cam, "Risk: 2 | holding", HELD hiện dưới phone bbox, mũi tên vẫn thẳng (xanh).

**Đoạn 3**: Cầm phone nói chuyện, phone gần tai → Overlay đỏ, "Risk: 3 | calling".

**Đoạn 4**: Nhắn tin, cúi đầu → Overlay đỏ đậm, "Risk: 4 | texting", mũi tên cúi xuống (đỏ), duration tăng dần, sau 3s hiện alert: "DANGER: Driver is texting!"

**Đoạn 5**: Bỏ phone xuống → Risk drop nhanh về 0, overlay xanh lá trở lại.

*→ Nếu có thời gian, show Web Dashboard:*

Trên trang `monitor.html`, giám sát viên thấy video stream + risk level + alert history theo thời gian thực. Trang `history.html` ghi lại lịch sử các phiên giám sát trước đó.

*→ Chuyển sang Phần 8: Kết luận*
