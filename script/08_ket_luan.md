# 📝 SCRIPT THUYẾT TRÌNH — PHẦN 8: KẾT LUẬN

---

## 🎤 8.1 Tóm tắt kết quả (Slide: Tổng kết)

Vậy là em đã trình bày toàn bộ hệ thống. Em xin tóm tắt lại những gì đã đạt được:

**Về mặt kỹ thuật**, em đã xây dựng thành công một hệ thống AI hoàn chỉnh từ đầu đến cuối — từ việc thu thập dữ liệu, fine-tune model YOLOv8, kết hợp 3 module AI khác nhau, thiết kế bộ quy tắc phân loại hành vi, cho đến việc triển khai Web Dashboard.

**Cụ thể, hệ thống có khả năng:**

1. Phát hiện điện thoại trong xe ô tô bằng YOLOv8 fine-tuned, với Precision và Recall đạt mức tốt.

2. Phân tích hành vi tài xế bằng cách **kết hợp 3 nguồn thông tin** cùng lúc:
   - Vị trí phone (YOLO)
   - Hướng nhìn đầu (MediaPipe Face)
   - Vị trí tay (MediaPipe Hands)

3. Phân loại thành **5 cấp độ nguy hiểm**: An toàn → Phone visible → Holding → Distracted/Calling → Texting.

4. **Chống nhiễu** bằng Temporal Filter — loại bỏ false alarm, giữ kết quả ổn định.

5. **Leo thang cảnh báo** theo thời gian — càng cầm phone lâu, cảnh báo càng nghiêm trọng.

6. **Hiệu chuẩn camera** tự động — thích ứng với mọi vị trí đặt camera.

7. **Xử lý real-time** đạt 10-14 FPS trên CPU thông thường.

---

## 🎤 8.2 Đóng góp chính (Slide: Đóng góp)

Em muốn nhấn mạnh **6 đóng góp kỹ thuật** chính của đề tài:

**Đóng góp 1 — Dual-backend:** Hệ thống hỗ trợ cả `.pt` và `.onnx` bằng 1 interface duy nhất. Lập trình viên chỉ cần đổi tên file, không cần sửa code.

**Đóng góp 2 — ONNX Native:** Em tự viết hoàn toàn phần preprocessing (letterbox) và postprocessing (NMS) bằng numpy thuần — không cần cài PyTorch. Điều này giảm **2GB** dependencies.

**Đóng góp 3 — Concurrent Execution:** 3 module AI chạy song song, tăng FPS ~40%.

**Đóng góp 4 — Camera Calibration:** Tính năng chưa có ở phiên bản trước. Cho phép hệ thống thích ứng với mọi góc camera.

**Đóng góp 5 — 3 Fixes thực tế:**
- **Fix A**: Hand-only fallback — phát hiện phone bị che khuất
- **Fix B**: Pitch suppresses Yaw — tránh false trigger khi cúi đầu
- **Fix C**: Fast-drop — reset nhanh khi tài xế bỏ phone

**Đóng góp 6 — Stateless Risk Engine:** Chỉ 63 dòng code, logic rõ ràng, dễ test, dễ mở rộng.

---

## 🎤 8.3 Hạn chế (Slide: Hạn chế)

Em xin thành thật trình bày những hạn chế hiện tại:

**Hạn chế 1 — Ánh sáng:** Hệ thống hoạt động tốt trong điều kiện ánh sáng đủ (ban ngày, có đèn xe). Nhưng trong điều kiện tối (ban đêm, không có đèn nội thất), hiệu suất giảm đáng kể — cả YOLO và MediaPipe đều phụ thuộc vào ảnh có đủ sáng.

Giải pháp tiềm năng: Sử dụng camera **hồng ngoại** (IR camera) — loại camera hoạt động trong bóng tối.

**Hạn chế 2 — FPS trên CPU:** Hiện tại đạt ~10-14 FPS trên CPU. Đủ dùng nhưng chưa thực sự "mượt". Nếu cần FPS cao hơn, cần GPU.

**Hạn chế 3 — Scope giới hạn:** Chỉ test với 4 góc camera, 1 tài xế, 1 loại xe. Chưa test rộng rãi trên nhiều loại xe, nhiều người lái, nhiều loại camera khác nhau.

**Hạn chế 4 — False positive:** Đôi khi các vật thể có hình dạng tương tự điện thoại (ví, remote xe, máy tính bảng nhỏ) có thể bị detect nhầm là phone.

**Hạn chế 5 — Chưa có âm thanh:** Cảnh báo hiện tại chỉ qua text và màu sắc trên web. Chưa tích hợp cảnh báo bằng **âm thanh** — mà đây mới là cách cảnh báo hiệu quả nhất cho tài xế (vì tài xế đang nhìn đường, không phải nhìn web).

---

## 🎤 8.4 Hướng phát triển (Slide: Future Work)

Về hướng phát triển, em chia thành 3 giai đoạn:

### Ngắn hạn (có thể làm ngay):

- **GPU acceleration**: Tích hợp CUDA cho YOLO, hoặc chuyển sang TensorRT → tăng FPS lên 30+ trên GPU.
- **Thêm cảnh báo âm thanh**: Text-to-Speech hoặc buzzer → tài xế nghe được ngay.
- **Thêm hành vi**: Phát hiện **buồn ngủ** (mắt nhắm lâu — dùng thêm từ Face Mesh), **hút thuốc** (detect vật thể mới), **không thắt dây an toàn**.

### Trung hạn:

- **Multi-camera**: Hỗ trợ giám sát nhiều xe cùng lúc trên 1 server.
- **Edge deployment**: Triển khai trên thiết bị nhỏ gọn như **Jetson Nano** (NVIDIA) hoặc **Raspberry Pi** — gắn trực tiếp trên xe, chạy độc lập mà không cần laptop.
- **Cloud dashboard**: Tổng hợp dữ liệu từ nhiều xe lên cloud cho đội xe lớn (công ty vận tải).

### Dài hạn:

- **End-to-end Learning**: Khi đã thu thập đủ dữ liệu hành vi từ hệ thống Rule-based, có thể dùng dữ liệu đó để **train model ML** thay thế Rule-based → xử lý các hành vi phức tạp hơn mà luật không diễn tả được.
- **V2X Integration**: Tích hợp với hệ thống giao thông thông minh.

---

## 🎤 8.5 Lời kết

Tóm lại, đề tài này đã chứng minh rằng việc xây dựng một hệ thống giám sát hành vi tài xế real-time là **hoàn toàn khả thi** chỉ với:
- 1 chiếc camera USB bình thường
- 1 chiếc máy tính có CPU
- Các công nghệ AI mã nguồn mở (YOLOv8, MediaPipe, ONNX Runtime)

Hệ thống không cần phần cứng đắt tiền, không cần GPU, không cần cloud — hoàn toàn có thể chạy **offline, trên xe**.

Em xin cảm ơn thầy/cô đã lắng nghe. Em sẵn sàng trả lời câu hỏi ạ.

---

## 🎤 Chuẩn bị Q&A (Không đọc ra — tự ôn)

### Câu 1: "Tại sao chọn Rule-based thay vì ML cho Risk Engine?"
→ Vì 5 cấp độ hành vi có logic rõ ràng, diễn tả được bằng luật. Rule-based explainable, không cần labeled behavior data, latency ~0.01ms, dễ tinh chỉnh. ML là hướng phát triển khi đã có đủ data.

### Câu 2: "ONNX có khác nhiều so với PT không?"
→ Giảm 1-3% accuracy, nhưng triển khai nhẹ hơn ~2GB. Trade-off chấp nhận được.

### Câu 3: "Hoạt động ban đêm?"
→ Hiện tại giảm hiệu suất. Giải pháp: Camera IR.

### Câu 4: "Temporal Filter có gây delay?"
→ Delay ~1-3 giây giai đoạn monitoring (cho benefit of the doubt). Khi đã alert thì ổn định. Fast-drop giảm delay khi bỏ phone xuống ~1.2 giây.

### Câu 5: "Calibration bắt buộc không?"
→ Không bắt buộc, có auto-calibrate. Manual chính xác hơn.

### Câu 6: "Tài xế che camera?"
→ Face = None → head_looking_road = None → classify conservative (Level 2). An toàn nhưng không tối ưu.

### Câu 7: "Sao không dùng PnP cho Head Pose?"
→ PnP cần focal length chính xác, phải calibrate từng camera. Ratio-based đơn giản hơn, hoạt động với mọi camera, đủ tốt cho bài toán binary (nhìn đường / không).

### Câu 8: "phone_held = True nhưng thực tế tay không cầm phone?"
→ Có thể xảy ra khi phone lớn trên frame (heuristic fallback). Đây là trade-off: chấp nhận 1 ít false positive để giảm false negative (bỏ sót). Trong bài toán an toàn, bỏ sót nguy hiểm hơn báo nhầm.

### Câu 9: "Tại sao dùng ThreadPoolExecutor chứ không phải multiprocessing?"
→ Vì các module AI đều là I/O-bound (chờ inference engine trả kết quả) chứ không phải CPU-bound thuần. ThreadPoolExecutor đủ hiệu quả và đơn giản hơn multiprocessing (không cần serialize data giữa processes).

### Câu 10: "Model YOLO detect những class nào?"
→ Model fine-tuned chỉ detect 1 class: "phone". Model COCO gốc có 80 classes nhưng hệ thống chỉ quan tâm class "cell phone" (class 67).
