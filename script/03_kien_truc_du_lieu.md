# 📝 SCRIPT THUYẾT TRÌNH — PHẦN 3: KIẾN TRÚC & DỮ LIỆU

---

## 🎤 Tổng quan kiến trúc (Slide: Pipeline Diagram)

Bây giờ em xin trình bày kiến trúc tổng thể của hệ thống. Thầy/cô nhìn vào sơ đồ trên slide — em sẽ giải thích từng bước.

Hãy tưởng tượng mỗi giây, camera gửi vào hệ thống khoảng 15-30 tấm ảnh (frame). Mỗi tấm ảnh được xử lý qua **6 bước tuần tự**:

### Bước 1 — Phone Detector (YOLOv8)
Ảnh được đưa vào model YOLOv8. Model trả lời câu hỏi: **"Trong ảnh này có điện thoại không? Nếu có, nó ở vị trí nào?"**

Output: Một bounding box (hình chữ nhật) bao quanh phone, kèm confidence score (độ tự tin). Ví dụ: "Phone ở tọa độ (120, 350) đến (200, 450), confidence 87%".

### Bước 2 — Face Analyzer (MediaPipe)
Cùng tấm ảnh đó (đã chuyển sang RGB), được đưa vào MediaPipe Face Mesh. Trả lời: **"Tài xế đang nhìn đâu?"**

Output: Tâm mặt, vị trí 2 tai, yaw_score (quay đầu), pitch_score (cúi đầu).

### Bước 3 — Hand Analyzer (MediaPipe)
Cùng tấm ảnh, đưa vào MediaPipe Hands. Trả lời: **"Tay tài xế ở đâu?"**

Output: Tâm mỗi bàn tay, bounding box, nhãn trái/phải.

**Điểm đặc biệt**: 3 bước trên chạy **SONG SONG** cùng lúc (concurrent), không chạy tuần tự. Em sẽ giải thích lý do ở phần tối ưu.

### Bước 4 — Feature Builder
Nhận output thô từ 3 module trên và **chuẩn hóa** thành một bộ đặc trưng thống nhất. Ví dụ:
- Khoảng cách phone → tay = 0.15 (15% chiều rộng frame) → nhỏ hơn ngưỡng 0.22 → `phone_held = True` (tay đang cầm phone)
- Yaw_score = 0.30 → lớn hơn ngưỡng 0.25 → `head_looking_road = False` (không nhìn đường)

### Bước 5 — Risk Engine
Nhận bộ đặc trưng đã chuẩn hóa và **phân loại** hành vi thành 1 trong 5 cấp độ (Level 0-4). Đây là bộ não quyết định, hoạt động bằng Rule-based.

### Bước 6 — Temporal Filter
Nhận kết quả phân loại và **làm mượt** — chống hiện tượng alert nhấp nháy — đồng thời quyết định **có nên cảnh báo** không và cảnh báo ở mức nào.

### Output cuối cùng → Web Dashboard
Toàn bộ kết quả (risk level, alert message, bbox phone...) được gửi lên **Web Dashboard** để người quản lý xem theo thời gian thực.

---

## 🎤 Concurrent Execution — Tại sao quan trọng?

Em muốn nhấn mạnh bước 1, 2, 3 chạy song song. Tại sao?

Giả sử YOLO mất 80ms, Face mất 30ms, Hand mất 25ms:
- Nếu chạy **tuần tự**: 80 + 30 + 25 = **135ms** → FPS = 7 (chậm)
- Nếu chạy **song song**: max(80, 30, 25) = **80ms** → FPS = 12 (nhanh hơn 40%)

Em sử dụng **ThreadPoolExecutor** của Python với 3 worker threads — mỗi module chạy trên 1 thread riêng. Khi cả 3 xong, mới chuyển sang bước 4.

---

## 🎤 Cấu trúc thư mục (Slide: Directory Structure)

Hệ thống được tổ chức thành 3 phần chính:

**Thư mục `inference/`** — Chứa toàn bộ code AI:
- `phone_detector.py` — Wrapper YOLO (tự chọn backend .pt hoặc .onnx)
- `phone_detector_onnx.py` — Backend ONNX thuần (tự viết NMS)
- `face_analyzer.py` — MediaPipe Face Mesh
- `hand_analyzer.py` — MediaPipe Hands
- `feature_builder.py` — Chuẩn hóa đặc trưng
- `risk_engine.py` — Phân loại Risk Level
- `temporal_filter.py` — Chống nhiễu + escalation
- `calibration.py` — Calibrate camera
- `config.py` — Tất cả ngưỡng ở 1 file duy nhất (dễ chỉnh)

**Thư mục `web/`** — Giao diện web:
- `backend/` — Flask API server
- `frontend/` — HTML + CSS + JS (3 trang)

**Thư mục `models/`** — Chứa pretrained models:
- `face_landmarker.task` — Model Face MediaPipe (3.6 MB)
- `hand_landmarker.task` — Model Hand MediaPipe (7.5 MB)

File `config.py` là **bảng điều khiển** duy nhất — khi muốn tinh chỉnh độ nhạy, chỉ cần thay đổi các số trong file này mà không cần sửa bất kỳ code logic nào.

---

## 🎤 Dữ liệu huấn luyện (Slide: Dataset)

Về dữ liệu huấn luyện cho model YOLO, em tự thu thập và gán nhãn.

### Nguồn dữ liệu:
Em đã chụp ảnh và trích frame từ video tài xế sử dụng điện thoại trong xe, từ **4 góc nhìn** khác nhau:

1. **Góc dashcam** — camera đặt trên taplo hướng vào cabin (phổ biến nhất)
2. **Góc bên hông** — camera ở bên cửa tài xế
3. **Góc trên xuống** — camera trên trần xe
4. **Góc chính diện** — camera phía trước mặt tài xế

Tại sao cần nhiều góc? Vì mỗi xe đặt camera ở vị trí khác nhau. Nếu chỉ train với 1 góc, model sẽ không nhận ra phone khi camera đặt ở góc khác.

### Gán nhãn:
Em sử dụng format **YOLO** — mỗi ảnh có 1 file `.txt` ghi tọa độ phone:
```
0 0.45 0.62 0.08 0.15
```
Nghĩa là: class 0 (phone), tâm phone ở 45% chiều ngang và 62% chiều cao frame, bounding box rộng 8% và cao 15%.

### Chia tập dữ liệu:
- **Train**: ~70-80% ảnh → Để YOLO học
- **Validation**: ~15-20% → Để đo lường trong quá trình train
- **Test**: ~5-10% → Để đánh giá cuối cùng (chưa bao giờ thấy)

---

## 🎤 Dữ liệu kiểm thử (Slide: Test Videos)

Ngoài tập ảnh test, em cũng chuẩn bị **5 video** với các kịch bản khác nhau:

- **Video 1**: Tài xế cầm phone nói chuyện → test khả năng detect calling
- **Video 2**: Tài xế nhắn tin cúi đầu → test khả năng detect texting
- **Video 3**: Phone nằm trên taplo, không ai cầm → test phân biệt phone_visible vs holding
- **Video 4**: Tài xế lái bình thường, không có phone → test false positive (báo nhầm)
- **Video 5**: Kịch bản hỗn hợp → test chuyển đổi giữa các level

Các video này giúp em đánh giá hệ thống một cách toàn diện trên nhiều tình huống thực tế.

*→ Chuyển sang Phần 4: Quá trình Huấn luyện*
