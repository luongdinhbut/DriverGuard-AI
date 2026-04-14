# 📝 SCRIPT THUYẾT TRÌNH — PHẦN 6: MODULES AI (CHI TIẾT CODE)

---

## 🎤 Mở đầu phần 6

Phần trước em đã trình bày **logic** hoạt động. Bây giờ em xin đi sâu vào **chi tiết kỹ thuật** của từng module AI và các kỹ thuật tối ưu đã áp dụng.

---

## 🎤 6.1 Phone Detector — Dual Backend (Slide: Phone Detector)

Hệ thống của em hỗ trợ **2 backend** cho YOLO chỉ bằng 1 interface thống nhất.

```python
# Người dùng chỉ cần:
detector = PhoneDetector("best.pt")     # → tự dùng Ultralytics
detector = PhoneDetector("best.onnx")   # → tự dùng ONNX Runtime
```

Bên trong, file `phone_detector.py` kiểm tra đuôi file:
- `.pt` → tạo `_UltralyticsBackend` (dùng thư viện Ultralytics chính chủ)
- `.onnx` → tạo `PhoneDetectorONNX` (backend tự viết hoàn toàn)

Cả 2 backend đều có cùng method: `detect(frame)` và `detect_batch(frames)`.

### ONNX Backend tự viết — Tại sao?

Câu hỏi: Ultralytics cũng hỗ trợ ONNX mà, sao em phải tự viết?

Trả lời: Vì nếu dùng Ultralytics để load ONNX, vẫn phải cài **toàn bộ** package Ultralytics + PyTorch (~2GB). Mất ý nghĩa của việc dùng ONNX.

Em tự viết backend ONNX chỉ dùng **onnxruntime** + **numpy** — tổng dependencies khoảng **50MB** thay vì **2GB**.

### Preprocessing tự viết (Letterbox):

YOLO yêu cầu ảnh đầu vào phải là **640×640**. Nhưng ảnh gốc từ camera thường là 1280×720, 1920×1080... Nếu resize trực tiếp sẽ **méo tỷ lệ** → phát hiện sai.

Giải pháp: **Letterbox resize** — giữ nguyên tỷ lệ, thêm padding (viền xám) cho vừa 640×640.

```
Ảnh gốc 1920×1080 → resize giữ tỷ lệ → 640×360
                   → padding trên/dưới 140px → 640×640
```

Sau khi detect, tọa độ bounding box phải **map ngược** lại về pixel gốc bằng cách trừ padding và chia ratio.

### NMS tự viết (Non-Maximum Suppression):

YOLO output ra **hàng nghìn** bounding box tiềm năng cho mỗi ảnh. Nhiều box chồng chéo lên nhau. NMS giữ lại box tốt nhất:

```
1. Sắp xếp tất cả boxes theo confidence (cao → thấp)
2. Lấy box confidence cao nhất → giữ
3. So sánh box đó với tất cả box còn lại:
   - Nếu IoU (Intersection over Union) > 0.45 → xóa (bị trùng)
   - Nếu IoU ≤ 0.45 → giữ (vị trí khác, vật thể khác)
4. Lặp lại bước 2-3 cho đến khi hết box
```

Em viết NMS bằng numpy thuần — không phụ thuộc thư viện nào.

### Tự nhận diện class "phone":

Model COCO gốc gọi phone là "cell phone" (class 67). Model fine-tuned gọi là "phone" (class 0). Hệ thống tự kiểm tra metadata model và nhận diện:

```python
PHONE_CLASS_NAMES = {"phone", "cell phone", "cellphone", "mobile phone"}
```

Bất kể model nào, miễn class name nằm trong danh sách trên → hệ thống nhận ra.

---

## 🎤 6.2 Face Analyzer (Slide: Face Analyzer)

File `face_analyzer.py` sử dụng **MediaPipe Tasks API** — đây là phiên bản mới nhất, thay thế `mp.solutions` cũ (đã bị deprecate).

### Tasks API khác gì Solutions cũ?

**Solutions cũ** (em KHÔNG dùng):
```python
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(...)
```

**Tasks API** (em dùng):
```python
from mediapipe.tasks.python import vision
landmarker = vision.FaceLandmarker.create_from_options(options)
```

Khác biệt chính:
- Tasks API yêu cầu **file model riêng** (`face_landmarker.task`) — không bundle sẵn trong pip
- Hỗ trợ **VIDEO mode** (tracking liên tục, mượt hơn) thay vì chỉ IMAGE mode
- Chuẩn hóa hơn, ổn định hơn

### VIDEO mode:

Em chọn `running_mode = VIDEO` thay vì `IMAGE`. Khác biệt:
- **IMAGE mode**: Mỗi frame detect độc lập, không tracking → face có thể nhảy qua lại
- **VIDEO mode**: Kết quả frame trước được dùng để **tracking** → mượt hơn, nhanh hơn, ít nhảy hơn

Nhưng VIDEO mode yêu cầu **timestamp tăng dần** — em tự tạo bộ đếm `self._frame_ts_ms += 33` (giả lập 30 FPS).

### Fix B — Pitch suppresses Yaw:

Đây là bug em phát hiện khi test thực tế. Khi tài xế **cúi đầu mạnh** (ví dụ nhìn xuống phone trên đùi), khoảng cách mũi → tai bị thay đổi không đều do góc nhìn → yaw_score bị **méo**, cho ra giá trị lớn dù tài xế không quay đầu.

Hậu quả: Tài xế cúi đầu nhắn tin → hệ thống báo "quay đầu" (Level 3 distracted) thay vì "nhắn tin" (Level 4 texting). **Sai level!**

Fix: Khi pitch_score vượt ngưỡng (đang cúi) → ép yaw_score = 0:

```python
if pitch_score >= 0.18:    # đang cúi
    yaw_score = 0.0         # bỏ qua yaw, chỉ xét pitch
```

Kết quả: Cúi đầu → chỉ pitch trigger → head_looking_road = False → kết hợp phone_held + phone ở thấp → Level 4 Texting. **Đúng!**

*→ Nếu thầy/cô hỏi "Làm sao em phát hiện ra bug này?": Em có một Debug Panel trong test_pipeline.py hiển thị giá trị yaw_score, pitch_score, head_looking_road... theo thời gian thực. Khi nhìn thấy yaw tăng vô nghĩa lúc cúi đầu, em biết đó là cross-axis interference.*

---

## 🎤 6.3 Hand Analyzer (Slide: Hand Analyzer)

Tương tự Face, Hand Analyzer dùng **MediaPipe Tasks API** — `HandLandmarker`.

- Model: `hand_landmarker.task` (7.5 MB)
- Detect tối đa **2 tay** cùng lúc
- Output: 21 landmarks → em tính bounding box và tâm tay

### Vai trò chính:

Hand Analyzer cung cấp **tâm bàn tay** → Feature Builder tính khoảng cách tay → phone → xác định `phone_held`.

Ngoài ra, Hand Analyzer còn phục vụ **Hand-only Fallback** (Fix A): Khi YOLO miss phone, nếu tay ở vị trí đáng ngờ → vẫn ghi nhận phone_held.

### Hạn chế của MediaPipe Hands:

Em muốn thành thật chia sẻ: MediaPipe Hands **không phải lúc nào cũng detect được tay**, đặc biệt khi:
- Tay bị khuất bởi phone (phone che tay)
- Ánh sáng yếu / ngược sáng
- Tay ở rìa frame

Đó là lý do em có nhiều fallback heuristic để bù đắp.

---

## 🎤 6.4 Các kỹ thuật tối ưu (Slide: Optimization)

### A. Concurrent Execution

*→ Đã giải thích ở phần Kiến trúc, nhắc lại ngắn gọn:*

3 module AI chạy song song bằng `ThreadPoolExecutor(max_workers=3)`. Mỗi module là 1 thread. Khi cả 3 xong mới chuyển sang Feature Builder.

Kết quả: Latency giảm **~40%** so với chạy tuần tự.

### B. Dynamic Batching

File `dynamic_batcher.py` cung cấp 2 tính năng:

**Adaptive Batch Sizer**: Tự điều chỉnh batch size dựa trên latency thực tế:
- Nếu mỗi frame xử lý **nhanh hơn target** (ví dụ target 33ms, thực tế chỉ 20ms) → tăng batch size để tận dụng sức mạnh phần cứng
- Nếu **chậm hơn target** → giảm batch size để giảm delay

**Dynamic Batch Stream Processor**: Gom nhiều frame thành batch trước khi đưa vào YOLO. YOLO batch inference nhanh hơn nhiều so với chạy từng frame (do GPU xử lý song song nhiều ảnh cùng lúc).

### C. Tóm tắt pipeline chạy song song:

```
Frame 1 ────→ [YOLO ─┐
                      ├─ max latency ─→ Feature → Risk → Temporal → Output
               Face ─┤
               Hand ─┘
               
Frame 2 ────→ [YOLO ─┐
                      ├─ ... → Output
               Face ─┤
               Hand ─┘
```

Mỗi frame được xử lý hoàn toàn qua pipeline, kết quả ra ngay.

*→ Chuyển sang Phần 7: Kết quả thực nghiệm*
