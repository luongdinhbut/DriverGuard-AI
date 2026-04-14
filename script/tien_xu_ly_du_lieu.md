# 📝 SCRIPT THUYẾT TRÌNH — TIỀN XỬ LÝ DỮ LIỆU ĐẦU VÀO (PREPROCESSING)

> Phần này mô tả chi tiết **từng bước** tiền xử lý mà hệ thống thực hiện trên dữ liệu đầu vào (frame ảnh từ camera) trước khi đưa vào các model AI.

---

## Tổng quan luồng tiền xử lý

```
Camera (ảnh thô BGR, resolution bất kỳ)
  │
  ▼
┌─────────────────────────────────────┐
│  BƯỚC 1: Chuyển không gian màu     │  BGR → RGB
│          (cho MediaPipe)            │
└────────────────┬────────────────────┘
                 │
     ┌───────────┼────────────────┐
     │           │                │
     ▼           ▼                ▼
┌─────────┐ ┌─────────┐   ┌──────────┐
│ BƯỚC 2  │ │ BƯỚC 5  │   │ BƯỚC 5   │
│Letterbox│ │numpy →  │   │numpy →   │
│ Resize  │ │mp.Image │   │mp.Image  │
│640×640  │ │(Face)   │   │(Hand)    │
├─────────┤ └─────────┘   └──────────┘
│ BƯỚC 3  │
│Normalize│
│ [0,1]   │
├─────────┤
│ BƯỚC 4  │
│HWC→CHW  │
│Transpose│
└─────────┘
     │           │                │
     ▼           ▼                ▼
   YOLO      MediaPipe        MediaPipe
  Inference   Face Mesh        Hands
     │           │                │
     └───────────┼────────────────┘
                 ▼
┌─────────────────────────────────────┐
│  BƯỚC 6: Calibration Correction    │  Trừ baseline yaw/pitch
└────────────────┬────────────────────┘
                 ▼
┌─────────────────────────────────────┐
│  BƯỚC 7: Feature Normalization     │  Chuẩn hóa khoảng cách
│          (theo kích thước frame)    │  pixel → tỷ lệ [0, 1]
└────────────────┬────────────────────┘
                 ▼
           Risk Engine
         (phân loại hành vi)
```

---

## BƯỚC 1: Chuyển Không Gian Màu — BGR → RGB

### Vị trí code:
```python
# inference/main_pipeline.py, dòng 154
frame_rgb = frame[:, :, ::-1].copy()
```

### Tại sao cần?

Camera và thư viện OpenCV mặc định trả ảnh ở định dạng **BGR** (Blue-Green-Red) — tức là thứ tự kênh màu là Xanh dương → Xanh lá → Đỏ.

Nhưng MediaPipe (cả Face và Hands đều) yêu cầu ảnh đầu vào phải ở định dạng **RGB** (Red-Green-Blue) — thứ tự: Đỏ → Xanh lá → Xanh dương.

Nếu không chuyển đổi, MediaPipe sẽ hiểu nhầm Đỏ thành Xanh dương và ngược lại → kết quả detect sai hoàn toàn.

### Cách chuyển:

```python
frame_rgb = frame[:, :, ::-1]
# Giải thích:
#   frame.shape = (H, W, 3)  →  3 kênh: [B, G, R]
#   [:, :, ::-1]  →  đảo ngược kênh cuối: [R, G, B]
#   .copy()       →  tạo bản sao mới trong bộ nhớ (tránh lỗi reference)
```

### Hình dung trực quan:

```
BGR (OpenCV):                    RGB (MediaPipe):
Pixel gốc: [120, 200, 50]   →   Pixel sau: [50, 200, 120]
             B    G    R                      R    G    B
```

### Lưu ý:
- YOLO (cả PT và ONNX) nhận ảnh **BGR** — không cần chuyển.
- MediaPipe (Face + Hands) nhận ảnh **RGB** — cần chuyển.
- Vì vậy trong pipeline, frame BGR gốc được giữ cho YOLO, còn frame_rgb được tạo riêng cho MediaPipe.

---

## BƯỚC 2: Letterbox Resize — Chuẩn Hóa Kích Thước Ảnh

### Vị trí code:
```python
# inference/phone_detector_onnx.py, dòng 171-203
def _preprocess(self, frame):
    ...
```

### Tại sao cần?

Model YOLO yêu cầu ảnh đầu vào phải có kích thước cố định **640 × 640 pixel**. Nhưng camera trả ảnh với resolution bất kỳ:
- Camera 720p: 1280 × 720
- Camera 1080p: 1920 × 1080
- Camera 4K: 3840 × 2160

Nếu resize trực tiếp từ 1920×1080 về 640×640 → ảnh bị **méo tỷ lệ** (nén ngang, vật thể bị bóp) → YOLO phát hiện sai.

### Giải pháp: Letterbox Resize

Letterbox giữ nguyên tỷ lệ khung hình, thêm **padding** (viền xám) vào phần thừa:

```
Ảnh gốc: 1920 × 1080 (tỷ lệ 16:9)
                                                    
┌────────────────────────┐       ┌──────────────┐
│                        │       │ ██████████████│ ← padding xám (114)
│                        │       │              │
│    Ảnh gốc 16:9        │  →→→  │  Ảnh resize  │  640 × 360
│                        │       │   giữ tỷ lệ  │
│                        │       │              │
│                        │       │ ██████████████│ ← padding xám (114)
└────────────────────────┘       └──────────────┘
      1920 × 1080                    640 × 640
```

### Các bước chi tiết:

```python
# 1. Tính tỷ lệ scale
ratio = min(640 / 1920, 640 / 1080)   # = min(0.333, 0.593) = 0.333

# 2. Resize giữ tỷ lệ
new_w = int(1920 × 0.333) = 640
new_h = int(1080 × 0.333) = 360

# 3. Tính padding
pad_w = (640 - 640) // 2 = 0    pixel (trái/phải)
pad_h = (640 - 360) // 2 = 140  pixel (trên/dưới)

# 4. Tạo canvas xám 640×640 và paste ảnh resize vào giữa
canvas = np.full((640, 640, 3), 114, dtype=np.uint8)  # 114 = màu xám chuẩn YOLO
canvas[140:500, 0:640] = ảnh_resize
```

### Tại sao padding màu 114?

Giá trị **114** (xám nhạt) là quy ước chuẩn của YOLO trong quá trình training. Model đã được train với padding 114, nên inference cũng phải dùng 114 để kết quả nhất quán. Nếu dùng padding đen (0) hoặc trắng (255), confidence có thể giảm.

### Sau khi detect — Map ngược tọa độ:

YOLO trả bounding box trên ảnh 640×640 đã padding. Cần **map ngược** về ảnh gốc:

```python
# Tọa độ trên ảnh padded: x1_pad, y1_pad
x1_gốc = (x1_pad - pad_w) / ratio
y1_gốc = (y1_pad - pad_h) / ratio
```

---

## BƯỚC 3: Normalize — Chuẩn Hóa Giá Trị Pixel

### Vị trí code:
```python
# inference/phone_detector_onnx.py, dòng 199
blob = canvas.astype(np.float32) / 255.0
```

### Tại sao cần?

Ảnh gốc có giá trị pixel từ **0 đến 255** (integer). Model YOLO yêu cầu giá trị từ **0.0 đến 1.0** (float).

```
Pixel gốc:   [120, 200, 50]  (uint8, range 0-255)
        ↓  chia 255
Pixel chuẩn: [0.47, 0.78, 0.20]  (float32, range 0.0-1.0)
```

### Tại sao chuẩn hóa?

- Neural network hoạt động tốt hơn khi input nằm trong khoảng nhỏ (0-1 hoặc -1 đến 1).
- Giá trị lớn (0-255) có thể gây ra **gradient explosion** trong quá trình training.
- Model YOLO đã được train với dữ liệu normalized → inference cũng phải normalize.

---

## BƯỚC 4: Transpose — Đổi Thứ Tự Chiều

### Vị trí code:
```python
# inference/phone_detector_onnx.py, dòng 200-201
blob = blob.transpose(2, 0, 1)      # HWC → CHW
blob = blob[np.newaxis, ...]         # CHW → NCHW
```

### Tại sao cần?

OpenCV/numpy lưu ảnh dạng **HWC** (Height, Width, Channels):
```
Ví dụ ảnh 640×640 RGB:
shape = (640, 640, 3)
         H    W    C
```

YOLO ONNX yêu cầu input dạng **NCHW** (Batch, Channels, Height, Width):
```
shape = (1, 3, 640, 640)
         N  C   H    W
```

### Bước chuyển:

```
Bước 1: HWC → CHW
  (640, 640, 3) → transpose(2, 0, 1) → (3, 640, 640)
  
  Tại sao? Vì deep learning framework (PyTorch, ONNX) đặt kênh màu
  ĐẦU TIÊN (Channel-first). Còn OpenCV đặt kênh cuối (Channel-last).

Bước 2: CHW → NCHW  
  (3, 640, 640) → thêm chiều batch → (1, 3, 640, 640)
  
  N = batch size = 1 (xử lý 1 ảnh). Nếu batch 4 ảnh → N = 4.
```

### Minh họa:

```
HWC (OpenCV hiểu):            CHW (YOLO hiểu):
┌──────────────┐               ┌──────────────┐
│ R  G  B      │               │ TOÀN BỘ R    │  ← Channel 0
│ R  G  B      │               │ TOÀN BỘ R    │
│ ...          │    Transpose  │ ...          │
│ R  G  B      │  ──────────→  ├──────────────┤
│              │               │ TOÀN BỘ G    │  ← Channel 1
│  640×640     │               │ ...          │
│  pixels      │               ├──────────────┤
│              │               │ TOÀN BỘ B    │  ← Channel 2
└──────────────┘               │ ...          │
                               └──────────────┘
```

---

## BƯỚC 5: Chuyển Đổi Format Cho MediaPipe

### Vị trí code:
```python
# inference/face_analyzer.py, dòng 75-78
mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=frame_rgb,
)
```

### Tại sao cần?

MediaPipe Tasks API không nhận trực tiếp numpy array. Cần bọc (wrap) trong đối tượng `mp.Image` với format `SRGB` (Standard RGB).

Bước này rất đơn giản — chỉ là đổi kiểu dữ liệu, không thay đổi nội dung ảnh. Nhưng nếu thiếu bước này, MediaPipe sẽ báo lỗi.

### Áp dụng cho cả:
- **Face Analyzer** (face_analyzer.py dòng 75-78)
- **Hand Analyzer** (hand_analyzer.py dòng 63-66)

Cả 2 đều nhận `frame_rgb` (đã chuyển ở Bước 1) và bọc trong `mp.Image`.

---

## BƯỚC 6: Calibration Correction — Hiệu Chuẩn Góc Camera

### Vị trí code:
```python
# inference/feature_builder.py, dòng 142
yaw_score, pitch_score = apply_calibration(raw_yaw, raw_pitch, calibration)

# inference/calibration.py, dòng 47-66
def apply_calibration(yaw_score, pitch_score, calibration):
    yaw_delta   = yaw_score   - calibration.yaw_baseline
    pitch_delta = pitch_score - calibration.pitch_baseline
    return yaw_delta, pitch_delta
```

### Tại sao cần?

Mỗi xe đặt camera ở vị trí khác nhau. Khi tài xế nhìn thẳng đường:
- Camera đặt hơi lệch trái → yaw_score = +0.08 (hệ thống nghĩ quay phải)
- Camera đặt hơi cao → pitch_score = +0.05 (hệ thống nghĩ cúi đầu)

Nếu không calibrate, những sai lệch nhỏ này tích lũy → **false positive** (báo nhầm "không nhìn đường" khi thực tế đang nhìn).

### Cách hoạt động:

```
TRƯỚC calibrate:
  Nhìn thẳng → yaw_raw = +0.08
  Ngưỡng = 0.25
  |0.08| < 0.25 → OK, nhưng "headroom" chỉ còn 0.17

SAU calibrate:
  Baseline = +0.08
  yaw_calibrated = 0.08 - 0.08 = 0.00
  Ngưỡng = 0.25
  |0.00| < 0.25 → OK, headroom = 0.25 (chính xác hơn!)
```

### Kết quả: Sau calibrate, mọi giá trị yaw/pitch được **center** về 0 khi nhìn thẳng → ngưỡng hoạt động chính xác bất kể góc camera.

---

## BƯỚC 7: Feature Normalization — Chuẩn Hóa Khoảng Cách

### Vị trí code:
```python
# inference/feature_builder.py, dòng 108
d = math.hypot(hcx - phone_cx, hcy - phone_cy) / W
#                                                 ↑
#                                          chia cho chiều rộng frame
```

### Tại sao cần?

Khoảng cách tính bằng **pixel** phụ thuộc vào resolution:
- Camera 720p (1280 wide): Tay cách phone 100 pixel → "gần"
- Camera 4K (3840 wide): Tay cách phone 100 pixel → "rất gần" (nhỏ hơn 3 lần so với frame)

Nếu so sánh trực tiếp pixel, cùng 1 ngưỡng sẽ cho kết quả khác nhau ở resolution khác nhau.

### Giải pháp: Chia cho chiều rộng frame

```
Chuẩn hóa:
  normalized_dist = khoảng_cách_pixel / frame_width

Ví dụ:
  Camera 720p: 100 / 1280 = 0.078  (7.8%)
  Camera 4K:   300 / 3840 = 0.078  (7.8%)
  → Cùng 1 giá trị → ngưỡng hoạt động nhất quán!
```

### Áp dụng cho:
- **phone → hand distance**: `< 0.22` → phone_held = True
- **phone → ear distance**: `< 0.12` → phone_near_ear = True
- **phone_bottom_relative**: dùng `frame_height` thay vì `frame_width`

---

## Tóm tắt toàn bộ 7 bước (cho slide)

| Bước | Tên | Input → Output | Phục vụ |
|------|-----|----------------|---------|
| 1 | BGR → RGB | BGR frame → RGB frame | MediaPipe cần RGB |
| 2 | Letterbox Resize | Resolution bất kỳ → 640×640 | YOLO cần kích thước cố định |
| 3 | Normalize | Pixel [0-255] → [0.0-1.0] | Neural network cần giá trị nhỏ |
| 4 | Transpose | HWC → NCHW | ONNX cần Channel-first |
| 5 | numpy → mp.Image | numpy array → MediaPipe format | MediaPipe API yêu cầu |
| 6 | Calibration | Raw yaw/pitch → Calibrated | Bù offset do góc camera |
| 7 | Feature Normalize | Pixel distance → Ratio [0-1] | Ngưỡng hoạt động mọi resolution |

> *Lưu ý khi thuyết trình: Bước 1-5 là tiền xử lý **hình ảnh** (image preprocessing). Bước 6-7 là tiền xử lý **đặc trưng** (feature preprocessing). Cả 2 đều cần thiết để hệ thống hoạt động với bất kỳ camera và resolution nào.*
