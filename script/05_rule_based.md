# 📝 SCRIPT THUYẾT TRÌNH — PHẦN 5: RULE-BASED (BỘ NÃO QUYẾT ĐỊNH)

---

## 🎤 Mở đầu phần 5

Phần này là **trái tim** của hệ thống — nơi mà các con số thô từ 3 module AI được biến thành **quyết định cụ thể**: tài xế đang làm gì, nguy hiểm ở mức nào, và có cần cảnh báo không.

Em chia phần này thành 5 thành phần nhỏ.

---

## 🎤 5.1 Feature Builder — Chuẩn hóa đặc trưng (Slide: Feature Builder)

Trước khi phân loại, em cần **quy đồng** output từ 3 module AI về cùng một ngôn ngữ.

Tại sao? Vì:
- YOLO trả về bounding box dạng **pixel** (ví dụ: x1=120, y1=350, x2=200, y2=450)
- MediaPipe trả về landmarks dạng **tỷ lệ** (ví dụ: x=0.45, y=0.62)
- Mỗi camera, mỗi video có **resolution khác nhau** (720p, 1080p, 4K...)

Nếu em so sánh trực tiếp pixel thì cùng 1 khoảng cách thực tế sẽ ra số pixel khác nhau ở resolution khác nhau. Vậy nên Feature Builder **chuẩn hóa tất cả về tỷ lệ 0.0 → 1.0** so với kích thước frame.

### Xác định "phone_held" — Tay có cầm phone không?

Cách tính rất đơn giản:

```
Bước 1: Lấy tâm phone (từ YOLO): phone_cx, phone_cy
Bước 2: Lấy tâm tay (từ MediaPipe Hands): hand_cx, hand_cy
Bước 3: Tính khoảng cách Euclidean:
         distance = √[(phone_cx - hand_cx)² + (phone_cy - hand_cy)²]
Bước 4: Chuẩn hóa theo chiều rộng frame:
         normalized_dist = distance / frame_width
Bước 5: So sánh với ngưỡng:
         Nếu normalized_dist < 0.22 → phone_held = True (đang cầm)
         Nếu normalized_dist ≥ 0.22 → phone_held = False (không cầm)
```

Con số **0.22** (22% chiều rộng frame) là ngưỡng em đã tinh chỉnh qua nhiều lần test trên video thực tế. Quá nhỏ → bỏ sót; quá lớn → báo nhầm.

### Xác định "phone_near_ear" — Phone gần tai?

Tương tự, em tính khoảng cách từ tâm phone đến vị trí tai (từ Face Mesh):

```
Tính khoảng cách phone → tai trái
Tính khoảng cách phone → tai phải
Lấy min (tai nào gần hơn)

Nếu min_distance < 0.12 (12% frame width) → phone_near_ear = True → CALLING
```

### Xác định "head_looking_road" — Có nhìn đường không?

Em lấy yaw_score và pitch_score đã tính ở Face Analyzer, rồi:

```
yaw_ok   = |yaw_score| < 0.25    (đầu không quay quá 25% sang ngang)
pitch_ok = pitch_score < 0.18     (đầu không cúi quá 18%)

head_looking_road = yaw_ok AND pitch_ok
```

Nếu cả 2 điều kiện đều thỏa → tài xế đang nhìn đường. Nếu bất kỳ điều kiện nào vi phạm → không nhìn đường.

### Tính "phone_bottom_relative" — Phone ở vùng nào?

Đây là đặc trưng giúp phân biệt **texting vs calling**:

```
phone_bottom_relative = (đáy_bbox_phone - tâm_mặt_y) / chiều_cao_frame
```

- Nếu **> 0** (dương) → Phone thấp hơn mặt → vùng **texting** (phone ở ngang ngực/đùi)
- Nếu **< 0** (âm) → Phone cao hơn mặt → vùng **calling** (phone ngang tai)

### Hai kỹ thuật Fallback quan trọng:

**Fallback 1 — Phone lớn → assume held:**
Khi tài xế cầm phone rất gần camera, phone chiếm diện tích lớn trên ảnh. Vấn đề: tay bị khuất **phía sau** phone → MediaPipe Hands không thấy tay → `phone_held = False` (sai!).

Giải pháp: Nếu phone chiếm **>8% diện tích frame** VÀ nằm ở **giữa frame** (15-85% chiều ngang) → hệ thống tự suy luận đây là phone đang được cầm. Vì nếu phone nằm thật trên taplo, nó thường ở rìa frame hoặc nhỏ hơn.

**Fallback 2 — Hand-only (Fix A):**
Ngược lại: YOLO không thấy phone (có thể phone bị che khuất hoặc góc xấu), nhưng MediaPipe thấy **tay ở vùng lái** bất thường (phía trước mặt, dưới tầm nhìn). Hệ thống suy luận: "Có tay ở vị trí đáng ngờ nhưng không thấy phone → có thể phone đang bị tay che" → vẫn ghi nhận `phone_held = True` với cờ `phone_occluded = True`.

*→ Nếu thầy/cô hỏi "Tại sao con số ngưỡng là 0.22, 0.12, 0.25, 0.18?": Đây là các giá trị em tinh chỉnh bằng thực nghiệm. Em chạy hệ thống trên nhiều video, mở Debug Panel (hiển thị giá trị thực tế real-time), và điều chỉnh cho đến khi kết quả phân loại chính xác nhất. Tất cả ngưỡng nằm trong 1 file `config.py` duy nhất — rất dễ thay đổi.*

---

## 🎤 5.2 Risk Engine — Phân loại 5 cấp độ (Slide: Decision Tree)

Sau khi Feature Builder cho ra bộ đặc trưng đã chuẩn hóa, Risk Engine **classify** bằng cây quyết định (decision tree):

*→ Trỏ vào sơ đồ trên slide và giải thích từng nhánh:*

**Câu hỏi 1: Có phone trong frame không?**
- **KHÔNG** → **Level 0: An toàn** ✅. Dừng ở đây, không cần kiểm tra gì thêm.
- **CÓ** → Tiếp tục hỏi câu hỏi 2.

**Câu hỏi 2: Tay có gần phone không? (phone_held)**
- **KHÔNG** → **Level 1: Phone Visible** 📱. Phone nằm trên xe (taplo, ghế phụ) nhưng không ai cầm. Vẫn ghi nhận để theo dõi.
- **CÓ** → Tiếp tục câu hỏi 3, 4.

**Câu hỏi 3: Phone ở vùng thấp VÀ không nhìn đường VÀ cầm phone?**
- **ĐÚNG** → **Level 4: Texting** 📝. Đây là cấp nguy hiểm **cao nhất**. Tài xế vừa cầm phone, vừa cúi đầu nhìn xuống, phone ở ngang đùi/ngực → đang nhắn tin hoặc lướt mạng.

**Câu hỏi 4: Phone gần tai VÀ cầm phone?**
- **ĐÚNG** → **Level 3: Calling** 📞. Đang gọi điện.

**Câu hỏi 5: Không nhìn đường VÀ cầm phone?**
- **ĐÚNG** → **Level 3: Distracted** ⚠️. Cầm phone và mất tập trung (nhưng phone không gần tai, không ở vùng texting).

**Câu hỏi 6: Cầm phone nhưng vẫn nhìn đường?**
- **ĐÚNG** → **Level 2: Holding** 🤚. Cầm phone nhưng vẫn nhìn đường — nguy hiểm ở mức trung bình.

Điểm quan trọng mà em muốn nhấn mạnh: **Level 4 được check TRƯỚC Level 3**. Tại sao? Vì texting nguy hiểm hơn calling — tài xế vừa không nhìn đường, vừa dùng tay thao tác. Nếu check calling trước, một số trường hợp texting sẽ bị classify nhầm thành calling.

### Stateless Design:

Risk Engine là **stateless** — nghĩa là mỗi frame được phân loại **độc lập**. Risk Engine không nhớ frame trước đó nói gì. Toàn bộ "bộ nhớ" nằm ở Temporal Filter (sẽ trình bày tiếp).

Tại sao stateless? Vì:
- Dễ **unit test** (đưa input vào, kiểm tra output, không phụ thuộc trạng thái)
- Dễ **debug** (mỗi frame nhìn độc lập, biết ngay sai ở đâu)
- Dễ **bảo trì** (thay đổi logic không sợ ảnh hưởng state cũ)
- Code chỉ có **63 dòng** — rất gọn gàng

---

## 🎤 5.3 Temporal Filter — Chống nhiễu (Slide: Smoothing)

Đây là phần giải quyết một vấn đề rất **thực tế**.

### Vấn đề:

YOLO không hoàn hảo. Có thể frame 1 detect phone, frame 2 miss, frame 3 detect lại, frame 4 miss... Nếu em cảnh báo trực tiếp theo raw output, alert sẽ **nhấp nháy liên tục**: BẬT → TẮT → BẬT → TẮT. Trải nghiệm người dùng rất tệ.

Ngoài ra, tài xế có thể vô tình cầm phone chỉ 0.5 giây (để nhét vào túi chẳng hạn) — trường hợp này không nên cảnh báo.

### Giải pháp: Time-Window Buffer

Temporal Filter giữ một **bộ nhớ đệm** (buffer) chứa kết quả phân loại của tất cả frame trong **2.5 giây** gần nhất.

Ví dụ ở 30 FPS, 2.5 giây = 75 frame. Buffer chứa 75 kết quả gần nhất.

```
Buffer: [0, 0, 2, 2, 2, 0, 2, 2, 2, 2, 0, 2, 2, ...]
         (1 = risk thấp, 2+ = risk cao)
```

Hệ thống đếm: Trong 75 frame, bao nhiêu frame có risk ≥ 2 (holding trở lên)?

```
high_risk_count = 55/75 = 73%
```

Ngưỡng trigger: **45%** (con số từ config.py).
73% > 45% → ✅ XÁC NHẬN: Hành vi nguy hiểm **thật sự** đang xảy ra, không phải nhiễu.

Nếu chỉ có vài frame ngẫu nhiên detect phone rồi mất → tỷ lệ sẽ thấp hơn 45% → KHÔNG trigger → không báo nhầm.

### Fast-drop (Fix C):

Còn khi tài xế bỏ phone xuống thì sao?

Nếu dùng buffer thuần, phải chờ 2.5 giây để buffer "trôi" hết data cũ rồi mới clear. Cảm giác sẽ rất lag — tài xế đã bỏ phone 2 giây rồi mà alert vẫn hiện.

Fix C: Nếu **5 frame liên tiếp cuối cùng** đều có risk = 0 (không thấy phone) → reset ngay lập tức, không chờ buffer.

```
Buffer: [2, 2, 2, 2, 2, 0, 0, 0, 0, 0]
                            ↑ 5 frame cuối đều = 0
                            → FAST DROP! Reset về safe ngay.
```

Ở tốc độ ~4 FPS, 5 frame tương đương khoảng **1.2 giây** — đủ nhanh.

---

## 🎤 5.4 Duration Escalation — Leo thang cảnh báo (Slide: Escalation Timeline)

Temporal Filter còn một chức năng nữa: **leo thang cảnh báo theo thời gian cầm phone**.

Hãy tưởng tượng bạn cầm phone:

```
0 giây ─────── 3 giây ─────── 5 giây ─────── 10 giây ──────→
  [Im lặng]     [Nhắc nhẹ]     [Cảnh báo]     [KHẨN CẤP!]
  (theo dõi)     gentle          warning         critical
```

- **0 đến 3 giây**: Hệ thống biết bạn đang cầm phone, nhưng **chưa cảnh báo**. Có thể bạn chỉ cầm nhanh rồi bỏ. Đây là giai đoạn "cho benefit of the doubt".
- **3 đến 5 giây**: Bắt đầu nhắc nhẹ: "Driver is holding a phone."
- **5 đến 10 giây**: Cảnh báo rõ ràng: "Driver is distracted by phone! (7s elapsed)"
- **Sau 10 giây**: Khẩn cấp: "DANGER: Driver is texting! (15s elapsed — critical)"

Severity (mức nghiêm trọng) cũng tăng dần: mỗi mốc thời gian cộng thêm 5-15% vào severity gốc.

### Cooldown:

Để tránh spam alert liên tục, hệ thống có **cooldown 5 giây** giữa 2 lần cảnh báo. Tức là sau khi cảnh báo 1 lần, phải chờ ít nhất 5 giây mới cảnh báo tiếp.

**Ngoại trừ Level 4 (Texting)** — vì đây là hành vi nguy hiểm nhất, bypass cooldown, cảnh báo liên tục.

---

## 🎤 5.5 Camera Calibration (Slide: Calibration)

Cuối cùng là **Calibration** — hiệu chuẩn camera.

### Tại sao cần?

Mỗi chiếc xe đặt camera ở vị trí khác nhau. Ví dụ:
- Xe A đặt camera hơi lệch trái → khi tài xế nhìn thẳng đường, yaw_score ra +0.08 (hơi phải) thay vì 0.0
- Xe B đặt camera hơi cao → khi nhìn thẳng, pitch_score ra +0.05 (hơi cúi) thay vì 0.0

Nếu không calibrate, ngưỡng yaw = 0.25 thực tế sẽ trở thành 0.25 - 0.08 = 0.17 (cho xe A) → dễ báo nhầm "quay đầu" hơn.

### Cách hoạt động:

**Bước 1**: Chạy `calibrate.py`. Hệ thống hiện camera lên màn hình và nói: "Hãy nhìn thẳng đường trong 5 giây".

**Bước 2**: Trong 5 giây đó, hệ thống thu thập hàng chục samples yaw_score và pitch_score.

**Bước 3**: Tính trung bình → lưu làm **baseline**:
```json
{
  "yaw_baseline": 0.08,
  "pitch_baseline": 0.05
}
```

**Bước 4**: Từ đó, mỗi frame, trước khi so sánh ngưỡng:
```
yaw_calibrated  = yaw_raw  - 0.08  = yaw thật sự
pitch_calibrated = pitch_raw - 0.05 = pitch thật sự
```

### Auto-calibrate:

Nếu người dùng không chạy calibrate.py (quên hoặc lười), hệ thống có **auto-calibrate**: Thu thập 60 frame đầu tiên (~15 giây) khi khởi chạy, giả sử tài xế đang nhìn đường trong khoảng đó, và tự tính baseline.

Không hoàn hảo bằng manual, nhưng "có còn hơn không".

*→ Nếu thầy/cô hỏi "Calibrate 1 lần hay mỗi lần chạy?": Chỉ cần calibrate 1 lần cho mỗi vị trí đặt camera. Dữ liệu lưu trong file `calibration.json`. Nếu camera không thay đổi vị trí, không cần calibrate lại.*

*→ Chuyển sang Phần 6: Modules AI*
