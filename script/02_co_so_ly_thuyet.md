# 📝 SCRIPT THUYẾT TRÌNH — PHẦN 2: CƠ SỞ LÝ THUYẾT & PHƯƠNG PHÁP

---

## 🎤 Mở đầu phần 2

Trước khi đi vào hệ thống, em xin trình bày ngắn gọn các nền tảng lý thuyết và công nghệ mà em đã sử dụng.

---

## 🎤 YOLOv8 — Phát hiện vật thể (Slide: YOLO)

Để phát hiện điện thoại trong khung hình, em sử dụng mô hình **YOLOv8** — viết tắt của "You Only Look Once", nghĩa là "Bạn chỉ cần nhìn một lần".

Nói đơn giản, khi chúng ta đưa 1 tấm ảnh vào YOLO, nó sẽ làm 3 việc cùng lúc trong **1 lần xử lý duy nhất**:
1. Tìm xem **ở đâu** có vật thể (vẽ hình chữ nhật bao quanh — gọi là bounding box)
2. Vật thể đó **là gì** (phân loại: phone, người, xe...)
3. **Tự tin bao nhiêu** phần trăm về kết quả đó (confidence score)

Điều đặc biệt của YOLO so với các phương pháp cũ hơn như Faster R-CNN là gì? Các phương pháp cũ xử lý qua **2 giai đoạn**: giai đoạn 1 đề xuất các vùng có thể chứa vật thể, giai đoạn 2 mới phân loại từng vùng. Còn YOLO chỉ cần **1 giai đoạn** — nhanh hơn rất nhiều, đủ để xử lý real-time.

Em chọn **YOLOv8** vì đây là phiên bản mới nhất tại thời điểm nghiên cứu, của công ty Ultralytics, với nhiều cải tiến:
- Sử dụng kiến trúc **anchor-free** — linh hoạt hơn khi phát hiện vật thể có kích thước đa dạng.
- **Decoupled head** — tách riêng việc xác định vị trí (regression) và phân loại (classification) → chính xác hơn.

*→ Nếu thầy/cô hỏi "anchor-free là gì?": Các phiên bản YOLO cũ dùng anchor — tức là các hình chữ nhật có kích thước cố định được định sẵn, model chỉ tinh chỉnh anchor đó. Anchor-free bỏ hoàn toàn bước này, model tự predict trực tiếp tọa độ → linh hoạt hơn.*

---

## 🎤 Transfer Learning — Tại sao không train từ đầu? (Slide: Fine-tuning)

Câu hỏi mà thầy/cô có thể đặt ra là: "Tại sao em không tự train một model YOLO từ đầu?"

Câu trả lời nằm ở khái niệm **Transfer Learning** — hay "Học chuyển giao".

Hãy hình dung thế này: YOLOv8 đã được Ultralytics train trên tập dữ liệu **COCO** — một bộ dữ liệu khổng lồ với **330 nghìn ảnh** và **80 loại vật thể** (người, xe, con chó, cái bàn...). Sau quá trình huấn luyện đó, model đã **học được** cách nhận diện các đặc trưng cơ bản của hình ảnh: cạnh, góc, hình dạng, texture, bóng đổ...

Giống như một đứa trẻ đã biết nhận diện hình dạng tổng quát — bây giờ chúng ta chỉ cần **dạy thêm** cho nó nhận ra "điện thoại" chứ không cần dạy lại từ đầu "cái gì là cạnh, cái gì là góc".

Đó là lý do em chọn phương pháp **Fine-tuning**: Lấy model YOLOv8 đã train sẵn trên COCO, rồi train tiếp (fine-tune) chỉ trên dữ liệu điện thoại của em. Cách này:
- **Tiết kiệm thời gian** huấn luyện cực kỳ nhiều
- **Không cần hàng trăm nghìn ảnh** — chỉ cần vài trăm đến vài nghìn ảnh phone
- **Giữ được kiến thức** nhận diện cơ bản từ COCO

---

## 🎤 MediaPipe — Phân tích khuôn mặt và bàn tay (Slide: MediaPipe)

Ngoài việc phát hiện điện thoại, hệ thống của em cần biết thêm 2 thông tin nữa:
1. **Tài xế đang nhìn đâu?** (hướng đầu)
2. **Tay tài xế ở vị trí nào?** (có đang cầm phone không)

Để trả lời 2 câu hỏi này, em sử dụng **MediaPipe** — một framework AI của Google, chạy trên CPU, không cần GPU.

### Face Mesh — Bản đồ khuôn mặt

MediaPipe Face Mesh phát hiện **478 điểm mốc** (landmarks) trên khuôn mặt. Hãy tưởng tượng như đặt 478 cái chấm nhỏ lên toàn bộ khuôn mặt: mũi, mắt, miệng, tai, trán, cằm...

Em chỉ cần 5 điểm:
- **Đầu mũi** (landmark số 1) → Tâm mặt
- **Tai trái** (landmark 234)
- **Tai phải** (landmark 454)
- **Trán** (landmark 10)
- **Cằm** (landmark 152)

Từ 5 điểm này, em tính được tài xế đang **quay đầu** (yaw) hay **cúi đầu** (pitch) — em sẽ giải thích chi tiết cách tính ở phần tiếp theo.

### Hand Landmark — Điểm mốc bàn tay

MediaPipe Hands phát hiện **21 điểm** trên mỗi bàn tay: đầu ngón tay, đốt ngón tay, cổ tay... Hệ thống detect tối đa **2 tay** cùng lúc.

Từ 21 điểm này, em tính được: tâm bàn tay ở đâu, bounding box của tay, và tay đó là tay trái hay tay phải. Thông tin quan trọng nhất là **tâm bàn tay** — vì em sẽ đo khoảng cách từ tâm tay đến tâm phone để biết tay có đang cầm phone hay không.

---

## 🎤 Head Pose — Ước lượng hướng đầu (Slide: Head Pose Estimation)

Đây là một phần rất quan trọng và cũng là phần em nghĩ thầy/cô sẽ quan tâm.

**Bài toán**: Từ ảnh 2D của camera, làm sao biết tài xế **đang quay đầu bao nhiêu độ**?

Có 2 cách phổ biến:

**Cách 1**: Dùng phương pháp **PnP (Perspective-n-Point)** — cần biết tham số nội tại camera (focal length, optical center). Phức tạp, cần calibrate camera chính xác.

**Cách 2 (em chọn)**: Phương pháp **Ratio-based** — chỉ cần tính tỷ lệ khoảng cách giữa các landmarks. Đơn giản hơn, hoạt động với mọi loại camera mà không cần biết thông số camera.

### Cách tính Yaw Score (quay đầu trái/phải):

Nguyên lý rất trực quan: Khi bạn quay đầu sang **phải**, khoảng cách từ mũi đến tai phải sẽ **ngắn lại**, còn khoảng cách từ mũi đến tai trái sẽ **dài ra**.

```
dist_left  = mũi_x - tai_trái_x     (khoảng cách mũi → tai trái)
dist_right = tai_phải_x - mũi_x     (khoảng cách mũi → tai phải)

yaw_score = (dist_right - dist_left) / (dist_right + dist_left)
```

- Nhìn **thẳng**: dist_left ≈ dist_right → yaw ≈ **0**
- Quay **phải**: dist_right < dist_left → yaw → **dương**
- Quay **trái**: dist_left < dist_right → yaw → **âm**

### Cách tính Pitch Score (cúi/ngửa đầu):

Tương tự, khi cúi đầu xuống, khoảng cách từ mũi đến cằm **ngắn lại**, còn khoảng cách từ mũi đến trán **dài ra**.

```
dist_chin     = cằm_y - mũi_y       (mũi → cằm)
dist_forehead = mũi_y - trán_y      (trán → mũi)

pitch_score = (dist_chin - dist_forehead) / (dist_chin + dist_forehead)
```

- Nhìn **ngang**: pitch ≈ **0**
- **Cúi xuống**: pitch → **dương** (nguy hiểm — có thể đang nhắn tin)
- **Ngửa lên**: pitch → **âm**

Giá trị yaw_score và pitch_score nằm trong khoảng **-1.0 đến 1.0**. Đây KHÔNG phải đơn vị độ (degree) chính xác, mà là một **điểm tương đối** — nhưng đủ để phân biệt "nhìn đường" vs "không nhìn đường".

*→ Nếu thầy/cô hỏi "Tại sao không dùng PnP cho chính xác hơn?": Vì PnP cần biết focal length chính xác của từng camera — mà hệ thống cần hoạt động với BẤT KỲ camera USB nào, không thể yêu cầu người dùng calibrate từng camera. Phương pháp ratio-based cho kết quả đủ tốt cho bài toán phân loại nhị phân "nhìn đường / không nhìn đường".*

---

## 🎤 ONNX Runtime (Slide: ONNX)

Về ONNX — viết tắt của **Open Neural Network Exchange**. Đây là một định dạng chuẩn mở để lưu trữ model AI, được hỗ trợ bởi Microsoft, Meta, và Google.

Tại sao em cần ONNX? Vì khi deploy hệ thống ra thực tế:

- Nếu dùng file `.pt` (PyTorch), máy tính cần cài **PyTorch + Ultralytics** → tổng dung lượng khoảng **2GB dependencies**. Rất nặng.
- Nếu export sang `.onnx` và dùng **ONNX Runtime**, chỉ cần cài 1 thư viện khoảng **50MB**. Nhẹ hơn **40 lần**.
- Tốc độ inference trên ONNX Runtime cũng **nhanh hơn ~10-20%** nhờ tối ưu hóa computational graph.

Trong hệ thống của em, em hỗ trợ **cả 2 định dạng**: Khi phát triển dùng `.pt` cho tiện debug, khi deploy production dùng `.onnx` cho nhẹ và nhanh. Hệ thống tự nhận diện định dạng file và chọn backend phù hợp.

---

## 🎤 Rule-based vs ML (Slide: Tại sao Rule-based?)

Cuối cùng, một quyết định thiết kế quan trọng mà em muốn giải thích: Tại sao em chọn **Rule-based** (hệ luật) cho phần phân loại hành vi, thay vì train thêm 1 model Machine Learning?

Câu trả lời:

**Thứ nhất — Explainability (Giải thích được)**: Với Rule-based, em có thể nói chính xác TẠI SAO hệ thống classify một hành vi là Level 3. Ví dụ: "Vì phone_held = True VÀ head_looking_road = False → tài xế cầm phone và không nhìn đường → Level 3 Distracted". Với ML, đó sẽ là một black box — không giải thích được.

**Thứ hai — Không cần dữ liệu labeled**: Để train ML classifier, em cần hàng nghìn video clip đã được gán nhãn hành vi (đoạn này là "calling", đoạn kia là "texting"). Dữ liệu này rất tốn công tạo. Với Rule-based, em chỉ cần thiết kế luật logic từ các thông số đã có.

**Thứ ba — Dễ tinh chỉnh**: Nếu hệ thống nhận nhầm, em chỉ cần thay đổi 1 ngưỡng trong file config (ví dụ: tăng khoảng cách phone → tai từ 12% lên 15%). Không cần retrain model.

**Thứ tư — Tốc độ**: Risk Engine chạy trong khoảng **0.01 mili-giây** — gần như tức thời. Nếu dùng thêm 1 model ML, sẽ tốn thêm thời gian inference.

→ Với bài toán 5 cấp độ hành vi có logic rõ ràng như thế này, Rule-based là lựa chọn **tối ưu nhất**.

*→ Chuyển slide sang Phần 3: Kiến trúc & Dữ liệu*
