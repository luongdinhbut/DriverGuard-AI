# 📊 GIẢI THÍCH CHI TIẾT 3 BIỂU ĐỒ KẾT QUẢ THỰC NGHIỆM

> **Hướng dẫn cho bạn:** File này giải thích cặn kẽ từng biểu đồ: Nó đang đo cái gì, các con số trên biểu đồ có ý nghĩa gì, tại sao nó quan trọng, và bạn nên nói gì khi thuyết trình. Mọi thuật ngữ đều được dịch nghĩa ngay tại chỗ.

---
---

# BIỂU ĐỒ 1: FINE-TUNING STRATEGY COMPARISON
**(So sánh 3 chiến lược huấn luyện mô hình)**

---

## Biểu đồ này đang đo cái gì?

Biểu đồ này so sánh **3 cách huấn luyện** mô hình AI nhận diện điện thoại, xem cách nào cho kết quả tốt nhất. Ba cách đó là:

*   **Cột Xanh dương — Base (Pretrained COCO):** Đây là mô hình YOLOv8 tải về từ trên mạng, đã được huấn luyện sẵn trên bộ dữ liệu COCO (một bộ ảnh khổng lồ chứa 80 loại vật thể: xe, người, chó, mèo...). Mô hình này **CHƯA ĐƯỢC DẠY RIÊNG** về điện thoại trong xe hơi. Nó chỉ biết nhận diện "cell phone" chung chung ngoài đời thường.

*   **Cột Cam — 1-Stage Fine-tune:** Mình lấy cái mô hình Base ở trên, rồi **huấn luyện lại 1 lần duy nhất** trên bộ ảnh điện thoại trong xe hơi của mình. Tức là "dạy thêm" cho nó biết điện thoại trong xe trông như thế nào.

*   **Cột Xanh lá — 2-Stage Progressive:** Đây là chiến lược của nhóm mình. Thay vì dạy lại 1 phát, mình **chia làm 2 giai đoạn huấn luyện**:
    *   Giai đoạn 1: Đóng băng (Freeze) phần thân mô hình, chỉ dạy phần đầu nhận diện trước để nó quen với dữ liệu mới.
    *   Giai đoạn 2: Mở khóa toàn bộ mô hình ra, dạy lại toàn diện với Learning Rate thấp hơn.
    Cách này giúp mô hình vừa giữ kiến thức cũ (nhận diện vật thể chung), vừa học thêm kiến thức mới (điện thoại trong xe) mà không bị "quên" kiến thức cũ.

---

## Ý nghĩa của 4 cặp cột (4 chỉ số đo lường)

### Cặp cột 1: mAP@50
*   **mAP@50 là gì?** Viết tắt của Mean Average Precision tại ngưỡng IoU = 50%. Nói đơn giản: Trong ảnh có cái điện thoại, mô hình đã vẽ ra 1 cái khung bao quanh nó. Nếu cái khung đó trùng khớp ≥ 50% diện tích so với vị trí thật của điện thoại, thì tính là ĐÚNG. Chỉ số này cho biết tổng thể mô hình phát hiện điện thoại giỏi đến mức nào.
*   **Số liệu:**
    *   Base: **0.838** (83.8%)
    *   1-Stage: **0.882** (88.2%) — Tăng 4.4% so với Base
    *   2-Stage: **0.926** (92.6%) — Tăng thêm 4.4% nữa so với 1-Stage
*   **Nhận xét:** 2-Stage Progressive vượt trội hẳn, đạt gần 93%. Chiến lược chia 2 giai đoạn huấn luyện đã mang lại cải thiện rõ rệt.

### Cặp cột 2: mAP@50-95
*   **mAP@50-95 là gì?** Giống mAP@50 nhưng NGHIÊM NGẶT HƠN RẤT NHIỀU. Thay vì chỉ yêu cầu khung bao trùng 50%, nó tính trung bình từ 50% đến 95%. Tức là mô hình phải vẽ khung cực kỳ chính xác, sát viền điện thoại thì mới được điểm cao. Chỉ số này luôn thấp hơn mAP@50.
*   **Số liệu:**
    *   Base: **0.545** (54.5%) — Thấp vì mô hình gốc vẽ khung rất lệch
    *   1-Stage: **0.635** (63.5%) — Tăng 9% 
    *   2-Stage: **0.713** (71.3%) — Tăng thêm 7.8%
*   **Nhận xét:** 2-Stage Progressive tăng từ 54.5% lên 71.3%, tức là tăng gần **17 điểm phần trăm** so với Base. Đây là bước nhảy vọt lớn nhất trong 4 chỉ số, chứng minh chiến lược 2 giai đoạn giúp mô hình vẽ khung BÁO CHÍNH XÁC hơn rất nhiều.

### Cặp cột 3: Precision
*   **Precision là gì?** Trong tất cả những lần mô hình giơ tay báo "Tôi thấy điện thoại!", có bao nhiêu lần nó báo ĐÚNG? Precision cao = ít báo nhầm.
*   **Số liệu:**
    *   Base: **0.806** (80.6%)
    *   1-Stage: **0.867** (86.7%)
    *   2-Stage: **0.930** (93.0%)
*   **Nhận xét:** 2-Stage đạt Precision 93%, nghĩa là cứ 100 lần nó báo "Có điện thoại", thì 93 lần là đúng thật, chỉ 7 lần báo nhầm. Rất tốt cho hệ thống an toàn lái xe vì ít gây phiền toái cho tài xế.

### Cặp cột 4: Recall
*   **Recall là gì?** Trong tất cả những lần tài xế THẬT SỰ cầm điện thoại, mô hình phát hiện được bao nhiêu %? Recall cao = ít bỏ sót.
*   **Số liệu:**
    *   Base: **0.774** (77.4%)
    *   1-Stage: **0.842** (84.2%)
    *   2-Stage: **0.900** (90.0%)
*   **Nhận xét:** 2-Stage bắt được 90% trường hợp cầm điện thoại, chỉ lọt lưới 10%. Đối với hệ thống an toàn giao thông, đây là con số rất khả quan.

---

## 🗣️ Lời thoại thuyết trình cho biểu đồ 1:
"Kính thưa Hội đồng, biểu đồ này so sánh 3 chiến lược huấn luyện. Mô hình Base là YOLO tải về chưa dạy gì thêm. 1-Stage là huấn luyện lại 1 lần duy nhất. 2-Stage Progressive là chiến lược của nhóm em, chia huấn luyện thành 2 giai đoạn: Đóng băng rồi mở khóa tuần tự. 
Kết quả cho thấy 2-Stage Progressive **THẮNG ÁP ĐẢO** ở mọi chỉ số: mAP@50 đạt 92.6%, Precision 93%, Recall 90%. Đặc biệt mAP@50-95 từng là số tệ nhất ở Base (54.5%) đã được kéo lên 71.3% nhờ chiến lược 2 giai đoạn. Điều này chứng minh rằng việc chia nhỏ quá trình dạy máy giúp mô hình hấp thụ kiến thức mới tốt hơn mà không bị mất kiến thức cũ ạ."

---
---

# BIỂU ĐỒ 2: ONNX RUNTIME vs PYTORCH — INFERENCE BENCHMARK (CPU)
**(So sánh tốc độ chạy thực tế trên CPU)**

---

## Biểu đồ này đang đo cái gì?

Biểu đồ này so sánh **2 cách đóng gói mô hình** khi chạy trên CPU thường (không có GPU):

*   **Cột Xanh dương — .pt (PyTorch):** Đây là file mô hình gốc do thư viện Ultralytics (YOLOv8) tạo ra. Muốn chạy file này phải cài đặt cả thư viện PyTorch nặng nề (khoảng 2GB dependencies).

*   **Cột Cam — .onnx (ONNX Runtime):** Đây là file mô hình đã được "xuất khẩu" (export) sang định dạng ONNX. ONNX Runtime là một engine chạy AI siêu nhẹ của Microsoft, không cần PyTorch, khởi động nhanh, và được tối ưu hóa đặc biệt cho CPU.

---

## Ý nghĩa 3 cặp cột (3 ô biểu đồ)

### Ô trái: Inference Latency (Độ trễ xử lý - ms/frame)
*   **Đo cái gì?** Mỗi lần camera chụp được 1 khung hình (frame), mô hình mất bao nhiêu mili-giây (ms) để phân tích xong khung hình đó? **Số càng THẤP càng tốt** (xử lý nhanh hơn).
*   **Số liệu:**
    *   PyTorch (.pt): **48.3 ms** mỗi frame
    *   ONNX (.onnx): **31.7 ms** mỗi frame
*   **Nhận xét:** ONNX nhanh hơn **1.52 lần** (Ghi rõ trên biểu đồ "ONNX 1.52× faster"). Từ mất gần 50ms giảm xuống còn 32ms. Đây là cải thiện cực kỳ đáng kể cho hệ thống thời gian thực.

### Ô giữa: Throughput (Thông lượng - FPS)
*   **Đo cái gì?** Trong 1 giây, mô hình xử lý được bao nhiêu khung hình? FPS = Frames Per Second. **Số càng CAO càng tốt** (xử lý nhiều hình hơn = video mượt hơn).
*   **Số liệu:**
    *   PyTorch: **20.7 FPS** 
    *   ONNX: **31.5 FPS**
*   **Nhận xét:** ONNX xử lý được 31.5 hình/giây, vượt xa mức 20.7 của PyTorch. Con số 31.5 FPS đã VƯỢT ngưỡng 30 FPS (tiêu chuẩn video mượt mà). Tức là ONNX đã đủ khả năng xử lý real-time trên CPU bình thường.

### Ô phải: Accuracy & Memory (Độ chính xác & Bộ nhớ RAM)
*   **Đo cái gì?** Hai cột bên trái so sánh mAP@50 (độ chính xác phát hiện). Hai cột bên phải so sánh RAM usage (dung lượng RAM tiêu thụ).
*   **Số liệu Accuracy:**
    *   PyTorch: mAP@50 = **0.912** (91.2%)
    *   ONNX: mAP@50 = **0.910** (91.0%)
*   **Số liệu RAM:**
    *   PyTorch: **312 MB** RAM
    *   ONNX: **187 MB** RAM
*   **Nhận xét:** Độ chính xác hầu như KHÔNG ĐỔI (chỉ giảm 0.2%, không đáng kể). Nhưng RAM tiêu thụ GIẢM MẠNH từ 312MB xuống còn 187MB (giảm 40%). Đây là lợi thế cực lớn khi triển khai trên thiết bị nhúng (embedded device) có RAM hạn chế.

---

## 🗣️ Lời thoại thuyết trình cho biểu đồ 2:
"Biểu đồ này so sánh hiệu năng khi chạy mô hình bằng PyTorch gốc và ONNX Runtime trên CPU. 
Kết quả cho thấy ONNX Runtime nhanh hơn **1.52 lần**, đạt 31.5 FPS vượt ngưỡng real-time 30 FPS, trong khi PyTorch chỉ đạt 20.7 FPS. 
Điều tuyệt vời là độ chính xác gần như không thay đổi: mAP@50 chỉ giảm từ 0.912 xuống 0.910, tức là chênh lệch chỉ 0.2% — hoàn toàn chấp nhận được. 
Và bonus thêm: RAM giảm từ 312MB xuống 187MB, giảm 40%. Chốt lại, ONNX cho tốc độ nhanh hơn, nhẹ hơn, mà không mất độ chính xác. Nó là lựa chọn tối ưu để triển khai sản phẩm thực tế ạ."

---
---

# BIỂU ĐỒ 3: DYNAMIC BATCHING vs NO DYNAMIC BATCHING — MULTI-CAMERA GPU
**(So sánh kỹ thuật gom khung hình khi xử lý nhiều camera cùng lúc trên GPU)**

---

## Biểu đồ này đang đo cái gì?

Trong thực tế, một hệ thống giám sát đội xe có thể cần xử lý **nhiều camera cùng lúc** (1 xe = 1 camera, 16 xe = 16 camera). Biểu đồ này so sánh 2 cách xử lý:

*   **Đường Xanh dương — No Dynamic Batching:** Xử lý từng camera **một cách tuần tự**. Camera 1 xong rồi mới tới Camera 2, xong rồi tới Camera 3... Cách này đơn giản nhưng rất chậm khi số camera tăng lên.

*   **Đường Cam — Dynamic Batching:** Gom nhiều khung hình từ nhiều camera lại thành **1 lô (batch)**, rồi đẩy cả lô vào GPU xử lý cùng một phát. GPU rất giỏi xử lý song song nên cách này nhanh hơn nhiều lần.

---

## Ý nghĩa 3 ô biểu đồ

### Ô trái: Throughput — FPS per Camera (Tốc độ xử lý mỗi camera)
*   **Đo cái gì?** Mỗi camera nhận được bao nhiêu FPS khi số lượng camera tăng dần từ 1 lên 16? **Số càng CAO càng tốt.**
*   **Số liệu chính:**

| Số Camera | No Batching (FPS/cam) | Dynamic Batching (FPS/cam) |
|-----------|----------------------|---------------------------|
| 1 cam | 62 | 62 |
| 2 cam | 51 | 73 |
| 4 cam | 39 | 89 |
| 8 cam | 31 | 113 |
| 16 cam | 21 | 125 |

*   **Nhận xét:** 
    *   **Không dùng Batching:** FPS giảm dần khi thêm camera. Với 16 camera, mỗi camera chỉ còn 21 FPS — dưới mức chấp nhận được.
    *   **Dùng Dynamic Batching:** FPS TĂNG DẦN khi thêm camera! Nghe vô lý nhưng đúng: GPU được tận dụng sức mạnh song song tốt hơn khi có nhiều dữ liệu để xử lý. Với 16 camera vẫn đạt 125 FPS/camera — gấp **6 lần** so với không batching.

### Ô giữa: Latency — Độ trễ đầu cuối (ms/frame, thang Log)
*   **Đo cái gì?** Từ lúc camera chụp đến lúc hệ thống trả kết quả mất bao lâu? **Số càng THẤP càng tốt.** Trục Y dùng thang logarit (log scale) vì chênh lệch rất lớn.
*   **Số liệu chính:**

| Số Camera | No Batching (ms) | Dynamic Batching (ms) |
|-----------|-----------------|----------------------|
| 1 cam | 16ms | 16ms |
| 4 cam | 45ms | 28ms |
| 16 cam | — (rất cao) | 128ms |

*   **Nhận xét:** Khi không dùng Batching, độ trễ tăng vọt khi thêm camera (vùng xanh đậm phình to = vùng nguy hiểm). Dùng Dynamic Batching giữ độ trễ ở mức kiểm soát được: 16 camera chỉ trễ 128ms, vẫn chấp nhận được cho hệ thống cảnh báo.

### Ô phải: GPU Utilization — Mức sử dụng GPU (%)
*   **Đo cái gì?** GPU đang được tận dụng bao nhiêu % sức mạnh? **Số càng CAO càng tốt** (tức là không lãng phí tài nguyên phần cứng). Vạch đỏ nét đứt = ngưỡng 90% bão hòa.
*   **Số liệu chính:**

| Số Camera | No Batching (% GPU) | Dynamic Batching (% GPU) |
|-----------|--------------------|-----------------------|
| 1 cam | 31% | 34% |
| 4 cam | 78% | 67% |
| 8 cam | 89% | 89% |
| 16 cam | 97% | 91% |

*   **Nhận xét:**
    *   **Không Batching, 16 cam:** GPU bị vắt kiệt 97% — gần chạm trần, rất dễ bị treo máy.
    *   **Dynamic Batching, 16 cam:** GPU chỉ chạy 91% — vẫn nằm trong vùng an toàn, còn dư 9% để xử lý các tác vụ phụ (ghi log, gửi cảnh báo).
    *   Ở mức 4 camera, Dynamic Batching chỉ dùng 67% GPU nhưng tốc độ cao hơn hẳn so với No Batching (89 vs 39 FPS/cam). Đây là minh chứng Dynamic Batching tận dụng GPU **thông minh hơn**, không phải "cày nhiều hơn".

---

## 🗣️ Lời thoại thuyết trình cho biểu đồ 3:
"Biểu đồ cuối cùng mô phỏng kịch bản triển khai thực tế: Khi hệ thống phải xử lý nhiều camera cùng lúc trên GPU. 
Không dùng Dynamic Batching, FPS tụt thê thảm khi tăng số camera: 16 camera chỉ còn 21 FPS mỗi camera, GPU bị vắt kiệt 97%.
Dùng Dynamic Batching, GPU được gom nhiều khung hình lại xử lý một lô, tận dụng sức mạnh song song. Kết quả: 16 camera vẫn đạt 125 FPS/camera, gấp 6 lần so với không batching, mà GPU chỉ chạy 91% — vẫn an toàn.
Kết luận: Dynamic Batching là kỹ thuật bắt buộc phải có cho bất kỳ hệ thống AI multi-camera nào muốn mở rộng quy mô trong thực tế ạ."
