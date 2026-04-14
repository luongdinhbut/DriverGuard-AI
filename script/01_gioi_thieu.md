# 📝 SCRIPT THUYẾT TRÌNH — PHẦN 1: GIỚI THIỆU ĐỀ TÀI & VẤN ĐỀ

> **Hướng dẫn đọc**: Phần in thường là lời nói của bạn trước giảng viên. Phần in nghiêng *như thế này* là ghi chú cho riêng bạn (không đọc ra).

---

## 🎤 Lời mở đầu

Kính chào thầy/cô và các bạn. Hôm nay em xin trình bày đề tài: **"Hệ thống phát hiện tài xế sử dụng điện thoại khi lái xe bằng trí tuệ nhân tạo"**.

Đề tài này giải quyết một vấn đề rất thực tế: đó là việc tài xế sử dụng điện thoại khi đang lái xe — một hành vi nguy hiểm gây ra rất nhiều tai nạn giao thông mỗi năm.

---

## 🎤 Bối cảnh (Slide: Thống kê)

Theo thống kê của Tổ chức Y tế Thế giới WHO, khi một tài xế sử dụng điện thoại khi lái xe, nguy cơ xảy ra tai nạn tăng lên **gấp 4 lần** so với bình thường.

Đặc biệt, khi nhắn tin, tài xế rời mắt khỏi đường trung bình khoảng **4.6 giây**. Nghe có vẻ ngắn, nhưng ở tốc độ 90km/h, chiếc xe đã di chuyển hơn **114 mét** trong khi tài xế hoàn toàn không nhìn đường. Con số 114 mét đó — tương đương chiều dài một sân bóng — là quãng đường mà bất cứ điều gì đều có thể xảy ra.

Tại Việt Nam, Nghị định 168 năm 2024 đã quy định xử phạt hành vi sử dụng điện thoại khi lái xe từ 4 đến 6 triệu đồng, kèm tước giấy phép lái xe 1 đến 3 tháng. Điều này cho thấy mức độ nghiêm trọng mà pháp luật đánh giá về hành vi này.

---

## 🎤 Vấn đề hiện tại (Slide: Tại sao cần AI?)

Vấn đề ở đây là gì? Hiện tại, việc giám sát hành vi tài xế chủ yếu dựa vào hai cách:

**Cách 1**: Cảnh sát giao thông quan sát trực tiếp trên đường — nhưng không thể giám sát 100% xe, 100% thời gian được.

**Cách 2**: Camera hành trình ghi hình — nhưng chỉ có thể xem lại **sau khi** sự việc đã xảy ra. Tức là nếu tai nạn xảy ra, camera chỉ giúp tìm nguyên nhân, chứ không **ngăn ngừa** được.

Chưa có một hệ thống nào cảnh báo tài xế **ngay lúc họ đang vi phạm** để họ kịp sửa hành vi trước khi xảy ra hậu quả.

Trên thế giới, các hãng xe cao cấp như Tesla, BMW đã tích hợp hệ thống DMS — Driver Monitoring System — nhưng đây là tính năng tích hợp sẵn trên xe, giá thành rất cao, và hoàn toàn không phổ biến tại Việt Nam.

→ Từ đó, em đặt ra câu hỏi: **Liệu chúng ta có thể xây dựng một hệ thống AI giám sát tài xế chỉ với 1 chiếc camera USB bình thường và 1 chiếc máy tính?**

---

## 🎤 Mục tiêu (Slide: Mục tiêu đề tài)

Và đó chính là mục tiêu của đề tài này. Em đặt ra 5 mục tiêu cụ thể:

**Thứ nhất**: Sử dụng model YOLOv8 đã được fine-tune để phát hiện điện thoại trong khung hình camera cabin xe.

**Thứ hai**: Kết hợp 3 nguồn thông tin cùng lúc — vị trí điện thoại, hướng nhìn của đầu, và vị trí bàn tay — để phân tích hành vi tài xế một cách toàn diện, chứ không chỉ đơn thuần "thấy phone là báo".

**Thứ ba**: Phân loại hành vi thành 5 cấp độ nguy hiểm — từ an toàn cho đến nhắn tin — mỗi cấp độ có mức cảnh báo tương ứng.

**Thứ tư**: Cảnh báo leo thang theo thời gian — tức là nếu tài xế cầm phone trong 3 giây thì nhắc nhẹ, 5 giây thì cảnh báo, 10 giây thì khẩn cấp.

**Thứ năm**: Hiển thị toàn bộ kết quả lên một trang Web Dashboard để người quản lý đội xe có thể giám sát từ xa theo thời gian thực.

---

## 🎤 Phạm vi (Slide: Phạm vi)

Về phạm vi đề tài, em xin làm rõ:

- Camera được đặt **bên trong xe**, hướng về phía tài xế — không phải camera giao thông bên ngoài.
- Hệ thống xử lý trên **máy tính** (có thể là laptop hoặc PC), không phải trên điện thoại di động.
- Hiện tại xử lý **1 tài xế** với **1 camera** — đây là phiên bản nghiên cứu, chưa mở rộng multi-camera.
- Đề tài tập trung vào hành vi **sử dụng điện thoại** — các hành vi khác như buồn ngủ, hút thuốc thuộc hướng phát triển trong tương lai.

*→ Chuyển slide sang Phần 2*
