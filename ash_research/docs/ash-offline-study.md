# Nghiên cứu Ash khi không có máy chạy mô phỏng tại chỗ

## Mục tiêu

Khảo sát Ash như một mô hình VLA gọn cho bài toán phân loại vật thể bằng tay máy Panthera,
trong điều kiện laptop hiện tại không chạy được RoboTwin. Giai đoạn này chỉ đánh giá ngoại
tuyến trên dữ liệu đã ghi; chưa kết luận về tỉ lệ thành công trong mô phỏng hay trên robot thật.

## Dữ liệu và checkpoint đã kiểm tra

- Dataset tại `data/blocks_v1`: định dạng LeRobot v3.0, 682 episode thành công, 204.553 frame,
  15 Hz, hai luồng video RGB 320×240 (`workspace`, `wrist`). Mỗi frame có state 7 giá trị,
  action mục tiêu khớp/gripper 7 giá trị và câu lệnh tương ứng.
- Dataset card ghi nhận 502 lệnh chỉ định vật thể cụ thể, 180 lệnh chọn một vật thuộc lớp mô tả;
  tổng cộng 669 câu lệnh khác nhau.
- Episode được tạo bởi scripted expert và chỉ giữ lại episode thành công. Dataset không có lượt
  thất bại/phục hồi, cũng không có nhãn bounding box hay segmentation cho từng vật thể.
- Đã tải checkpoint SmolVLA tại Modal, bước 20.000, về
  `ash_research/outputs/ash-study/smolvla-020000/pretrained_model`. File `model.safetensors` khoảng 907 MB.
- Cần xác minh khai báo feature của checkpoint: `config.json` ghi
  `observation.state` có shape `[6]`, trong khi dataset có shape `[7]`. Tuy nhiên, bộ chuẩn hóa
  của checkpoint chứa state/action đủ 7 giá trị và khớp thống kê dataset với sai khác tối đa
  khoảng `3e-8`. Vì vậy, quá trình train đã dùng thống kê 7 chiều; vẫn cần kiểm tra đường chạy
  inference để giải thích khai báo shape `[6]`.
- Python trên laptop đang dùng PyTorch chỉ có CPU (`cuda_available=False`). Thử nạp một frame
  ngoại tuyến đã dừng trước inference vì backbone
  `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` chưa có trong cache cục bộ. Chưa tạo tác vụ GPU
  trên cloud. Do đó, kiểm tra state 7 chiều ở bước inference vẫn đang chờ.

## Tương thích giữa Ash và dữ liệu Panthera

| Mô hình/dữ liệu | Giao diện state/action | Mức tương thích với Panthera |
|---|---|---|
| Dataset Panthera | 6 khớp + gripper; action là mục tiêu vị trí tuyệt đối gồm 7 giá trị | Định dạng gốc của nhóm |
| Ash-DROID | Franka: 7 khớp + gripper; mỗi action chunk có 8 giá trị | Cần bộ chuyển đổi robot/action và fine-tune |
| Ash-LIBERO | State/action ở không gian end-effector, kèm gripper; output 7 giá trị | Cần động học thuận/nghịch và bộ điều khiển tương ứng; không thể dùng trực tiếp |

Ash là mô hình VLA dự đoán hành động, không phải detector xuất nhãn hoặc bounding box. Có thể
đo mức độ giống giữa action dự đoán và action trong demo, nhưng kết quả đó không phải độ chính
xác nhận diện vật thể hay tỉ lệ hoàn thành thao tác. Model card mô tả Ash-LIBERO là mô hình
chuyên biệt và cần fine-tune cho robot/bối cảnh khác.

## Kế hoạch đánh giá ngoại tuyến

1. **Chuẩn bị checkpoint.** Checkpoint SmolVLA đã được lấy từ Modal. Để nạp mô hình cần có
   backbone SmolVLM2 còn thiếu trong cache. Trước khi tải Ash, cần chấp thuận điều khoản truy cập
   và giấy phép trên Hugging Face nếu trang model yêu cầu.
2. **Tạo tập giữ lại theo episode.** Để riêng các episode hoàn chỉnh khỏi tập dùng để train;
   không chia các frame liền kề của cùng episode giữa train và validation. Tập này chỉ đo khả
   năng khớp demo trong dữ liệu đã ghi, không đo khả năng khái quát sang seed RoboTwin mới.
3. **Đo baseline SmolVLA.** Chạy mô hình trên quan sát đã ghi trong các episode giữ lại và so
   action dự đoán với action scripted expert. Báo cáo MAE từng khớp, độ chính xác trạng thái
   mở/đóng gripper, phân nhóm theo ngôn ngữ và dạng câu lệnh.
4. **Kiểm tra khả thi với Ash.** Trước tiên xây dựng và xác minh bộ ánh xạ state/action trên một
   mẫu nhỏ. Giao diện Ash-DROID và Ash-LIBERO khác Panthera; chỉ so sánh sai số action sau khi
   chuyển chúng về cùng hệ tọa độ và đơn vị.
5. **Chạy thử nhỏ.** Nếu bộ ánh xạ hợp lệ, chạy inference trên một nhóm episode nhỏ bằng GPU
   thuê, rồi mới mở rộng sau khi xác nhận đúng shape, đơn vị, chuẩn hóa và độ trễ.

## Giới hạn khi diễn giải kết quả

- Khớp action với demo chỉ đo mức độ bắt chước hành động; không chứng minh action đó gắp hoặc
  đặt thành công nếu chưa chạy trong mô phỏng hay trên robot.
- Dataset không có nhãn bounding box/mask theo frame. Muốn báo cáo precision/recall của detector
  hoặc sai số định vị, cần tạo thêm tập ảnh được gán nhãn thủ công.
- Kết quả Ash trong bài viết được đo trên benchmark và phần cứng của tác giả; không thể xem đó
  là kết quả dự kiến của Panthera hoặc so sánh trực tiếp với phép đo action ngoại tuyến này.

## Nguồn tham khảo

- [Dataset Panthera trên Hugging Face](https://huggingface.co/datasets/vla-robot-sorting/panthera-twin-blocks-v1)
- [Bài viết về Ash](https://huggingface.co/blog/MultiverseComputingCAI/ash-a-compact-robot-model)
- [Model card Ash-DROID](https://huggingface.co/MultiverseComputingCAI/Ash-DROID)
- [Model card Ash-LIBERO](https://huggingface.co/MultiverseComputingCAI/Ash-LIBERO)
- [Quy trình đánh giá của dự án](evaluation-protocol.md)
