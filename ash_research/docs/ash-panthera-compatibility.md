# Đánh giá tương thích Ash với Panthera

## Kết luận hiện tại

Đã tạo custom `AshPolicy` cho schema Panthera 6 khớp + gripper, fine-tune 20.000 bước và chạy holdout offline thành công. `tools/twin/policy_bridge.py` hiện có loader riêng cho Ash, dùng processor checkpoint, ánh xạ hai camera và gripper, đồng thời hỗ trợ chạy một action rồi suy luận lại từ observation mới. **Mã đã được kiểm tra cục bộ; chưa chạy RoboTwin thật**, vì laptop hiện tại không có SAPIEN/RoboTwin.


## Đối chiếu giao diện

| Thành phần | Panthera / dataset nhóm | Ash-DROID gốc | Việc cần làm |
|---|---|---|---|
| Camera ngoài | `observation.images.workspace`, RGB 320×240 | `observation/exterior_image_1_left`, 224×224 | Đổi tên trường, giữ tỉ lệ khi resize/padding, xác nhận thứ tự màu RGB |
| Camera cổ tay | `observation.images.wrist`, RGB 320×240 | `observation/wrist_image_left`, 224×224 | Đổi tên trường và resize/padding như trên |
| Trạng thái | 6 khớp + gripper = 7 giá trị | 7 khớp + gripper = 8 giá trị | Dùng cấu hình policy cho 6 khớp; xác nhận đơn vị và thứ tự từ controller Panthera |
| Action | 6 mục tiêu khớp + gripper = 7 giá trị | DROID gốc: 7 mục tiêu khớp + gripper; chunk 15×8 | Fine-tune với schema Panthera 7 chiều, kiểm tra delta/absolute và cách giải mã chunk |
| Chỉ dẫn | Văn bản trong LeRobot `task` | Prompt văn bản | Giữ nguyên nội dung lệnh; kiểm tra tokenizer/tiền xử lý của Ash |

## Các cổng thực hiện

1. **Quyền truy cập Ash-DROID — hoàn tất.** Model đã được tải đủ weights, config, normalization, tokenizer, mã LeRobot, license và notice.
2. **Xác minh giao diện LeRobot — hoàn tất.** Dùng `lerobot[pi,dataset]==0.7.0`; checkpoint Panthera có 6 khớp + 1 gripper, hai camera và action chunk dài 15.
3. **Tạo adapter Panthera — hoàn tất.** `AshPolicy` dùng camera mapping từ sidecar, đổi gripper state/action giữa hai quy ước, dùng processor để chuyển action delta sang mục tiêu tuyệt đối. Policy bridge đặt `n_action_steps=1` cho pilot.
4. **Fine-tune với split cố định — hoàn tất.** 20.000 bước; split seed 42 có 546 episode train và 136 episode holdout.
5. **Đánh giá offline — hoàn tất.** Trên 408 mẫu holdout, fine-tuned MAE `0.021196`, RMSE `0.045666`, gripper binary accuracy `0.997549`; overall MAE vẫn cao hơn baseline giữ state `0.008069`.
6. **Pilot closed-loop RoboTwin — mã đã chuẩn bị, mô phỏng còn chờ.** Bridge chuyển state/ảnh/task qua Ash, và evaluator kiểm tra giới hạn joint/gripper. Chạy một expert episode và một Ash episode cùng seed trên Ubuntu có SAPIEN/RoboTwin; đo grasp success trước khi mở rộng benchmark.


## Trạng thái repo

- Đã xác minh thư mục tải `ash_research/models/Ash-DROID` có weights `model.safetensors` 3,017,835,832 byte, cùng `config.json`, `norm_stats.json`, tokenizer, mã LeRobot và các license/notice cần thiết. Dòng `Access denied` xuất hiện sớm trong log nhưng lệnh kết thúc với đủ 12 file và hoàn tất 3.02 GB.
- Đã tạo `ash_research/models/Ash-DROID-Panthera` bằng script `ash_research/tools/prepare_ash_panthera.py`. Thư mục này giữ nguyên model gốc, đặt `action_dim=7`, tên state/action theo metadata Panthera và cập nhật thống kê chuẩn hóa từ dataset. File weights dùng hard link tới file gốc nên không nhân đôi 3 GB.
- Chuẩn hóa action trong bản Panthera dùng delta cho 6 khớp (`target - current state`) và giữ gripper tuyệt đối, khớp với `absolute_joints=true` trong processor Ash. Các quantile được tính từ đủ 204,553 frame. Mapping camera: `workspace`→`exterior_image_1_left`; `wrist`→`wrist_image_left`.
- Bản `Ash-DROID-Panthera` là config khởi tạo. Checkpoint fine-tuned cuối nằm ở Modal Volume `vrs-data:/runs/ash_panthera_seed42_smoke_v4/checkpoints/last/pretrained_model`; model có 7 đầu ra theo schema 6 khớp + gripper.
- `tools/train/modal_train.py` hiện có nhánh `smolvla` và `act`; chưa có nhánh Ash. Lệnh train hiện tại không thể fine-tune Ash chỉ bằng cách đổi tên model.
- `tools/twin/policy_bridge.py` đã hỗ trợ custom `AshPolicy` bên cạnh các policy LeRobot. Ash dùng `n_action_steps=1` mặc định cho closed-loop; có thể tăng bằng `--action-steps` nếu cần ưu tiên tốc độ.
- Bộ chia tập `tools/train/episode_split.py` và evaluator `tools/train/offline_eval.py` đã chuẩn bị cho checkpoint LeRobot tương thích; cần chỉnh evaluator/loader nếu interface fine-tune Ash khác.
- Đã tải Ash-DROID weights, tạo config Panthera, fine-tune 20.000 bước và benchmark holdout offline. Đã tích hợp Ash vào `policy_bridge.py` và kiểm tra đường mapping cục bộ; chưa chạy simulator.

## Thông tin model tham khảo

- [Ash-DROID model card](https://huggingface.co/MultiverseComputingCAI/Ash-DROID)
- [Ash-LIBERO model card](https://huggingface.co/MultiverseComputingCAI/Ash-LIBERO)
- [Bài viết Ash](https://huggingface.co/blog/MultiverseComputingCAI/ash-a-compact-robot-model)
