# Fine-tune Ash-DROID trên Modal

Trainer riêng cho Ash: `ash_research/tools/modal_ash_finetune.py`. Trainer dùng loss flow-matching PI05 với đường chạy cached-prefix phù hợp kiến trúc Ash gồm 18 layer ngôn ngữ và 9 layer action expert. Khi dùng KV cache, trainer tắt gradient checkpointing trên hai transformer stack để cache không bị LeRobot vô hiệu hóa; các checkpoint hook cho vision/embedding vẫn hoạt động. Nó chuyển gripper Panthera sang quy ước Ash cho cả state/action, chỉ lấy mẫu từ 546 episode train của split seed 42, và bỏ các frame không đủ action chunk 15 bước. 136 episode holdout không được dùng khi train.

Checkpoint cuối được lưu trong Modal Volume tại `/runs/<run>/checkpoints/last/pretrained_model/`; optimizer, scheduler và trạng thái RNG nằm cạnh thư mục `pretrained_model` để có thể resume. Dùng `--steps` làm tổng số bước đích, không phải số bước cộng thêm. Khi resume, giữ nguyên `batch_size`, `learning_rate`, `schedule_steps`, `seed` và split.

## 1. Kiểm tra dữ liệu và tải cấu hình mới lên Volume

Mở PowerShell ở thư mục gốc repo:

```powershell
cd "D:\DoAnTotNghiep_HCMUT\vla-robot-sorting"
modal volume ls vrs-data /datasets/blocks_v1
modal volume ls vrs-data /models/Ash-DROID-Panthera

modal volume put --force vrs-data .\ash_research\outputs\ash-study\smolvla-heldout-split-seed42.json /runs/ash_blocks_v1_holdout.split.json
modal volume put --force vrs-data .\ash_research\models\Ash-DROID-Panthera-TrainOnly-GripperMapped\norm_stats.json /runs/ash_panthera_train_only_gripper_mapped_norm_stats.json
modal volume put --force vrs-data .\ash_research\models\Ash-DROID-Panthera-TrainOnly-GripperMapped\panthera_mapping.json /runs/ash_panthera_train_only_gripper_mapped_mapping.json
```

Dataset và model gốc đã được upload trong các lượt trước. Nếu hai lệnh `modal volume ls` không tìm thấy chúng, hãy dừng để kiểm tra Modal profile/volume; không chạy trainer với volume trống.

## 2. Chạy smoke fine-tune 200 bước

Lượt này xác nhận dataset, action chunk, loss, gradient và checkpoint hoạt động. Đây chưa phải lượt đủ dài để đánh giá chất lượng policy. Ba lần chạy trước dừng trước optimizer update do khác biệt kiến trúc Ash/PI05, cách `KeyValueBlock` lưu `layer_idx`, và gradient checkpointing làm tắt KV cache. Trainer đã xử lý các điểm này; dùng run name mới:

```powershell
$Run = "ash_panthera_seed42_smoke_v4"
modal run --detach ".\ash_research\tools\modal_ash_finetune.py::train" --run $Run --steps 200 --batch-size 1 --save-every 100 --learning-rate 2.5e-5 --schedule-steps 20000 --num-workers 2
```

Lệnh trả về App ID. Gán đúng ID vừa xuất hiện rồi xem log trực tiếp:

```powershell
$AppId = "ap-PASTE-THE-ID-SHOWN-BY-MODAL"
modal app logs $AppId
```

Hoặc sau khi run hoàn tất, xem trạng thái và các dòng log gần nhất:

```powershell
modal run ".\ash_research\tools\modal_ash_finetune.py::status" --run $Run
modal volume ls vrs-data "/runs/$Run/checkpoints/last/pretrained_model"
```

Trong log, `loss` và `grad_norm` phải là số hữu hạn; không được xuất hiện traceback hoặc CUDA out-of-memory. Loss có thể dao động giữa các batch, nên xem xu hướng của nhiều dòng chứ không yêu cầu giảm ở mỗi bước. Cần thấy checkpoint `model.safetensors`, `trainer_state.json` và `training_state.pt`.

## 3. Đánh giá checkpoint smoke trên cùng holdout

Evaluator dùng lại 136 episode holdout và 3 frame/episode, tức 408 mẫu. `checkpoint_run` trỏ tới checkpoint `last` của run:

```powershell
modal run ".\ash_research\tools\modal_ash_offline_eval.py::evaluate" --samples-per-episode 3 --checkpoint-run $Run

$LocalRunDir = ".\ash_research\outputs\ash-study\ash-runs\04_finetune_$Run"
New-Item -ItemType Directory -Force -Path $LocalRunDir | Out-Null
modal volume get --force vrs-data "/runs/$Run/eval/ash_panthera_holdout_gripper_mapped.json" "$LocalRunDir\ash_panthera_holdout_gripper_mapped.json"
modal volume get --force vrs-data "/runs/$Run/eval/ash_panthera_holdout_gripper_mapped.csv" "$LocalRunDir\ash_panthera_holdout_gripper_mapped.csv"

$Eval = Get-Content "$LocalRunDir\ash_panthera_holdout_gripper_mapped.json" -Raw | ConvertFrom-Json
$Eval.metrics | ConvertTo-Json -Depth 6
```

So sánh với pretrained trong `ash-runs/03_holdout_gripper_mapped/` và baseline giữ state trong JSON. Chỉ tiếp tục lượt dài nếu smoke hoàn tất và checkpoint tải/đánh giá được. 200 bước có thể chưa cải thiện metric; mục tiêu chính của smoke là xác nhận đường train/resume/eval.

## 4. Tiếp tục cùng run lên 20.000 bước

Nếu smoke chạy sạch, resume cùng run name. Giữ nguyên batch size, learning rate, schedule và seed. `--steps 20000` đặt tổng mục tiêu 20.000 bước; đã chạy 200 bước nên trainer tiếp tục từ bước 201.

```powershell
modal run --detach ".\ash_research\tools\modal_ash_finetune.py::train" --run $Run --steps 20000 --batch-size 1 --save-every 500 --learning-rate 2.5e-5 --schedule-steps 20000 --num-workers 2 --resume
```

Theo dõi bằng `modal app logs <APP_ID>` hoặc chạy lệnh `status` ở phần 2. Trainer commit checkpoint mỗi 500 bước và khi hoàn tất. Nếu kết nối máy cá nhân rớt nhưng Modal app vẫn chạy, dùng App ID để theo dõi; không khởi động run thứ hai cùng tên. Khi app kết thúc, gọi `status` để xác nhận `steps_completed` và `summary.json`.

Nếu resume báo lỗi ở `torch.cuda.set_rng_state_all`, giữ nguyên run có checkpoint và cập nhật trainer mới nhất; bản hiện tại nạp trạng thái RNG trên CPU rồi khôi phục CUDA RNG từ CPU ByteTensor. Lỗi ở bước khôi phục RNG xảy ra trước bước train tiếp theo nên không làm hỏng checkpoint.

## 5. Đánh giá checkpoint cuối

Chạy lại evaluator với cùng run name; nó tự nạp checkpoint cuối cùng:

```powershell
modal run ".\ash_research\tools\modal_ash_offline_eval.py::evaluate" --samples-per-episode 3 --checkpoint-run $Run
$Eval = Get-Content "$LocalRunDir\ash_panthera_holdout_gripper_mapped.json" -Raw | ConvertFrom-Json
$Eval.metrics | ConvertTo-Json -Depth 6
```

Evaluator lưu JSON/CSV mới trên Modal Volume; tải đè vào thư mục run cục bộ bằng hai lệnh `modal volume get` ở phần 3. Nếu kết quả vẫn kém baseline giữ state, ghi nhận như vậy và chưa kết luận model sẵn sàng cho robot. Đây vẫn là action imitation offline, không phải grasp success trong RoboTwin.

## Thời gian

Tốc độ Ash chưa được đo trước khi trainer này chạy. Log ghi `step_s` là số giây trung bình mỗi update. Ước lượng thời gian còn lại bằng `(steps đích - step hiện tại) × step_s`; mốc SmolVLA trước đây của nhóm là khoảng 3 giờ 35 phút cho 20.000 bước ở 1,55 bước/giây, nhưng không đảm bảo Ash có cùng tốc độ.
