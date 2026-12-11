# Chạy pilot closed-loop Ash trong RoboTwin

Ngày cập nhật: 10-12-2026

## Mục tiêu và giới hạn

Pilot dùng checkpoint Ash fine-tuned trên `blocks_v1` để điều khiển tay Panthera trong RoboTwin. `twin_eval.py` gửi ảnh `workspace` + `wrist`, state 6 khớp + gripper và câu lệnh vào policy bridge. Ash dự đoán một action, evaluator kiểm tra giới hạn rồi gửi mục tiêu qpos tới simulator. `--action-steps 1` buộc policy suy luận lại từ observation mới sau mỗi action.

Policy chỉ nhận ảnh, state và lệnh. Evaluator đọc vị trí vật thể bên trong simulator để chấm kết quả; thông tin đó không được gửi vào policy. Đây là pilot ban đầu, chưa thay cho benchmark nhiều episode.

Laptop Windows hiện tại không có SAPIEN/RoboTwin. Chạy các lệnh mô phỏng dưới đây trên máy Ubuntu của nhóm đã cài RoboTwin, SAPIEN và driver NVIDIA. Dùng hai môi trường Python tách biệt: một môi trường LeRobot/CUDA cho policy server, một môi trường RoboTwin cho evaluator.

## 1. Đồng bộ mã và lấy checkpoint trên Ubuntu

Đảm bảo Ubuntu có phiên bản mới của hai file sau (có thể chuyển từ máy Windows hoặc commit/push các thay đổi của nhóm rồi pull):

```text
tools/twin/policy_bridge.py
tools/twin/twin_eval.py
```

Tại thư mục repo trên Ubuntu, lấy checkpoint từ Modal Volume. Tài khoản Modal cần quyền đọc volume `vrs-data`:

```bash
cd ~/worktrees/vla-robot-sorting
REPO_DIR="$PWD"
CHECKPOINT_PARENT="$REPO_DIR/ash_research/outputs/ash-study/ash-runs/04_finetune_ash_panthera_seed42_smoke_v4/checkpoint"
mkdir -p "$CHECKPOINT_PARENT"
modal volume get --force vrs-data \
  /runs/ash_panthera_seed42_smoke_v4/checkpoints/last/pretrained_model \
  "$CHECKPOINT_PARENT"
CHECKPOINT_DIR="$CHECKPOINT_PARENT/pretrained_model"
test -s "$CHECKPOINT_DIR/model.safetensors"
```

Lệnh tải khoảng 3.5 GB. Nếu checkpoint đã được chuyển từ laptop, đặt `CHECKPOINT_DIR` trỏ tới thư mục `pretrained_model` đó và bỏ qua `modal volume get`. Bản repo WSL trên laptop dùng symlink cho `model.safetensors`; khi chuyển sang máy khác phải sao chép nội dung file gốc trên ổ D hoặc tải lại từ Modal, không chuyển nguyên symlink. Có thể kiểm tra các file:

```bash
ls -lh "$CHECKPOINT_DIR/model.safetensors" \
  "$CHECKPOINT_DIR/config.json" \
  "$CHECKPOINT_DIR/panthera_mapping.json" \
  "$CHECKPOINT_DIR/ash_lerobot.py"
```

## 2. Kiểm tra hai môi trường

Trên Ubuntu:

```bash
nvidia-smi
```

Môi trường policy phải có LeRobot `0.7.0`, CUDA-enabled PyTorch, protobuf, sentencepiece và safetensors. Kiểm tra trước khi chạy:

```bash
conda activate <lerobot-cuda-env>
python - <<'PY'
import torch, lerobot, sentencepiece, safetensors
print("torch:", torch.__version__, "CUDA:", torch.cuda.is_available())
print("lerobot:", lerobot.__file__)
if not torch.cuda.is_available():
    raise SystemExit("PyTorch trong môi trường policy chưa thấy GPU CUDA")
PY
```

Nếu thiếu thư viện Ash trong đúng môi trường policy, cài các gói được dùng khi train:

```bash
python -m pip install "lerobot[pi,dataset]==0.7.0" protobuf sentencepiece pyarrow av safetensors
```

Sau khi cài, chạy lại phần kiểm tra trên và xác nhận PyTorch vẫn thấy GPU.

Môi trường simulator phải là môi trường Ubuntu đã cài dependency theo RoboTwin của nhóm. Đặt đường dẫn thật đến checkout RoboTwin:

```bash
conda activate <robotwin-env>
export REPO_DIR="$HOME/worktrees/vla-robot-sorting"
export ROBOTWIN_ROOT="$HOME/worktrees/Panthera-HT_RoboTwin/RoboTwin"
test -d "$ROBOTWIN_ROOT/envs"
```

## 3. Mở policy server

Mở terminal thứ nhất trên cùng máy Ubuntu. Kích hoạt môi trường policy, nạp checkpoint GPU và giữ terminal chạy:

```bash
REPO_DIR="$HOME/worktrees/vla-robot-sorting"  # sửa nếu repo ở đường dẫn khác
cd "$REPO_DIR"
conda activate <lerobot-cuda-env>
export CHECKPOINT_DIR="$REPO_DIR/ash_research/outputs/ash-study/ash-runs/04_finetune_ash_panthera_seed42_smoke_v4/checkpoint/pretrained_model"
python tools/twin/policy_bridge.py serve \
  --checkpoint "$CHECKPOINT_DIR" \
  --policy-format ash \
  --device cuda \
  --action-steps 1 \
  --gripper-mode binary \
  --port 5555
```

Chờ dòng tương tự:

```text
POLICY_SERVER_READY type=AshPolicy cameras=['exterior_image_1_left', 'wrist_image_left'] action_steps=1 port=5555
```

Giữ terminal này mở. Server chỉ bind vào `127.0.0.1`, do đó policy server và RoboTwin evaluator phải chạy trên cùng máy. Chế độ `binary` phù hợp với action gripper 0/1 trong dataset. Nếu sau này muốn thử lệnh gripper liên tục, đổi thành `--gripper-mode continuous` trong một run riêng.

## 4. Chạy một cặp episode đối chứng

Mở terminal thứ hai, kích hoạt môi trường RoboTwin. Dùng đường dẫn tuyệt đối cho output vì evaluator đổi working directory sang thư mục RoboTwin trong lúc chạy.

```bash
REPO_DIR="$HOME/worktrees/vla-robot-sorting"  # sửa nếu repo ở đường dẫn khác
cd "$REPO_DIR"
conda activate <robotwin-env>
export ROBOTWIN_ROOT="$HOME/worktrees/Panthera-HT_RoboTwin/RoboTwin"
OUT="$REPO_DIR/ash_research/outputs/ash-study/ash-runs/05_closed_loop_robotwin_pilot"
mkdir -p "$OUT"
```

Chạy expert trước để xác nhận simulator khởi động và tạo baseline. Sau đó chạy Ash với cùng seed, ngôn ngữ, cấu trúc lệnh và scene:

```bash
python "$REPO_DIR/tools/twin/twin_eval.py" run \
  --robotwin-root "$ROBOTWIN_ROOT" \
  --executor expert \
  --episodes 1 --seed 77 --language en --class-share 0 \
  --out "$OUT/expert_seed77.jsonl"

python "$REPO_DIR/tools/twin/twin_eval.py" run \
  --robotwin-root "$ROBOTWIN_ROOT" \
  --executor policy \
  --policy-server 127.0.0.1:5555 \
  --checkpoint ash_panthera_seed42_smoke_v4 \
  --episodes 1 --seed 77 --language en --class-share 0 \
  --out "$OUT/ash_seed77.jsonl"
```

`--class-share 0` chọn lệnh cho vật thể cụ thể, gần với phần lớn lệnh trong dữ liệu train. Cùng seed đảm bảo hai lượt dùng cùng scene và cùng câu lệnh. Nếu expert không chạy xong hoặc không thành công, xử lý lỗi scene/environment trước khi diễn giải kết quả Ash.

Trong cửa sổ policy server, mỗi action sẽ kích hoạt suy luận mới. Latency offline fine-tuned đo được trung bình khoảng 239 ms/action trên A100; GPU và tốc độ của máy Ubuntu có thể khác.

## 5. Đọc kết quả và mở rộng

Tạo bảng so sánh:

```bash
python "$REPO_DIR/tools/twin/twin_eval.py" summarise \
  "$OUT/expert_seed77.jsonl" "$OUT/ash_seed77.jsonl" \
  --by executor,language,command_kind
```

Xem bản ghi chi tiết của Ash:

```bash
cat "$OUT/ash_seed77.jsonl"
```

Trong bản ghi, đọc `success`, `failure_phase`, `lifted`, `safety_interventions`, `safety_stop` và `summary`. Pilot 1 episode chỉ xác nhận đường điều khiển; không dùng nó để kết luận tỷ lệ thành công. Nếu expert chạy ổn và Ash không kích hoạt safety stop, chạy một bộ paired 20-30 episode với seed mới, cùng tham số cho expert và Ash. Giữ nguyên seed và output file riêng cho mỗi policy.

Mỗi lần chạy lại, dùng tên JSONL mới hoặc dời file cũ đi. Evaluator tự resume bằng cách bỏ qua các episode đã có trong file.

## Lỗi thường gặp

- `POLICY_SERVER_UNREACHABLE`: policy server chưa chạy hoặc không ở cùng host; kiểm tra terminal thứ nhất và cổng 5555.
- `FileNotFoundError` cho checkpoint: `CHECKPOINT_DIR` phải trỏ thẳng vào thư mục chứa `model.safetensors`, không phải thư mục cha `checkpoint`.
- `missing twin camera`: phiên bản `twin_console.py`/RoboTwin không cung cấp một trong hai stream `workspace` hoặc `wrist`; dừng run và kiểm tra camera names trước khi đổi mapping.
- `safety_stop`: evaluator đã chặn action không hữu hạn hoặc bước nhảy khớp lớn hơn giới hạn. Giữ lại JSONL và log server; không tắt safety filter để ép run tiếp.
- `ModuleNotFoundError` như `sapien` hoặc `envs`: lệnh evaluator đang chạy sai môi trường hoặc RoboTwin chưa được cài trong môi trường Ubuntu đó.
