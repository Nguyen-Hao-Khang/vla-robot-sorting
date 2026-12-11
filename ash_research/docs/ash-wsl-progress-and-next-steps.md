# Tiến độ Ash và các bước tiếp theo trong WSL

Cập nhật: **10-12-2026**

Tài liệu này ghi lại trạng thái của repo sau khi chuyển sang Ubuntu 24.04 trong WSL trên laptop. Hướng dẫn lệnh chạy pilot chi tiết nằm ở [ash-robotwin-closed-loop.md](ash-robotwin-closed-loop.md); lịch sử thí nghiệm nằm ở [ash-research-log.md](ash-research-log.md).

## 1. Vị trí và trạng thái đồng bộ

| Nơi | Đường dẫn | Vai trò |
|---|---|---|
| Windows | `D:\DoAnTotNghiep_HCMUT\vla-robot-sorting` | Bản làm việc trước khi chuyển sang WSL. |
| WSL Ubuntu 24.04 | `/home/m_s_i/worktrees/vla-robot-sorting` | Bản sao Linux đã mở trong VS Code Remote WSL. |
| Windows nhìn từ WSL | `/mnt/d/DoAnTotNghiep_HCMUT/vla-robot-sorting` | Nguồn để so sánh và đồng bộ một chiều nếu cần. |

Đã dùng `rsync` chép toàn bộ repo sang hệ tệp Linux, gồm code chưa commit, `data/`, model và checkpoint Ash; không xóa file ở đích. SHA-256 của `policy_bridge.py`, `twin_eval.py` và checkpoint `model.safetensors` khớp với bản Windows. `git status` ở bản WSL vẫn cho thấy các sửa đổi chưa commit như bản Windows. VS Code đã mở **cả thư mục repo** và `code --status` xác nhận `Remote: WSL: Ubuntu-24.04`.

Hai thư mục Windows và WSL là hai bản sao độc lập. Từ đây nên chỉnh sửa trên bản WSL cho công việc Ubuntu; nếu sửa ở Windows, hãy xem trước các khác biệt rồi mới đồng bộ lại, tránh ghi đè công việc mới ở WSL:

```bash
cd ~/worktrees/vla-robot-sorting
rsync -rltHn --itemize-changes --exclude 'data/blocks_v1/' --exclude '*.safetensors' /mnt/d/DoAnTotNghiep_HCMUT/vla-robot-sorting/ ./
```

Lệnh trên chỉ xem trước, không sửa file. Hai quy tắc `--exclude` giữ nguyên các liên kết dataset/weights tới D và tránh chép lại nhiều GB vào ổ C. Không dùng `--delete` khi đồng bộ hai bản có thể đã được chỉnh sửa riêng. Để mở lại toàn bộ repo trong VS Code WSL:

```bash
cd ~/worktrees/vla-robot-sorting
code .
```

## 2. Những việc đã hoàn tất

| Mốc | Kết quả hiện có |
|---|---|
| Dữ liệu | `data/blocks_v1` có 682 episode thành công, 204.553 frame ở 15 fps; hai camera RGB `workspace` và `wrist`; state/action gồm 6 khớp và gripper. Split seed 42 gồm 546 episode train và 136 episode holdout. |
| Chuẩn bị Ash | Đã tải Ash-DROID và tạo cấu hình Panthera 7 chiều. Camera ngoài được map `workspace` → `exterior_image_1_left`, camera trên tay `wrist` → `wrist_image_left`. Gripper Panthera `1=mở` được đổi sang quy ước Ash `0=mở` khi đưa vào model, rồi đổi ngược ở đầu ra. |
| Fine-tune | Modal run `ash_panthera_seed42_smoke_v4` hoàn tất **20.000 bước** trên A100 80 GB. Checkpoint cuối có 13 tệp tại `ash_research/outputs/ash-study/ash-runs/04_finetune_ash_panthera_seed42_smoke_v4/checkpoint/pretrained_model/` trong repo WSL; file weights khoảng 3,48 GB. |
| Đánh giá offline | Trên 408 mẫu từ 136 episode holdout: action MAE `0,021196`, RMSE `0,045666`, gripper accuracy tại ngưỡng 0,5 là **407/408 = 99,75%**. MAE baseline giữ state là `0,008069`, thấp hơn MAE tổng của model. Đây là kết quả bắt chước action, chưa phải tỷ lệ gắp thành công. |
| Chuẩn bị closed-loop | `tools/twin/policy_bridge.py` đã nạp custom `AshPolicy`, xử lý hai camera/gripper và có `--action-steps 1` để suy luận từ observation mới sau mỗi action. `tools/twin/twin_eval.py` kiểm tra action hữu hạn, giới hạn khớp, bước nhảy và miền gripper. |
| Kiểm tra code | Trên Windows đã qua `py_compile`, CLI help và smoke bằng policy giả để kiểm tra mapping. Trên WSL, `python3 -m py_compile` cùng lệnh `--help` của bridge/evaluator cũng chạy được. |

**Chưa có lượt chạy closed-loop RoboTwin.** Thư mục kết quả `05_closed_loop_robotwin_pilot/` chưa có JSONL; vì vậy hiện chưa thể báo grasp success hoặc phân tích lỗi nhận diện từ mô phỏng. Báo cáo holdout chi tiết nằm ở `ash_research/outputs/ash-study/ash-runs/04_finetune_ash_panthera_seed42_smoke_v4/ash_panthera_holdout_gripper_mapped.json`.

## 3. Môi trường phù hợp cho từng việc

| Môi trường | Việc phù hợp | Trạng thái hiện tại / điều kiện cần |
|---|---|---|
| **WSL Ubuntu 24.04 trên laptop** | Sửa code, đọc dữ liệu/checkpoint, chuẩn bị lệnh, kiểm tra cú pháp và giao diện CLI. | Đã có repo, Python 3.12.3, pip và NumPy. Chưa có PyTorch, LeRobot, SAPIEN, RoboTwin, Conda hoặc GPU NVIDIA; `nvidia-smi` không có. Không chạy được pilot Ash + RoboTwin tại đây với cấu hình hiện tại. |
| **Windows PowerShell trên laptop** | Quản lý bản gốc Windows, Hugging Face/Modal CLI và chuyển file. | Đã dùng để tải dữ liệu, checkpoint và theo dõi Modal. Nếu tiếp tục sửa code ở Windows, cần đồng bộ có kiểm tra sang WSL. |
| **Modal GPU** | Fine-tune Ash, inference và đánh giá offline trên dataset đã ghi. | Pipeline hiện tại chạy bằng Python 3.12, `lerobot[pi,dataset]==0.7.0` và các gói `protobuf`, `sentencepiece`, `pyarrow`, `av`, `safetensors`; đã chạy A100 80 GB khi train và A100 40 GB khi đánh giá. App hiện tại chưa chứa RoboTwin/SAPIEN để chấm closed-loop. |
| **Ubuntu có GPU NVIDIA của nhóm hoặc máy thuê** | Chạy RoboTwin headless và đo kết quả closed-loop. | Cần driver/GPU hoạt động, checkout RoboTwin của nhóm, SAPIEN và dependency RoboTwin; đồng thời cần một môi trường LeRobot/CUDA riêng để phục vụ checkpoint Ash. Đặt policy server và evaluator trên cùng host vì bridge dùng `127.0.0.1`. |

Trên máy Ubuntu GPU, dùng **hai môi trường Python riêng**: (1) môi trường policy với CUDA PyTorch và LeRobot 0.7.0 tương thích checkpoint; (2) môi trường simulator theo hướng dẫn cài đặt của checkout RoboTwin. Phiên bản Python của môi trường simulator phải theo yêu cầu RoboTwin thực tế; không tự áp phiên bản của môi trường Modal cho RoboTwin.

## 4. Việc tiếp theo từ WSL

1. **Giữ bản WSL làm nơi sửa code Ubuntu.** Kiểm tra file và thay đổi trước khi chuyển sang máy GPU:

   ```bash
   cd ~/worktrees/vla-robot-sorting
   git status --short
   python3 -m py_compile tools/twin/policy_bridge.py tools/twin/twin_eval.py
   test -s ash_research/outputs/ash-study/ash-runs/04_finetune_ash_panthera_seed42_smoke_v4/checkpoint/pretrained_model/model.safetensors
   ```

2. **Đưa mã hiện tại lên máy Ubuntu GPU.** Git ở WSL còn thay đổi chưa commit; `git clone`/`git pull` từ remote sẽ không tự mang theo bridge Ash và tài liệu mới. Rà `git diff`/`git status`, rồi chọn commit/push các file mã và tài liệu hoặc chuyển trực tiếp bằng SSH/rsync. Dataset, `outputs/` và `*.safetensors` bị `.gitignore` loại trừ; chuyển checkpoint riêng, tốt nhất tải từ Modal Volume theo hướng dẫn pilot.

3. **Chuẩn bị host GPU.** Xác nhận `nvidia-smi`, `torch.cuda.is_available()` trong môi trường policy, đường dẫn `ROBOTWIN_ROOT` và khả năng import `sapien`/`envs` trong môi trường simulator. Kiểm tra hai camera `workspace` và `wrist` đều xuất hiện trong RoboTwin.

4. **Chạy pilot ghép cặp.** Mở Ash policy server với `--policy-format ash --device cuda --action-steps 1 --gripper-mode binary`. Chạy một episode expert và một episode policy với cùng `--seed 77 --language en --class-share 0`, rồi đọc `success`, `failure_phase`, `lifted`, `safety_interventions` và `safety_stop`. Lệnh đầy đủ và tên file JSONL nằm trong [hướng dẫn closed-loop](ash-robotwin-closed-loop.md).

5. **Mở rộng sau pilot.** Khi expert chạy ổn và luồng policy không lỗi, chạy cặp 20–30 episode cùng seed/tham số cho hai executor. Báo tỷ lệ hoàn thành task và lỗi theo giai đoạn; không dùng metric offline để thay thế kết quả mô phỏng.

## 5. Điểm dừng hiện tại

Đã hoàn tất đồng bộ và mở repo trong WSL. Công việc kế tiếp cần môi trường Ubuntu có GPU NVIDIA và RoboTwin để chạy episode đầu tiên; WSL laptop hiện dùng được cho chuẩn bị và kiểm tra code.


## 6. Dọn dung lượng WSL ngày 10-12-2026

- Repo WSL trước dọn khoảng **7,3 GiB**. Đã thay sáu file weights lớn (bốn tên Ash gốc cùng hardlink, SmolVLA và checkpoint Ash fine-tuned) bằng symlink tới bản gốc trên ổ D. Dataset `data/blocks_v1` đã đối chiếu hai chiều bằng checksum rồi thay bằng symlink tới D. Repo Linux còn khoảng **12 MiB**, gồm code, cấu hình và báo cáo.
- Đã chạy `python3 -m pip cache purge` trong WSL: xóa 978 mục cache tải gói; thư mục pip cache giảm từ khoảng **3,6 GiB** xuống **6,7 MiB**. Việc này không gỡ các package đã cài.
- Đã dọn ba thư mục `__pycache__` sinh tự động trong repo. Giữ các báo cáo cũ (khoảng vài trăm KiB) vì chúng ghi lại các lượt thử và hầu như không ảnh hưởng dung lượng C; repo không có các bản trainer lỗi v1/v2 lưu thành file riêng.
- Giữ cache Hugging Face khoảng **1,9 GiB** vì còn được snapshot SmolVLM2 tham chiếu, và giữ VS Code Server đang hoạt động. Không đụng tới Docker hoặc Ubuntu 26.04.
- Sau khi dừng riêng Ubuntu 24.04 và chạy `wsl --manage Ubuntu-24.04 --compact`, file `ext4.vhdx` giảm từ **24,73 GiB** xuống **13,84 GiB**; dung lượng trống ổ C tăng từ **50,84 GiB** lên **62,65 GiB** ngay sau thu gọn. Đã mở lại repo trong VS Code Remote WSL.

Các symlink tới `/mnt/d/...` chỉ dùng được trên laptop khi ổ D được mount vào WSL. Khi chuyển model/dataset sang máy Ubuntu GPU, tải checkpoint trực tiếp từ Modal hoặc sao chép nội dung file gốc trên D; không chuyển nguyên symlink vì đích `/mnt/d` sẽ không tồn tại trên máy khác.
