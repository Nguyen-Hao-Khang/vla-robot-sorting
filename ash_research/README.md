# Tài liệu và tài nguyên nghiên cứu Ash

Thư mục này tập hợp tài liệu, mã và hiện vật để khảo sát Ash-DROID cho robot Panthera. Trainer đã fine-tune 20.000 bước trên Modal và checkpoint đã được đánh giá offline; phần còn lại là chạy pilot closed-loop trên máy Ubuntu có RoboTwin.

## Nội dung

- `docs/ash-research-log.md`: nhật ký các bước đã làm, phát hiện và việc còn thiếu.
- `docs/ash-panthera-compatibility.md`: đối chiếu giao diện Ash-DROID với dataset/robot Panthera.
- `docs/ash-offline-study.md`: hướng nghiên cứu Ash khi máy cá nhân không chạy được simulator.
- `docs/ash-finetune-modal.md`: quy trình fine-tune Ash trên Modal và kiểm tra checkpoint/holdout.
- `docs/ash-robotwin-closed-loop.md`: chuẩn bị Ubuntu, nạp checkpoint và chạy pilot Ash so sánh với expert trong RoboTwin.
- `tools/prepare_ash_panthera.py`: tạo cấu hình Ash theo schema Panthera và thống kê chuẩn hóa từ dataset.
- `tools/modal_ash_smoke.py`: Chạy một lượt inference Ash trên GPU Modal bằng một frame thật.
- `tools/modal_ash_finetune.py`: fine-tune custom `AshPolicy` trên Modal, lưu checkpoint và hỗ trợ resume.
- `tools/modal_ash_offline_eval.py`: đánh giá action imitation trên holdout; nhận được cả model pretrained và checkpoint fine-tune.
- `models/Ash-DROID/`: model gốc tải từ Hugging Face, gồm weights, mã, cấu hình và license.
- `models/Ash-DROID-Panthera/`: cấu hình khởi tạo đã điều chỉnh cho Panthera; chưa fine-tune. Weights được hard-link với model gốc trên cùng ổ đĩa.
- `models/Ash-DROID-Panthera-TrainOnly-GripperMapped/`: cấu hình normalization train-only, đã đổi quy ước gripper; chưa fine-tune.
- `outputs/ash-study/`: checkpoint SmolVLA và manifest chia train/holdout seed 42; các report chạy Ash được gom tại `outputs/ash-study/ash-runs/`.

Dataset dùng chung vẫn nằm ở `data/blocks_v1/`; không tạo thêm bản sao trong thư mục này.

## Tạo một bản cấu hình Panthera mới

Chạy từ thư mục gốc repo trong PowerShell hoặc terminal:

```powershell
python ash_research/tools/prepare_ash_panthera.py --ash-model ash_research/models/Ash-DROID --dataset-root data/blocks_v1 --output ash_research/models/Ash-DROID-Panthera-rebuilt
```

Script không ghi đè thư mục đầu ra đã tồn tại. Lệnh trên tạo thư mục `-rebuilt` để giữ nguyên cấu hình Panthera hiện tại.

## Phần dùng chung của repo

Các tiện ích chia episode, train và đánh giá vẫn ở `tools/train/` vì chúng dùng được cho nhiều policy, không riêng Ash. Tài liệu đánh giá offline chung nằm ở `docs/offline-action-evaluation.md`.

## Trạng thái hiện tại

Smoke test inference, fine-tune Ash 20.000 bước và holdout fine-tuned đã chạy xong trên Modal. Trên 408 mẫu holdout, overall MAE giảm 73.6% và RMSE giảm 75.0% so với pretrained; gripper binary accuracy là 99.75%. Đầu ra liên tục gripper còn lệch và overall MAE vẫn cao hơn baseline giữ state; đây chưa phải grasp success. `tools/twin/policy_bridge.py` hiện hỗ trợ Ash và `tools/twin/twin_eval.py` có safety check cho action. Mã đã qua kiểm tra cục bộ; lần chạy mô phỏng đầu cần thực hiện trên Ubuntu có RoboTwin/SAPIEN theo `docs/ash-robotwin-closed-loop.md`.


## Chạy GPU smoke test trên Modal

Smoke test chỉ nạp Ash-DROID-Panthera và dự đoán action chunk cho một frame trong dataset; không fine-tune và không chạy RoboTwin. Script dùng volume `vrs-data`, dataset ở `/datasets/blocks_v1`, model ở `/models/Ash-DROID-Panthera`, và GPU A100-40GB.

Mở PowerShell tại thư mục gốc repo:

```powershell
cd "D:\DoAnTotNghiep_HCMUT\vla-robot-sorting"
modal volume ls vrs-data /datasets/blocks_v1
modal volume ls vrs-data /models/Ash-DROID-Panthera
```

Nếu dataset đã có trong volume thì bỏ qua upload dataset. Nếu chưa có, tải lên một lần:

```powershell
modal volume put vrs-data .\data\blocks_v1 /datasets/blocks_v1
```

Nếu thư mục model chưa có trong volume, tải cấu hình Panthera lên. File weights khoảng 3 GB nên lần đầu có thể mất thời gian:

```powershell
modal volume put vrs-data .\ash_research\models\Ash-DROID-Panthera /models/Ash-DROID-Panthera
```

Sau đó chạy smoke test trực tiếp (không thêm `--detach`, để xem kết quả khi kết thúc):

```powershell
modal run ".\ash_research\tools\modal_ash_smoke.py::smoke"
```

Kết quả đạt khi trạng thái là `passed`, đầu ra có dạng `[1, 15, 7]`, và không có NaN/Inf. Báo cáo được lưu trong Modal Volume tại `/runs/ash_panthera_smoke.json`. Tải báo cáo về:

```powershell
modal volume get --force vrs-data /runs/ash_panthera_smoke.json .\ash_research\outputs\ash-study\ash-runs\01_modal_smoke\ash_panthera_smoke.json
Get-Content .\ash_research\outputs\ash-study\ash-runs\01_modal_smoke\ash_panthera_smoke.json
```

Nếu lệnh liệt kê volume báo không tìm thấy `vrs-data`, hãy kiểm tra Modal profile/environment đang chọn; repo trước đó dùng volume này để train SmolVLA. Không tạo volume mới trước khi xác nhận đúng environment, vì volume mới sẽ không có dataset.


## Đánh giá offline Ash trên holdout bằng Modal

Bản chuẩn hóa gripper mới được tạo tại `models/Ash-DROID-Panthera-TrainOnly-GripperMapped/`, dùng seed 42 và chỉ 546 episode train (164,062 frame). Weights vẫn hard-link với model gốc.

Mở PowerShell tại thư mục gốc repo. Model weights đã được tải lên volume trong bước smoke test, vì vậy chỉ tải lên manifest chia tập và hai file normalization/mapping nhỏ:

```powershell
cd "D:\DoAnTotNghiep_HCMUT\vla-robot-sorting"
modal volume put --force vrs-data .\ash_research\outputs\ash-study\smolvla-heldout-split-seed42.json /runs/ash_blocks_v1_holdout.split.json
modal volume put --force vrs-data .\ash_research\models\Ash-DROID-Panthera-TrainOnly-GripperMapped\norm_stats.json /runs/ash_panthera_train_only_gripper_mapped_norm_stats.json
modal volume put --force vrs-data .\ash_research\models\Ash-DROID-Panthera-TrainOnly-GripperMapped\panthera_mapping.json /runs/ash_panthera_train_only_gripper_mapped_mapping.json
```

Chạy ba mẫu mỗi episode trong 136 episode holdout (408 mẫu):

```powershell
modal run ".\ash_research\tools\modal_ash_offline_eval.py::evaluate" --samples-per-episode 3
```

Modal chạy inference trên GPU, không train model. Evaluator chuyển gripper state Panthera sang quy ước Ash trước inference và chuyển action gripper dự đoán về quy ước Panthera trước khi tính metric.

Evaluator kiểm tra train/holdout không giao nhau và không có cùng task string ở hai tập. Nó so sánh action đầu tiên của chunk dự đoán với action đã ghi trong dataset, rồi tính MAE/RMSE theo từng chiều, gripper accuracy và baseline giữ nguyên state. Đây là action imitation; báo cáo không gọi các metric này là tỷ lệ gắp thành công.

Sau khi lệnh hoàn tất, tải JSON và CSV về máy:

```powershell
modal volume get --force vrs-data /runs/ash_panthera_pretrained_holdout_gripper_mapped.json .\ash_research\outputs\ash-study\ash-runs\03_holdout_gripper_mapped\ash_panthera_pretrained_holdout_gripper_mapped.json
modal volume get --force vrs-data /runs/ash_panthera_pretrained_holdout_gripper_mapped.csv .\ash_research\outputs\ash-study\ash-runs\03_holdout_gripper_mapped\ash_panthera_pretrained_holdout_gripper_mapped.csv
$Eval = Get-Content .\ash_research\outputs\ash-study\ash-runs\03_holdout_gripper_mapped\ash_panthera_pretrained_holdout_gripper_mapped.json -Raw | ConvertFrom-Json
$Eval.metrics | ConvertTo-Json -Depth 6
```

Đọc MAE/RMSE cạnh `state_hold_baseline_mae`: thấp hơn baseline nghĩa là action dự đoán gần action ghi nhận hơn. Xem gripper accuracy riêng. Các chỉ số này chưa thay thế đánh giá grasp success trong RoboTwin.


## Hiệu chỉnh quy ước gripper (10-12-2026)

Đã xác nhận trực quan episode 0: Panthera ghi 1 = mở, 0 = đóng; Ash-DROID dùng 0 = mở, 1 = đóng. Report cũ được tạo trước khi đổi quy ước nên không dùng để kết luận metric gripper; đầu vào gripper sai quy ước cũng có thể ảnh hưởng dự đoán các khớp. Các report và mục lục kết quả đã được gom tại `outputs/ash-study/ash-runs/`.

Đã tạo normalization mới từ 546 episode train, 164.062 frame, seed 42 tại models/Ash-DROID-Panthera-TrainOnly-GripperMapped/. Evaluator đổi gripper state sang quy ước Ash trước inference và đổi action gripper dự đoán về quy ước Panthera trước khi tính metric. Dùng lệnh ở phần đánh giá offline để chạy lại; report mới có hậu tố gripper_mapped.
