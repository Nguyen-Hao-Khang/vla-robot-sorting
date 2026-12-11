# Nhật ký nghiên cứu Ash cho đồ án Panthera

Ngày cập nhật: 09-12-2026

## 1. Mục tiêu

Khảo sát khả năng dùng Ash làm VLA cho bài toán phân loại/gắp vật trên Panthera-HT trong RoboTwin. Vì laptop hiện tại không chạy được simulator, các bước đầu được làm ngoại tuyến: kiểm tra dataset, model card/mã Ash, chuẩn bị cấu hình tương thích và lên quy trình smoke test/fine-tune. Chưa có kết quả nào ở đây chứng minh tỷ lệ gắp thành công.

## 2. Dữ liệu và baseline hiện có

Dataset cục bộ `data/blocks_v1` là LeRobot v3.0, có 682 episode thành công, 204.553 frame, 15 Hz, 2 camera RGB 320×240 (`workspace`, `wrist`) và state/action 7 chiều (`joint_0`…`joint_5`, `gripper`). Có 669 nhóm câu lệnh khác nhau. Dữ liệu không có episode thất bại hay nhãn bounding box/mask cho từng vật.

Checkpoint SmolVLA 20.000 bước đã có tại `ash_research/outputs/ash-study/smolvla-020000/pretrained_model`, nhưng được train trên toàn bộ 682 episode với `eval_split=0.0`. Không dùng checkpoint đó làm đánh giá held-out cho Ash.

Đã tạo split mẫu cố định bằng seed 42: 546 train episode, 136 holdout episode, 535 nhóm chỉ dẫn train và 134 nhóm chỉ dẫn holdout. Split chia theo nhóm câu lệnh trùng nhau, không chia frame của cùng episode sang hai bên. Manifest: `ash_research/outputs/ash-study/smolvla-heldout-split-seed42.json`.

## 3. Chọn biến thể Ash

Ash-DROID là ứng viên gần Panthera hơn Ash-LIBERO vì giao diện của nó dùng joint-position và hai camera ngoài/wrist. Ash-LIBERO dùng end-effector pose/action, nên cần thêm ánh xạ động học và controller riêng.

Giao diện Ash-DROID gốc khác Panthera:

| Phần | Panthera | Ash-DROID gốc |
|---|---|---|
| Camera ngoài | `workspace`, 320×240 RGB | `exterior_image_1_left`, 224×224 |
| Camera cổ tay | `wrist`, 320×240 RGB | `wrist_image_left`, 224×224 |
| State/action | 6 khớp + gripper = 7 chiều | 7 khớp + gripper = 8 chiều |
| Action chunk | Panthera dataset ghi 7 chiều | 15 bước mỗi lần dự đoán, 8 chiều mỗi bước |

Không được thêm khớp giả bằng số 0 hoặc cắt bớt một chiều để ép khớp. Cần dùng feature schema Panthera 7 chiều và kiểm tra phép đổi delta/absolute trong processor. Model card mô tả Ash-DROID dùng hai camera, 7 joint position + gripper ở state, và dự đoán action chunk 15×8 trong giao diện DROID gốc. Xem [Ash-DROID model card](https://huggingface.co/MultiverseComputingCAI/Ash-DROID).

## 4. Tải và kiểm tra Ash-DROID

Lệnh người dùng chạy:

```powershell
hf download MultiverseComputingCAI/Ash-DROID --local-dir .\ash_research\models\Ash-DROID
```

Log có `Access denied` và chờ lock ở phần đầu, nhưng lệnh kết thúc với `Fetching 12 files: 100%` và `Download complete`. Mình xác minh thư mục có đủ các file chính:

- `model.safetensors`: 3.017.835.832 byte.
- `config.json`, `norm_stats.json`, `tokenizer_ids.json`.
- `ash_lerobot.py`, `ash_model.py`, `serve_ash.py`.
- `LICENSE`, `LICENSE_GEMMA.txt`, `NOTICE`.

Cấu hình gốc có `robot_io=droid`, `action_dim=8`, `action_horizon=15`, 2 camera Ash, 8 tên state/action (`joint_0`…`joint_6`, `gripper`), `absolute_joints=true` và 10 bước denoising.

## 5. Đã đọc mã AshPolicy

`ash_lerobot.py` định nghĩa custom `AshPolicy` dựa trên PI05/LeRobot. Lớp này:

- Dựng input/output feature từ `state_names` và `action_dim` trong `config.json`.
- Nạp network và weights Ash, rồi dựng processor cho state/action/image.
- Khi `absolute_joints=true`, processor biến target khớp tuyệt đối thành delta khi xử lý action; processor đầu ra cộng lại state làm mốc để trả mục tiêu tuyệt đối. Gripper được loại khỏi phép đổi delta.
- Đọc các quantile `q01/q99` để chuẩn hóa.
- Trả action chunk; vòng điều khiển có thể lấy từng action bằng `select_action` và cần `reset()` đầu mỗi episode.

Model card hướng dẫn LeRobot `0.7.0` cùng `protobuf`; môi trường Python hiện có LeRobot `0.7.1`, PyTorch `2.15.0` CPU, chưa cài `sentencepiece` và không có CUDA. Tại thời điểm kiểm tra RAM còn khoảng 2,4 GB trống, trong khi file weights khoảng 3,02 GB, nên chưa chạy thử nạp Ash trên laptop. Model card nêu 8 GB CUDA VRAM trống đủ cho inference theo cấu hình của họ; đây không phải ước lượng VRAM fine-tune hay chạy đồng thời simulator.

## 6. Chuẩn bị cấu hình khởi tạo Panthera

Đã thêm script `ash_research/tools/prepare_ash_panthera.py` và chạy trên dataset thật:

```powershell
python ash_research/tools/prepare_ash_panthera.py --ash-model ash_research/models/Ash-DROID --dataset-root data/blocks_v1 --output ash_research/models/Ash-DROID-Panthera
```

Script tạo thư mục mới `ash_research/models/Ash-DROID-Panthera`; không sửa cấu hình Ash gốc. Kết quả:

- Đặt `robot_io=panthera_ht_sim`, `action_dim=7` và state/action names thành 6 khớp + gripper.
- Giữ hai trường camera của Ash, kèm mapping: `workspace`→`exterior_image_1_left`, `wrist`→`wrist_image_left`.
- Đặt cách resize là RGB, giữ tỉ lệ và padding lên 224×224.
- Cập nhật state quantiles từ thống kê dataset.
- Tính action quantiles từ đủ 204.553 frame theo đúng biến đổi: `delta_joint = action_target - observation_state` cho 6 khớp; gripper giữ tuyệt đối.
- Dùng hard link cho `model.safetensors`; kiểm tra hai đường dẫn cùng trỏ một file, không nhân đôi 3 GB.
- Ghi chi tiết vào `ash_research/models/Ash-DROID-Panthera/panthera_mapping.json`.

Thư mục này là **cấu hình khởi tạo**, chưa phải checkpoint fine-tuned. Smoke test Modal trên một frame đã pass, xác nhận Ash nạp được config Panthera và xuất chunk 15x7; các frame và tác vụ khác chưa được kiểm tra.

## 7. Những phần hiện chưa hỗ trợ

- `tools/train/modal_train.py` hiện có nhánh SmolVLA và ACT; chưa có nhánh train Ash.
- `tools/twin/policy_bridge.py` hiện nạp ACT/SmolVLA theo LeRobot `PreTrainedConfig`; chưa tích hợp custom `AshPolicy`.
- `tools/train/offline_eval.py` được chuẩn bị cho policy LeRobot hiện tại; cần sửa loader nếu AshPolicy được tích hợp theo cách riêng.
- Smoke test Modal một frame đã pass trên NVIDIA A100 80GB PCIe: output `(1, 15, 7)`, latency 1,270.14 ms, peak VRAM 3.35 GB. Báo cáo hiện được lưu tại `ash_research/outputs/ash-study/ash-runs/01_modal_smoke/ash_panthera_smoke.json`.
- Cấu hình `Ash-DROID-Panthera-TrainOnly` ban đầu được tạo từ 546 episode train (164,062 frame), seed 42; weights hard-link, không nhân bản 3 GB. Cấu hình normalization đó chưa đổi quy ước gripper.
- Các lượt holdout trước hiệu chỉnh (lượt 1 mẫu/episode trước đó và report 3 mẫu/episode hiện có tại `ash_panthera_pretrained_holdout.*`) là kết quả lịch sử, không dùng để kết luận hiệu năng Ash trên Panthera: đầu vào state gripper và action gripper chưa được đổi quy ước.
- Khi đọc lại dữ liệu 3 mẫu/episode, 272/408 target gripper có giá trị `>= 0.5`; theo quy ước Panthera được xác nhận sau đó, đây là trạng thái mở, còn 136 mẫu `< 0.5` là đóng. Ghi chú cũ gọi nhầm 272 mẫu này là đóng.
- Chưa fine-tune Ash và chưa chạy RoboTwin. Holdout bằng adapter gripper đã hiệu chỉnh đã hoàn tất; metric được ghi ở mục 12.

## 8. Việc tiếp theo

1. **Chạy smoke fine-tune 200 bước trên Modal.** Kiểm tra loss hữu hạn, gradient, VRAM, checkpoint và resume; lượt này chưa dùng để kết luận chất lượng.
2. **Resume run lên tổng 20.000 bước** nếu smoke hoàn tất sạch. Chỉ dùng 546 episode train, giữ nguyên 136 episode holdout và lịch learning-rate.
3. **Đánh giá checkpoint cuối bằng evaluator đã mapping.** So MAE/RMSE từng chiều, gripper và baseline giữ nguyên state trên cùng 408 mẫu.
4. **Tích hợp checkpoint Ash vào bridge RoboTwin.** Bridge hiện tại mới hỗ trợ ACT/SmolVLA; sau khi tích hợp, chạy một task/seed nhỏ và đo grasp success trước khi tăng số lượt.

## 9. File liên quan

- `ash_research/models/Ash-DROID/`: model tải từ Hugging Face.
- `ash_research/models/Ash-DROID-Panthera/`: cấu hình khởi tạo Panthera, chưa fine-tune.
- `ash_research/models/Ash-DROID-Panthera-TrainOnly-GripperMapped/`: normalization chỉ từ train split, đã đổi gripper sang quy ước Ash; chưa fine-tune.
- `ash_research/tools/prepare_ash_panthera.py`: tạo cấu hình Panthera và thống kê chuẩn hóa.
- `ash_research/tools/modal_ash_smoke.py`: smoke test inference Ash trên một frame thật đã chạy thành công trên Modal.
- `ash_research/tools/modal_ash_offline_eval.py`: evaluator Ash trên holdout; đã sửa adapter gripper và nhận checkpoint fine-tune theo `--checkpoint-run`.
- `ash_research/tools/modal_ash_finetune.py`: custom Ash trainer trên Modal, dùng train-only split và hỗ trợ checkpoint/resume; chưa chạy.
- `ash_research/docs/ash-finetune-modal.md`: quy trình smoke train, resume, kiểm tra log/checkpoint và đánh giá holdout.
- `ash_research/docs/ash-panthera-compatibility.md`: bảng đối chiếu interface Ash/Panthera.
- `tools/train/episode_split.py`, `ash_research/outputs/ash-study/smolvla-heldout-split-seed42.json`: logic và manifest split episode.
- `ash_research/outputs/ash-study/ash-runs/`: kho report Ash, chia theo smoke test, holdout trước mapping và holdout đã mapping.
- `ash_research/outputs/ash-study/ash-runs/01_modal_smoke/ash_panthera_smoke.json`: kết quả smoke test Modal một frame.
- `tools/train/modal_train.py`: pipeline Modal hiện có, chưa hỗ trợ Ash.
- `tools/twin/policy_bridge.py`: bridge hiện tại cho ACT/SmolVLA, chưa hỗ trợ Ash.

## 10. Diễn giải an toàn kết quả

Ash là VLA xuất action, không phải detector xuất bounding box. Sai số action ngoại tuyến không đo trực tiếp độ chính xác nhận diện vật thể hoặc tỷ lệ gắp thành công. Kết luận về task success phải dựa trên đánh giá trong simulator hoặc robot sau khi adapter/controller đã được kiểm tra.

Weights Ash có license/notice riêng. Trước khi chia sẻ model folder với người khác, cần tuân thủ điều khoản trong các file license đi kèm và điều kiện truy cập Hugging Face.


## 11. Holdout trước hiệu chỉnh và thay đổi adapter gripper

Ngày cập nhật: 10-12-2026

### Kết quả 3 mẫu/episode trước hiệu chỉnh

Report do người dùng tải về: `ash_research/outputs/ash-study/ash-runs/02_holdout_pre_mapping/ash_panthera_pretrained_holdout.json` và `.csv`. Có 408 dự đoán từ 136 episode holdout, split seed 42. Đây là action imitation với Ash pretrained, không phải kết quả fine-tune hay tỷ lệ gắp thành công.

| Chiều action | MAE | RMSE | Baseline giữ state (MAE) |
|---|---:|---:|---:|
| `joint_0` | 0.008203 | 0.011748 | 0.006348 |
| `joint_1` | 0.026844 | 0.034421 | 0.016017 |
| `joint_2` | 0.020935 | 0.027986 | 0.013342 |
| `joint_3` | 0.023167 | 0.030830 | 0.012797 |
| `joint_4` | 0.003247 | 0.004963 | 0.000936 |
| `joint_5` | 0.005589 | 0.007654 | 0.001107 |
| `gripper` | 0.519660 | 0.527713 | 0.005937 |

MAE tổng là 0.086807, RMSE tổng 0.200578, baseline MAE tổng 0.008069; gripper binary accuracy ở ngưỡng 0.5 là 0.382353. Báo cáo cùng lượt có latency trung bình 169.45 ms, p50 166.58 ms, p95 172.48 ms và peak inference VRAM 3.35 GB.

Các số trên **chưa hợp lệ để kết luận Ash kém**, vì evaluator lúc đó đưa gripper state Panthera vào Ash mà chưa đổi giá trị, đồng thời so trực tiếp action gripper của Ash với action Panthera. Sai state gripper đầu vào cũng có thể làm thay đổi dự đoán sáu khớp. Vì vậy việc sáu chiều khớp có MAE cao hơn baseline chưa thể được xem là kết luận cuối cùng. Trong dữ liệu Panthera, 272/408 action gripper có giá trị `>= 0.5` nghĩa là mở; các ghi chú trước đây gọi nhầm chúng là đóng.

### Quy ước đã xác minh và thay đổi đã làm

- Đối chiếu ảnh mô phỏng episode 0 với state/action: Panthera dùng `1 = mở, 0 = đóng`; Ash-DROID dùng `0 = mở, 1 = đóng`. Phép ánh xạ ở cả state và action là `1.0 - value`.
- Cập nhật `ash_research/tools/prepare_ash_panthera.py`: đổi gripper state/action sang quy ước Ash trước khi tính normalization; các action khớp vẫn được chuẩn hóa theo delta `target - current_state`. Normalization chỉ dùng 546 episode train, 164,062 frame, seed 42.
- Tạo `ash_research/models/Ash-DROID-Panthera-TrainOnly-GripperMapped/`. Weights được hard-link với Ash gốc, không tạo thêm bản sao 3 GB. Mapping sidecar ghi lại quy ước và phép chuyển đổi.
- Cập nhật `ash_research/tools/modal_ash_offline_eval.py`: xác thực mapping, đảo gripper của `observation.state` trước inference, đảo gripper action Ash về Panthera trước khi so sánh; baseline giữ state và target vẫn tính trong quy ước Panthera.
- Đổi đường dẫn normalization/mapping trên Modal sang `ash_panthera_train_only_gripper_mapped_*`; report mới được ghi riêng tại `/runs/ash_panthera_pretrained_holdout_gripper_mapped.json` và `.csv`, không ghi đè kết quả cũ.
- Cập nhật `ash_research/README.md` với các lệnh upload, chạy 3 mẫu/episode và tải report mới.

### Trạng thái sau khi chạy lại

Lượt inference Modal đã hiệu chỉnh đã chạy xong. JSON/CSV hiện được lưu trong `ash_research/outputs/ash-study/ash-runs/03_holdout_gripper_mapped/`. Phân tích metric và baseline được ghi ở mục 12. Kết quả vẫn là action imitation offline; chưa fine-tune Ash và chưa đo grasp success trong RoboTwin.

## 12. Kết quả holdout sau khi hiệu chỉnh gripper

Report: `ash_research/outputs/ash-study/ash-runs/03_holdout_gripper_mapped/ash_panthera_pretrained_holdout_gripper_mapped.json` và `.csv`. Chạy pretrained Ash trên NVIDIA A100-SXM4-40GB, 136 episode holdout, 3 frame mỗi episode (408 mẫu), seed 42. Normalization chỉ dùng 546 episode train / 164,062 frame. Latency trung bình 180.76 ms, p50 177.20 ms, p95 208.63 ms; peak VRAM 3.35 GB.

| Chiều action | MAE | RMSE | Baseline giữ state (MAE) |
|---|---:|---:|---:|
| `joint_0` | 0.007971 | 0.011467 | 0.006348 |
| `joint_1` | 0.026117 | 0.033850 | 0.016017 |
| `joint_2` | 0.020462 | 0.027924 | 0.013342 |
| `joint_3` | 0.024442 | 0.030844 | 0.012797 |
| `joint_4` | 0.003108 | 0.004601 | 0.000936 |
| `joint_5` | 0.005285 | 0.007140 | 0.001107 |
| `gripper` | 0.474423 | 0.480773 | 0.005937 |

MAE tổng `0.080258`, RMSE tổng `0.182922`; baseline MAE tổng `0.008069`. Gripper binary accuracy là `0.625` (62.5%). So với lượt chưa mapping, metric mới được tính theo đúng quy ước, nhưng kết quả cũ không phải baseline so sánh hợp lệ.

Phân tích CSV ở ngưỡng `0.5`: target có 272 mẫu mở và 136 mẫu đóng. Ash dự đoán 255 mẫu mở và 153 mẫu đóng; recall mở `0.6875`, recall đóng `0.5`, balanced accuracy `0.59375`. Baseline luôn dự đoán mở đạt accuracy `0.666667`; baseline giữ nguyên gripper state đạt `0.997549` trên đúng 408 frame lấy mẫu. Do đó accuracy 62.5% của Ash thấp hơn cả baseline theo lớp đa số và baseline giữ state. Các action gripper tại những frame này thường giữ nguyên trạng thái hiện tại.

Cả sáu joint MAE cũng cao hơn baseline giữ state theo từng chiều; MAE tổng của Ash gần 9.95 lần baseline. Kết luận hiện tại: adapter gripper đã được xử lý đúng và lượt đánh giá chạy thành công, nhưng **Ash pretrained chưa bắt chước action Panthera tốt trên holdout**. Đây không chứng minh trực tiếp nhận diện vật thể kém và cũng không phải tỷ lệ gắp thành công. Bước tiếp theo là chạy smoke fine-tune ngắn bằng trainer riêng, sau đó mới tiếp tục run dài và đánh giá lại.

## 13. Tạo trainer fine-tune Ash trên Modal

Ngày cập nhật: 10-12-2026

- Tạo `ash_research/tools/modal_ash_finetune.py`, một Modal app riêng cho `AshPolicy`; `tools/train/modal_train.py` vẫn chỉ dành cho ACT/SmolVLA.
- Trainer dùng LeRobot `LeRobotDataset` với action chunk 15 bước. Nó tạo chỉ số mẫu hợp lệ theo `dataset_from_index` và chiều dài từng episode, tránh chunk vượt qua biên episode; sampler chỉ nhận 546 episode train và kiểm tra `episode_index` mỗi batch. Nếu sampler phát ra episode ngoài train split, run dừng.
- Mỗi batch đổi `observation.state.gripper` và `action.gripper` từ Panthera sang quy ước Ash; hai camera `workspace`/`wrist` được map sang tên Ash. Sau đó dùng processor của Ash cho chuẩn hóa, đổi action khớp sang delta và mã hóa task prompt.
- Dùng loss flow-matching PI05, AdamW (LR mặc định `2.5e-5`), warmup + cosine schedule, gradient clipping và gradient checkpointing. Modal GPU cấu hình A100 80GB; batch mặc định 1 để smoke trước.
- Lưu `model.safetensors` theo định dạng Ash, kèm `training_state.pt` gồm optimizer/scheduler/RNG để resume từ `checkpoints/last`. `--steps` là tổng số bước mục tiêu; `schedule_steps` phải giữ cố định khi resume.
- Cập nhật `modal_ash_offline_eval.py` nhận `--checkpoint-run <run>`; report fine-tune được ghi riêng trong `/runs/<run>/eval/` và vẫn dùng holdout seed 42.
- Viết hướng dẫn lệnh và kiểm tra tại `ash_research/docs/ash-finetune-modal.md`; smoke 200 bước, resume 20.000 bước, trạng thái và tải/so sánh report.

Trainer mới chỉ được tạo và rà soát tĩnh; **chưa xác nhận forward mới trên GPU**. Hai lần khởi tạo đã dừng trước optimizer update. Bước kế tiếp: chạy smoke bằng tên run mới, kiểm tra loss/gradient/checkpoint, rồi mới quyết định resume tới 20.000 bước.

## 14. Sửa lỗi smoke fine-tune: số layer Ash không khớp PI05 mặc định

Ngày cập nhật: 10-12-2026

- Lần train đầu dừng ở `policy(model_batch)` với `ValueError: zip() argument 2 is shorter than argument 1`, trong PI05 `PaliGemmaWithExpertModel.forward()`.
- Ash giữ 18 layer ở nhánh PaliGemma nhưng chỉ 9 layer action expert, có layer ID `[0, 1, 4, 10, 13, 14, 15, 16, 17]`. Đường train joint mặc định của LeRobot ghép toàn bộ hai danh sách bằng `zip(..., strict=True)`, nên không dùng được với cấu hình Ash. Inference trước đó vẫn chạy vì nó tạo KV cache cho toàn bộ prefix rồi chạy action expert riêng trên các layer được giữ.
- Cập nhật `modal_ash_finetune.py` để dùng cùng luồng cached-prefix khi tính loss flow-matching: forward prefix có gradient và cache, sau đó forward action expert với cache đó. Thêm xác nhận số layer và layer ID để báo lỗi cấu hình rõ ràng trước khi lấy batch.
- Lỗi xảy ra trong forward đầu tiên, trước `backward()`, `optimizer.step()` và checkpoint đầu tiên; vì vậy không có weight update nào cần khôi phục. Run name cũ có thể đã để lại thư mục dở dang trên Volume; dùng tên mới như `ash_panthera_seed42_smoke_v2` khi chạy lại.
- Đã chạy `python -m py_compile` cho trainer/evaluator sau khi cập nhật; cú pháp hợp lệ. Chưa chạy lại trên GPU Modal, nên cần smoke 200 bước để xác minh đường cached-prefix thực tế trước khi train dài.

## 15. Sửa lỗi layer ID của KeyValueBlock

Ngày cập nhật: 10-12-2026

- Lần chạy kế tiếp dừng trong phần kiểm tra layer ID, trước vòng lặp train, với `AttributeError: 'Module' object has no attribute 'layer_idx'`.
- `build_network()` thay layer ngôn ngữ cuối bằng `KeyValueBlock`. Layer này lưu `layer_idx` trực tiếp trên chính nó và phần `self_attn` chỉ là `nn.Module` chứa các projection K/V, nên kiểm tra cũ đọc nhầm đường dẫn `layer.self_attn.layer_idx`.
- Sửa trainer để lấy ID từ `self_attn.layer_idx` ở layer thường hoặc `layer.layer_idx` ở `KeyValueBlock`; vẫn xác minh đủ 18 layer ngôn ngữ, 9 expert và expert IDs là tập con của language-cache IDs.
- Chạy lại `py_compile`: thành công. Chưa gọi GPU sau sửa đổi này. Dùng run name mới `ash_panthera_seed42_smoke_v3`; không cần resume vì chưa có bước optimizer/checkpoint.

## 16. Tắt gradient checkpointing ở transformer khi cần KV cache

Ngày cập nhật: 10-12-2026

- Lần chạy tiếp theo in cảnh báo ``use_cache=True is incompatible with gradient checkpointing. Setting use_cache=False`` rồi lỗi khi `KeyValueBlock` gọi `cache.update(...)` trên cache `None`.
- `gradient_checkpointing_enable()` đã bật cờ `gradient_checkpointing` cho language model. Trong lúc train, LeRobot `PiGemmaModel.forward()` tự chuyển `use_cache` thành `False`; Ash cần `use_cache=True` để `KeyValueBlock` tạo cache prefix cho nhánh expert rút gọn.
- Cập nhật helper cài custom forward để tắt các cờ gradient checkpointing bên trong hai transformer stack (language và expert) trước khi chạy cached-prefix. Giữ lại cờ của PI05 cho checkpoint hooks ở vision/embedding.
- Lỗi xuất hiện trong forward đầu tiên, trước `backward()`, `optimizer.step()` và checkpoint. `py_compile` chạy thành công sau chỉnh sửa. Chưa xác minh trên Modal; chạy lại smoke bằng run mới `ash_panthera_seed42_smoke_v4`, sau đó mới resume dài nếu forward/checkpoint đều qua.

## 17. Sửa khôi phục CUDA RNG khi resume

Ngày cập nhật: 10-12-2026

- Smoke `ash_panthera_seed42_smoke_v4` đã hoàn tất 200/200 bước trên NVIDIA A100-SXM4-80GB, elapsed 3.36 phút, peak VRAM 15.25 GB; checkpoint Ash weights khoảng 3.2 GiB đã được lưu.
- Lượt resume tới 20,000 dừng khi khôi phục RNG: `TypeError: RNG state must be a torch.ByteTensor` tại `torch.cuda.set_rng_state_all`. Code trước đó nạp toàn bộ `training_state.pt` với `map_location="cuda"`, làm các RNG ByteTensor bị đưa lên GPU.
- Sửa resume để nạp state trên CPU và truyền các CUDA RNG ByteTensor CPU cho `set_rng_state_all`. Optimizer load state theo tham số model trên CUDA.
- Lỗi xảy ra trước bước optimizer 201; checkpoint ở bước 200 còn dùng được. Có thể chạy lại đúng run `ash_panthera_seed42_smoke_v4` với `--resume`; không cần train lại smoke.
- Đã rà cú pháp sau thay đổi; chưa thử lại resume trên Modal.

## 18. Fine-tune Ash 20.000 bước đã hoàn tất

Ngày cập nhật: 10-12-2026

- Run: `ash_panthera_seed42_smoke_v4`; tiếp tục từ checkpoint step 200 lên tổng step 20.000, batch size 1, LR ban đầu `2.5e-5`, schedule 20.000, seed/split seed 42.
- Modal báo `status: completed`, `steps_completed: 20000`; checkpoint cuối đã commit tại `/data/runs/ash_panthera_seed42_smoke_v4/checkpoints/last/pretrained_model` trên volume `vrs-data`.
- Phần resumed training mất 117.74 phút; cộng smoke 200 bước 3.36 phút là khoảng 121.1 phút trong function time. GPU NVIDIA A100-SXM4-80GB, peak VRAM 15.24 GB.
- Batch cuối có `loss=0.057262`, `grad_norm=2.6781`, LR `2.5e-6`. Đây là loss/gradient của batch cuối, không phải trung bình toàn run; loss batch trong log dao động. Trainer clip gradient ở ngưỡng mặc định 1.0; norm log là trước khi clip.
- Modal client báo timeout khi đợi log cuối, nhưng ứng dụng đã in summary `completed`, báo checkpoint committed ở step 20.000 và `✓ App completed`; đây là timeout lấy log cuối chứ không phải train thất bại.
- Bước tiếp theo: chạy `modal_ash_offline_eval.py::evaluate --samples-per-episode 3 --checkpoint-run ash_panthera_seed42_smoke_v4`, tải JSON/CSV về, rồi so sánh với pretrained và state-hold baseline. Chỉ sau đánh giá offline mới quyết định tích hợp checkpoint vào RoboTwin; metric hiện tại chưa phải grasp success.

## 19. Holdout fine-tuned Ash sau 20.000 bước

Ngày cập nhật: 10-12-2026

- Report: `ash_research/outputs/ash-study/ash-runs/04_finetune_ash_panthera_seed42_smoke_v4/ash_panthera_holdout_gripper_mapped.json` và `.csv`. Đánh giá checkpoint `ash_panthera_seed42_smoke_v4` trên 136 episode holdout, 3 frame/episode, tổng 408 mẫu; split seed 42, normalization từ 546 episode train. GPU evaluator A100-SXM4-40GB; latency trung bình 238.84 ms, p50 233.89 ms, p95 249.89 ms; peak inference VRAM 3.35 GB.
- MAE tổng `0.021196` và RMSE tổng `0.045666`, so với pretrained lần lượt `0.080258` và `0.182922`: giảm 73.59% MAE và 75.04% RMSE. Tất cả sáu joint MAE cũng giảm so với pretrained.
- Gripper binary accuracy `0.997549` = 407/408 mẫu; confusion: TP 272 mở, TN 135 đóng, FP 1 dự đoán mở nhầm, FN 0. Tuy vậy gripper MAE liên tục là `0.107911`, so với baseline giữ state `0.005937`. Target mở trung bình 1.0, dự đoán mở trung bình 0.894; target đóng trung bình 0.0217, dự đoán đóng trung bình 0.127. Do đó ngưỡng 0.5 phân loại đúng gần hết, nhưng biên độ action gripper còn bias lên và baseline giữ state tốt hơn cho continuous imitation.
- Baseline giữ state có MAE tổng `0.008069`, thấp hơn model tổng. Theo từng chiều, joint_0..joint_3 của model tốt hơn baseline; joint_4, joint_5 và gripper continuous MAE vẫn cao hơn baseline. Kết quả này cho thấy fine-tune cải thiện mạnh so với Ash pretrained nhưng không thắng mọi baseline.
- Kết quả là action imitation offline, không phải tỷ lệ gắp thành công. `tools/twin/policy_bridge.py` hiện chỉ nạp policy LeRobot ACT/SmolVLA qua `PreTrainedConfig`, chưa hỗ trợ custom `AshPolicy`. Bước tiếp theo là mở rộng bridge để tải checkpoint Ash, map đúng hai camera/state/action và kiểm tra giới hạn gripper; sau đó chạy closed-loop RoboTwin trên cùng task/scenario để đo grasp success.



## 20. Tích hợp Ash vào policy bridge cho pilot closed-loop

Ngày cập nhật: 10-12-2026

- Thêm loader riêng cho checkpoint custom `AshPolicy` trong `tools/twin/policy_bridge.py`; tự đọc `panthera_mapping.json`, map `workspace` → `exterior_image_1_left` và `wrist` → `wrist_image_left`, rồi dùng processor Ash để chuẩn hóa/giải mã action.
- Chuyển gripper state Panthera `1=mở, 0=đóng` sang Ash `0=mở, 1=đóng` trước inference; đổi action về quy ước Panthera sau inference. Có chế độ `--gripper-mode binary` để đưa giá trị về đúng 0/1 như trong dataset.
- Thêm `--action-steps` cho Ash, mặc định 1: sau mỗi action sẽ lấy observation mới và dự đoán lại; lựa chọn này tạo closed-loop từng action thay vì áp trọn chunk 15 bước trước khi quan sát lại.
- Củng cố `SafetyFilter` trong `tools/twin/twin_eval.py`: action NaN/Inf dừng episode, joint target được kiểm tra theo giới hạn và bước nhảy, gripper bị chặn trong [0, 1].
- Tải checkpoint fine-tuned từ Modal về `outputs/ash-study/ash-runs/04_finetune_ash_panthera_seed42_smoke_v4/checkpoint/pretrained_model/`; đủ 13 file, weights `model.safetensors` 3,477,058,248 byte.
- Kiểm tra tại laptop: `py_compile` và CLI help thành công; smoke bridge với policy giả xác nhận tên hai camera, RGB decode, đổi gripper state/action. Máy hiện tại không có `sapien` hay `envs`, vì vậy chưa chạy simulator.
- Hướng dẫn pilot, chuẩn bị checkpoint, lệnh server/client và summarise được ghi ở `docs/ash-robotwin-closed-loop.md`. Bước kế tiếp là đồng bộ hai file `tools/twin/policy_bridge.py`, `tools/twin/twin_eval.py` sang Ubuntu, chạy 1 expert episode và 1 Ash episode cùng seed 77, rồi mới tăng lên nhiều episode.

## 21. Kiểm tra lại khả năng chạy pilot trong WSL

Ngày cập nhật: 10-12-2026

- Shell hiện tại là WSL2 trên máy `MSI`, Ubuntu với Python 3.12.3. `/dev/dxg` tồn tại nhưng không có `nvidia-smi` hay thư viện CUDA WSL; `torch`, `lerobot`, `sapien`, `envs` và `modal` chưa cài. Chưa có môi trường CUDA/RoboTwin có thể chạy pilot.
- SHA-256 của `tools/twin/policy_bridge.py` và `tools/twin/twin_eval.py` khớp với bản Windows. Checkpoint 20.000 bước có đủ 13 file ở WSL; file weights cũng tồn tại trong bản Windows, nhưng chưa đối chiếu xong SHA-256 toàn file do đọc 3,3 GiB qua ổ D: chậm.
- Không chạy episode mô phỏng trong lần kiểm tra này. Bước kế tiếp vẫn là chuyển mã/checkpoint sang host Ubuntu có CUDA hoạt động, LeRobot và RoboTwin/SAPIEN; sau đó chạy expert seed 77 trước Ash cùng seed.
