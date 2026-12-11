# Kho lưu các lượt chạy Ash

Các kết quả được gom theo thứ tự thí nghiệm. Split và checkpoint SmolVLA dùng chung vẫn nằm ở thư mục `ash-study` cha.

| Thư mục | Nội dung | Kết luận |
|---|---|---|
| `01_modal_smoke/` | Một frame, kiểm tra nạp Ash và đầu ra action chunk `(1, 15, 7)`. | Qua kiểm tra inference cơ bản; chưa đánh giá task. |
| `02_holdout_pre_mapping/` | JSON/CSV 408 mẫu trước khi đổi quy ước gripper. | Chỉ lưu lịch sử; không dùng metric để kết luận do state/action gripper lệch quy ước. |
| `03_holdout_gripper_mapped/` | Ash pretrained trên 136 episode holdout, 3 frame/episode. | MAE `0.080258`, RMSE `0.182922`, baseline giữ state `0.008069`, gripper binary accuracy `62.5%`; chưa phải grasp success. |
| `04_finetune_ash_panthera_seed42_smoke_v4/` | Checkpoint fine-tuned 20.000 bước và holdout; weights đã tải về `checkpoint/pretrained_model/`. | MAE `0.021196`, RMSE `0.045666`, gripper binary accuracy `99.75%`; overall MAE vẫn kém baseline giữ state. |
| `05_closed_loop_robotwin_pilot/` | Thư mục đích cho expert/policy pilot trên Ubuntu. | Chưa có kết quả mô phỏng; chạy theo `ash_research/docs/ash-robotwin-closed-loop.md`. |

Holdout gồm 408 mẫu từ 136 episode, split seed 42. Fine-tuned giảm MAE 73.6% và RMSE 75.0% so với pretrained, nhưng những metric này chỉ đo action imitation. Tỷ lệ gắp thành công chỉ được báo cáo sau khi chạy RoboTwin.

Checkpoint fine-tuned cần cho evaluator:

```text
ash_research/outputs/ash-study/ash-runs/04_finetune_ash_panthera_seed42_smoke_v4/checkpoint/pretrained_model/
```
