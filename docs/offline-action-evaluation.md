# Offline action evaluation

This workflow measures how well a fine-tuned policy reproduces expert actions on held-out episodes. It does not require RoboTwin or a physical robot.

## Split design

`tools/train/episode_split.py` reads the LeRobot episode metadata and groups episodes by their exact task instruction. It randomizes whole task groups with a fixed seed, then puts approximately 20% of episodes in the evaluation split. This keeps every episode intact and prevents identical task strings from appearing in both splits.

The dataset has many task instructions that occur once. LeRobot's built-in `dataset.eval_split` holds out the last fraction of episodes per task; for a task with one episode, that would hold out the only example. This workflow instead assigns complete task groups randomly so the training split retains most singleton-task examples while keeping the two splits disjoint by instruction.

The split manifest is saved to `/data/runs/<run>.split.json` on the Modal volume. It records the seed, episode IDs, and actual split fraction. Use a fresh run name for this experiment. The existing 20,000-step checkpoint was trained on the full dataset and cannot be used as an unbiased held-out result.

## Train a fresh split checkpoint

From the repository root in PowerShell:

```powershell
modal run --detach tools/train/modal_train.py::train --dataset blocks_v1 --run smolvla_blocks_v1_holdout --steps 20000 --batch 64 --save-freq 2000 --eval-fraction 0.2 --split-seed 42
```

The training function uses only `train_episodes` from the manifest. It refuses to resume a checkpoint if its saved episode list does not match the manifest. Training with `--eval-fraction 0` retains the original full-dataset behavior.

## Score held-out episodes

After training completes, run the offline evaluator on Modal's A100:

```powershell
modal run tools/train/modal_train.py::evaluate --dataset blocks_v1 --run smolvla_blocks_v1_holdout --samples-per-episode 3
```

The evaluator samples evenly spaced frames from each held-out episode and supplies the two physical views using the training mapping: `wrist` to `camera1`, and `workspace` to `camera2`. The checkpoint's `camera3` input remains an empty image slot, as in the training setup.

It writes:

- `/data/runs/<run>.offline_eval.json`: overall and per-action-dimension MAE/RMSE, a state-hold baseline, and binary gripper accuracy at threshold 0.5.
- `/data/runs/<run>.offline_eval.csv`: episode/frame/task, recorded action, predicted action, and per-dimension absolute error for each sampled frame.

Download the split and result files with:

```powershell
modal volume get vrs-data /runs/smolvla_blocks_v1_holdout.split.json .\ash_research\outputs\ash-study\smolvla_blocks_v1_holdout.split.json
modal volume get vrs-data /runs/smolvla_blocks_v1_holdout.offline_eval.json .\ash_research\outputs\ash-study\smolvla_blocks_v1_holdout.offline_eval.json
modal volume get vrs-data /runs/smolvla_blocks_v1_holdout.offline_eval.csv .\ash_research\outputs\ash-study\smolvla_blocks_v1_holdout.offline_eval.csv
```

## Interpretation

These metrics measure action imitation on held-out task instructions. Lower action MAE/RMSE is better; compare against the state-hold baseline as well as across checkpoints. Gripper accuracy treats values at or above 0.5 as one class. It does not measure object-detection accuracy, task completion, or grasp success. Those claims still require a simulator or robot evaluation.

The evaluation runs on a rented Modal A100 and may incur GPU charges. The workflow is prepared but no new Modal run is started automatically.
