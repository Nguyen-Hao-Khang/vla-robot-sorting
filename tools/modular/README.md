# Modular sorting application

This folder holds the modular application evaluated in the report (Chapters 6 and 7). A rule-based parser reads a Vietnamese or English command. An RGB attribute selector picks the object and the tray, and a learned pose head predicts the grasp and place poses. Shape-specific refiners correct the grasp, and the RoboTwin motion executor converts the poses into joint and gripper commands.

## Evaluated revision

The Python files and scenario manifests here are the exact revision used for the reported runs. `EVALUATED.sha256` lists their hashes. Each run record on the evidence dataset carries an `IMPLEMENTATION.sha256` file, and its entries match these files. To keep that correspondence, the folder is excluded from formatting and linting (`pyproject.toml`, `.pre-commit-config.yaml`). Check the folder with:

```bash
cd tools/modular && sha256sum -c EVALUATED.sha256
```

The pose-head ablation added the `VRS_LIVE_GEOMETRY_POSE` switch and per-stage timing to `live_policy.py`, `live_scenarios.py` and `live_sorting.py`. With the switch unset, the main scenario suite reproduced 160 of the 162 outcomes of the 13 December run.

## Modules

| Area | Modules |
|---|---|
| Entry point and simulator loop | `live_sorting.py`, `live_scenarios.py`, `live_sandbox.py`, `live_display.py`, `live_reacquire.py`, `rehearsal.py` |
| Command parsing and refusal | `live_commands.py` |
| RGB proposals and attribute selection | `dense_regions.py`, `regions.py`, `region_policy.py`, `region_fused.py`, `formal_grounding.py`, `live_domain.py`, `live_optics.py`, `robust_input.py` |
| Pose head and frozen SmolVLA features | `model.py`, `live_policy.py`, `probe.py` |
| Grasp refiners and geometry checks | `wood_grasp.py`, `evening_grasp.py`, `prism_grasp.py`, `live_geometry.py`, `live_group.py`, `robust_pick_fit.py` |
| RoboTwin harness | `sim.py`, `check.py`, `native.py`, `native_appearance.py`, `evening_cases.py`, `evening_act.py` |
| Scoring and reports | `live_sorting_summary.py`, `compare_scenario_runs.py`, `pose_ablation_report.py`, `verify_frozen_evaluation.py`, `attribute_probe.py`, `robust_windows_audit.py` |

Module names that start with `evening_` or `prism_` come from the development sessions that introduced them. They were kept so that the hashes stay comparable.

## Running

The application runs on Ubuntu with the Panthera-HT RoboTwin fork (SAPIEN) and a separate LeRobot 0.7 environment for the model. The modules locate their inputs under a data root and expect the layout of the evaluation kit, for example `<data>/DAMH-Bridge/vla-sim-next` and `<data>/DAMH-Bridge/models`. The kit contains the region models, the adapted attribute heads, the launch scripts and their lock files. It is published with the run records in the [evidence dataset](https://huggingface.co/datasets/vla-robot-sorting/vla-robot-sorting-evidence). The pose head reads frozen features from the [SmolVLA checkpoint](https://huggingface.co/vla-robot-sorting/smolvla-delta-eef-mix498), which goes in `<data>/DAMH-Bridge/models/smolvla_delta_eef_mix498_010000/pretrained_model`. The lock check of the launch scripts also covers the [ACT baseline checkpoint](https://huggingface.co/vla-robot-sorting/act-v2-435) in `<data>/DAMH-Bridge/models/act_v2_435_030000/pretrained_model`.

The report's scenario suite was started as follows. `--model-python` is the interpreter of the LeRobot environment:

```bash
export VRS_ADAPTED_VISION=<data>/DAMH-Bridge/vla-sim-overnight/live-domain-adapted.npz
export VRS_GROUP_REACQUIRE=1 VRS_GROUP_PREFLIGHT=1 VRS_PLANNER_OBSTACLES=1 PYTHONUTF8=1
python live_sorting.py scenarios --data <data> --robotwin <RoboTwin> \
    --model-python <lerobot-python> --device cpu --out <output-dir> \
    --scenario-manifest LIVE-SCENARIOS-FINAL-REPORT.json --headless
```

Set `VRS_LIVE_GEOMETRY_POSE=1` to replace the pose head with the geometric baseline of the ablation. Use `LIVE-SCENARIOS-DEV.json` without `--headless` for a free-command demonstration in the SAPIEN viewer.
