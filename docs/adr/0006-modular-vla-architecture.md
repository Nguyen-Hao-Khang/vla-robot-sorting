# ADR 0006: Modular sorting pipeline with frozen SmolVLA encoder

- Status: Accepted
- Date: 2026-12-17

## Context

The project evolved through three architecture stages:

1. **Midterm stage (`sprint1-archive`):** an initial digital-twin sorting prototype with Gemini-based command routing and scripted planning, which did not use a trained VLA policy.
2. **End-to-end VLA pivot (ADR 0002, ADR 0005):** fine-tuning SmolVLA (0.45B) directly from overview/wrist RGB, joint state, and bilingual instructions to 50-step joint chunks. Across closed-loop rounds on `TEST seed 10`, the end-to-end policy learned to grasp (`35/60` grasps at `c4b`) but failed to condition object selection on the instruction (`9/60` target picks, `4/60` completions). A final unfreezing run on 2,874 episodes (including 1,105 instruction-paired episodes) up to ~1.6 epochs still did not pass the pre-specified primary criterion (`6/60` completions, `9/31` target picks at `k=25`; `9/60` and `13/25` at secondary `k=10`, $p=0.089$).
3. **Need for a verifiable sorting application:** the course deliverable requires an integrated sorting application with stage-level error attribution and deterministic refusal before motion when commands are ambiguous or infeasible.

## Options

| Option | Description |
|---|---|
| A. End-to-end SmolVLA only | Deploy the fine-tuned end-to-end policy as the final sorting application |
| B. Modular pipeline with frozen SmolVLA encoder | Explicit bilingual rule parser, LAB colour differencing + tray edge matching, kernel ridge attribute classifier, pose head on frozen SmolVLA VL features, geometric silhouette refiners, and damped-least-squares IK through the shared safety layer |
| C. Pure geometry without VLA features | Same modular pipeline, replacing the pose head with a hand-written geometric grasp/place rule |

## Decision

Adopt **Option B** (`tools/modular`) as the evaluated sorting application, while keeping **Option A** as the parallel end-to-end research track for Stage 2.

- **Supervising selection directly:** decoupling selection from motion raised single-object completion on held-out scenes to `50/60` (`83.3%`) and refusal accuracy to `29/30` (`96.7%`).
- **Retaining VLA features where measured:** keeping the pose head driven by frozen SmolVLA encoder features outperformed the geometry-only baseline (Option C) in a paired 162-scene rerun (`51/60` vs `42/60` on single commands, McNemar $p=0.035$; `80/132` vs `58/132` across positive trials, $p=1.1 \times 10^{-4}$).
- **Keeping hardware and calibration readiness separate:** `src/vla_robot_sorting/hardware` and `src/vla_robot_sorting/calibration` hold the Panthera-HT control layer (written against the vendor Panthera-HT_ROS2 interfaces, unit-tested only against an in-memory ROS graph, not yet run on the arm) and Zhang camera calibration, without altering the locked `tools/modular` evaluation snapshot (`EVALUATED.sha256`).

## Consequences

- Command coverage is bounded by the bilingual rule dictionary and template grammar; the midterm Gemini router remains isolated as an exploratory CLI outside quantitative evaluation.
- Quantitative evidence in the report comes from simulation; Stage 2 focuses on physical Panthera-HT validation and closing the language-conditioning gap for end-to-end VLA with paired real demonstrations.
