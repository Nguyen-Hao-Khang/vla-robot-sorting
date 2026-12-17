"""Offline SmolVLA probes. Outputs measured action response, not a success rate."""
from __future__ import annotations
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


def rows_to_probe(root):
    groups = defaultdict(list)
    for line in (root / "collection.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("decision") == "accepted" and r["family"] == "kit-v0":
            groups[r["layout_seed"]].append(r)
    return [
        (group[0], group[1]) for group in groups.values()
        if len(group) >= 2 and group[0]["target"] != group[1]["target"]
    ][:3]


def load_runner(bridge, ckpt, snapshot, device, n, *, runner=None, camera_map=None):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel
    cfg = PreTrainedConfig.from_pretrained(str(ckpt))
    if cfg.vlm_model_name != "HuggingFaceTB/SmolVLM2-500M-Video-Instruct":
        raise ValueError(f"No bundled VLM configuration for {cfg.vlm_model_name}")
    metadata = Path(__file__).with_name("vlm-config")
    for entry in metadata.glob("*.json"):
        copyfile(entry, snapshot / entry.name)
    copyfile(ckpt / "tokenizer" / "tokenizer.json", snapshot / "tokenizer.json")
    cfg.vlm_model_name = str(snapshot)
    cfg.device = device
    cfg.load_vlm_weights = False
    bridge.pb.apply_inference_options(cfg, n, None)
    original = SmolVLMWithExpertModel.__init__

    def init_fp32(model, *a, **kw):
        original(model, *a, **kw)
        model.float()

    with patch.object(SmolVLMWithExpertModel, "__init__", init_fp32):
        policy = get_policy_class(cfg.type).from_pretrained(str(ckpt), config=cfg, strict=True).eval()
    if runner is None:
        runner = bridge.pb.PolicyRunner.__new__(bridge.pb.PolicyRunner)
    runner.torch = torch
    runner.device = torch.device(device)
    runner.policy = policy.to(runner.device)
    runner.pre, runner.post = make_pre_post_processors(
        cfg, pretrained_path=str(ckpt),
        preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": str(ckpt / "tokenizer")}},
    )
    runner.image_keys = [
        key for key in cfg.input_features
        if key.startswith("observation.images.") and "empty_camera" not in key
    ]
    runner.camera_map = camera_map or {"workspace": "camera2", "wrist": "camera1"}
    runner.policy_type = cfg.type
    runner.n_action_steps = cfg.n_action_steps
    runner.temporal_ensemble = getattr(cfg, "temporal_ensemble_coeff", None)
    runner._logged_first_step = False
    return runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    import torch

    data = args.data
    sys.path.insert(0, str(data / "DAMH-Bridge/vla-ubuntu-check"))
    import check

    bridge = check.imports(data)
    root = data / "DAMH-Bridge/incoming/vrs-paired-cf-20261205"
    ckpt = data / "DAMH-Bridge/models/smolvla_delta_eef_mix498_010000/pretrained_model"
    n = 8
    pairs = rows_to_probe(root)
    if len(pairs) != 3:
        raise RuntimeError(f"Need three logged counterfactual pairs, found {len(pairs)}")
    report = {"checkpoint": str(ckpt), "precision": "FP32", "pairs": [], "closure": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def persist():
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with TemporaryDirectory(prefix="vrs-config-") as d:
        runner = load_runner(bridge, ckpt, Path(d), args.device, n)
        print("CHECKPOINT_LOADED", flush=True)

        def predict(folder, at, task):
            images = {key: (folder / key / f"{at:06d}.jpg").read_bytes() for key in ("workspace", "wrist")}
            q = np.load(folder / "states.npy")[at]
            pos, rot, *_ = bridge.tk.fk(q[:6])
            state = np.r_[pos, bridge.de.rot_to_rotvec(rot), q[6]].tolist()
            runner.reset()
            random.seed(24)
            torch.manual_seed(24)
            return np.asarray([runner.act(state, images, task) for _ in range(n)])

        for a, b in pairs:
            folder = root / "raw" / a["folder"]
            task_a, task_b = a["expert"]["text"], b["expert"]["text"]
            other = root / "raw" / b["folder"]
            _, demo_a = bridge.de.joints_to_delta_eef_trajectory(
                bridge.tk, np.load(folder / "states.npy"), np.load(folder / "actions.npy")
            )
            _, demo_b = bridge.de.joints_to_delta_eef_trajectory(
                bridge.tk, np.load(other / "states.npy"), np.load(other / "actions.npy")
            )
            def demo_difference(at):
                return float(np.linalg.norm((demo_a[at:at + n, :2] - demo_b[at:at + n, :2]).sum(0)) * 1000)
            strongest = max(range(15, 60), key=demo_difference)
            for at in sorted({0, 24, strongest}):
                first, second = predict(folder, at, task_a), predict(folder, at, task_b)
                row = {
                    "layout_seed": a["layout_seed"], "frame": at, "target_a": a["target"], "target_b": b["target"],
                    "language_a": a["language"], "language_b": b["language"],
                    "translation_sum_a_mm": (first[:, :3].sum(0) * 1000).round(3).tolist(),
                    "translation_sum_b_mm": (second[:, :3].sum(0) * 1000).round(3).tolist(),
                    "demo_change_in_sum_xy_mm_at_same_frame_index": round(demo_difference(at), 3),
                    "change_in_sum_xy_mm": round(float(np.linalg.norm((first[:, :2] - second[:, :2]).sum(0)) * 1000), 3),
                }
                report["pairs"].append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                persist()
            actions = np.load(folder / "actions.npy")
            closes = np.flatnonzero((actions[:-1, 6] > 0.5) & (actions[1:, 6] <= 0.5))
            if len(closes):
                start = max(0, int(closes[0]) - 3)
                predicted = predict(folder, start, task_a)
                row = {
                    "seed": a["seed"], "target": a["target"], "start": start,
                    "demo_gripper": actions[start:start + n, 6].round(3).tolist(),
                    "predicted_gripper": predicted[:, 6].round(3).tolist(),
                }
                report["closure"].append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                persist()
    report["completed"] = True
    persist()


if __name__ == "__main__":
    main()

