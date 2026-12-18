"""Run the local ACT checkpoint on the locked Panthera appearance cases."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import socket
import struct
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

import native


BRIDGE = "DAMH-Bridge"
SOURCE = f"{BRIDGE}/incoming/vrs-fixed-rate-scoped.0Z2B7gfe/source"
TRAINING = f"{BRIDGE}/incoming/vrs-fixed-rate-435"
CHECKPOINT = f"{BRIDGE}/models/act_v2_435_030000/pretrained_model"
TRAIN_REPO = "local/panthera_435"
DATA_ROOT = Path("/mnt/data")


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def policy_bridge(data):
    source = data / SOURCE / "tools/twin"
    sys.path.insert(0, str(source))
    import policy_bridge as bridge

    if Path(bridge.__file__).resolve() != source / "policy_bridge.py":
        raise RuntimeError(f"Unexpected policy bridge: {bridge.__file__}")
    return bridge


def training_entries(data):
    manifest = read_json(data / TRAINING / "source-manifest.json")
    entries = native.by_seed(manifest["entries"])
    if manifest["episodes"] != 435 or len(entries) != 435:
        raise ValueError("Expected all 435 ACT training episodes in the source manifest")
    return entries


def training_exclusion(data, selected):
    entries = training_entries(data)
    plans = {row["plan_sha256"] for row in entries.values()}
    layouts = set()
    for seed, entry in entries.items():
        meta = read_json(data / BRIDGE / "incoming" / entry["raw"] / "meta.json")
        if meta["seed"] != seed or meta["replay_plan_sha256"] != entry["plan_sha256"]:
            raise ValueError(f"Training provenance mismatch for seed {seed}")
        layouts.add(json.dumps(native.layout_signature(meta["spawns"])))
    for _, _, plan, plan_sha, spawns in selected:
        if plan.seed in entries or plan_sha in plans or json.dumps(spawns) in layouts:
            raise ValueError(f"Training overlap with evaluation seed {plan.seed}")


def load_runner(args, bridge):
    import torch
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from safetensors.numpy import load_file

    checkpoint = args.checkpoint
    train = read_json(checkpoint / "train_config.json")
    config = read_json(checkpoint / "config.json")
    expected_inputs = {"observation.state": [7], **{
        f"observation.images.{camera}": [3, native.SIZE[1], native.SIZE[0]]
        for camera in native.CAMERAS
    }}
    if (config["type"] != "act"
            or {name: feature["shape"] for name, feature in config["input_features"].items()}
            != expected_inputs
            or {name: feature["shape"] for name, feature in config["output_features"].items()}
            != {"action": [7]}
            or train["dataset"]["repo_id"] != TRAIN_REPO
            or train["dataset"].get("episodes") is not None
            or train["dataset"].get("exclude_episodes") is not None):
        raise ValueError("Checkpoint does not have the expected ACT training and feature contract")

    pre_path = checkpoint / "policy_preprocessor.json"
    post_path = checkpoint / "policy_postprocessor.json"
    normalizer = checkpoint / next(step["state_file"] for step in read_json(pre_path)["steps"]
                                  if step["registry_name"] == "normalizer_processor")
    unnormalizer = checkpoint / next(step["state_file"] for step in read_json(post_path)["steps"]
                                    if step["registry_name"] == "unnormalizer_processor")
    training_meta = args.data / TRAINING / "train-lerobot/meta"
    stats = read_json(training_meta / "stats.json")
    info = read_json(training_meta / "info.json")
    if info["fps"] != native.FPS or info["total_episodes"] != len(training_entries(args.data)):
        raise ValueError("ACT training metadata does not match 435 episodes at 15 Hz")
    for stats_path, features in ((normalizer, ("observation.state", "action")),
                                 (unnormalizer, ("action",))):
        saved = load_file(str(stats_path))
        for feature in features:
            for key in ("mean", "std"):
                actual = saved[f"{feature}.{key}"]
                if not np.array_equal(actual, np.asarray(stats[feature][key], dtype=actual.dtype)):
                    raise ValueError(f"ACT processor does not match training {feature}.{key}")

    cls = get_policy_class("act")
    load_model = cls.from_pretrained

    def offline_load(*paths, config, **kwargs):
        config.pretrained_backbone_weights = None
        device, config.device = config.device, "cpu"
        try:
            return load_model(*paths, config=config, strict=True, local_files_only=True, **kwargs)
        finally:
            config.device = device

    torch.manual_seed(1203)
    with patch.object(cls, "from_pretrained", offline_load):
        runner = bridge.PolicyRunner(checkpoint, args.device, n_action_steps=args.chunk_steps)
    if runner.device.type == "cpu":
        runner.pre, runner.post = make_pre_post_processors(
            runner.policy.config, pretrained_path=str(checkpoint),
            preprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
    metadata = {
        "checkpoint": f"act_v2_435_030000-n{runner.n_action_steps}",
        "checkpoint_path": str(checkpoint),
        "weights_sha256": digest(checkpoint / "model.safetensors"),
        "model_files_sha256": {
            path.name: digest(path) for path in (checkpoint / "config.json",
                                                 checkpoint / "train_config.json", pre_path,
                                                 post_path, normalizer, unnormalizer)
        },
        "training_dataset": TRAIN_REPO,
        "training_manifest_sha256": digest(args.data / TRAINING / "source-manifest.json"),
        "inference_device": str(runner.device),
        "inference_chunk_steps": runner.n_action_steps,
        "language_input": False,
    }
    return runner, metadata


def act(runner, state, images):
    if len(state) != 7 or not np.isfinite(state).all() or set(images) != set(native.CAMERAS):
        raise ValueError("ACT requires seven measured joint values and both RGB cameras")
    action = runner.act(state, images, "")
    if len(action) != 7 or not np.isfinite(action).all():
        raise ValueError("ACT returned an invalid joint target")
    return action


def serve(bridge, runner, metadata, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", port))
        server.listen(1)
        print("ACT_SERVER_READY", server.getsockname()[1], json.dumps(metadata), flush=True)
        while True:
            connection, _ = server.accept()
            with connection:
                while True:
                    try:
                        request = bridge.recv_message(connection)
                    except (ConnectionError, struct.error):
                        break
                    try:
                        if request.get("metadata"):
                            response = {"metadata": metadata}
                        elif request.get("reset"):
                            runner.reset()
                            response = {"ok": True}
                        else:
                            images = {name: base64.b64decode(value, validate=True)
                                      for name, value in request["images"].items()}
                            response = {"action": act(runner, request["state"], images)}
                        bridge.send_message(connection, response)
                    except (ValueError, RuntimeError, KeyError, OSError) as exc:
                        bridge.send_message(connection, {"error": str(exc)})


def shared_metadata(args, bridge, client, te):
    bridge.send_message(client.sock, {"metadata": True})
    model = bridge.recv_message(client.sock).get("metadata", {})
    if (model.get("training_dataset") != TRAIN_REPO or model.get("language_input") is not False
            or model.get("weights_sha256") != digest(args.checkpoint / "model.safetensors")
            or model.get("training_manifest_sha256")
            != digest(args.data / TRAINING / "source-manifest.json")):
        raise RuntimeError("ACT server does not match the local checkpoint and training manifest")
    return {
        **model, "executor": "policy", "safety": "on", "fps": native.FPS,
        "action_controller": "fixed-rate", "case_manifest_sha256": digest(args.case_manifest),
        "training_overlap_checked": True, "commit": te.git_commit(),
        "source_sha256": te.source_fingerprint(),
        "robotwin_source_sha256": te.simulator_fingerprint(args.robotwin),
        "safety_sha256": digest(te.SAFETY_CONFIG),
    }


def evaluate_case(args, app, te, twin, client, index, case, live, meta):
    _, _, plan, plan_sha, spawns = case
    try:
        clock, before, state = native.reset(twin, te, plan, spawns)
        if not np.allclose(live["reset_state"], state, atol=0.015, rtol=0):
            raise ValueError("Measured reset state differs from the matching VLA capture")
        app.apply_appearance(twin, meta["appearance"], args.out)
        client.reset()
        result = te.run_actions(
            twin, plan, lambda state, images: client.act(state, images, ""),
            fps=native.FPS, size=native.SIZE, max_actions=int(te.TIME_LIMIT_S * native.FPS),
            clock=clock, fixed_rate=True, safety_on=True,
        )
        return te.episode_record(meta, index, plan, before, te.locations(twin), result)
    except Exception as exc:
        traceback.print_exc()
        return {
            **meta, "episode": index, "seed": plan.seed, "plan_sha256": plan_sha,
            "text": plan.command.text, "language": plan.command.language,
            "targets": list(plan.command.targets), "destination": plan.command.destination,
            "target_selected": False, "grasped": False, "success": False, "lifted": [],
            "failure_phase": "harness error", "execution_error": str(exc),
        }


def evaluate(args, bridge):
    import native_appearance as app

    collector, batch2, _, te, _ = native.imports(args.data)
    requested_limit, args.limit = args.limit, None
    selected, _ = app.select_cases(args, collector, batch2, te)
    live = app.checked_live(args, selected, required=True)
    indexed = [(index, case) for index, case in enumerate(selected)
               if not args.match_language or case[2].command.language == args.match_language]
    if requested_limit is not None:
        indexed = indexed[:requested_limit]
    if not indexed:
        raise ValueError("The manifest has no episodes matching the requested language")
    selected = [case for _, case in indexed]
    if missing := [plan.seed for _, _, plan, _, _ in selected if plan.seed not in live]:
        raise ValueError(f"Matched VLA captures are missing for seeds {missing}")
    training_exclusion(args.data, selected)
    done = native.by_seed(native.rows(args.result)) if args.result.is_file() else {}
    if done.keys() - {case[2].seed for case in selected}:
        raise ValueError("ACT results contain cases outside the selected manifest prefix")
    client = bridge.PolicyClient(f"127.0.0.1:{args.port}")
    twin = None
    try:
        common = shared_metadata(args, bridge, client, te)
        tasks = []
        for index, case in indexed:
            entry, _, plan, plan_sha, _ = case
            meta = {**common, "layout_seed": entry["layout_seed"],
                    "appearance": live[plan.seed]["appearance"]}
            if plan.seed in done:
                expected = {**meta, "episode": index, "plan_sha256": plan_sha}
                if any(done[plan.seed].get(key) != value for key, value in expected.items()):
                    raise ValueError(f"Incompatible prior ACT result for seed {plan.seed}")
            else:
                tasks.append((index, case, live[plan.seed], meta))
        if tasks:
            twin = native.simulate(args, selected, te)
            for index, case, capture, meta in tasks:
                started = time.perf_counter()
                record = evaluate_case(args, app, te, twin, client, index, case, capture, meta)
                record["wall_time_s"] = round(time.perf_counter() - started, 3)
                native.append(args.result, record)
                done[record["seed"]] = record
                print(f"ACT {args.mode} {record['seed']} success={record['success']} "
                      f"phase={record['failure_phase']} wall_s={record['wall_time_s']} "
                      f"error={record.get('execution_error')}", flush=True)
    finally:
        client.close()
        if twin is not None and twin.task is not None:
            twin.task.close_env()
    errors = sum(bool(row.get("execution_error")) for row in done.values())
    print(json.dumps({"condition": args.mode, "attempted": len(done),
                      "success": sum(row["success"] for row in done.values()),
                      "harness_or_execution_errors": errors}), flush=True)
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "serve", "eval"))
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--chunk-steps", type=int, default=8)
    parser.add_argument("--port", type=int, default=5578)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--wrist", type=Path)
    parser.add_argument("--robotwin", type=Path)
    parser.add_argument("--case-manifest", type=Path)
    parser.add_argument("--mode", choices=("clean", "varied"))
    parser.add_argument("--match-language", choices=native.LANGUAGES)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.data = args.data.resolve()
    args.checkpoint = (args.checkpoint or args.data / CHECKPOINT).resolve()
    bridge = policy_bridge(args.data)
    if args.stage == "eval":
        if not (args.robotwin and args.case_manifest and args.mode and args.out):
            parser.error("eval requires --robotwin, --case-manifest, --mode, and --out")
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        args.robotwin = args.robotwin.resolve()
        args.case_manifest = args.case_manifest.resolve()
        args.out = args.out.resolve()
        args.result = (args.result or args.out / "act.jsonl").resolve()
        if args.result in (args.out / "live.jsonl", args.case_manifest):
            parser.error("--result must be distinct from both input manifests")
        args.result.parent.mkdir(parents=True, exist_ok=True)
        return evaluate(args, bridge)
    if args.stage == "preflight" and not (args.workspace and args.wrist):
        parser.error("preflight requires --workspace and --wrist JPEG captures")
    runner, metadata = load_runner(args, bridge)
    if args.stage == "serve":
        serve(bridge, runner, metadata, args.port)
    else:
        images = {"workspace": args.workspace.read_bytes(), "wrist": args.wrist.read_bytes()}
        state = [0.0, 0.05, 0.06, 0.0, 0.0, 0.0, 1.0]
        first = act(runner, state, images)
        next_action = act(runner, state, images)
        runner.reset()
        np.testing.assert_allclose(act(runner, state, images), first, atol=1e-6, rtol=0)
        print(json.dumps({**metadata, "status": "PASS", "first_action": first,
                          "second_action": next_action}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
