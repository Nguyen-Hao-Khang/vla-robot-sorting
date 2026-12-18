"""Read-only Panthera simulation diagnostics for the Ubuntu handoff."""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

EIGHT_SEEDS = (914000001, 914000010, 914000021, 914000031, 914000060, 914000061, 914000140, 914000141)
DATA = Path("/mnt/data")


def append_json(path, data):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(data, ensure_ascii=False) + "\n")


def paths(data):
    cycle = data / "workspace/vrs-cycle"
    incoming = data / "DAMH-Bridge/incoming"
    return (
        incoming / "vrs-fixed-rate-scoped.0Z2B7gfe/source",
        cycle / "diagnosis-20261202/fixed-rate-night",
        cycle / "delta-eef-20261205",
        incoming / "vrs-paired-cf-20261205",
    )


def imports(data):
    source, package, delta, _ = paths(data)
    sys.path[:0] = [str(delta), str(package), str(source / "tools/twin"), str(source / "src")]
    import policy_bridge_delta_eef as bridge

    if Path(bridge.pb.__file__).resolve() != (source / "tools/twin/policy_bridge.py").resolve():
        raise RuntimeError(f"Wrong PolicyRunner module: {bridge.pb.__file__}")
    return bridge


def bridge_for_replay(bridge):
    # Replace model inference alone. Keep this branch's real FK, clamps and IK.
    runner = bridge.DeltaEEFPolicyRunner.__new__(bridge.DeltaEEFPolicyRunner)
    runner.policy = None
    runner.action_space = "delta-eef"
    runner.max_delta_pos = 0.06
    runner.max_delta_rot = 0.25
    runner._step_count = 0
    runner._ik_fail_count = 0
    return runner


def trial_inputs(data):
    _, _, _, paired = paths(data)
    manifest = paired / "collection.jsonl"
    records = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("decision") == "accepted":
            records[row["seed"]] = row
    for seed in EIGHT_SEEDS:
        row = records[seed]
        folder = paired / "raw" / row["folder"]
        for leaf in ("states.npy", "actions.npy"):
            if not (folder / leaf).is_file():
                raise FileNotFoundError(folder / leaf)
        yield row, folder


def trial_plans(data, te, collector):
    source, _, _, _ = paths(data)
    bank = te.st.load_template_bank(source / "configs/command_templates.json")
    for row, folder in trial_inputs(data):
        seed = row["seed"]
        layout = row["layout_seed"]
        target = row["target"]
        family = row["family"]
        scene = collector.make_scene_for_spec(te, layout, family, target if family != "blocks" else "*")
        command = te.st.make_command(
            scene, random.Random(f"{seed}/cmd"), row["language"],
            class_share=0.0, available={target}, open_containers={row["destination"]},
            bank=bank, bank_share=0.5,
        )
        if command is None or command.targets != (target,) or command.destination != row["destination"]:
            raise RuntimeError(f"Could not reconstruct target/destination for seed {seed}")
        plan = te.EpisodePlan(seed, scene, command, f"{layout}/layout", target)
        yield row, folder, plan


def self_test(data):
    import numpy as np

    bridge = imports(data)
    import collect_paired_cf as collector
    import twin_eval as te

    inputs = list(trial_plans(data, te, collector))
    runner = bridge_for_replay(bridge)
    state = [0.0] * 7
    feed = [0.08, 0, 0, 0, 0.4, 0, 1.1]
    original_ik = bridge.de.apply_delta_eef
    with patch.object(bridge.pb.PolicyRunner, "act", return_value=feed):
        with patch.object(bridge.de, "apply_delta_eef", wraps=original_ik) as check:
            action = runner.act(state, {}, "")
    np.testing.assert_allclose(check.call_args.args[2], [0.06, 0, 0, 0, 0.25, 0, 1])
    assert len(action) == 7 and np.isfinite(action).all()
    mover = chunk_delta_adapter(bridge)
    shifted_state = np.array([0.12, 0, 0, 0, 0, 0, 0.1])
    delta = np.array([0.005, 0, 0, 0, 0, 0, 0.37])
    start, *_ = bridge.tk.fk(np.asarray(state[:6]))
    shifted, *_ = bridge.tk.fk(shifted_state[:6])
    with patch.object(bridge.de, "solve_ik_seeded", return_value=(np.zeros(6), 0.0, 0.0, True)) as ik:
        for step in range(9):
            q = np.asarray(state) if step == 0 else shifted_state
            moved, *_ = mover(bridge.tk, q, delta)
            target = ik.call_args.args[1]
            expected = (start + (step + 1) * delta[:3]) if step < 8 else shifted + delta[:3]
            np.testing.assert_allclose(target, expected)
            assert moved[6] == delta[6]
    print(f"SELF_TEST_OK bridge clamps + IK, {len(inputs)} original plans and inputs checked")


def chunk_delta_adapter(bridge):
    """Diagnostic variant. Preserve the production bridge's clamps and solver."""
    import numpy as np

    step = 0
    position = rotation = None

    def apply(tk, q_curr, delta):
        nonlocal step, position, rotation
        if step % 8 == 0:
            position, rotation, *_ = tk.fk(q_curr[:6])
        position = position + delta[:3]
        rotation = bridge.de.rotvec_to_rot(delta[3:6]) @ rotation
        solved, p_err, r_err, ok = bridge.de.solve_ik_seeded(tk, position, rotation, q_curr[:6])
        step += 1
        return np.r_[solved, delta[6]], p_err, r_err, ok

    return apply


def run_pair(data, robotwin, output, compare_chunk=False):
    import numpy as np

    bridge = imports(data)
    import collect_paired_cf as collector
    import twin_eval as te
    from twin_console import Twin
    from twin_record import seed_everything

    inputs = list(trial_plans(data, te, collector))
    print(f"HARNESS {te.__file__} | BRIDGE {bridge.__file__} | ROBOTWIN {te.simulator_fingerprint(robotwin)}")
    twin = Twin(robotwin, EIGHT_SEEDS[0] - 1, 0, "free", 1, headless=True)
    try:
        for index, (row, folder, plan) in enumerate(inputs):
            seed = row["seed"]
            command = plan.command
            states = np.load(folder / "states.npy")
            joints = np.load(folder / "actions.npy")
            _, deltas = bridge.de.joints_to_delta_eef_trajectory(bridge.tk, states, joints)
            joint_path = None
            modes = [("joint", joints), ("delta_bridge", deltas)]
            if compare_chunk:
                modes.append(("delta_chunk8", deltas))
            for name, actions in modes:
                twin.custom_level = te.st.to_level(plan.scene)
                twin.setup()
                clock = te.StepClock(twin.task, twin.step_dt())
                twin.reset_layout(random.Random(plan.layout_rng_seed))
                before = te.locations(twin)
                seed_everything(f"eval/{plan.seed}")
                runner = bridge_for_replay(bridge)
                queue = iter(actions.tolist())
                trace = []
                original_filter = te.ActionSafetyFilter.filter

                def act(state, images):
                    recorded_action = next(queue, None)
                    if recorded_action is None:
                        return None
                    if name != "joint":
                        with patch.object(bridge.pb.PolicyRunner, "act", return_value=recorded_action):
                            action = runner.act(state, images, command.text)
                    else:
                        action = recorded_action
                    p, *_ = bridge.tk.fk(np.asarray(state[:6]))
                    trace.append({
                        "step": len(trace),
                        "state": list(map(float, state)),
                        "eef_m": p.tolist(),
                        "recorded_action": recorded_action,
                        "requested_joint": action,
                        "ik_failures_so_far": runner._ik_fail_count,
                    })
                    return action

                def record_filter(safety, action, state, time_s):
                    decision = original_filter(safety, action, state, time_s)
                    trace[-1]["safety"] = {
                        "status": decision.status.name,
                        "reasons": list(map(str, decision.reasons)),
                        "filtered_joint": list(map(float, decision.action)) if decision.action is not None else None,
                    }
                    return decision

                adapter = (
                    patch.object(bridge.de, "apply_delta_eef", chunk_delta_adapter(bridge))
                    if name == "delta_chunk8" else nullcontext()
                )
                with adapter, patch.object(te.ActionSafetyFilter, "filter", record_filter):
                    result = te.run_actions(
                        twin, plan, act, fps=15.0, size=(320, 240),
                        max_actions=len(actions) + 1, with_images=False,
                        clock=clock, fixed_rate=True, safety_on=True,
                    )
                record = te.episode_record(
                    {"executor": "replay", "checkpoint": name, "safety": "on", "action_controller": "fixed-rate"},
                    index, plan, before, te.locations(twin), result,
                )
                record["ik_failures"] = runner._ik_fail_count
                record["rejected_or_stopped"] = sum(
                    step["safety"]["status"] in ("REJECTED", "STOPPED") for step in trace
                )
                record["outside_limit_events"] = sum(
                    any("outside" in reason for reason in step["safety"]["reasons"]) for step in trace
                )
                track = np.array([step["eef_m"] for step in trace], dtype=float).reshape(-1, 3)
                if name == "joint":
                    joint_path = track
                else:
                    overlap = min(len(joint_path), len(track))
                    distances = np.linalg.norm(joint_path[:overlap] - track[:overlap], axis=1)
                    diverged = np.flatnonzero(distances > 0.005)
                    record["first_measured_eef_deviation_over_5mm_step"] = int(diverged[0]) if len(diverged) else None
                    record["max_measured_eef_overlap_error_mm"] = float(distances.max() * 1000) if overlap else None
                (output / f"{seed}-{name}-trace.json").write_text(
                    json.dumps(trace, ensure_ascii=False), encoding="utf-8"
                )
                append_json(output / "replay.jsonl", record)
                print(
                    f"{seed} {name} success={record['success']} phase={record['failure_phase']} "
                    f"ik_failures={record['ik_failures']} first_5mm_step="
                    f"{record.get('first_measured_eef_deviation_over_5mm_step')}",
                    flush=True,
                )
    finally:
        if twin.task is not None:
            twin.task.close_env()


def run_expert_variant(data, robotwin, output):
    imports(data)
    import collect_paired_cf as collector
    import collect_scoped_pilot as scoped
    import probe_scoped_grasp as grasp
    import probe_scoped_recovery as recovery
    import twin_console as tc
    import twin_eval as te

    source, _, _, _ = paths(data)
    original = te.run_expert

    def with_collection_grasps(twin, plan, clock):
        twin.bad_grasps.clear()
        detail = {}
        if plan.expert_target in scoped.KIT_GAPS:
            mode = grasp.raised_kit_contact(twin, tc, te, "grasp_z_margin", detail)
        elif plan.expert_target in collector.BOTTLES:
            mode = recovery.try_ranked_grasp(twin, tc, te, plan, "higher_reachable_lift", detail)
        else:
            mode = nullcontext()
        with mode:
            result = original(twin, plan, clock)
        print(f"EXPERT_FIX seed={plan.seed} detail={json.dumps(detail, default=str)}", flush=True)
        return result

    argv = [
        "collect_scoped_pilot.py", "--source", str(source), "--robotwin-root", str(robotwin),
        "--expert", "--out", str(output / "expert_variant.jsonl"),
    ]
    with patch.object(te, "run_expert", with_collection_grasps), patch.object(sys, "argv", argv):
        if scoped.main() != 0:
            raise RuntimeError("Expert-variant evaluation failed")


def followup_summary(output, baseline):
    def read(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []

    replay = read(output / "replay.jsonl")
    modes = {
        name: {r["seed"]: r for r in replay if r["checkpoint"] == name}
        for name in ("joint", "delta_bridge", "delta_chunk8")
    }
    old = {r["seed"]: r for r in read(baseline / "expert.jsonl")}
    new = {r["seed"]: r for r in read(output / "expert_variant.jsonl")}
    lines = [f"{name}: {sum(r['success'] for r in rows.values())}/{len(rows)}" for name, rows in modes.items()]
    lines.append(f"Expert baseline: {sum(r['success'] for r in old.values())}/{len(old)}")
    lines.append(f"Expert collection variant: {sum(r['success'] for r in new.values())}/{len(new)}")
    gained = [seed for seed in sorted(old.keys() & new.keys()) if not old[seed]["success"] and new[seed]["success"]]
    lost = [seed for seed in sorted(old.keys() & new.keys()) if old[seed]["success"] and not new[seed]["success"]]
    lines.extend([f"Expert rescued: {gained}", f"Expert regressions: {lost}"])
    for mode, rows in modes.items():
        for seed, row in rows.items():
            if not row["success"]:
                lines.append(f"FAIL {mode} seed={seed}: {row['failure_phase']}; {row['summary']}")
    for seed, row in new.items():
        if not row["success"]:
            lines.append(f"FAIL expert seed={seed}: {row['failure_phase']}; {row['summary']}")

    same_cases = (
        all(set(rows) == set(EIGHT_SEEDS) for rows in modes.values())
        and set(old) == set(new) == set(range(912440000, 912440016))
        and all(old[seed]["plan_sha256"] == new[seed]["plan_sha256"] for seed in new)
    )
    chunk = modes["delta_chunk8"]
    safe = all(not (r["rejected_or_stopped"] or r["outside_limit_events"]) for r in chunk.values())
    if not same_cases:
        lines.append("INCOMPLETE - inspect run.log or unmatched plans")
    elif not (
        all(r["success"] for r in modes["joint"].values())
        and all(r["success"] for r in chunk.values()) and safe
    ):
        lines.append("HOLD - chunk8 did not restore all 8 safely")
    elif sum(r["success"] for r in new.values()) < 14 or lost:
        lines.append("HOLD - bridge variant passes known demos; resolve remaining expert failures")
    else:
        lines.append("REVIEW - tested known demos and DEV16; review before any Modal job")
    summary = "\n".join(lines) + "\n"
    (output / "SUMMARY.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")


def local_snapshot(hub, model_name, destination):
    repo = hub / ("models--" + model_name.replace("/", "--"))
    revision = (repo / "refs/main").read_text(encoding="ascii").strip()
    snapshot = repo / "snapshots" / revision
    if not (snapshot / "config.json").is_file():
        raise FileNotFoundError(snapshot / "config.json")
    for entry in snapshot.glob("*.json"):
        source = entry.resolve()
        header = source.read_bytes() if source.stat().st_size <= 512 else b""
        if header.startswith(b"IntxLNK\x01"):
            source = (entry.parent / header[8:].decode("utf-16-le").rstrip("\x00")).resolve()
            if source.parent != (repo / "blobs").resolve():
                raise ValueError(f"Cache entry points outside its blobs directory: {entry}")
        shutil.copyfile(source, destination / entry.name)


def fp32(checkpoint, output, hub):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class
    from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel
    from safetensors import safe_open

    torch.set_num_threads(4)
    config = PreTrainedConfig.from_pretrained(str(checkpoint))
    config.device = "cpu"
    config.load_vlm_weights = False
    original = SmolVLMWithExpertModel.__init__
    report = {}

    def init_with_fp32(model, *args, **kwargs):
        original(model, *args, **kwargs)
        report["bf16_parameters_before_cast"] = [
            name for name, param in model.named_parameters() if param.dtype == torch.bfloat16
        ]
        model.float()
        report["floating_parameters_before_load"] = sorted({
            str(param.dtype) for param in model.parameters() if param.is_floating_point()
        })
        if report["floating_parameters_before_load"] != ["torch.float32"]:
            raise RuntimeError("Found non-FP32 floating parameters before weight load")

    with TemporaryDirectory(prefix="vrs-smol-config-") as directory:
        model_config = Path(directory)
        local_snapshot(hub, config.vlm_model_name, model_config)
        config.vlm_model_name = str(model_config)
        with patch.object(SmolVLMWithExpertModel, "__init__", init_with_fp32):
            policy = get_policy_class(config.type).from_pretrained(str(checkpoint), config=config, strict=True)

    state = policy.state_dict()
    count = 0
    with safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as saved:
        for name in saved.keys():
            tensor = saved.get_tensor(name)
            if tensor.is_floating_point():
                if not torch.equal(tensor, state[name]) or state[name].dtype != torch.float32:
                    raise RuntimeError(f"Stored weights changed during load: {name}")
                count += 1
    if not count or "floating_parameters_before_load" not in report:
        raise RuntimeError("No FP32 loading evidence collected")
    report["floating_tensors_equal_to_warm_start"] = count
    report["checkpoint"] = str(checkpoint)
    (output / "fp32.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"FP32_WARM_START_OK tensors={count}", flush=True)


def summarize(output):
    def records(name):
        path = output / name
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []

    replay, expert = records("replay.jsonl"), records("expert.jsonl")
    joint = [r for r in replay if r["checkpoint"] == "joint"]
    delta = [r for r in replay if r["checkpoint"] == "delta_bridge"]
    lines = [
        f"Joint replay: {sum(r['success'] for r in joint)}/{len(joint)} (expected 8 cases)",
        f"Delta-EEF bridge replay: {sum(r['success'] for r in delta)}/{len(delta)} (expected 8 cases)",
        f"Scripted expert: {sum(r['success'] for r in expert)}/{len(expert)} (expected 16 cases)",
        f"CPU FP32 preflight: {'PASS' if (output / 'fp32.json').is_file() else 'NO PASS REPORT'}",
    ]
    for row in replay + expert:
        if not row["success"]:
            lines.append(
                f"FAIL seed={row['seed']} {row.get('checkpoint')}: {row['failure_phase']}; "
                f"error={row.get('execution_error')}; first_5mm_step="
                f"{row.get('first_measured_eef_deviation_over_5mm_step')}"
            )
    finished = len(joint) == len(delta) == 8 and len(expert) == 16
    if not finished:
        lines.append("INCOMPLETE - see run.log")
    elif not all(r["success"] for r in joint + delta):
        lines.append("HOLD - inspect joint and bridge replay traces before any Modal job")
    elif sum(r["success"] for r in expert) < 14:
        lines.append("HOLD - inspect failures on DEV16 before any Modal job")
    elif not (output / "fp32.json").is_file():
        lines.append("HOLD - inspect CPU FP32 preflight before any Modal job")
    else:
        lines.append("READY FOR REVIEW - next decision is the 10-step Modal smoke, not a full train")
    summary = "\n".join(lines) + "\n"
    (output / "SUMMARY.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("self-test", "replay", "replay-ab", "expert-ab", "fp32", "summary", "summary-ab"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--robotwin", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.stage == "self-test":
        self_test(args.data)
    elif args.stage in ("replay", "replay-ab"):
        run_pair(args.data, args.robotwin, args.output, compare_chunk=args.stage == "replay-ab")
    elif args.stage == "expert-ab":
        run_expert_variant(args.data, args.robotwin, args.output)
    elif args.stage == "summary-ab":
        followup_summary(args.output, args.baseline)
    elif args.stage == "fp32":
        fp32(args.checkpoint, args.output, args.data / "vrs-cache/hf_ubuntu_hub")
    else:
        summarize(args.output)


if __name__ == "__main__":
    main()



