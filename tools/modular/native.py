"""Evaluate staged world-frame gripper poses in the frozen Panthera RoboTwin harness."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import traceback

import numpy as np


BATCH = "vrs-paired-cf-batch2-20261206"
BASE_SEED = 915000000
CAMERAS = ("workspace", "wrist")
LANGUAGES = ("en", "vi")
FPS = 15.0
SIZE = (320, 240)
POSE_KEY = "tcp_world_xyz_m_rotvec_rad"
CONTROLLER = "staged-pose-ik-v1"
HOLD_WRIST_CONTROLLER = "staged-pose-ik-v1-hold-wrist"
OFFSETS_M = {"offset5": 0.005, "offset10": 0.010}


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def by_seed(records):
    indexed = {}
    for row in records:
        seed = row["seed"]
        if type(seed) is not int or seed in indexed:
            raise ValueError(f"Invalid or duplicate seed {seed!r}")
        indexed[seed] = row
    return indexed


def append(path, row):
    prior = path.read_bytes() if path.is_file() else b""
    encoded = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("wb") as out:
        out.write(prior)
        out.write(encoded)
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


def imports(data):
    sys.path.insert(0, str(data / "DAMH-Bridge/vla-ubuntu-check"))
    import check

    check.imports(data)
    import collect_paired_cf as collector
    import collect_paired_cf_batch2 as batch2
    import delta_eef as de
    import twin_eval as te
    import twin_kinematics as tk

    return collector, batch2, de, te, tk


def selection(entries):
    layouts = defaultdict(list)
    for entry in sorted(entries.values(), key=lambda row: row["seed"]):
        layouts[entry["layout_seed"]].append(entry)
    pairs = {language: [] for language in LANGUAGES}
    for pair in layouts.values():
        if (len(pair) == 2 and pair[0]["language"] == pair[1]["language"]
                and pair[0]["target"] != pair[1]["target"]
                and pair[0]["destination"] != pair[1]["destination"]):
            pairs[pair[0]["language"]].append(pair)
    if any(len(pairs[language]) < 3 for language in LANGUAGES):
        raise ValueError("Expected three held-out, replay-passed counterfactual layouts per language")
    return [pairs[language][layout][member]["seed"] for layout in range(3)
            for member in range(2) for language in LANGUAGES]


def layout_signature(spawns):
    return [[name, *[round(float(x), 4) for x in coordinates]]
            for name, coordinates in sorted(spawns.items())]


def cases(data, collector, batch2, te):
    root = data / "DAMH-Bridge/incoming" / BATCH
    entries = by_seed(row for row in rows(root / "collection.jsonl")
                      if row["family"] == "kit-v0" and row["decision"] == "accepted"
                      and row["replay"]["success"] and row["replay"]["action_controller"] == "fixed-rate")
    specs = batch2.build_batch2_specs()
    for seed in selection(entries):
        entry = entries[seed]
        folder = root / "raw" / entry["folder"]
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        layout = entry["layout_seed"]
        slot, offset = divmod(layout - BASE_SEED, 10)
        group, family, language, primary = specs[slot % len(specs)]
        if offset or (group, family, language) != ("kit", entry["family"], entry["language"]):
            raise ValueError(f"Collection slot mismatch for seed {seed}")
        scene = collector.make_scene_for_spec(te, layout, family, primary)
        command = te.st.Command(
            meta["task"], meta["language"], meta["command_kind"], tuple(meta["targets"]),
            meta["destination"], tuple(meta["object_reference"].items()),
            tuple(meta["container_reference"]),
        )
        plan = te.EpisodePlan(seed, scene, command, f"{layout}/layout", entry["target"])
        plan_sha = te.plan_fingerprint(plan)
        if not (seed == meta["seed"] and meta["replay_verified"]
                and command.text == entry["expert"]["text"] and command.language == language
                and command.targets == (entry["target"],) and command.destination == entry["destination"]
                and plan_sha == meta["replay_plan_sha256"] == entry["replay"]["plan_sha256"]):
            raise ValueError(f"Recorded and reconstructed plans differ for seed {seed}")
        expected = layout_signature(meta["spawns"])
        spawns = te.ts.jittered_spawns(te.st.to_level(scene), random.Random(plan.layout_rng_seed))
        if layout_signature(spawns) != expected or te.scene_meta(scene) != meta["scene"]:
            raise ValueError(f"Recorded and reconstructed layouts differ for seed {seed}")
        yield entry, folder, plan, plan_sha, expected


def held_out_labels(data, selected, labels_path=None):
    path = labels_path or data / "DAMH-Bridge/vla-sim-next/KIT-KEYPOSES.jsonl"
    labels = by_seed(rows(path))
    train_layouts = {json.dumps(row["audit_only"]["layout_positions_m_and_yaw_rad"])
                     for row in labels.values() if row["split"] == "train"}
    for entry, _, plan, _, expected in selected:
        row = labels[plan.seed]
        audit = row["audit_only"]
        if not (row["split"] == "validation" and row["batch"] == BATCH
                and row["task"] == plan.command.text and row["language"] == plan.command.language
                and row["layout_seed"] == entry["layout_seed"]
                and audit["target"] == entry["target"] and audit["destination"] == entry["destination"]
                and audit["layout_positions_m_and_yaw_rad"] == expected
                and json.dumps(expected) not in train_layouts):
            raise ValueError(f"Hold-out label mismatch for seed {plan.seed}")
    return labels


def simulate(args, selected, te):
    from twin_console import Twin

    fingerprint = te.simulator_fingerprint(args.robotwin)
    if any(entry["replay"]["robotwin_source_sha256"] != fingerprint
           for entry, *_ in selected):
        raise ValueError(f"Simulator sources differ from accepted batch 2 replay ({fingerprint})")
    source = te.source_fingerprint()
    if any(entry["replay"]["source_sha256"] != source
           for entry, *_ in selected):
        raise ValueError("Twin sources differ from accepted batch 2 replay")
    return Twin(args.robotwin, BASE_SEED, 0, "free", 1, headless=True)


def reset(twin, te, plan, expected):
    from twin_record import seed_everything

    twin.custom_level = te.st.to_level(plan.scene)
    twin.setup()
    clock = te.StepClock(twin.task, twin.step_dt())
    observed = twin.reset_layout(random.Random(plan.layout_rng_seed))
    if layout_signature(observed) != expected:
        raise ValueError(f"Live spawn mismatch for seed {plan.seed}")
    seed_everything(f"eval/{plan.seed}")
    before = te.locations(twin)
    if set(before.values()) != {"table"}:
        raise ValueError(f"Expected all objects on the table at reset for seed {plan.seed}: {before}")
    state = te.measured_joint_state(twin.task.robot)
    if state is None or not np.isfinite(state).all():
        raise ValueError(f"Missing measured reset state for seed {plan.seed}")
    return clock, before, state


def capture(args, selected, te):
    import cv2

    manifest = args.out / "live.jsonl"
    done = by_seed(rows(manifest)) if manifest.is_file() else {}
    todo = [case for case in selected if case[2].seed not in done]
    if not todo:
        return 0
    twin = simulate(args, selected, te)
    failures = 0
    try:
        for entry, _, plan, plan_sha, expected in todo:
            try:
                _, _, state = reset(twin, te, plan, expected)
                _, images = twin.record_frame(SIZE)
                if set(images) != set(CAMERAS):
                    raise ValueError(f"Expected both live RGB cameras, received {list(images)}")
                live = args.out / "live-rgb"
                live.mkdir(exist_ok=True)
                image_paths = {}
                for name in CAMERAS:
                    path = live / f"{plan.seed}-{name}.jpg"
                    image = images[name]
                    if image.shape != (SIZE[1], SIZE[0], 3) or image.dtype != np.uint8:
                        raise ValueError(f"Unexpected live {name} image {image.dtype} {image.shape}")
                    if not cv2.imwrite(str(path), np.ascontiguousarray(image[:, :, ::-1]),
                                       [cv2.IMWRITE_JPEG_QUALITY, 92]):
                        raise OSError(f"Could not write {path}")
                    image_paths[name] = str(path)
                append(manifest, {
                    "seed": plan.seed, "layout_seed": entry["layout_seed"],
                    "language": plan.command.language, "task": plan.command.text,
                    "plan_sha256": plan_sha, "reset_state": state, "initial_rgb": image_paths,
                })
                print(f"CAPTURED {plan.seed}", flush=True)
            except Exception:
                failures += 1
                print(f"CAPTURE_ERROR {plan.seed}", flush=True)
                traceback.print_exc()
    finally:
        if twin.task is not None:
            twin.task.close_env()
    return 1 if failures else 0


def pose_values(value):
    invalid = "Expected six finite pose numbers in world metres and radians"
    if not isinstance(value, list) or len(value) != 6 or any(type(x) not in (int, float) for x in value):
        raise ValueError(invalid)
    try:
        pose = np.asarray(value, dtype=float)
    except OverflowError as exc:
        raise ValueError(invalid) from exc
    if not np.isfinite(pose).all():
        raise ValueError(invalid)
    if math.hypot(*pose[3:]) > 2 * math.pi:
        raise ValueError("Invalid rotation vector magnitude")
    return pose


@dataclass
class Stage:
    name: str
    actions: np.ndarray
    position: np.ndarray
    rotation: np.ndarray


class PoseController:
    """A fixed sequence of raised approaches, vertical contacts, and gripper holds."""

    def __init__(self, te, tk, de, state, table_top, *, hold_wrist=False):
        from scipy.spatial.transform import Rotation

        self.te, self.tk, self.de, self.Rotation = te, tk, de, Rotation
        self.cfg = te.SafetyConfig.load(te.SAFETY_CONFIG, "simulation")
        self.start = np.asarray(state[:6], dtype=float)
        self.table = table_top
        self.hold_wrist = hold_wrist
        self.transport_path = None
        self.transport_fallback_reason = None
        self.stages = []

    def cartesian(self, q, position, rotation):
        start_p, start_r, *_ = self.tk.fk(q)
        rotvec = self.Rotation.from_matrix(rotation @ start_r.T).as_rotvec()
        count = max(1, math.ceil(max(np.linalg.norm(position - start_p) / 0.008,
                                     np.linalg.norm(rotvec) / 0.055)))
        segment = [q]
        for t in np.linspace(0, 1, count + 1)[1:]:
            p = start_p + t * (position - start_p)
            r = self.Rotation.from_rotvec(t * rotvec).as_matrix() @ start_r
            result, p_error, _, ok = self.de.solve_ik_seeded(self.tk, p, r, segment[-1], iters=45)
            reach_r = self.tk.fk(result)[1]
            rot_error = self.Rotation.from_matrix(r @ reach_r.T).magnitude()
            if not ok or p_error > 0.003 or rot_error > 0.03 or np.max(np.abs(result - segment[-1])) > 0.25:
                raise ValueError(f"IK path failed at {p.round(3).tolist()} ({p_error:.4f} m, {rot_error:.3f} rad)")
            segment.append(result)
        return np.asarray(segment)

    def validate_endpoint(self, pose):
        point = pose[:3]
        if (abs(point[0]) > 0.31 or not -0.245 <= point[1] <= 0.19
                or not max(self.table + 0.005, self.tk.BASE_XYZ[2]) <= point[2] <= self.table + 0.18):
            raise ValueError(f"Requested contact outside table workspace: {point.round(4).tolist()}")

    def transit_pose(self, point):
        radial = np.r_[point[:2] - self.tk.BASE_XYZ[:2], 0.0]
        radial /= np.linalg.norm(radial)
        tilt = math.radians(40)
        forward = math.cos(tilt) * radial - np.array([0.0, 0.0, math.sin(tilt)])
        sideways = np.cross([0.0, 0.0, 1.0], radial)
        return np.r_[point[:2], self.table + 0.19], np.column_stack(
            [forward, sideways, np.cross(forward, sideways)]
        )

    def contact_route(self, raised, point, rotation):
        errors = []
        for clearance in (0.07, 0.06, 0.05, 0.045):
            hover = point + [0.0, 0.0, clearance]
            try:
                approach = self.cartesian(raised, hover, rotation)
                down = self.cartesian(approach[-1], point, rotation)
                return approach, down
            except ValueError as exc:
                errors.append(str(exc))
        raise ValueError("Contact and vertical clearance unreachable. " + errors[-1])

    def movement(self, name, joint_path, gripper):
        from scipy.interpolate import PchipInterpolator

        lengths = np.r_[0.0, np.cumsum(np.max(np.abs(np.diff(joint_path, axis=0)), axis=1))]
        keep = np.r_[True, np.diff(lengths) > 1e-7]
        if lengths[-1] < 1e-7:
            return self.hold(name, joint_path[-1], gripper, 5)
        interpolate = PchipInterpolator(lengths[keep], joint_path[keep], axis=0)
        count = max(8, math.ceil(1.875 * lengths[-1] * FPS / 0.75))
        for _ in range(5):
            t = np.linspace(0.0, 1.0, count + 1)[1:]
            joints = interpolate(lengths[-1] * t**3 * (10.0 + t * (-15.0 + 6.0 * t)))
            velocities = np.diff(np.vstack((joint_path[0], joints, joints[-1])), axis=0) * FPS
            if (np.max(np.abs(velocities)) <= 1.0
                    and np.max(np.abs(np.diff(velocities, axis=0))) * FPS <= 4.0):
                break
            count = math.ceil(1.35 * count)
        else:
            raise ValueError(f"Unable to time {name} within velocity and acceleration bounds")
        self.add_stage(name, np.vstack((joints, np.repeat(joints[-1:], 5, axis=0))), gripper)

    def hold(self, name, joints, gripper, count):
        self.add_stage(name, np.repeat(joints[None, :], count, axis=0), gripper)

    def add_stage(self, name, joints, gripper):
        p, r, *_ = self.tk.fk(joints[-1])
        self.stages.append(Stage(name, np.c_[joints, np.full(len(joints), gripper)], p, r))

    def pick(self, pose):
        self.validate_endpoint(pose)
        point, rotation = pose[:3], self.de.rotvec_to_rot(pose[3:])
        raised = self.cartesian(self.start, *self.transit_pose(point))
        approach, down = self.contact_route(raised[-1], point, rotation)
        self.movement("above-pick", raised, 1.0)
        self.movement("pregrasp", approach, 1.0)
        self.movement("descend-to-pick", down, 1.0)
        self.hold("close", down[-1], 0.0, 14)
        self.movement("lift", down[::-1], 0.0)
        return approach[::-1]

    def place(self, pose, rise):
        point, rotation = pose[:3], self.de.rotvec_to_rot(pose[3:])
        transfer = self.cartesian(rise[-1], *self.transit_pose(point))
        approach, down = self.contact_route(transfer[-1], point, rotation)
        self.movement("raise-for-transfer", rise, 0.0)
        self.movement("transfer", transfer, 0.0)
        self.movement("above-place", approach, 0.0)
        self.movement("descend-to-place", down, 0.0)
        self.hold("open", down[-1], 1.0, 15)
        self.movement("retreat", down[::-1], 1.0)

    def preflight(self, stages, state, max_frames, *, require_unlimited_transport=False):
        safety = self.te.ActionSafetyFilter(self.cfg)
        frame = 0
        command = state
        for stage in stages:
            for action in stage.actions:
                frame += 1
                decision = safety.filter(action, command, frame / FPS)
                if decision.status in (self.te.Status.REJECTED, self.te.Status.STOPPED):
                    raise ValueError(f"Preflight rejected {stage.name} at action {frame}: {decision.reasons}")
                if (require_unlimited_transport and stage.name in ("raise-for-transfer", "transfer")
                        and decision.status is self.te.Status.LIMITED):
                    raise ValueError(f"Held-wrist preflight limited {stage.name} at action {frame}: {decision.reasons}")
                command = decision.action
        if frame >= max_frames:
            raise ValueError(f"Preflight planned {frame} actions for a {max_frames}-action horizon")

    def plan(self, pick, place, state):
        max_frames = int(self.te.TIME_LIMIT_S * FPS) - 5
        pick_pose = pose_values(pick)
        rise = self.pick(pick_pose)
        self.preflight(self.stages, state, max_frames)
        n_pick = len(self.stages)
        try:
            place_pose = pose_values(place)
            self.validate_endpoint(place_pose)
            if self.hold_wrist:
                try:
                    carry_position, _ = self.transit_pose(pick_pose[:3])
                    lift_rotation = self.stages[-1].rotation
                    held_rise = self.cartesian(rise[0], carry_position, lift_rotation)
                    self.place(place_pose, held_rise)
                    self.preflight(self.stages, state, max_frames, require_unlimited_transport=True)
                except ValueError as exc:
                    del self.stages[n_pick:]
                    self.transport_fallback_reason = str(exc)
                else:
                    self.transport_path = "hold-wrist"
                    return None
            self.place(place_pose, rise)
            self.preflight(self.stages, state, max_frames)
        except ValueError as exc:
            del self.stages[n_pick:]
            return str(exc)
        self.transport_path = "legacy-fallback" if self.hold_wrist else "legacy"
        return None


def snapshot(te, tk, robot):
    measured = te.measured_joint_state(robot)
    if measured is None or not np.isfinite(measured).all():
        raise ValueError("Measured arm and gripper feedback unavailable")
    p, r, *_ = tk.fk(measured[:6])
    return measured, p, r


def pick_plan(te, tk, de, state, table, pick, place, alternatives, *, hold_wrist=False):
    best = problem = None
    for index, pose in enumerate((pick, *alternatives)):
        controller = PoseController(te, tk, de, state, table, hold_wrist=hold_wrist)
        try:
            placement_error = controller.plan(pose, place, state)
        except ValueError as exc:
            if problem is None:
                problem = exc
            continue
        current = controller, placement_error, index
        if placement_error is None:
            return current
        if best is None:
            best = current
    if best is not None:
        return best
    raise problem


def rollout(twin, te, tk, de, clock, plan, state, pick, place, trace, *,
            pick_fallbacks=(), hold_wrist=False):
    controller, placement_error, plan_index = pick_plan(
        te, tk, de, state, twin.table_top, pick, place, pick_fallbacks,
        hold_wrist=hold_wrist,
    )
    phases = iter(controller.stages)
    stage = None
    frame = total = 0

    def act(_state, _images):
        nonlocal stage, frame, total
        if stage is None or frame >= len(stage.actions):
            measured, position, rotation = snapshot(te, tk, twin.task.robot)
            if stage is not None:
                position_error = float(np.linalg.norm(position - stage.position))
                angular_error = float(controller.Rotation.from_matrix(
                    stage.rotation @ rotation.T).magnitude())
                trace[-1].update(
                    end_state=measured, end_eef_m=position.round(5).tolist(),
                    position_error_m=round(position_error, 5), angular_error_rad=round(angular_error, 5),
                )
                if position_error > 0.012 or angular_error > 0.12:
                    raise ValueError(f"Tracking error after {stage.name}: {position_error:.3f} m, "
                                     f"{angular_error:.3f} rad")
            stage = next(phases, None)
            if stage is None:
                if placement_error:
                    raise ValueError(f"Place planning failed: {placement_error}")
                return None
            frame = 0
            trace.append({
                "stage": stage.name, "start_frame": total, "planned_frames": len(stage.actions),
                "start_state": measured, "start_eef_m": position.round(5).tolist(),
                "goal_eef_m": stage.position.round(5).tolist(),
                "goal_gripper": float(stage.actions[-1, 6]),
            })
        action = stage.actions[frame].tolist()
        frame += 1
        total += 1
        trace[-1]["requested_frames"] = frame
        return action

    result = te.run_actions(
        twin, plan, act, FPS, SIZE, int(te.TIME_LIMIT_S * FPS),
        clock=clock, fixed_rate=True, safety_on=True, with_images=False,
    )
    measured, position, _ = snapshot(te, tk, twin.task.robot)
    result["final_measured"] = {"joint_gripper": measured, "eef_m": position.round(5).tolist()}
    result["pick_plan_index"] = plan_index
    result["transport_path"] = controller.transport_path
    result["transport_fallback_reason"] = controller.transport_fallback_reason
    return result


def pose_inputs(args, selected, chosen):
    if args.mode == "oracle" or args.mode in OFFSETS_M:
        labels = held_out_labels(args.data, selected, args.labels)
        inputs = {}
        for index, row in enumerate(chosen):
            seed = row["seed"]
            target = {kind: list(labels[seed][kind][POSE_KEY]) for kind in ("pick", "place")}
            if args.mode in OFFSETS_M:
                offset = OFFSETS_M[args.mode] * (1 if index % 2 == 0 else -1)
                target["pick"][0] += offset
                target["pick_offset_world_x_m"] = offset
            inputs[seed] = target
        return inputs
    if args.mode == "learned":
        return by_seed(rows(args.out / "predictions.jsonl"))
    return {plan.seed: {
        "path": folder / "actions.npy",
        "sha256": json.loads((folder / "meta.json").read_text(encoding="utf-8"))["expert_actions_sha256"],
    } for _, folder, plan, _, _ in selected}


def recorded_actions(target):
    actions = np.load(target["path"], allow_pickle=False)
    if (actions.ndim != 2 or len(actions) < 2 or actions.shape[1] != 7
            or not np.isfinite(actions).all()
            or hashlib.sha256(actions.tobytes()).hexdigest() != target["sha256"]):
        raise ValueError(f"Accepted replay actions failed validation: {target['path']}")
    return actions


def replay(twin, te, tk, clock, plan, target, trace):
    actions = recorded_actions(target)
    queue = iter(actions.tolist())
    frame = 0

    def act(_state, _images):
        nonlocal frame
        action = next(queue, None)
        if frame % 60 == 0:
            state, p, _ = snapshot(te, tk, twin.task.robot)
            trace.append({"frame": frame, "state": state, "eef_m": p.round(5).tolist()})
        frame += 1
        return action

    result = te.run_actions(
        twin, plan, act, FPS, SIZE, min(len(actions) + 1, int(te.TIME_LIMIT_S * FPS)),
        clock=clock, fixed_rate=True, safety_on=True, with_images=False,
    )
    measured, position, _ = snapshot(te, tk, twin.task.robot)
    result["final_measured"] = {"joint_gripper": measured, "eef_m": position.round(5).tolist()}
    return result


def evaluate(args, selected, te, tk, de):
    indexed = {case[2].seed: case for case in selected}
    live = rows(args.out / "live.jsonl")
    by_seed(live)
    if not live:
        raise ValueError("No successful captures in live.jsonl")
    if args.mode in OFFSETS_M:
        oracle_path = args.out / "oracle.jsonl"
        oracle = by_seed(rows(oracle_path)) if oracle_path.is_file() else {}
        chosen = [row for row in live if row["seed"] in oracle
                  and oracle[row["seed"]].get("success") is True
                  and oracle[row["seed"]].get("plan_sha256") == row.get("plan_sha256")]
        chosen = chosen[:min(args.limit or 3, 3)]
        if not chosen:
            print(f"{args.mode}: no matched oracle successes for the conditional offset probe", flush=True)
            return
        print(f"{args.mode}: conditional on oracle success for {[row['seed'] for row in chosen]}", flush=True)
    else:
        chosen = live[:args.limit]
    inputs = pose_inputs(args, selected, chosen)
    output = args.out / f"{args.mode}.jsonl"
    done = by_seed(rows(output)) if output.is_file() else {}
    todo = []
    for index, row in enumerate(chosen):
        seed = row["seed"]
        entry, _, plan, plan_sha, expected = indexed[seed]
        if (row.get("plan_sha256") != plan_sha or row["task"] != plan.command.text
                or row["language"] != plan.command.language or row["layout_seed"] != entry["layout_seed"]
                or set(row["initial_rgb"]) != set(CAMERAS)):
            raise ValueError(f"Live manifest mismatch for seed {seed}")
        target = inputs.get(seed, {})
        meta = {"executor": "policy", "checkpoint": args.mode, "safety": "on", "fps": FPS,
                "action_controller": "fixed-rate", "layout_seed": entry["layout_seed"]}
        if args.mode == "replay":
            meta.update(executor="replay", replay_action_sha256=target["sha256"])
        else:
            action_sha = hashlib.sha256(json.dumps([target.get("pick"), target.get("place")],
                                                   sort_keys=True).encode()).hexdigest()
            meta.update(pose_controller=CONTROLLER, pose_input_sha256=action_sha)
            if args.mode in OFFSETS_M:
                meta.update(pick_offset_world_x_m=target["pick_offset_world_x_m"],
                            oracle_episode=oracle[seed]["episode"])
        if seed in done:
            if (done[seed].get("plan_sha256") != plan_sha or done[seed].get("episode") != index
                    or any(done[seed].get(key) != value for key, value in meta.items())):
                raise ValueError(f"Incompatible prior {args.mode} result for seed {seed}")
            continue
        todo.append((index, meta, row, plan, expected, target))
    twin = simulate(args, selected, te) if todo else None
    try:
        for index, meta, row, plan, expected, target in todo:
            trace = []
            try:
                clock, before, state = reset(twin, te, plan, expected)
                if not np.allclose(row["reset_state"], state, atol=0.015, rtol=0):
                    raise ValueError("Measured reset state differs from the live RGB capture")
                try:
                    if args.mode == "replay":
                        result = replay(twin, te, tk, clock, plan, target, trace)
                    else:
                        result = rollout(twin, te, tk, de, clock, plan, state,
                                         target.get("pick"), target.get("place"), trace)
                except ValueError as exc:
                    result = {"lifted": [], "episode_time_s": 0.0, "safety_stop": False,
                              "executor_phase": None, "safety_interventions": 0,
                              "execution_error": str(exc), "summary": str(exc)}
                record = te.episode_record(meta, index, plan, before, te.locations(twin), result)
                record["final_measured"] = result.get("final_measured")
            except Exception as exc:
                traceback.print_exc()
                record = {
                    **meta, "seed": plan.seed, "episode": index, "plan_sha256": row["plan_sha256"],
                    "text": plan.command.text, "language": plan.command.language,
                    "target_selected": False, "grasped": False, "success": False, "lifted": [],
                    "failure_phase": "harness error", "execution_error": str(exc),
                }
            if args.mode == "replay":
                record["trace"] = trace
            else:
                record["stages"] = trace
                record["requested_poses"] = {
                    kind: valid_pose_or_none(target.get(kind)) for kind in ("pick", "place")
                }
            append(output, record)
            done[plan.seed] = record
            print(f"POSE {args.mode} {plan.seed} correct_lift={record['target_selected']} "
                  f"any_lift={record['grasped']} success={record['success']} "
                  f"phase={record['failure_phase']} error={record.get('execution_error')}", flush=True)
    finally:
        if twin is not None and twin.task is not None:
            twin.task.close_env()
    evaluated = [done[row["seed"]] for row in chosen]
    print(json.dumps({
        "mode": args.mode, "cases": len(evaluated),
        "conditional_on_oracle_success": args.mode in OFFSETS_M,
        "correct_lift": sum(r["target_selected"] for r in evaluated),
        "any_lift": sum(r["grasped"] for r in evaluated),
        "success": sum(r["success"] for r in evaluated),
        "errors": sum(bool(r.get("execution_error")) for r in evaluated),
    }), flush=True)


def valid_pose_or_none(value):
    try:
        return pose_values(value).tolist()
    except ValueError:
        return None


def audit(data, labels_path, selected, te, tk, de):
    labels = held_out_labels(data, selected, labels_path)
    from twin_console import TABLE_Z

    errors = 0
    for _, folder, plan, plan_sha, _ in selected:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        recorded_actions({"path": folder / "actions.npy", "sha256": meta["expert_actions_sha256"]})
        state = np.load(folder / "states.npy", allow_pickle=False)[0].tolist()
        label = labels[plan.seed]
        controller = PoseController(te, tk, de, state, TABLE_Z)
        try:
            problem = controller.plan(label["pick"][POSE_KEY], label["place"][POSE_KEY], state)
        except ValueError as exc:
            problem = str(exc)
        errors += bool(problem)
        print(f"AUDIT {plan.seed} {plan.command.language} {plan_sha[:12]} "
              f"{sum(len(stage.actions) for stage in controller.stages)} planned frames"
              + (f" | {problem}" if problem else ""), flush=True)
    print(f"AUDIT matched_plans={len(selected)} full_pose_preflights={len(selected) - errors}", flush=True)
    return 1 if errors else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capture", "eval", "audit"))
    parser.add_argument("--data", type=Path, default=Path("/mnt/data"))
    parser.add_argument("--robotwin", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--mode", choices=("oracle", "learned", "replay", *OFFSETS_M))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.stage in ("capture", "eval") and (not args.robotwin or not args.out):
        parser.error("capture and eval require --robotwin and --out")
    if args.stage == "eval" and not args.mode:
        parser.error("eval requires --mode oracle|learned|replay|offset5|offset10")
    args.data = args.data.resolve()
    if args.labels:
        args.labels = args.labels.resolve()
    collector, batch2, de, te, tk = imports(args.data)
    selected = list(cases(args.data, collector, batch2, te))
    if args.stage == "audit":
        return audit(args.data, args.labels, selected, te, tk, de)
    args.out, args.robotwin = args.out.resolve(), args.robotwin.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "capture":
        held_out_labels(args.data, selected, args.labels)
        return capture(args, selected, te)
    return evaluate(args, selected, te, tk, de)


if __name__ == "__main__":
    raise SystemExit(main())
