"""Capture and score paired native RoboTwin appearance conditions."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import traceback
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import native
import numpy as np

PRIOR_LIVE = "DAMH-Bridge/incoming/vla-overnight-20261208-012343-0Rnp1s/live.jsonl"
APPEARANCE_VERSION = "native-table-light-v1"


def pick_seeds(entries, excluded):
    layouts = defaultdict(list)
    for row in sorted(entries.values(), key=lambda item: item["seed"]):
        if row["layout_seed"] not in excluded:
            layouts[row["layout_seed"]].append(row)
    pairs = {language: [] for language in native.LANGUAGES}
    for pair in layouts.values():
        if len(pair) == 2:
            first, second = pair
            if (first["language"] == second["language"]
                    and first["target"] != second["target"]
                    and first["destination"] != second["destination"]):
                pairs[first["language"]].append(pair)
    if any(len(pairs[language]) < 3 for language in native.LANGUAGES):
        raise ValueError("Expected three new replay-passed layout pairs per language")
    return [pairs[language][layout][member]["seed"] for layout in range(3)
            for member in range(2) for language in native.LANGUAGES]


def select_cases(args, collector, batch2, te):
    manifest = getattr(args, "case_manifest", None)
    if manifest is not None:
        import evening_cases

        selected = evening_cases.load(manifest, args.data, te, getattr(args, "labels", None))
        seeds = getattr(args, "case_seeds", None)
        if seeds is not None:
            requested = set(seeds)
            if not requested or len(requested) != len(seeds) or args.limit is not None:
                raise ValueError("Explicit seeds must be nonempty, unique and used without --limit")
            retained = [case for case in selected if case[2].seed in requested]
            if len(retained) != len(requested):
                missing = requested - {case[2].seed for case in retained}
                raise ValueError(f"Seeds outside pinned manifest: {sorted(missing)}")
            return retained, []
        if args.limit is not None and args.limit > len(selected):
            raise ValueError(f"Only {len(selected)} episodes are pinned in {manifest}")
        return selected[:args.limit], []

    prior = native.by_seed(native.rows(args.data / PRIOR_LIVE))
    excluded = {row["layout_seed"] for row in prior.values()}
    if len(prior) != 12 or len(excluded) != 6:
        raise ValueError("Expected the twelve prior native captures on six layouts")
    with patch.object(native, "selection", lambda entries: pick_seeds(entries, excluded)):
        selected = list(native.cases(args.data, collector, batch2, te))
    limit = 6 if args.limit is None else args.limit
    if limit > len(selected):
        raise ValueError(f"Only {len(selected)} paired appearance cases are available")
    return selected[:limit], sorted(excluded)


def appearance_spec(mode, layout_seed):
    spec = {"version": APPEARANCE_VERSION, "condition": mode, "layout_seed": layout_seed}
    if mode == "clean":
        return spec
    rng = random.Random(f"{APPEARANCE_VERSION}/{layout_seed}")
    temperature = rng.choice((-1.0, 1.0))
    ambient = rng.uniform(0.26, 0.45)
    light = rng.uniform(0.42, 0.72)
    return {
        **spec,
        "ambient_rgb": [round(ambient * gain, 5)
                        for gain in (1 + 0.16 * temperature, 1.0, 1 - 0.16 * temperature)],
        "directional_rgb": [round(light * gain, 5)
                            for gain in (1 - 0.2 * temperature, 1.0, 1 + 0.2 * temperature)],
        "point_light_gains": [round(rng.uniform(0.5, 0.94), 5) for _ in range(2)],
        "table_texture": {
            "base_rgb": rng.choice([[113, 133, 144], [163, 143, 125], [137, 151, 125]]),
            "angle_rad": round(rng.uniform(0, np.pi), 5),
            "period_px": rng.randint(12, 36),
            "seed": rng.randrange(1 << 31),
        },
    }


def texture_rgb(recipe):
    rng = np.random.default_rng(recipe["seed"])
    yy, xx = np.indices((256, 256))
    angle = recipe["angle_rad"]
    direction = np.cos(angle) * xx + np.sin(angle) * yy
    wave = np.sin(2 * np.pi * direction / recipe["period_px"])
    shade = 13 * wave + 6 * np.sin(2 * np.pi * direction / 79) + rng.normal(0, 2, wave.shape)
    return np.uint8(np.clip(np.array(recipe["base_rgb"]) + shade[..., None], 0, 255))


def save_rgb(path, image):
    import cv2

    path.parent.mkdir(exist_ok=True, parents=True)
    options = [cv2.IMWRITE_JPEG_QUALITY, 92] if path.suffix == ".jpg" else []
    if not cv2.imwrite(str(path), np.ascontiguousarray(image[:, :, ::-1]), options):
        raise OSError(f"Could not write {path}")
    return str(path)


def apply_appearance(twin, spec, out):
    task = twin.task
    if any(getattr(task, key, False) for key in ("random_background", "cluttered_table",
                                                "random_light", "crazy_random_light")):
        raise ValueError("Expected the pinned clean RoboTwin task before applying appearance")
    if spec["condition"] == "clean":
        return

    import sapien

    body = task.table.find_component_by_type(sapien.render.RenderBodyComponent)
    # Pinned create_table attaches the tabletop first, followed by its four legs.
    shapes = body.render_shapes if body is not None else ()
    if len(shapes) != 5:
        raise ValueError(f"Expected one tabletop and four legs, got {len(shapes)} shapes")
    material = shapes[0].material
    path = out / "appearance-textures" / f"{spec['layout_seed']}.png"
    save_rgb(path, texture_rgb(spec["table_texture"]))
    texture = sapien.render.RenderTexture2D(str(path))
    material.set_base_color_texture(texture)
    material.base_color = [1.0, 1.0, 1.0, 1.0]
    material.roughness = 0.8
    if len(task.point_light_lst) != 2 or len(task.direction_light_lst) != 1:
        raise ValueError("Unexpected lighting geometry in the pinned task")
    task.scene.set_ambient_light(spec["ambient_rgb"])
    task.direction_light_lst[0].set_color(spec["directional_rgb"])
    for light, gain in zip(task.point_light_lst, spec["point_light_gains"], strict=True):
        light.set_color([gain] * 3)


def validate_image(image):
    if (not isinstance(image, np.ndarray) or image.shape != (native.SIZE[1], native.SIZE[0], 3)
            or image.dtype != np.uint8):
        raise ValueError("Expected a 320 by 240 RGB uint8 render")
    return image


def workspace_rgb(twin):
    import cv2

    image = twin.workspace_rgb()
    if image is None:
        raise ValueError("Workspace camera unavailable")
    return validate_image(cv2.resize(np.asarray(image)[:, :, :3], native.SIZE,
                                     interpolation=cv2.INTER_AREA))


@contextmanager
def hidden_kit(entities):
    import sapien

    bodies = [entity.find_component_by_type(sapien.render.RenderBodyComponent)
              for entity in entities]
    if all(body is not None and hasattr(body, "is_enabled") for body in bodies):
        disabled = []
        try:
            for body in bodies:
                if body.is_enabled:
                    body.disable()
                    disabled.append(body)
            yield "disabled-kit-render-components"
        finally:
            for body in disabled:
                body.enable()
    else:
        with parked_kit(entities) as method:
            yield method


@contextmanager
def parked_kit(entities):
    import sapien

    poses = [entity.get_pose() for entity in entities]
    try:
        for index, entity in enumerate(entities):
            entity.set_pose(sapien.Pose([20.0 + index, 20.0, -10.0]))
        yield "off-camera-render-without-physics-step"
    finally:
        for entity, pose in zip(entities, poses, strict=True):
            entity.set_pose(pose)


def blank_frame(twin, initial):
    entities = [wrapper.actor for wrapper in twin.actors.values()]
    if not entities:
        raise ValueError("Frozen scene has no kit objects to hide")
    with hidden_kit(entities) as method:
        blank = workspace_rgb(twin)
    restored = workspace_rgb(twin)
    restoration_error = float(np.mean(np.abs(initial.astype(np.int16) - restored)))
    difference = np.abs(restored.astype(np.int16) - blank)
    if restoration_error > 0.3 or np.count_nonzero(difference.max(axis=2) > 10) < 30:
        raise ValueError(f"Blank failed validation (restore error {restoration_error:.4f})")
    return blank, method


def manifest_metadata(mode, case):
    entry, _, plan, plan_sha, _ = case
    layout_seed = entry["layout_seed"]
    return {
        "seed": plan.seed, "layout_seed": layout_seed,
        "language": plan.command.language, "task": plan.command.text,
        "plan_sha256": plan_sha, "appearance": appearance_spec(mode, layout_seed),
    }


def checked_live(args, selected, required=False):
    path = args.out / "live.jsonl"
    live = native.by_seed(native.rows(path)) if required or path.is_file() else {}
    expected = {case[2].seed: manifest_metadata(args.mode, case) for case in selected}
    if live.keys() - expected.keys():
        raise ValueError("The capture directory contains cases outside the selected plan prefix")
    for seed, row in live.items():
        if any(row.get(key) != value for key, value in expected[seed].items()):
            raise ValueError(f"Live manifest mismatch for seed {seed}")
        if (set(row["initial_rgb"]) != set(native.CAMERAS)
                or any(not Path(path).is_file() for path in row["initial_rgb"].values())):
            raise ValueError(f"Missing native camera captures for seed {seed}")
        if row["blank_status"] == "matched" and not Path(row["blank_rgb"]["workspace"]).is_file():
            raise ValueError(f"Missing matched blank capture for seed {seed}")
    return live


def capture(args, selected, te):
    manifest = args.out / "live.jsonl"
    done = checked_live(args, selected)
    todo = [case for case in selected if case[2].seed not in done]
    twin = native.simulate(args, selected, te) if todo else None
    failures = blanks_missing = 0
    try:
        for case in todo:
            _, _, plan, _, expected = case
            info = manifest_metadata(args.mode, case)
            try:
                _, _, state = native.reset(twin, te, plan, expected)
                apply_appearance(twin, info["appearance"], args.out)
                _, images = twin.record_frame(native.SIZE)
                if set(images) != set(native.CAMERAS):
                    raise ValueError(f"Expected both native cameras, received {list(images)}")
                prefix = args.out / "live-rgb"
                image_paths = {
                    name: save_rgb(prefix / f"{plan.seed}-{name}.jpg", validate_image(image))
                    for name, image in images.items()
                }
                blank_rgb = {}
                blank_status = "matched"
                blank_method = blank_error = None
                try:
                    blank, blank_method = blank_frame(twin, images["workspace"])
                    blank_path = prefix / f"{plan.seed}-blank-workspace.jpg"
                    blank_rgb["workspace"] = save_rgb(blank_path, blank)
                except Exception as exc:
                    blank_status, blank_error = "unavailable", str(exc)
                    blanks_missing += 1
                native.append(manifest, {
                    **info, "reset_state": state, "initial_rgb": image_paths,
                    "blank_rgb": blank_rgb, "blank_status": blank_status,
                    "blank_method": blank_method, "blank_error": blank_error,
                    "blank_contains_trays": True if blank_rgb else None,
                })
                print(f"CAPTURED {args.mode} {plan.seed} blank={blank_status} "
                      f"method={blank_method} error={blank_error}", flush=True)
            except Exception:
                failures += 1
                print(f"CAPTURE_ERROR {args.mode} {plan.seed}", flush=True)
                traceback.print_exc()
    finally:
        if twin is not None and twin.task is not None:
            twin.task.close_env()
    print(json.dumps({"stage": "capture", "condition": args.mode, "cases": len(selected),
                      "captured": len(selected) - failures, "capture_errors": failures,
                      "blanks_unavailable": blanks_missing + sum(
                          row["blank_status"] != "matched" for row in done.values())}), flush=True)
    return int(bool(failures))


def pose_targets(args, selected, labels):
    if args.kind == "expert":
        return {}
    if args.kind == "oracle":
        return {seed: {kind: row[kind][native.POSE_KEY] for kind in ("pick", "place")}
                for seed, row in labels.items()}
    predictions = native.by_seed(native.rows(args.predictions))
    fingerprints = {case[2].seed: case[3] for case in selected}
    if predictions.keys() - fingerprints.keys():
        raise ValueError("Predictions contain seeds outside the selected plan prefix")
    for seed, row in predictions.items():
        if ((getattr(args, "case_manifest", None) is not None or "plan_sha256" in row)
                and row.get("plan_sha256") != fingerprints[seed]):
            raise ValueError(f"Prediction plan fingerprint mismatch for seed {seed}")
    return predictions


def evaluate_episode(args, twin, te, tk, de, index, case, live, target, meta):
    _, _, plan, plan_sha, expected = case
    trace = []
    try:
        clock, before, state = native.reset(twin, te, plan, expected)
        if not np.allclose(live["reset_state"], state, atol=0.015, rtol=0):
            raise ValueError("Measured reset state differs from the live RGB capture")
        apply_appearance(twin, meta["appearance"], args.out)
        if args.kind == "expert":
            twin.bad_grasps.clear()
            result = te.run_expert(twin, plan, clock)
        else:
            try:
                options = target.get("pick_fallbacks", ())
                if not isinstance(options, (tuple, list)) or len(options) > 3:
                    raise ValueError("At most three pre-motion pick alternatives are supported")
                options = [native.pose_values(pose) for pose in options]
                result = native.rollout(twin, te, tk, de, clock, plan, state,
                                        target.get("pick"), target.get("place"), trace,
                                        pick_fallbacks=options,
                                        hold_wrist=getattr(args, "hold_wrist", False))
            except ValueError as exc:
                result = {"lifted": [], "episode_time_s": 0.0, "safety_stop": False,
                          "executor_phase": None, "safety_interventions": 0,
                          "execution_error": str(exc), "summary": str(exc)}
        record = te.episode_record(meta, index, plan, before, te.locations(twin), result)
        record["final_measured"] = result.get("final_measured")
        record["pick_plan_index"] = result.get("pick_plan_index")
        record["transport_path"] = result.get("transport_path")
        record["transport_fallback_reason"] = result.get("transport_fallback_reason")
    except Exception as exc:
        traceback.print_exc()
        record = {
            **meta, "seed": plan.seed, "episode": index, "plan_sha256": plan_sha,
            "text": plan.command.text, "language": plan.command.language,
            "target_selected": False, "grasped": False, "success": False, "lifted": [],
            "failure_phase": "harness error", "execution_error": str(exc),
        }
    record["stages"] = trace
    record["requested_poses"] = {
        kind: native.valid_pose_or_none(target.get(kind)) for kind in ("pick", "place")
    }
    return record


def evaluate(args, selected, labels, te, tk, de):
    live = checked_live(args, selected, required=True)
    if not live:
        raise ValueError("No successful appearance captures in live.jsonl")
    targets = pose_targets(args, selected, labels)
    if args.kind == "learned" and getattr(args, "case_manifest", None) is not None:
        missing = live.keys() - targets.keys()
        if missing:
            raise ValueError(f"Predictions missing for captured seeds: {sorted(missing)}")
    done = native.by_seed(native.rows(args.result)) if args.result.is_file() else {}
    if done.keys() - live.keys():
        raise ValueError("The result contains cases without matching live captures")
    controller = native.HOLD_WRIST_CONTROLLER if getattr(args, "hold_wrist", False) else native.CONTROLLER
    todo = []
    for index, case in enumerate(selected):
        entry, _, plan, plan_sha, _ = case
        if plan.seed not in live:
            continue
        target = targets.get(plan.seed, {})
        poses = [target.get("pick"), target.get("place")]
        if target.get("pick_fallbacks"):
            poses.append(target["pick_fallbacks"])
        pose_sha = hashlib.sha256(json.dumps(poses, sort_keys=True).encode()).hexdigest()
        meta = {"executor": "policy", "checkpoint": args.kind, "safety": "on", "fps": native.FPS,
                "action_controller": "fixed-rate", "layout_seed": entry["layout_seed"],
                "pose_controller": controller, "pose_input_sha256": pose_sha,
                "appearance": live[plan.seed]["appearance"]}
        if args.kind == "expert":
            meta.update(executor="expert", safety="scripted-motion", fps=None,
                        action_controller="scripted-motion", pose_controller=None)
        if plan.seed in done:
            expected = {**meta, "episode": index, "plan_sha256": plan_sha}
            if any(done[plan.seed].get(key) != value for key, value in expected.items()):
                raise ValueError(f"Incompatible prior {args.kind} result for seed {plan.seed}")
        else:
            todo.append((index, case, live[plan.seed], target, meta))
    twin = native.simulate(args, selected, te) if todo else None
    try:
        for index, case, row, target, meta in todo:
            record = evaluate_episode(args, twin, te, tk, de, index, case, row, target, meta)
            native.append(args.result, record)
            done[row["seed"]] = record
            print(
                f"POSE {args.mode} {args.kind} {row['seed']} "
                f"correct_lift={record['target_selected']} any_lift={record['grasped']} "
                f"success={record['success']} phase={record['failure_phase']} "
                f"error={record.get('execution_error')}", flush=True,
            )
    finally:
        if twin is not None and twin.task is not None:
            twin.task.close_env()
    harness_errors = sum(row["failure_phase"] == "harness error" for row in done.values())
    print(json.dumps({
        "stage": "eval", "condition": args.mode, "kind": args.kind, "cases": len(done),
        "missing_captures": len(selected) - len(live),
        "correct_lift": sum(row["target_selected"] for row in done.values()),
        "any_lift": sum(row["grasped"] for row in done.values()),
        "success": sum(row["success"] for row in done.values()),
        "harness_errors": harness_errors,
        "execution_errors": sum(bool(row.get("execution_error")) for row in done.values()),
    }), flush=True)
    return int(bool(harness_errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capture", "eval", "audit"))
    parser.add_argument("--data", type=Path, default=Path("/mnt/data"))
    parser.add_argument("--robotwin", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--mode", choices=("clean", "varied"))
    parser.add_argument("--kind", choices=("oracle", "expert", "learned"))
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--hold-wrist", action="store_true",
                        help="For learned eval, hold the lift attitude until carry height when feasible")
    parser.add_argument("--case-manifest", type=Path, help="Pinned fresh wood-kit case manifest")
    parser.add_argument("--limit", type=int, help="Optional case prefix (legacy default: 6)")
    parser.add_argument("--case-seeds", type=lambda value: [int(seed) for seed in value.split(",")],
                        help="Comma-separated seeds from --case-manifest, in manifest order")
    args = parser.parse_args()
    if args.case_seeds is not None and (not args.case_manifest or args.limit is not None):
        parser.error("--case-seeds requires --case-manifest and cannot be combined with --limit")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.stage != "audit" and not (args.mode and args.out and args.robotwin):
        parser.error("capture and eval require --mode, --out, and --robotwin")
    if args.stage == "eval" and not args.kind:
        parser.error("eval requires --kind oracle, expert, or learned")
    if args.stage == "eval" and args.kind == "oracle" and args.case_manifest:
        parser.error("fresh cases have no archived keyposes; use --kind expert for a scripted control")
    if args.predictions and (args.stage != "eval" or args.kind != "learned"):
        parser.error("--predictions requires eval --kind learned")
    if args.hold_wrist and (args.stage != "eval" or args.kind != "learned"):
        parser.error("--hold-wrist requires eval --kind learned")
    args.data = args.data.resolve()
    if args.labels:
        args.labels = args.labels.resolve()
    collector, batch2, de, te, tk = native.imports(args.data)
    selected, excluded = select_cases(args, collector, batch2, te)
    if args.case_manifest:
        labels = None
        provenance = {"case_manifest": str(args.case_manifest.resolve()),
                      "case_manifest_sha256": hashlib.sha256(args.case_manifest.read_bytes()).hexdigest(),
                      "layouts": len({case[0]["layout_seed"] for case in selected})}
    else:
        labels = native.held_out_labels(args.data, selected, args.labels)
        provenance = {"batch": native.BATCH, "prior_capture": PRIOR_LIVE, "excluded_layouts": excluded}
    print(json.dumps({**provenance, "seeds": [case[2].seed for case in selected]}), flush=True)
    if args.stage == "audit":
        if args.case_manifest:
            print(f"AUDIT verified_fresh_plans={len(selected)}", flush=True)
            return 0
        return native.audit(args.data, args.labels, selected, te, tk, de)
    args.out, args.robotwin = args.out.resolve(), args.robotwin.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "capture":
        return capture(args, selected, te)
    args.predictions = (args.predictions or args.out / "predictions.jsonl").resolve()
    result_name = f"{args.kind}-hold-wrist.jsonl" if args.hold_wrist else f"{args.kind}.jsonl"
    args.result = (args.result or args.out / result_name).resolve()
    if args.result in (args.predictions, args.out / "live.jsonl"):
        parser.error("--result must differ from both prediction and capture manifests")
    args.result.parent.mkdir(parents=True, exist_ok=True)
    return evaluate(args, selected, labels, te, tk, de)


if __name__ == "__main__":
    raise SystemExit(main())
