"""Test train-only lighting augmentation for the blank-only pick selector."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

import attribute_probe as attr
import robust_input as frontend
import robust_windows_audit as audit
from regions import WIDTH, read_rgb, workspace_lab

KEYS = ("colour", "size", "shape")
CASES = ("clean", "prior_wood_light", "cool_side", "wood_gradient", "warm_dim")
TRAIN_REPEATS = 3


def distance_matrix(a, b):
    # This avoids allocating an N x M x feature-size array.
    result = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * (a @ b.T)
    return np.maximum(result, 0) / a.shape[1]


class ColourRobustAttribute:
    def __init__(self, points, values):
        points = np.asarray(points, dtype=np.float32)
        self.scale = np.maximum(points.std(0), np.float32(1e-5))
        self.features = points / self.scale
        distance = distance_matrix(self.features, self.features)
        self.bandwidth = max(0.2, float(np.median(distance)) * 0.48)
        self.labels = sorted(set(values))
        hot = np.asarray([[value == label for label in self.labels] for value in values], dtype=np.float32)
        kernel = np.exp(-distance / self.bandwidth)
        kernel.flat[::len(values) + 1] += 0.15
        self.weights = np.linalg.solve(kernel, hot)

    def classify(self, points):
        new = np.asarray(points, dtype=np.float32) / self.scale
        kernel = np.exp(-distance_matrix(new, self.features) / self.bandwidth)
        return [dict(zip(self.labels, row, strict=True)) for row in attr.soft_scores(kernel @ self.weights)]


def save_augmented_pick(path, models):
    arrays = {"format": np.array(1)}
    for key in KEYS:
        model = models[key]
        arrays.update({
            key + "_scale": model.scale,
            key + "_features": model.features,
            key + "_bandwidth": np.array(model.bandwidth),
            key + "_labels": np.array(model.labels, dtype=str),
            key + "_weights": model.weights,
        })
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".pending")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def load_augmented_pick(path):
    models = {}
    with np.load(path, allow_pickle=False) as saved:
        if int(saved["format"]) != 1:
            raise ValueError("Unsupported pick attribute checkpoint")
        for key in KEYS:
            model = ColourRobustAttribute.__new__(ColourRobustAttribute)
            model.scale = saved[key + "_scale"]
            model.features = saved[key + "_features"]
            model.bandwidth = float(saved[key + "_bandwidth"])
            model.labels = saved[key + "_labels"].tolist()
            model.weights = saved[key + "_weights"]
            if (model.features.shape[1:] != model.scale.shape
                    or model.weights.shape != (len(model.features), len(model.labels))
                    or model.bandwidth <= 0
                    or not all(np.isfinite(a).all() for a in (model.scale, model.features, model.weights))):
                raise ValueError(f"Invalid {key} pick attribute parameters")
            models[key] = model
    return models


def lighten(rgb, gain):
    return frontend.quantize(rgb * gain)


def examples(table, rgb, row):
    # Parameters are from the training seed, independent of the fixed held-out probes.
    yield rgb, table.reference.copy()
    rng = np.random.default_rng(row["layout_seed"] + 78623)
    for index in range(TRAIN_REPEATS):
        scene, blank = (table.textured(rgb, row["layout_seed"] + index * 401)
                        if index != 0 else (rgb, table.reference))
        strength = rng.uniform(0.74, 1.0)
        if index == 0:
            channel = np.array([rng.uniform(.92, 1.04), rng.uniform(.87, 1.0), rng.uniform(.71, .94)])
        elif index == 1:
            channel = np.array([rng.uniform(.73, .97), rng.uniform(.84, 1.0), rng.uniform(.94, 1.06)])
        else:
            channel = rng.uniform(.82, 1.04, size=3)
        gradient = np.linspace(rng.uniform(.72, .98), rng.uniform(.83, 1.08), WIDTH)[None, :, None]
        gain = strength * gradient * channel
        yield lighten(scene, gain), lighten(blank, gain)


def identifying_proposals(existing, observed):
    if not existing or not observed:
        return []
    source = np.array([r["xy_m"] for r in existing])
    target = np.array([r["xy_m"] for r in observed])
    distances = np.linalg.norm(source[:, None] - target[None, :], axis=-1)
    matches = []
    for i in range(len(source)):
        best = int(np.argmin(distances[i]))
        if distances[i, best] <= 0.014 and int(np.argmin(distances[:, best])) == i:
            matches.append((existing[i], observed[best]))
    return matches


def collect(rows, data, table, processor):
    from copy import copy
    pools = defaultdict(list)
    count = 0
    for row in rows:
        photo = read_rgb(data / row["initial_rgb"]["workspace"])
        known = [obj for obj in row["pick_regions"] if obj.get("audit_attributes")]
        for scene, blank in examples(table, photo, row):
            active = copy(processor.template)
            prepared = processor.prepare(scene, blank)
            active.background_lab = prepared.background_lab
            lab = workspace_lab(prepared.rgb).astype(np.float32)
            for gold, item in identifying_proposals(known, active.pick_regions(lab)):
                feature = attr.local_features(lab, prepared.background_lab, item, "pick")
                values = gold["audit_attributes"]
                for key in KEYS:
                    if values.get(key):
                        pools[key].append((feature[key], values[key]))
                count += 1
    result = {}
    for key in KEYS:
        points, labels = zip(*pools[key], strict=True)
        result[key] = ColourRobustAttribute(np.stack(points), labels)
    return result, count


def trial_frames(table, rgb, row, case):
    blank = table.reference
    if case == "clean":
        return rgb, blank
    if case in ("prior_wood_light", "wood_gradient"):
        rgb, blank = table.textured(rgb, row["layout_seed"] + (0 if case == "prior_wood_light" else 1000003))
    if case == "prior_wood_light":
        gains = np.array([.94, .88, .77]) * table.side_weight
    elif case == "cool_side":
        gains = np.array([.74, .88, .99]) * np.linspace(.91, .68, WIDTH)[None, :, None]
    elif case == "wood_gradient":
        gains = np.array([.88, .98, .90]) * np.linspace(.58, .96, WIDTH)[None, :, None]
    else:
        gains = np.array([.85, .69, .54])
    return lighten(rgb, gains), lighten(blank, gains)


def evaluate(data, rows, processor, table, original, augmented, language):
    summary = {}
    for case in CASES:
        counts = {label: {"pick_correct": 0, "tray_correct": 0, "both_correct": 0}
                  for label in ("current", "augmented_pick")}
        proposal = 0
        for row in rows:
            rgb, blank = trial_frames(table, read_rgb(data / row["initial_rgb"]["workspace"]), row, case)
            prepared = audit.raw(rgb, processor.template) if case == "clean" else processor.prepare(rgb, blank)
            for name, ranker in (("current", original), ("augmented_pick", augmented)):
                _, choices, truth = audit.select_evaluate(processor.template, prepared, ranker, language, row)
                pick = truth[0] is not None and choices[0] == truth[0]
                tray = truth[1] is not None and choices[1] == truth[1]
                counts[name]["pick_correct"] += pick
                counts[name]["tray_correct"] += tray
                counts[name]["both_correct"] += pick and tray
                if name == "current":
                    proposal += truth[0] is not None
        summary[case] = {"rows": len(rows), "pick_proposal_available": proposal, **counts}
    return summary


def pose_validation(args, processor, table, current, augmented, language):
    live_path = args.regions / "live-regions.jsonl"
    live = attr.read_rows(live_path)
    result = {}
    with TemporaryDirectory(prefix="pick-augmentation-test-") as temporary:
        work = Path(temporary)
        encoder = frontend.PoseSession(args.data, args.pose_model, args.device, work)
        variants = {"current": current, "augmented_pick": augmented}
        for case in ("prior_wood_light", "cool_side"):
            result[case] = {}
            for name, ranker in variants.items():
                stats = defaultdict(int)
                records = []
                for number, row in enumerate(live):
                    original = read_rgb(args.data / row["initial_rgb"]["workspace"])
                    rgb, blank = trial_frames(table, original, row, case)
                    prepared = processor.prepare(rgb, blank)
                    proposals, selection, truth = audit.select_evaluate(
                        processor.template, prepared, ranker, language, row,
                    )
                    frame = work / f"{case}-{number}.png"
                    if not frame.exists():
                        frontend.write_image(frame, prepared.rgb)
                    manifest = {
                        "seed": row["seed"], "task": row["task"],
                        "initial_rgb": {"workspace": str(frame)},
                        "pick_regions": proposals["pick"], "place_regions": proposals["place"],
                    }
                    predicted = encoder.predict([manifest], [selection])[0]
                    pose = frontend.prediction_row(row["seed"], predicted)
                    records.append(pose)
                    pick, tray = [gold is not None and idx == gold
                                  for idx, gold in zip(selection, truth, strict=True)]
                    close = pick and pose["pick"] is not None and np.linalg.norm(
                        np.subtract(pose["pick"][:2], row["pick"][audit.POSE_KEY][:2])) <= .01
                    inside = tray and pose["place"] is not None and audit.point_in_reference_tray(pose["place"], row)
                    stats["both_correct"] += bool(pick and tray)
                    stats["both_pose_xy_checks"] += bool(close and inside)
                    stats["finite_pose_pairs"] += pose["pick"] is not None and pose["place"] is not None
                path = args.out.parent / f"blank-poses-{case}-{name}.jsonl"
                with path.open("w", encoding="utf-8") as stream:
                    for row in records:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                result[case][name] = {"rows": len(live), **stats}
                print("POSE", case, name, dict(stats), flush=True)
    return result


def main(args):
    proposer, baseline, language = frontend.load_picker(args.data, args.regions)
    processor = frontend.WorkspaceInput(proposer)
    table = audit.Perturbations(processor)
    data = attr.read_rows(args.regions / "training-regions.jsonl")
    train = [r for r in data if r["split"] == "train"]
    held = [r for r in data if r["split"] == "validation"]
    if {r["layout_seed"] for r in train} & {r["layout_seed"] for r in held}:
        raise ValueError("Validation layouts overlap training layouts")
    pick, samples = collect(train, args.data, table, processor)
    if args.save_model is not None:
        save_augmented_pick(args.save_model, pick)
        pick = load_augmented_pick(args.save_model)
    summary = evaluate(args.data, held, processor, table, baseline, {**baseline, "pick": pick}, language)
    report = {
        "train_rows": len(train), "heldout_rows": len(held), "rgb_region_training_examples": samples,
        "scope": "Fixed camera with matching blank, synthetic illumination and textures. "
                 "Only visual object attributes were refit; the text model, tray scorer, "
                 "neural poses and simulator rollout policy remain the comparison baseline.",
        "results": summary,
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for tag, result in summary.items():
        print(tag, result["current"]["both_correct"], result["augmented_pick"]["both_correct"],
              "/", result["rows"], flush=True)
    if args.pose_model is not None:
        report["frozen_pose_head"] = pose_validation(
            args, processor, table, baseline, {**baseline, "pick": pick}, language,
        )
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-model", type=Path)
    parser.add_argument("--pose-model", type=Path, help="Verify selected output poses with a frozen head")
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())
