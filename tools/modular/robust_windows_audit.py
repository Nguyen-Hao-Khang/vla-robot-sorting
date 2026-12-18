"""Evaluate calibrated image selection and pose regression on Windows."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import attribute_probe as attributes
import robust_input as frontend
from regions import HEIGHT, WIDTH, TRAY_HALF, read_rgb, workspace_lab

STAGES = ("pick", "place")
POSE_KEY = "tcp_world_xyz_m_rotvec_rad"
TESTS = ("baseline", "white_balance", "side_light", "wood_surface", "distractor", "combined")
POSE_TESTS = (("baseline", "raw"), ("white_balance", "calibrated"),
              ("combined", "raw"), ("combined", "calibrated"))


def jpeg(image, quality):
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, stream = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError("Could not generate synthetic camera frame")
    return cv2.cvtColor(cv2.imdecode(stream, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class Perturbations:
    def __init__(self, processor):
        self.reference = processor.reference_rgb
        self.proposer = processor.template
        # Preserve a neutral strip, as a physical station could do with a
        # fixture or a reference card. All textures below are procedural.
        self.surface = frontend.geometric_mask(self.proposer, (-0.30, 0.30), (-0.125, 0.061))
        self.blur = np.ones((5, 5), dtype=np.uint8)
        self.side_weight = np.linspace(0.66, 0.98, WIDTH)[None, :, None]
        warp = cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), -1.3, 1.0)
        warp[:, 2] += [-5.0, 3.0]
        self.camera = np.vstack((warp, [0, 0, 1]))

    def textured(self, image, layout):
        generator = np.random.default_rng(layout)
        fibres = cv2.resize(generator.normal(0, 1, (45, 12)), (WIDTH, HEIGHT),
                            interpolation=cv2.INTER_CUBIC)
        coarse = cv2.resize(generator.normal(0, 1, (10, 15)), (WIDTH, HEIGHT),
                           interpolation=cv2.INTER_CUBIC)
        pattern = (fibres * 15 + coarse * 9)[..., None] + [-17.0, -40.0, -51.0]
        delta = pattern * self.surface[..., None]
        lab = workspace_lab(image).astype(np.float32)
        foreground = np.linalg.norm(lab - self.proposer.background_lab, axis=-1) > 17
        edges = cv2.dilate(foreground.astype(np.uint8), self.blur) != 0
        return frontend.quantize(image + delta * (~edges)[..., None]), frontend.quantize(self.reference + delta)

    def distractor(self, image, seed):
        difference = np.linalg.norm(workspace_lab(image).astype(np.float32)
                                    - self.proposer.background_lab, axis=-1)
        empty_area = self.proposer.pick_mask & (difference < 9)
        safe_radius = np.ones((17, 17), dtype=np.uint8)
        holes = cv2.erode(empty_area.astype(np.uint8), safe_radius)
        centres = np.argwhere(holes)
        if len(centres) == 0:
            raise ValueError(f"No visible space for a small synthetic distractor at layout {seed}")
        rng = np.random.default_rng(seed + 17)
        y, x = centres[rng.integers(len(centres))]
        canvas = image.copy()
        cv2.ellipse(canvas, (int(x), int(y)), (7, 4), 35, 0, 360, (38, 44, 48), 4, cv2.LINE_AA)
        return canvas

    def build(self, image, row, variant):
        blank = self.reference.copy()
        if variant == "distractor":
            image = self.distractor(image, row["layout_seed"])
        inverse = None
        if variant in ("wood_surface", "combined"):
            image, blank = self.textured(image, row["layout_seed"])
        if variant in ("white_balance", "combined"):
            gains = np.array([0.93, 0.84, 0.74] if variant == "white_balance" else [0.94, 0.88, 0.77])
            image, blank = [frontend.quantize(frame * gains) for frame in (image, blank)]
        if variant in ("side_light", "combined"):
            image, blank = [frontend.quantize(frame * self.side_weight) for frame in (image, blank)]
        if variant == "combined":
            image, blank = [jpeg(frontend.rectification(frame, self.camera), 60) for frame in (image, blank)]
            inverse = np.linalg.inv(self.camera)
        return image, blank, inverse


def raw(image, template):
    return frontend.Prepared(image, template.background_lab, {"status": "raw"})


def select_evaluate(proposer, prepared, vision, language, row):
    regions, choices = frontend.choose(proposer, prepared, vision, language, row["task"])
    truth = [attributes.matched_region(row, regions[stage], stage) for stage in STAGES]
    return regions, choices, truth


def selection_mirror(table, data, processor, vision, language, rows):
    answers = defaultdict(list)
    for row in rows:
        image = read_rgb(data / row["initial_rgb"]["workspace"])
        for variant in TESTS:
            modified, blank, inverse = table.build(image, row, variant)
            prepared = {"raw": raw(modified, processor.template)}
            if variant != "baseline":
                prepared["calibrated"] = processor.prepare(
                    modified, blank, frame_to_model=inverse, neutral_strip_verified=True,
                )
            for mode, inp in prepared.items():
                _, choice, truth = select_evaluate(processor.template, inp, vision, language, row)
                answers[(variant, mode)].append({
                    "seed": row["seed"],
                    "pick_available": truth[0] is not None,
                    "tray_available": truth[1] is not None,
                    "pick_correct": truth[0] is not None and choice[0] == truth[0],
                    "tray_correct": truth[1] is not None and choice[1] == truth[1],
                })
    results = {}
    for (variant, mode), batch in answers.items():
        results.setdefault(variant, {})[mode] = {
            "rows": len(batch),
            "pick_proposal_within_25_mm": sum(x["pick_available"] for x in batch),
            "tray_proposal_within_25_mm": sum(x["tray_available"] for x in batch),
            "correct_pick": sum(x["pick_correct"] for x in batch),
            "correct_tray": sum(x["tray_correct"] for x in batch),
            "both_correct": sum(x["pick_correct"] and x["tray_correct"] for x in batch),
        }
    return results


def point_in_reference_tray(pose, truth):
    """Check predicted TCP XY against the calibrated footprint. No contact or fit test."""
    place = truth["place_regions"][truth["place_index"]]
    outline = place["visual_outline"]
    size = np.asarray(TRAY_HALF[outline]) - 0.005
    delta = np.abs(np.array(pose[:2]) - place["xy_m"]) / size
    return bool(delta @ delta <= 1) if outline == "round" else bool(np.max(delta) <= 1)


def pose_mirror(args, table, processor, vision, language, live):
    results = {}
    with TemporaryDirectory(prefix="windows-calibrated-pose-") as temp:
        root = Path(temp)
        machine = frontend.PoseSession(args.data, args.model, args.device, root)
        for variant, mode in POSE_TESTS:
            key = f"{variant}-{mode}"
            samples, selected, references = [], [], []
            for index, row in enumerate(live):
                image = read_rgb(args.data / row["initial_rgb"]["workspace"])
                modified, blank, inverse = table.build(image, row, variant)
                prepared = (raw(modified, processor.template) if mode == "raw" else
                            processor.prepare(modified, blank, frame_to_model=inverse,
                                              neutral_strip_verified=True))
                regions, choice, truth = select_evaluate(processor.template, prepared, vision, language, row)
                image_path = root / f"{key}-{index}.png"
                frontend.write_image(image_path, prepared.rgb)
                samples.append({"seed": row["seed"], "task": row["task"],
                                "initial_rgb": {"workspace": str(image_path)},
                                **{f"{stage}_regions": regions[stage] for stage in STAGES}})
                selected.append(choice)
                references.append(truth)
            predictions = machine.predict(samples, selected)
            stats = defaultdict(int)
            records = []
            for truth, expected, result in zip(live, references, predictions, strict=True):
                pick_ok = expected[0] is not None and expected[0] == result[0][0]
                tray_ok = expected[1] is not None and expected[1] == result[1][0]
                record = frontend.prediction_row(truth["seed"], result)
                stats["both_correct"] += bool(pick_ok and tray_ok)
                pick = record["pick"]
                place = record["place"]
                close = pick_ok and pick is not None and np.linalg.norm(
                    np.subtract(pick[:2], truth["pick"][POSE_KEY][:2])) <= 0.01
                place_ok = tray_ok and place is not None and point_in_reference_tray(place, truth)
                stats["correct_pick_within_10_mm"] += bool(close)
                stats["correct_tray_tcp_inside_margin"] += bool(place_ok)
                stats["both_pose_xy_checks"] += bool(close and place_ok)
                stats["finite_pose_pairs"] += int(pick is not None and place is not None)
                records.append(record)
            metrics = {"rows": len(live), **stats}
            results[key] = metrics
            file = args.out / f"poses-{key}.jsonl"
            with file.open("w", encoding="utf-8") as output:
                for row in records:
                    output.write(json.dumps(row, allow_nan=False) + "\n")
            print(key, metrics, flush=True)
    return results


def main(args):
    args.out.mkdir(exist_ok=True, parents=True)
    proposer, vision, language = frontend.load_picker(args.data, args.regions)
    processor = frontend.WorkspaceInput(proposer)
    table = Perturbations(processor)
    labelled = attributes.read_rows(args.regions / "training-regions.jsonl")
    held = [row for row in labelled if row["split"] == "validation"]
    live = attributes.read_rows(args.regions / "live-regions.jsonl")
    if not held or not live:
        raise ValueError("Both validation and captured simulator frames are required")
    report = {
        "scope": "Synthetic shifts of existing simulated RGB. Matching blank is modeled. "
                 "The combined correction uses the known synthetic camera transform. No real camera.",
        "selection": selection_mirror(table, args.data, processor, vision, language, held),
        "weights": str(args.model),
    }
    path = args.out / "windows-report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for variant, modes in report["selection"].items():
        print(variant, [(mode, r["both_correct"], r["rows"]) for mode, r in modes.items()], flush=True)
    if not args.selection_only:
        report["frozen_pose_head"] = pose_mirror(args, table, processor, vision, language, live)
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--regions", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--selection-only", action="store_true")
    main(parser.parse_args())
