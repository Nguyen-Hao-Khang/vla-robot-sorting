"""Normalize a calibrated workspace image and run the existing region VLA offline."""
from __future__ import annotations

import argparse
from copy import copy
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import attribute_probe as attributes
from regions import HEIGHT, WIDTH, RegionProposer, read_rgb, workspace_lab

PHASES = ("pick", "place")


@dataclass
class Prepared:
    rgb: np.ndarray
    background_lab: np.ndarray
    diagnostics: dict


def geometric_mask(proposer, x_bounds, y_bounds):
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    world = proposer.pixel_to_plane(np.stack((x, y), axis=-1), 0.74)
    x, y = world.transpose(2, 0, 1)
    return ((x >= x_bounds[0]) & (x <= x_bounds[1])
            & (y >= y_bounds[0]) & (y <= y_bounds[1]))


def rectification(rgb, frame_to_model):
    transform = np.asarray(frame_to_model, dtype=float)
    if transform.shape != (3, 3) or not np.isfinite(transform).all():
        raise ValueError("frame_to_model_px must be a finite 3 by 3 matrix")
    if np.linalg.matrix_rank(transform) != 3:
        raise ValueError("frame_to_model_px is singular")
    h, w = rgb.shape[:2]
    return cv2.warpPerspective(rgb, transform, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)


class WorkspaceInput:
    def __init__(self, proposer):
        self.template = proposer
        self.neutral_strip = geometric_mask(proposer, (-0.245, 0.245), (0.064, 0.123))
        self.reference_rgb = cv2.cvtColor(
            quantize(proposer.background_lab), cv2.COLOR_LAB2RGB,
        )
        self.blank_pick_area = proposer.pick_mask

    def colour_gains(self, blank):
        """Estimate channel gains from the verified, fixed neutral tabletop strip."""
        ref = self.reference_rgb.astype(np.float32)
        seen = blank.astype(np.float32)
        good = self.neutral_strip & (seen.min(axis=-1) > 32) & (ref.min(axis=-1) > 32)
        if good.sum() < 100:
            raise ValueError("Too few valid neutral reference pixels")
        ratio = ref / np.maximum(seen, 1.0)
        gain = np.median(ratio[good], axis=0)
        if np.any((gain < 0.60) | (gain > 2.35)):
            raise ValueError("Neutral reference is outside the supported illumination range")

        # Local estimates recover gradual side lighting. A broad median
        # strip is more stable than per-pixel color division.
        centres = np.linspace(0, WIDTH - 1, 13)
        gain_samples, valid_centres = [], []
        columns = np.arange(WIDTH)
        for x in centres:
            group = good & (np.abs(columns - x)[None, :] < 38)
            if group.sum() >= 40:
                gain_samples.append(np.median(ratio[group], axis=0))
                valid_centres.append(x)
        if len(gain_samples) < 3:
            return gain[None, None, :]
        gain_samples = np.clip(np.stack(gain_samples), 0.60, 2.35)
        field = np.stack([np.interp(columns, valid_centres, c)
                          for c in gain_samples.T], axis=-1)
        return field[None, :, :]

    def prepare(self, image, blank=None, *, frame_to_model=None, neutral_strip_verified=False):
        workspace_lab(image)
        if blank is None:
            raise ValueError("No matching empty-table workspace image")
        workspace_lab(blank)
        info = {"status": "blank-only", "rectified": frame_to_model is not None,
                "neutral_strip_used": False}
        if frame_to_model is not None:
            image = rectification(image, frame_to_model)
            blank = rectification(blank, frame_to_model)
        if neutral_strip_verified:
            gain = self.colour_gains(blank)
            image = quantize(image * gain)
            blank = quantize(blank * gain)
            info.update(status="blank-and-colour", neutral_strip_used=True,
                        median_rgb_gains=np.median(gain.reshape(-1, 3), axis=0).round(4).tolist())
        lab = workspace_lab(blank).astype(np.float32)
        info["foreground_coverage"] = float(np.mean(
            np.linalg.norm(workspace_lab(image).astype(np.float32) - lab, axis=-1)[self.blank_pick_area] >= 20
        ))
        return Prepared(image, lab, info)


def quantize(image):
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def blank_path(row):
    value = row.get("blank_rgb")
    return value.get("workspace") if isinstance(value, dict) else value


def calibrated_row(data, row, processor, mode):
    rgb = read_rgb(data / row["initial_rgb"]["workspace"])
    if mode == "raw":
        return Prepared(rgb, processor.template.background_lab,
                        {"status": "raw", "rectified": False, "neutral_strip_used": False})
    path = blank_path(row)
    return processor.prepare(
        rgb, read_rgb(data / path) if path else None,
        frame_to_model=row.get("frame_to_model_px"),
        neutral_strip_verified=row.get("neutral_strip_verified") is True,
    )


def choose(proposer, prepared, vision, language, task, grounding=None):
    active = copy(proposer)
    active.background_lab = prepared.background_lab
    proposals = active.propose(prepared.rgb)
    lab = workspace_lab(prepared.rgb).astype(np.float32)
    questions = language.query(task)
    indices = []
    for stage in PHASES:
        features = [attributes.local_features(lab, prepared.background_lab, region, stage)
                    for region in proposals[stage]]
        visual = attributes.visual_scores(vision[stage], features)
        scores = attributes.rank(*questions, stage, visual, len(features))
        if grounding is not None:
            from formal_grounding import rerank

            scores = rerank(task, stage, proposals[stage], visual, scores,
                            include_pick=grounding == "pick-and-place")
        indices.append(int(scores.argmax()) if len(scores) else None)
    return proposals, indices


def load_picker(data, regions):
    rows = attributes.read_rows(regions / "training-regions.jsonl")
    train = [row for row in rows if row["split"] == "train"]
    if not train:
        raise ValueError("The attribute ranker requires the frozen training split")
    proposer = RegionProposer.load(data, regions / "regions.npz")
    attributes.enrich(train, data)
    pixels = [attributes.lab_image(data, row["initial_rgb"]["workspace"]) for row in train]
    vision = attributes.fit_visual(train, pixels, proposer.background_lab)
    return proposer, vision, attributes.Language(train)


def write_image(path, array):
    ok, compressed = cv2.imencode(".png", cv2.cvtColor(array, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError("Could not encode a transient workspace frame")
    path.write_bytes(compressed.tobytes())


class PoseSession:
    """Reuses one offlined SmolVLM backbone and the frozen learned pose head."""

    def __init__(self, data, model, device, snapshot):
        import torch
        import region_fused
        import region_policy
        self.data = data
        self.model = region_policy
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.head, self.normalizers = region_fused.load_head(model, device)
        self.features = region_policy.RegionFeatures(data, device, snapshot)

    def predict(self, samples, selections):
        if not samples:
            return []
        examples = [(self.features.scene(row), self.features.command(row["task"])) for row in samples]
        return self.model.predict_batch(
            self.head, examples, self.normalizers, selected_indices=selections,
        )


def prediction_row(seed, result):
    row = {"seed": seed}
    for stage, (index, pose) in zip(PHASES, result, strict=True):
        row[stage] = None if pose is None else pose.tolist()
        row[stage + "_index"] = index
    return row


def command_predict(args):
    proposer, vision, language = load_picker(args.data, args.regions)
    grasp = None
    prism = None
    if getattr(args, 'prism_grasp', False):
        import prism_grasp as prism
    if getattr(args, "grasp_refinement", None):
        import evening_grasp as grasp

        grasp_shape = vision['pick']
        grasp_z = grasp.contact_height(attributes.read_rows(args.regions / "training-regions.jsonl"))
    if args.pick_attributes is not None:
        from robust_pick_fit import load_augmented_pick

        vision = {**vision, "pick": load_augmented_pick(args.pick_attributes)}
    processor = WorkspaceInput(proposer)
    source = attributes.read_rows(args.manifest)
    if not source or len({row["seed"] for row in source}) != len(source):
        raise ValueError("A nonempty live manifest with unique integer seeds is required")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.diag is not None:
        args.diag.parent.mkdir(exist_ok=True, parents=True)
    if args.out.resolve() == args.manifest.resolve() or (
            args.diag is not None and args.diag.resolve() in {args.out.resolve(), args.manifest.resolve()}):
        raise ValueError("Input, output and diagnostics paths must be separate")

    with TemporaryDirectory(prefix="vrs-workspace-input-") as directory:
        work = Path(directory)
        encoder = PoseSession(args.data, args.model, args.device, work)
        with args.out.open("w", encoding="utf-8") as output:
            diagnostics = args.diag.open("w", encoding="utf-8") if args.diag else None
            try:
                for n, row in enumerate(source):
                    status = {"seed": row["seed"], "mode": args.mode,
                              "pick_selector": "augmented" if args.pick_attributes else "baseline"}
                    try:
                        input_frame = calibrated_row(args.data, row, processor, args.mode)
                        regions, chosen = choose(proposer, input_frame, vision, language, row["task"],
                                                 getattr(args, "grounding", None))
                        status.update(input_frame.diagnostics, candidate_counts=[len(regions[k]) for k in PHASES])
                        frame_path = work / f"workspace-{n}.png"
                        write_image(frame_path, input_frame.rgb)
                        sample = {"seed": row["seed"], "task": row["task"],
                                  "initial_rgb": {"workspace": str(frame_path)},
                                  **{f"{stage}_regions": regions[stage] for stage in PHASES}}
                        result = encoder.predict([sample], [chosen])[0]
                    except (ValueError, OSError, KeyError) as exc:
                        status.update(status="unavailable", error=str(exc))
                        result = [(None, None), (None, None)]
                    prediction = prediction_row(row["seed"], result)
                    if 'plan_sha256' in row:
                        prediction['plan_sha256'] = row['plan_sha256']
                    if prediction['pick'] is not None and chosen[0] is not None:
                        region = regions['pick'][chosen[0]]
                        if prism is not None:
                            status['prism_grasp'] = prism.refine(proposer, input_frame, vision['pick'], region, prediction)
                        if grasp is not None and not status.get('prism_grasp', {}).get('applied'):
                            status.update(grasp.refine(proposer, input_frame, grasp_shape, region, prediction,
                                                       args.grasp_refinement, grasp_z,
                                                       reachability=getattr(args, "reachable_grasp", False)))
                    print(json.dumps(prediction, allow_nan=False), file=output, flush=True)
                    if diagnostics is not None:
                        print(json.dumps(status, allow_nan=False), file=diagnostics, flush=True)
            finally:
                if diagnostics is not None:
                    diagnostics.close()
    print(f"VRS_IMAGE_PREDICTIONS rows={len(source)} mode={args.mode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("predict",))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--diag", type=Path)
    parser.add_argument("--mode", choices=("raw", "calibrated"), default="calibrated")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pick-attributes", type=Path, help="Optional learned appearance attribute head")
    parser.add_argument("--grasp-refinement", choices=("orientation", "pose"),
                        help="Use the matching RGB silhouette to refine a confident half-cylinder pick")
    parser.add_argument("--grounding", choices=("place", "pick-and-place"),
                        help="Disambiguate learned regions with explicit bilingual attributes")
    parser.add_argument("--reachable-grasp", action="store_true",
                        help="Provide alternate half-cylinder poses for pre-motion IK")
    parser.add_argument("--prism-grasp", action="store_true", help="Refine a confident upright prism pick from RGB")
    command_predict(parser.parse_args())
