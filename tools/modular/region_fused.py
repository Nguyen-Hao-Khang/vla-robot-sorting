"""Evaluate learned region selection with SmolVLM-conditioned command poses."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import attribute_probe as attributes
import region_policy as neural

POSES = ("pick", "place")


class AttributeSelector:
    def __init__(self, data, rows):
        if not rows or any(row["split"] != "train" for row in rows):
            raise ValueError("Attribute fitting requires the training split only")
        self.data = data
        attributes.enrich(rows, data)
        images = [attributes.lab_image(data, row["initial_rgb"]["workspace"]) for row in rows]
        self.background = np.median(np.stack(images), axis=0)
        self.vision = attributes.fit_visual(rows, images, self.background)
        self.language = attributes.Language(rows)

    def select(self, row, task=None):
        selected = attributes.image_selection(
            self.data, row, self.vision, self.language, self.background, task,
        )
        return [selected[stage] for stage in POSES]


def evaluate_pairs(rows, selector, encoder, head, normalizers):
    samples, truths, targets, indices = [], [], [], []
    for group in neural.layouts(rows).values():
        first = rows[group[0]]
        second = next((rows[i] for i in group[1:] if rows[i]["task"] != first["task"]
                       and rows[i]["audit_only"]["target"] != first["audit_only"]["target"]
                       and rows[i]["audit_only"]["layout_positions_m_and_yaw_rad"]
                       == first["audit_only"]["layout_positions_m_and_yaw_rad"]), None)
        if second is None:
            continue
        scene = encoder.scene(first)
        for truth in (first, second):
            samples.append((scene, encoder.command(truth["task"])))
            targets.append([attributes.matched_region(truth, first[stage + "_regions"], stage)
                            for stage in POSES])
            truths.append(truth)
            indices.append(selector.select(first, truth["task"]))
    if not samples:
        raise ValueError("No same-image pairs")
    predictions = neural.predict_batch(head, samples, normalizers, selected_indices=indices)
    labels = neural.pose_labels(truths)
    references = torch.tensor([[index if index is not None else -1 for index in target]
                               for target in targets], dtype=torch.int64)
    hit, error = neural.assess_selection(predictions, labels, references)
    hit = hit.reshape(-1, 2, 2)
    error = error.reshape(-1, 2, 2)
    return {
        "pairs": len(hit),
        "both_commands_correct_pick": int(hit[:, :, 0].all(dim=1).sum()),
        "both_commands_correct_place": int(hit[:, :, 1].all(dim=1).sum()),
        "both_commands_pick_and_place": int(hit.all(dim=(1, 2)).sum()),
        "both_commands_correct_pick_within_25_mm": int(
            (hit[:, :, 0] & (error[:, :, 0] <= 25)).all(dim=1).sum()
        ),
    }


def load_head(path, device):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint["version"] != 1 or checkpoint["backbone"] != neural.CHECKPOINT.as_posix():
        raise ValueError("Unsupported neural region checkpoint")
    head = neural.RankPoseHead(**checkpoint["dimensions"], variant=checkpoint["variant"]).to(device)
    head.load_state_dict(checkpoint["head"])
    return head.eval(), checkpoint["normalizers"]


def predict(args):
    from regions import RegionProposer, read_rgb

    raw_rows = list(neural.jsonl(args.manifest))
    if not raw_rows or len({r["seed"] for r in raw_rows}) != len(raw_rows):
        raise ValueError("The input requires unique case seeds")
    train = [row for row in neural.jsonl(args.regions / "training-regions.jsonl")
             if row["split"] == "train"]
    selector = AttributeSelector(args.data, train)
    proposer = RegionProposer.load(args.data, args.regions / "regions.npz")
    samples = []
    for item in raw_rows:
        rgb = item["initial_rgb"]["workspace"]
        candidates = proposer.propose(read_rgb(args.data / rgb))
        samples.append({
            "seed": item["seed"], "task": item["task"], "initial_rgb": {"workspace": rgb},
            "pick_regions": candidates["pick"], "place_regions": candidates["place"],
        })

    head, normalizers = load_head(args.model, args.device)
    with TemporaryDirectory(prefix="vrs-fused-region-config-") as snapshot:
        encoder = neural.RegionFeatures(args.data, args.device, Path(snapshot))
        features = neural.extract(encoder, samples, "predict")
        outputs = neural.predict_batch(head, features, normalizers,
                                       selected_indices=[selector.select(row) for row in samples])
    args.out.mkdir(parents=True, exist_ok=True)
    neural.write_predictions(args.out / "fused-predictions.jsonl", samples, outputs)
    print("FUSED_PREDICTIONS", len(samples))


def audit(args):
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(neural.jsonl(args.regions / "training-regions.jsonl"))
    train = [row for row in rows if row["split"] == "train"]
    valid = [row for row in rows if row["split"] == "validation"]
    if neural.layouts(train).keys() & neural.layouts(valid).keys():
        raise ValueError("Training and validation layouts overlap")
    live = list(neural.jsonl(args.regions / "live-regions.jsonl"))
    selector = AttributeSelector(args.data, train)
    head, normalizers = load_head(args.model, args.device)
    evidence = {"model": str(args.model), "native_rollout": False,
                "ranker": "trained region attributes and learned character/word command features",
                "pose": "SmolVLM neural action head evaluated on the regions selected by the ranker"}

    with TemporaryDirectory(prefix="vrs-fused-region-config-") as snapshot:
        encoder = neural.RegionFeatures(args.data, args.device, Path(snapshot))
        for mode, cohort in (("holdout", valid), ("fresh_ubuntu_images", live)):
            examples = neural.extract(encoder, cohort, mode)
            predicted = neural.predict_batch(
                head, examples, normalizers, selected_indices=[selector.select(row) for row in cohort],
            )
            evidence[mode] = neural.summarize(cohort, predicted)
            if mode == "fresh_ubuntu_images":
                neural.write_predictions(args.out / "fused-live-predictions.jsonl", cohort, predicted)
        evidence["same_image_pairs"] = evaluate_pairs(valid, selector, encoder, head, normalizers)
    neural.write_json(args.out / "fused-report.json", evidence)
    for name in ("holdout", "fresh_ubuntu_images", "same_image_pairs"):
        print(name, evidence[name], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--manifest", type=Path, help="Predict from a seed, workspace RGB path and task")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if args.manifest:
        predict(args)
    else:
        audit(args)
