"""Train a small attribute baseline and compare it with the true-inventory language control."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import json
import re
import unicodedata

import cv2
import numpy as np

PICK_KEYS = ("colour", "size", "shape")
PLACE_KEYS = ("position", "colour", "depth", "outline")
POSES = ("pick", "place")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def word_features(task, stage):
    normalized = " ".join(unicodedata.normalize("NFC", task).casefold().split())
    halves = re.split(r"\b(?:into|inside|in|to|v\u00e0o|trong)\b", normalized, maxsplit=1)
    words = re.findall(r"[^\W_]+", halves[0] if stage == "pick" else halves[-1])
    text = " " + " ".join(words) + " "
    tokens = {f"word:{word}" for word in words}
    for width in (2, 3, 4, 5):
        tokens.update(f"{width}:{text[i:i + width]}" for i in range(len(text) - width + 1))
    return tokens


def text_kernel(first, second):
    return np.asarray([[len(a & b) / max(1, len(a) * len(b)) ** 0.5 for b in second] for a in first])


def soft_scores(logits):
    values = np.exp((logits - logits.max(axis=-1, keepdims=True)) * 6)
    return values / values.sum(axis=-1, keepdims=True)


def ridge(kernel, labels, strength):
    classes = sorted(set(labels), key=str)
    targets = np.asarray([[value == label for value in classes] for label in labels], dtype=float)
    weights = np.linalg.solve(kernel + strength * np.eye(len(labels)), targets)
    return classes, weights


class Language:
    def __init__(self, rows):
        self.pick = [word_features(row["task"], "pick") for row in rows]
        self.place = [word_features(row["task"], "place") for row in rows]
        pick_basis = text_kernel(self.pick, self.pick) ** 1.9
        place_basis = text_kernel(self.place, self.place) ** 1.9
        self.picks = {key: ridge(pick_basis, [row["text_references"]["pick"].get(key, "") for row in rows], 0.35)
                      for key in PICK_KEYS}
        self.places = ridge(place_basis, [row["text_references"]["place"] for row in rows], 0.35)

    def query(self, task):
        pick = text_kernel([word_features(task, "pick")], self.pick)[0] ** 1.9
        place = text_kernel([word_features(task, "place")], self.place)[0] ** 1.9
        pick_probs = {key: dict(zip(labels, soft_scores(pick @ weights), strict=True))
                      for key, (labels, weights) in self.picks.items()}
        labels, weights = self.places
        return pick_probs, dict(zip(labels, soft_scores(place @ weights), strict=True))


def lab_image(data, path):
    image = cv2.imread(str(data / path))
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)


def local_features(image, background, region, stage):
    x, y, w, h = [int(value) for value in region["box_xywh_px"]]
    crop = image[y:y + h, x:x + w]
    if crop.size == 0:
        raise ValueError(f"Empty ROI at {region['box_xywh_px']}")
    core = crop[max(0, h // 4):max(1, 3 * h // 4), max(0, w // 4):max(1, 3 * w // 4)]
    if stage == "pick":
        base = background[y:y + h, x:x + w]
        difference = np.linalg.norm(crop - base, axis=-1)
        foreground = (difference >= 16).astype(np.uint8)
        colours = crop[difference >= 22]
    else:
        foreground = np.ones(crop.shape[:2], dtype=np.uint8)
        colours = core.reshape(-1, 3)
    if not len(colours):
        colours = core.reshape(-1, 3)
    colour_info = np.quantile(colours, [0.2, 0.5, 0.8], axis=0).ravel()
    outline = cv2.HuMoments(cv2.moments(foreground)).ravel()[:4]
    outline = np.sign(outline) * np.log10(1 + np.abs(outline) * 1000)
    geometry = np.array([w, h, min(w, h) / max(w, h), foreground.mean(), *outline])
    x_m, y_m = region["xy_m"]
    return {
        "colour": colour_info, "size": geometry[:4],
        "shape": np.r_[geometry, colour_info / 5], "position": np.array([x_m]),
        "outline": np.r_[geometry, colour_info / 5], "depth": np.r_[geometry, colour_info / 5, y_m],
    }


def dist_matrix(a, b):
    return ((a[:, None] - b[None, :]) ** 2).mean(-1)


class VisualAttribute:
    def __init__(self, features, labels):
        self.scale = np.maximum(np.std(features, axis=0), 1e-5)
        self.features = features / self.scale
        distances = dist_matrix(self.features, self.features)
        self.bandwidth = max(0.2, float(np.median(distances)) * 0.48)
        self.classes, self.weights = ridge(np.exp(-distances / self.bandwidth), labels, 0.15)

    def classify(self, values):
        weights = np.exp(-dist_matrix(np.asarray(values) / self.scale, self.features) / self.bandwidth)
        logits = weights @ self.weights
        return [dict(zip(self.classes, p, strict=True)) for p in soft_scores(logits)]


def candidates(row, stage):
    return row.get(stage + "_regions", [])


def visual_scores(visual, features):
    if not features:
        return {}
    return {name: model.classify([f[name] for f in features]) for name, model in visual.items()}


def rank(pick_text, place_text, stage, visual, count):
    scores = np.zeros(count, dtype=float)
    if stage == "pick":
        for key, text_probs in pick_text.items():
            neutral = text_probs.get("", 0.0)
            for i, crop in enumerate(visual.get(key, [{} for _ in range(count)])):
                match = sum(query * crop.get(label, 0.0) for label, query in text_probs.items() if label)
                scores[i] += np.log(max(neutral + match, 1e-7))
    else:
        for (key, value), probability in place_text.items():
            for i, crop in enumerate(visual.get(key, [{} for _ in range(count)])):
                scores[i] += probability * crop.get(value, 0.0)
    return scores


def direct_attributes(regions, keys):
    return {key: [{r.get(key, ""): 1.0} for r in regions] for key in keys}


def enrich(rows, data):
    for row in rows:
        image = data / row["initial_rgb"]["workspace"]
        meta = json.loads((image.parent.parent / "meta.json").read_text(encoding="utf-8"))
        row["text_references"] = {
            "pick": dict(meta["object_reference"]), "place": tuple(meta["container_reference"])
        }
        row["oracle_objects"] = meta["scene"]["objects"]
        row["oracle_trays"] = meta["scene"]["containers"]


def fit_visual(rows, images, background):
    learned = {}
    for stage, keys in (("pick", PICK_KEYS), ("place", PLACE_KEYS)):
        pools = defaultdict(list)
        for row, image in zip(rows, images, strict=True):
            for region in candidates(row, stage):
                attrs = region.get("audit_attributes") or {}
                if not attrs:
                    continue
                features = local_features(image, background, region, stage)
                for key in keys:
                    if attrs.get(key):
                        pools[key].append((features[key], attrs[key]))
        learned[stage] = {}
        for key in keys:
            points, labels = zip(*pools[key], strict=True)
            learned[stage][key] = VisualAttribute(np.stack(points), list(labels))
    return learned


def image_selection(data, row, learned, language, background, task=None):
    image = lab_image(data, row["initial_rgb"]["workspace"])
    query = language.query(task if task is not None else row["task"])
    indices = {}
    for stage in POSES:
        boxes = candidates(row, stage)
        if boxes:
            points = [local_features(image, background, region, stage) for region in boxes]
            scores = rank(*query, stage, visual_scores(learned[stage], points), len(boxes))
            indices[stage] = int(np.argmax(scores))
        else:
            indices[stage] = None
    return indices


def matched_region(target, proposals, stage):
    expected = np.asarray(target[stage]["tcp_world_xyz_m_rotvec_rad"][:2])
    distances = []
    for proposal in proposals:
        points = proposal.get("slot_xy_m", [proposal["xy_m"]]) if stage == "place" else [proposal["xy_m"]]
        distances.append(float(np.min(np.linalg.norm(np.asarray(points) - expected, axis=1))))
    if not distances or min(distances) > 0.025:
        return None
    return int(np.argmin(distances))


def pair_scores(data, rows, learned, language, background):
    layouts = defaultdict(list)
    for row in rows:
        layouts[row["layout_seed"]].append(row)
    stats = {"pairs": 0, "pick_both_commands": 0, "place_both_commands": 0, "pick_and_place_both": 0}
    for group in layouts.values():
        first = group[0]
        second = next((r for r in group[1:] if r["task"] != first["task"]
                       and r["audit_only"]["target"] != first["audit_only"]["target"]
                       and r["audit_only"]["layout_positions_m_and_yaw_rad"]
                       == first["audit_only"]["layout_positions_m_and_yaw_rad"]), None)
        if second is None:
            continue
        stats["pairs"] += 1
        success = {stage: [] for stage in POSES}
        for ground_truth in (first, second):
            actual = image_selection(data, first, learned, language, background, ground_truth["task"])
            for stage in POSES:
                truth_index = matched_region(ground_truth, candidates(first, stage), stage)
                success[stage].append(truth_index is not None and actual[stage] == truth_index)
        stats["pick_both_commands"] += all(success["pick"])
        stats["place_both_commands"] += all(success["place"])
        stats["pick_and_place_both"] += all(success["pick"]) and all(success["place"])
    return stats


def run(data, regions, out):
    rows = read_rows(regions / "training-regions.jsonl")
    tr = [row for row in rows if row["split"] == "train"]
    held = [row for row in rows if row["split"] == "validation"]
    enrich(rows, data)
    train_images = [lab_image(data, row["initial_rgb"]["workspace"]) for row in tr]
    background = np.median(np.stack(train_images), axis=0)
    learned = fit_visual(tr, train_images, background)
    language = Language(tr)
    report = {"train_rows": len(tr), "holdout_rows": len(held), "results": []}
    for row in held:
        args = language.query(row["task"])
        image = lab_image(data, row["initial_rgb"]["workspace"])
        results = {}
        for stage, names, truth, keys in (
            ("pick", "oracle_objects", "target", PICK_KEYS),
            ("place", "oracle_trays", "destination", PLACE_KEYS),
        ):
            truth_assets = row[names]
            ideal = direct_attributes(truth_assets, keys)
            ideal_id = int(np.argmax(rank(*args, stage, ideal, len(truth_assets))))
            boxes = candidates(row, stage)
            points = [local_features(image, background, r, stage) for r in boxes]
            scores = rank(*args, stage, visual_scores(learned[stage], points), len(boxes))
            exemplar = int(np.argmax(scores)) if len(boxes) else None
            results[stage] = {
                "oracle_vision": truth_assets[ideal_id]["name"] == row["audit_only"][truth],
                "region_selected": exemplar is not None and exemplar == row[stage + "_index"],
                "prediction_index": exemplar,
            }
        report["results"].append({"seed": row["seed"], "language": row["language"], **results})
    report["same_image_pairs"] = pair_scores(data, held, learned, language, background)
    live_path = regions / "live-regions.jsonl"
    if live_path.is_file():
        live = read_rows(live_path)
        selection_rows = []
        for row in live:
            indices = image_selection(data, row, learned, language, background)
            selection_rows.append({"seed": row["seed"], "pick_index": indices["pick"], "place_index": indices["place"]})
        with (out.parent / "attribute-live-indices.jsonl").open("w", encoding="utf-8") as stream:
            for item in selection_rows:
                stream.write(json.dumps(item) + "\n")
        matched = [{stage: pred[stage + "_index"] is not None and pred[stage + "_index"] == row[stage + "_index"]
                    for stage in POSES} for row, pred in zip(live, selection_rows, strict=True)]
        report["fresh_image_control"] = {
            "rows": len(live), "pick": sum(r["pick"] for r in matched),
            "place": sum(r["place"] for r in matched), "both": sum(all(r.values()) for r in matched),
        }
    for metric in ("region_selected", "oracle_vision"):
        scores = report["results"]
        report[metric] = {
            "pick": sum(r["pick"][metric] for r in scores),
            "place": sum(r["place"][metric] for r in scores),
            "both": sum(r["pick"][metric] and r["place"][metric] for r in scores),
        }
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.regions, args.out)
