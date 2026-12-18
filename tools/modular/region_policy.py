"""Learn RGB and language region selection plus TCP keyposes on an offline backbone."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
import time
import unicodedata

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from model import CHECKPOINT, FrozenFeatures, POSES, POSE_KEY, SEED, jsonl, layouts, metrics, write_json


WORD_FEATURES = 512
ROLE_KEYS = ("target", "destination")
MATCH_LIMIT_MM = (25, 35)
VARIANTS = ("direct", "attributes")
POSE_FLOOR = (0.006, 0.006, 0.008, 0.22, 0.22, 0.22)

# These optional lexical features are fed to a learned attribute-match scorer.
# Audit descriptions supply positive visual targets only during fitting.
PICK_ATTRIBUTES = (
    ("green", "xanh la"), ("blue", "xanh duong"), ("red", "do"),
    ("yellow", "vang"), ("orange", "cam"), ("natural", "go moc"),
    ("small", "nho"), ("large", "lon"), ("cube", "lap phuong"),
    ("cuboid", "hop chu nhat"), ("triangular prism", "lang tru tam giac"),
    ("cylinder", "khoi tru"), ("half cylinder", "ban tru"),
)
PLACE_ATTRIBUTES = (
    ("left", "trai"), ("middle", "giua", "center", "centre"), ("right", "phai"),
    ("grey", "gray", "xam"), ("black", "den"), ("brown", "nau"), ("white", "trang"),
    ("deep", "sau"), ("shallow", "nong"), ("round", "tron"),
    ("square", "hinh vuong"), ("rectangle", "rectangular", "hinh chu nhat"),
)


def words(text):
    text = unicodedata.normalize("NFKD", text.lower().replace("đ", "d"))
    return re.findall(r"[a-z0-9]+", "".join(c for c in text if not unicodedata.combining(c)))


def lexical_features(task):
    tokens = words(task)
    ngrams = set(tokens) | {a + " " + b for a, b in zip(tokens, tokens[1:])}
    for token in tokens:
        marked = "^" + token + "$"
        ngrams.update(marked[i:i + 3] for i in range(len(marked) - 2))
    vector = torch.zeros(WORD_FEATURES)
    for token in sorted(ngrams):
        code = int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "little")
        vector[code % WORD_FEATURES] += 1 if code & WORD_FEATURES else -1
    return F.normalize(vector, dim=0) * math.sqrt(WORD_FEATURES)


def has_phrase(phrase, tokens):
    return f" {phrase} " in " " + " ".join(tokens) + " "


def attribute_features(text, role, audit=False):
    tokens = words(text)
    groups = (PICK_ATTRIBUTES, PLACE_ATTRIBUTES)[role]
    if not audit and role == 1:
        # In Vietnamese a tray cue follows its noun. In English it precedes it,
        # including destination-first commands, so use the closest noun phrase.
        vietnamese = [i for i, token in enumerate(tokens) if token in ("khay", "thung")]
        english = [i for i, token in enumerate(tokens) if token in ("tray", "bin", "container")]
        if vietnamese:
            tokens = tokens[vietnamese[0] + 1:]
        elif english:
            tokens = tokens[max(0, english[0] - 4):english[0]]
    values = [any(has_phrase(phrase, tokens) for phrase in group) for group in groups]
    if role == 0 and values[-1]:
        values[-2] = False
    return torch.tensor(values, dtype=torch.float32)


def match(regions, expected_xy, limit_mm):
    """Identify a reference proposal for supervision or scoring."""
    if not regions:
        return -1
    distances = np.linalg.norm(np.asarray([r["xy_m"] for r in regions]) - expected_xy, axis=1)
    best = int(distances.argmin())
    return best if np.isfinite(distances[best]) and distances[best] <= limit_mm / 1000 else -1


def crop_descriptor(pixels, box, region):
    rgb = cv2.resize(pixels, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat, value = hsv[..., 1], hsv[..., 2]
    # Centre-weighted color, spatial RGB and gradient moments preserve small shapes.
    center = rgb[5:19, 5:19].reshape(-1, 3)
    grid = rgb.reshape(4, 6, 4, 6, 3).mean(axis=(1, 3)).flatten()
    hue = np.histogram(hsv[..., 0], bins=12, range=(0, 360), weights=sat)[0] / sat.size
    quantiles = np.quantile(center, (0.2, 0.5, 0.8), axis=0).ravel()
    edges = np.hypot(cv2.Sobel(value, cv2.CV_32F, 1, 0), cv2.Sobel(value, cv2.CV_32F, 0, 1))
    edge_grid = edges.reshape(4, 6, 4, 6).mean(axis=(1, 3)).flatten()
    x, y, w, h = box
    geometry = (w / 40, h / 40, np.log(w / h), x, y)
    tray = [float(region.get("visual_outline") == outline)
            for outline in ("round", "square", "rectangle")]
    tray.extend(float(region.get("visual_depth") == depth) for depth in ("deep", "shallow"))
    return torch.from_numpy(np.concatenate((center.mean(0), center.std(0), quantiles, grid,
                                            hue, edge_grid, geometry, tray)).astype(np.float32))


class RegionFeatures:
    def __init__(self, data, device, snapshot):
        self.encoder = FrozenFeatures(data, device, snapshot)
        self.data = data
        self.rectangles = {}
        self.scenes = {}
        self.commands = {}

    @torch.no_grad()
    def content_rectangle(self, width, height):
        key = width, height
        if key not in self.rectangles:
            source = torch.ones(1, 3, height, width, device=self.encoder.runner.device)
            camera_key = "observation.images." + self.encoder.runner.camera_map["workspace"]
            image = self.encoder.policy.prepare_images({camera_key: source})[0][0][0, 0]
            y, x = (image > 0).nonzero(as_tuple=True)
            canvas_height, canvas_width = image.shape
            self.rectangles[key] = (
                int(x.min()) / canvas_width, int(y.min()) / canvas_height,
                (int(x.max()) - int(x.min()) + 1) / canvas_width,
                (int(y.max()) - int(y.min()) + 1) / canvas_height,
            )
        return self.rectangles[key]

    def scene(self, row):
        path = row["initial_rgb"]["workspace"]
        regions = [row[f"{role}_regions"] for role in POSES]
        key = path, tuple(tuple((tuple(r["box_xywh_px"]), tuple(r["xy_m"]),
                                 r.get("visual_outline"), r.get("visual_depth")) for r in rs)
                          for rs in regions)
        if key in self.scenes:
            return self.scenes[key]
        with Image.open(self.data / path) as source:
            pixels = np.array(source.convert("RGB"))
        height, width = pixels.shape[:2]
        grid = self.encoder.image("workspace", path).float()
        side = math.isqrt(grid.shape[0])
        if side ** 2 != grid.shape[0]:
            raise ValueError(f"Expected square SmolVLM patch grid, got {grid.shape[0]} tokens")
        spatial = grid.T.reshape(1, -1, side, side)
        left, top, content_w, content_h = self.content_rectangle(width, height)
        role_features = []
        for candidates in regions:
            features = []
            for region in candidates:
                x, y, w, h = map(float, region["box_xywh_px"])
                min_x, min_y = max(0, math.floor(x)), max(0, math.floor(y))
                max_x = min(width, math.ceil(x + w))
                max_y = min(height, math.ceil(y + h))
                if min_x >= max_x or min_y >= max_y:
                    raise ValueError(f"Empty region {region['box_xywh_px']} in {path}")
                xx = left + content_w * (x + torch.linspace(0.2, 0.8, 3) * w) / width
                yy = top + content_h * (y + torch.linspace(0.2, 0.8, 3) * h) / height
                gy, gx = torch.meshgrid(yy, xx, indexing="ij")
                sample = torch.stack((gx, gy), dim=-1).unsqueeze(0) * 2 - 1
                visual = F.grid_sample(spatial, sample, align_corners=False,
                                       padding_mode="border").mean((0, 2, 3))
                xy = torch.tensor(region["xy_m"], dtype=torch.float32)
                local = crop_descriptor(pixels[min_y:max_y, min_x:max_x], (xy[0], xy[1], w, h), region)
                features.append((visual, local, xy))
            role_features.append(features)
        self.scenes[key] = role_features
        return role_features

    def command(self, task):
        if task not in self.commands:
            self.commands[task] = (
                self.encoder.language(task).float(), lexical_features(task),
                attribute_features(task, 0), attribute_features(task, 1),
            )
        return self.commands[task]


def pack(examples, device):
    scenes, commands = zip(*examples)
    roles = []
    for index in range(len(POSES)):
        rows = [scene[index] for scene in scenes]
        length = max(1, max(map(len, rows)))
        template = next(candidate for scene in scenes for role in scene for candidate in role)
        features = [torch.zeros((len(rows), length, tensor.numel())) for tensor in template]
        mask = torch.zeros((len(rows), length), dtype=torch.bool)
        for i, row in enumerate(rows):
            if row:
                mask[i, :len(row)] = True
                for dest, values in zip(features, zip(*row)):
                    dest[i, :len(row)] = torch.stack(values)
        roles.append(tuple(t.to(device) for t in (*features, mask)))
    return roles, tuple(torch.stack(tensors).to(device) for tensors in zip(*commands))


class RankPoseHead(nn.Module):
    def __init__(self, image_dim, local_dim, text_dim, variant):
        super().__init__()
        self.variant = variant
        width = 24
        self.vision = nn.Sequential(nn.LayerNorm(image_dim, elementwise_affine=False),
                                    nn.Linear(image_dim, width), nn.GELU(), nn.Dropout(0.15))
        self.language = nn.Sequential(nn.LayerNorm(text_dim, elementwise_affine=False),
                                       nn.Linear(text_dim, width), nn.GELU(), nn.Dropout(0.15))
        self.lexical = nn.Sequential(nn.Linear(WORD_FEATURES, width), nn.GELU(), nn.Dropout(0.15))
        self.region = nn.ModuleList(
            nn.Sequential(nn.Linear(width + local_dim * 2, 64), nn.LayerNorm(64), nn.GELU(),
                          nn.Dropout(0.10), nn.Linear(64, width), nn.GELU()) for _ in POSES
        )
        self.query = nn.ModuleList(nn.Linear(width * 2, width) for _ in POSES)
        self.ranking = nn.ModuleList(
            nn.Sequential(nn.Linear(width * 3, width), nn.GELU(), nn.Linear(width, 1))
            for _ in POSES
        )
        self.poses = nn.ModuleList(
            nn.Sequential(nn.Linear(width * 4, 48), nn.GELU(), nn.Linear(48, 6)) for _ in POSES
        )
        if variant == "attributes":
            self.attributes = nn.ModuleList(nn.Linear(width, len(groups))
                                            for groups in (PICK_ATTRIBUTES, PLACE_ATTRIBUTES))
            self.attribute_weights = nn.ParameterList(
                nn.Parameter(torch.ones(len(groups)))
                for groups in (PICK_ATTRIBUTES, PLACE_ATTRIBUTES)
            )

    def forward(self, roles, command):
        text, lexical, *cues = command
        language = torch.cat((self.language(text), self.lexical(lexical)), dim=-1)
        scores, poses, attributes = [], [], []
        summaries, candidate_features = [], []
        for i, (visual, local, xy, mask) in enumerate(roles):
            count = mask.sum(dim=1, keepdim=True).clamp_min(1)
            scene_local = (local * mask[..., None]).sum(1) / count
            visual = self.region[i](torch.cat((self.vision(visual), local,
                                               local - scene_local[:, None]), dim=-1))
            query = self.query[i](language)[:, None].expand_as(visual)
            joint = torch.cat((visual, query, visual * query), dim=-1)
            score = self.ranking[i](joint).squeeze(-1)
            if self.variant == "attributes":
                attr = self.attributes[i](visual)
                attributes.append(attr)
                weight = F.softplus(self.attribute_weights[i])
                score = score + 2 * (attr.sigmoid() * cues[i][:, None] * weight).sum(-1)
            score = score.masked_fill(~mask, -1e4)
            scores.append(score)
            candidate_features.append(joint)
            summaries.append((score.softmax(dim=1)[..., None] * visual * mask[..., None]).sum(1))
        for i, joint in enumerate(candidate_features):
            context = summaries[1 - i][:, None].expand(-1, joint.shape[1], -1)
            poses.append(self.poses[i](torch.cat((joint, context), dim=-1)))
        return scores, poses, attributes


def pose_labels(rows):
    return torch.tensor([[r[role][POSE_KEY] for role in POSES] for r in rows], dtype=torch.float32)


def labeled_indices(rows):
    result = []
    for row in rows:
        indices = []
        for i, role in enumerate(POSES):
            regions = row[f"{role}_regions"]
            explicit = row.get(f"{role}_index")
            if f"{role}_index" in row:
                index = int(explicit) if explicit is not None else -1
                if index < -1 or index >= len(regions):
                    raise ValueError(f"Invalid {role} proposal index {index} for seed {row['seed']}")
            else:
                index = match(regions, row[role][POSE_KEY][:2], MATCH_LIMIT_MM[i])
            indices.append(index)
        result.append(indices)
    return torch.tensor(result, dtype=torch.long).reshape(-1, len(POSES))


def residual_labels(rows, labels, indices):
    residuals = labels.clone()
    for i, row in enumerate(rows):
        for j, role in enumerate(POSES):
            if indices[i, j] >= 0:
                region = row[f"{role}_regions"][indices[i, j]]
                residuals[i, j, :2] -= torch.tensor(region["xy_m"])
    return residuals


@torch.no_grad()
def candidate_predictions(head, examples, normalizers):
    """Return every valid neural candidate as (logit, world TCP pose), in ROI order."""
    head.eval()
    device = next(head.parameters()).device
    output = []
    mean, scale = (x.to(device) for x in normalizers)
    for start in range(0, len(examples), 24):
        chunk = examples[start:start + 24]
        present = [i for i, (scene, _) in enumerate(chunk) if any(scene)]
        result = [[[] for _ in POSES] for _ in chunk]
        if present:
            roles, command = pack([chunk[i] for i in present], device)
            scores, poses, _ = head(roles, command)
            for k, i in enumerate(present):
                for role, (_, _, xy, mask) in enumerate(roles):
                    count = int(mask[k].sum())
                    prediction = poses[role][k, :count] * scale[role] + mean[role]
                    prediction[:, :2] += xy[k, :count]
                    result[i][role] = list(zip(scores[role][k, :count].tolist(), prediction.cpu()))
        output.extend(result)
    return output


def predict_batch(head, examples, normalizers, selected_indices=None):
    output = []
    for i, stages in enumerate(candidate_predictions(head, examples, normalizers)):
        chosen = []
        for j, candidates in enumerate(stages):
            if selected_indices is None:
                index = max(range(len(candidates)), key=lambda k: candidates[k][0], default=None)
            else:
                index = selected_indices[i][j]
            chosen.append((index, candidates[index][1]) if index is not None else (None, None))
        output.append(chosen)
    return output


def layout_split(train_rows):
    groups = layouts(train_rows)
    order = sorted(groups)
    if len(order) < 2:
        raise ValueError("At least two train layouts are required")
    random.Random(SEED).shuffle(order)
    val_seeds = set(order[:max(1, len(order) // 5)])
    fit = [i for layout, indices in groups.items() if layout not in val_seeds for i in indices]
    val = [i for layout, indices in groups.items() if layout in val_seeds for i in indices]
    return fit, val, sorted(val_seeds)


def dimensions(examples):
    visual, local, _ = next(candidate for scene, _ in examples for role in scene for candidate in role)
    text, *_ = examples[0][1]
    return {"image_dim": visual.numel(), "local_dim": local.numel(), "text_dim": text.numel()}


def assess_selection(prediction, labels, references):
    found = [[index if index is not None else -1 for index, _ in row] for row in prediction]
    selected = torch.tensor(found, dtype=torch.long).reshape(-1, len(POSES))
    available = references >= 0
    hit = (selected == references) & available
    errors = torch.full(references.shape, torch.inf)
    for i, row in enumerate(prediction):
        for j, (_, pose) in enumerate(row):
            if pose is not None:
                errors[i, j] = (pose[:2] - labels[i, j, :2]).norm() * 1000
    return hit, errors


def train_head(variant, examples, rows, fit, val, device, epochs):
    torch.manual_seed(SEED)
    randomizer = random.Random(SEED)
    head = RankPoseHead(**dimensions(examples), variant=variant).to(device)
    labels = pose_labels(rows)
    indices = labeled_indices(rows)
    residuals = residual_labels(rows, labels, indices)
    fitting = [residuals[fit, i][indices[fit, i] >= 0] for i in range(len(POSES))]
    if any(not len(values) for values in fitting):
        raise ValueError("No proposal supervision was available in the fit layouts")
    mean = torch.stack([values.mean(0) for values in fitting])
    scale = torch.stack([values.std(0, unbiased=False) for values in fitting]).clamp_min(
        torch.tensor(POSE_FLOOR))
    normalized = ((residuals - mean) / scale).to(device)
    attributes = {}
    if variant == "attributes":
        for i, (role, key) in enumerate(zip(POSES, ROLE_KEYS)):
            for row_index in fit:
                row = rows[row_index]
                for j, region in enumerate(row[f"{role}_regions"]):
                    desc = region.get("audit_attributes", {})
                    if desc:
                        description = " ".join(desc.values())
                    elif indices[row_index, i] == j:
                        description = row.get("audit_only", {}).get(key, "")
                    else:
                        continue
                    target = attribute_features(description, i, audit=True)
                    if target.any():
                        attributes[(i, row_index, j)] = target
    targets = indices.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.02)
    weights = torch.tensor((1.5, 1.5, 1.0, 0.45, 0.45, 0.45), device=device)
    val_examples = [examples[i] for i in val]
    fitted = [i for i in fit if any(examples[i][0]) and (indices[i] >= 0).any()]
    best, best_state = (-1, -1, -math.inf), None
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        head.train()
        randomizer.shuffle(fitted)
        for start in range(0, len(fitted), 16):
            batch = fitted[start:start + 16]
            roles, command = pack([examples[i] for i in batch], device)
            scores, poses, predicted_attributes = head(roles, command)
            losses = []
            for i in range(len(POSES)):
                target = targets[batch, i]
                valid = target >= 0
                if not valid.any():
                    continue
                losses.append(F.cross_entropy(scores[i][valid], target[valid]))
                chosen = poses[i][valid, target[valid]]
                pose_loss = F.smooth_l1_loss(chosen, normalized[batch, i][valid],
                                            reduction="none", beta=0.6)
                losses.append(0.5 * (pose_loss * weights).mean())
                if predicted_attributes:
                    auxiliary = [(k, j, attributes[(i, row_index, j)])
                                 for k, row_index in enumerate(batch)
                                 for j in range(len(examples[row_index][0][i]))
                                 if (i, row_index, j) in attributes]
                    if auxiliary:
                        k, j, targets_by_region = zip(*auxiliary)
                        visual = predicted_attributes[i][list(k), list(j)]
                        attr_target = torch.stack(targets_by_region).to(device)
                        losses.append(0.65 * F.binary_cross_entropy_with_logits(
                            visual, attr_target))
            loss = torch.stack(losses).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 3.0)
            optimizer.step()
        predicted = predict_batch(head, val_examples, (mean, scale))
        hit, errors = assess_selection(predicted, labels[val], indices[val])
        score = (int(hit.all(dim=1).sum()), int(hit.sum()), -float(errors.clamp_max(250).mean()))
        if score > best:
            best, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        if epoch == 1 or epoch % 8 == 0 or epoch == epochs:
            print(f"REGION_HEAD {variant} epoch={epoch}/{epochs} best={best_epoch} "
                  f"val_joint={best[0]}/{len(val)}", flush=True)
        if epoch - best_epoch >= 20:
            break
    head.load_state_dict(best_state)
    return head, (mean, scale), {
        "epochs_done": epoch, "selected_epoch": best_epoch, "validation_rows": len(val),
        "validation_joint_hits": best[0], "validation_role_hits": best[1],
        "validation_mean_clipped_xy_mm": -best[2],
        "trainable_parameters": sum(p.numel() for p in head.parameters()),
    }


def summarize(rows, predictions, references=None, by_language=True):
    if not rows:
        return {"rows": 0}
    labels = pose_labels(rows)
    if references is None:
        references = labeled_indices(rows)
    hit, error = assess_selection(predictions, labels, references)
    result = {
        "rows": len(rows),
        "joint_selected": int(hit.all(dim=1).sum()),
        "joint_proposals_available": int((references >= 0).all(dim=1).sum()),
    }
    for j, role in enumerate(POSES):
        proposed = [i for i, pred in enumerate(predictions) if pred[j][1] is not None]
        pose_metric = {}
        if proposed:
            predicted_pose = torch.stack([predictions[i][j][1] for i in proposed])
            pose_metric = metrics(predicted_pose[:, None].expand(-1, 2, -1),
                                  labels[proposed, j:j + 1].expand(-1, 2, -1))[role]
        result[role] = {
            **pose_metric, "predictions": len(proposed),
            "missing_target_proposal": int((references[:, j] < 0).sum()),
            "selected_correctly": int(hit[:, j].sum()),
            "within_10_mm": int((error[:, j] <= 10).sum()),
            "within_25_mm": int((error[:, j] <= 25).sum()),
            "correct_and_within_25_mm": int((hit[:, j] & (error[:, j] <= 25)).sum()),
        }
    if by_language:
        by_lang = defaultdict(list)
        for i, row in enumerate(rows):
            by_lang[row.get("language", "unknown")].append(i)
        result["by_language"] = {
            language: summarize([rows[i] for i in indices], [predictions[i] for i in indices],
                                references[indices], by_language=False)
            for language, indices in sorted(by_lang.items())
        }
    return result


def reference_on_image(source, truth, role, match_limit):
    proposals = source[f"{role}_regions"]
    if role == "pick":
        return match(proposals, truth[role][POSE_KEY][:2], match_limit)
    original_index = truth.get("place_index")
    if original_index is not None and original_index >= 0:
        center = truth["place_regions"][original_index]["xy_m"]
        return match(proposals, center, match_limit)
    return match(proposals, truth[role][POSE_KEY][:2], match_limit)


def paired(rows, features, head, normalizers):
    examples, truths, references, groups = [], [], [], []
    for layout, indices in sorted(layouts(rows).items()):
        first = rows[indices[0]]
        first_xy = first["pick"][POSE_KEY][:2]
        candidates = [
            i for i in indices[1:]
            if first["task"] != rows[i]["task"]
            and np.linalg.norm(np.subtract(first_xy, rows[i]["pick"][POSE_KEY][:2])) > 0.04
            and first.get("audit_only", {}).get("layout_positions_m_and_yaw_rad")
            == rows[i].get("audit_only", {}).get("layout_positions_m_and_yaw_rad")
        ]
        if not candidates:
            continue
        other = rows[candidates[0]]
        group_start = len(examples)
        groups.append((layout, first["seed"], group_start))
        scene = features.scene(first)
        for truth in (first, other):
            examples.append((scene, features.command(truth["task"])))
            truths.append(truth)
            references.append([reference_on_image(first, truth, role, MATCH_LIMIT_MM[j])
                               for j, role in enumerate(POSES)])
    predicted = predict_batch(head, examples, normalizers)
    refs = torch.tensor(references, dtype=torch.long).reshape(-1, len(POSES))
    if truths:
        hit, error = assess_selection(predicted, pose_labels(truths), refs)
    pair_results = []
    for layout, seed, start in groups:
        members = []
        for i in range(start, start + 2):
            members.append({
                "seed": truths[i]["seed"], "language": truths[i].get("language"),
                "reference_indices": refs[i].tolist(),
                "predicted_indices": [p[0] for p in predicted[i]],
                "xy_error_mm": [float(e) if e.isfinite() else None for e in error[i]],
            })
        sl = slice(start, start + 2)
        pair_results.append({
            "layout_seed": layout, "rgb_seed": seed, "commands": members,
            "both_pick_proposals_available": bool((refs[sl, 0] >= 0).all()),
            "both_pick_and_tray_proposals_available": bool((refs[sl] >= 0).all()),
            "both_pick_correct": bool(hit[sl, 0].all()),
            "both_pick_correct_and_within_25_mm": bool((hit[sl, 0] & (error[sl, 0] <= 25)).all()),
            "both_pick_and_tray_correct": bool(hit[sl].all()),
            "distinct_tray_targets": bool((refs[sl, 1] >= 0).all()
                                          and refs[start, 1] != refs[start + 1, 1]),
        })
    result = {
        "pairs": len(pair_results),
        "rule": "First image and proposals in each held-out layout, with two distinct pick commands.",
        "members": pair_results,
    }
    fields = ("both_pick_proposals_available", "both_pick_and_tray_proposals_available",
              "both_pick_correct", "both_pick_correct_and_within_25_mm",
              "both_pick_and_tray_correct", "distinct_tray_targets")
    result.update({key: sum(pair[key] for pair in pair_results) for key in fields})
    result["both_pick_and_tray_correct_on_distinct_tray_pairs"] = sum(
        pair["both_pick_and_tray_correct"] for pair in pair_results if pair["distinct_tray_targets"])
    result["command_metrics"] = summarize(truths, predicted, refs)
    return result


def write_predictions(path, rows, predictions):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row, values in zip(rows, predictions):
            predicted = {name: pose.tolist() if pose is not None else None
                         for name, (_, pose) in zip(POSES, values)}
            indices = {f"{name}_index": index for name, (index, _) in zip(POSES, values)}
            stream.write(json.dumps({"seed": row["seed"], **predicted, **indices}, allow_nan=False) + "\n")
    temporary.replace(path)


def extract(features, rows, name):
    examples = []
    for i, row in enumerate(rows, 1):
        examples.append((features.scene(row), features.command(row["task"])))
        if i == 1 or i % 20 == 0 or i == len(rows):
            print(f"REGION_FEATURES {name} {i}/{len(rows)}", flush=True)
    return examples


def save_checkpoint(path, head, normalizers, dims):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "version": 1, "backbone": CHECKPOINT.as_posix(), "dimensions": dims,
        "variant": head.variant, "normalizers": normalizers,
        "head": {key: value.detach().cpu() for key, value in head.state_dict().items()},
    }, temporary)
    temporary.replace(path)


def train(args):
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "region-policy-report.json"
    source = args.regions / "training-regions.jsonl"
    rows = list(jsonl(source))
    train_rows = [row for row in rows if row["split"] == "train"]
    holdout = [row for row in rows if row["split"] == "validation"]
    if not train_rows or not holdout or layouts(train_rows).keys() & layouts(holdout).keys():
        raise ValueError("Expected disjoint training and held-out layouts")
    live_path = args.regions / "live-regions.jsonl"
    live_rows = list(jsonl(live_path)) if live_path.is_file() else []
    if args.smoke:
        train_rows, holdout = ([row for row in split if row["layout_seed"] in list(layouts(split))[:3]]
                               for split in (train_rows, holdout))
        live_rows = live_rows[:3]
    if not args.smoke and not live_rows:
        print(f"No live rows at {live_path}", flush=True)
    fit, val, val_seeds = layout_split(train_rows)
    head_device = args.head_device or args.device
    with source.open("rb") as stream:
        manifest_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "phase": "training", "completed": False, "smoke": args.smoke,
        "backbone": CHECKPOINT.as_posix(), "device": args.device, "head_device": head_device,
        "training_manifest_sha256": manifest_sha256,
        "fit_rows": len(fit), "validation_rows": len(val), "train_rows": len(train_rows),
        "holdout_rows": len(holdout), "live_rows": len(live_rows),
        "train_layouts": len(layouts(train_rows)), "holdout_layouts": len(layouts(holdout)),
        "validation_layout_seeds": val_seeds, "variants": {},
    }
    write_json(path, report)
    if torch.device(args.device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)
    with TemporaryDirectory(prefix="vrs-region-config-") as snapshot:
        features = RegionFeatures(args.data, args.device, Path(snapshot))
        train_examples = extract(features, train_rows, "train")
        trained = {}
        for variant in VARIANTS:
            head, normalizers, validation = train_head(variant, train_examples, train_rows, fit, val,
                                                       head_device, min(args.epochs, 3) if args.smoke else args.epochs)
            trained[variant] = head, normalizers
            report["variants"][variant] = {"internal_validation": validation}
            write_json(path, report)
        selected = max(VARIANTS, key=lambda variant: (
            report["variants"][variant]["internal_validation"]["validation_joint_hits"],
            report["variants"][variant]["internal_validation"]["validation_role_hits"],
            -report["variants"][variant]["internal_validation"]["validation_mean_clipped_xy_mm"],
        ))
        report["selected_variant"] = selected
        report["phase"] = "scoring"
        write_json(path, report)
        head, normalizers = trained[selected]
        checkpoint = args.out / "region-policy.pt"
        save_checkpoint(checkpoint, head, normalizers, dimensions(train_examples))
        holdout_examples = extract(features, holdout, "holdout")
        live_examples = extract(features, live_rows, "live")
        for variant, (head, normalizers) in trained.items():
            validation = report["variants"][variant]
            validation["holdout"] = summarize(holdout, predict_batch(head, holdout_examples, normalizers))
            validation["paired_holdout"] = paired(holdout, features, head, normalizers)
            if live_rows:
                predictions = predict_batch(head, live_examples, normalizers)
                validation["live"] = summarize(live_rows, predictions)
                if variant == selected:
                    write_predictions(args.out / "live-predictions.jsonl", live_rows, predictions)
            write_json(path, report)
    with checkpoint.open("rb") as stream:
        report["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    if torch.device(args.device).type == "cuda":
        report["cuda_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(args.device) / 2**20, 1)
    report["elapsed_s"] = round(time.monotonic() - start, 1)
    report["phase"] = "complete"
    report["completed"] = True
    write_json(path, report)
    print(f"REGION_POLICY_COMPLETE {selected} {path}", flush=True)


def predict(args):
    if args.manifest.resolve() == args.out.resolve():
        raise ValueError("Manifest and output paths must differ")
    checkpoint = torch.load(args.model, weights_only=True, map_location="cpu")
    if checkpoint["version"] != 1 or checkpoint["backbone"] != CHECKPOINT.as_posix():
        raise ValueError("Unsupported region checkpoint")
    head = RankPoseHead(**checkpoint["dimensions"], variant=checkpoint["variant"]).to(args.device)
    head.load_state_dict(checkpoint["head"])
    rows = list(jsonl(args.manifest))
    with TemporaryDirectory(prefix="vrs-region-config-") as snapshot:
        features = RegionFeatures(args.data, args.device, Path(snapshot))
        predictions = predict_batch(head, extract(features, rows, "predict"), checkpoint["normalizers"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_predictions(args.out, rows, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, action in (("train", train), ("predict", predict)):
        sub = commands.add_parser(command)
        sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--device", default="cuda", help="Frozen backbone device")
        sub.set_defaults(action=action)
        if command == "train":
            sub.add_argument("--regions", type=Path, required=True)
            sub.add_argument("--epochs", type=int, default=64)
            sub.add_argument("--head-device")
            sub.add_argument("--smoke", action="store_true", help="Use three layouts per split")
        else:
            sub.add_argument("--model", type=Path, required=True)
            sub.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train" and args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    args.action(args)


if __name__ == "__main__":
    main()
