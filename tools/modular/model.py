"""Train and serve a small RGB-and-language SmolVLM keypose head offline."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

NEXT = Path("DAMH-Bridge/vla-sim-next")
CHECKPOINT = Path("DAMH-Bridge/models/smolvla_delta_eef_mix498_010000/pretrained_model")
SOURCE = Path("DAMH-Bridge/incoming/vrs-fixed-rate-scoped.0Z2B7gfe/source/tools/twin")
CAMERAS = ("workspace", "wrist")
POSES = ("pick", "place")
POSE_KEY = "tcp_world_xyz_m_rotvec_rad"
VARIANTS = ("spatial", "pooled", "calibrated")
SEED = 4408
WORKSPACE_JPEG = (320, 240)
HEATMAP_SIGMA_CELLS = 0.7
HEATMAP_WEIGHT = 0.5
PICK_LIMIT_MM = 25
MIN_PAIRED_LAYOUTS = 10
MIN_PAIR_PASS_RATE = 0.5
PLACE_LIMIT_MM = 25


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_json(path, report):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


class FrozenFeatures:
    def __init__(self, data, device, snapshot):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        sys.dont_write_bytecode = True
        sys.path[:0] = [str(data / NEXT), str(data / SOURCE)]
        import policy_bridge
        from probe import load_runner

        self.data = data
        self.runner = load_runner(SimpleNamespace(pb=policy_bridge), data / CHECKPOINT,
                                  snapshot, device, 8)
        self.policy = self.runner.policy.requires_grad_(False)
        self.vlm = self.policy.model.vlm_with_expert
        self.images = {}
        self.tasks = {}

    @torch.no_grad()
    def image(self, camera, path):
        path = self.data / path
        key = (camera, path)
        if key not in self.images:
            with Image.open(path) as image:
                if camera == "workspace" and 3 * image.width != 4 * image.height:
                    raise ValueError(f"Workspace RGB must preserve the calibrated 4:3 view: {path}")
                pixels = torch.from_numpy(np.array(image.convert("RGB")))
            pixels = pixels.permute(2, 0, 1).unsqueeze(0)
            pixels = pixels.to(self.runner.device, dtype=torch.float32).div_(255.0)
            camera_key = "observation.images." + self.runner.camera_map[camera]
            images, _ = self.policy.prepare_images({camera_key: pixels})
            self.images[key] = self.vlm.embed_image(images[0])[0].to("cpu", torch.float16)
        return self.images[key]

    @torch.no_grad()
    def language(self, task):
        if task not in self.tasks:
            inputs = self.vlm.processor.tokenizer(
                task.strip() + "\n", return_tensors="pt", truncation=True,
                max_length=self.policy.config.tokenizer_max_length,
            ).to(self.runner.device)
            ids = inputs["input_ids"]
            mask = inputs["attention_mask"]
            hidden = self.vlm.get_vlm_model().text_model(
                input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True,
            ).last_hidden_state
            tokens = self.vlm.embed_language_tokens(ids)
            # The lexical and contextual means preserve complementary parts of short commands.
            means = [(features[0] * mask[0, :, None]).sum(0) / mask.sum()
                     for features in (tokens, hidden)]
            means = [F.layer_norm(mean, mean.shape) for mean in means]
            self.tasks[task] = torch.cat(means).to("cpu", torch.float16)
        return self.tasks[task]

    def example(self, images, task):
        return (
            torch.stack([self.image(camera, images[camera]) for camera in CAMERAS]),
            self.language(task),
        )


class PoseHead(nn.Module):
    def __init__(self, variant, image_dim, text_dim, token_count):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown pose head {variant!r}")
        self.variant = variant
        width = 48
        self.width = width
        self.vision = nn.Sequential(nn.LayerNorm(image_dim, elementwise_affine=False),
                                    nn.Linear(image_dim, width), nn.GELU())
        self.language = nn.Sequential(nn.LayerNorm(text_dim, elementwise_affine=False),
                                      nn.Linear(text_dim, width), nn.GELU())
        value_width = width
        if variant != "pooled":
            side = math.isqrt(token_count)
            if side * side != token_count:
                raise ValueError(f"Expected a square projected patch grid, got {token_count} tokens")
            y, x = torch.meshgrid(torch.linspace(-1, 1, side), torch.linspace(-1, 1, side),
                                  indexing="ij")
            self.register_buffer("grid_xy", torch.stack((x.flatten(), y.flatten()), dim=-1))
            self.query = nn.Linear(width, len(POSES) * len(CAMERAS) * width)
            value_width += 2
        if variant == "calibrated":
            self.register_buffer("camera_origin", torch.zeros(3))
            self.register_buffer("workspace_slopes", torch.zeros(token_count, 2))
            self.register_buffer("workspace_valid", torch.ones(token_count, dtype=torch.bool))
        self.outputs = nn.ModuleList(
            nn.Sequential(nn.Linear(width + len(CAMERAS) * value_width, 64), nn.GELU(),
                          nn.Dropout(0.1), nn.Linear(64, 4 if variant == "calibrated" else 6))
            for _ in POSES
        )

    def forward(self, images, text):
        language = self.language(text)
        workspace_logits = None
        if self.variant != "pooled":
            visual = self.vision(images)
            query = self.query(language).reshape(-1, len(POSES), len(CAMERAS), self.width)
            logits = torch.einsum("bpch,bcnh->bpcn", query, visual) / math.sqrt(self.width)
            if self.variant == "calibrated":
                workspace_logits = logits[:, :, 0].masked_fill(~self.workspace_valid, -1e4)
                logits = torch.stack((workspace_logits, logits[:, :, 1]), dim=2)
            attention = logits.softmax(dim=-1)
            pooled = torch.einsum("bpcn,bcnh->bpch", attention, visual)
            xy = attention @ self.grid_xy
            visual_by_pose = torch.cat((pooled, xy), dim=-1).flatten(2)
        else:
            pooled = self.vision(images.mean(dim=2)).flatten(1)
            visual_by_pose = pooled[:, None, :].expand(-1, len(POSES), -1)
        prediction = torch.stack([
            layer(torch.cat((language, visual_by_pose[:, index]), dim=-1))
            for index, layer in enumerate(self.outputs)
        ], dim=1)
        return prediction, workspace_logits

    def normalized_pose(self, prediction, logits, mean, scale):
        if self.variant != "calibrated":
            return prediction
        z = prediction[..., :1] * scale[:, 2:3] + mean[:, 2:3]
        slope = logits.softmax(dim=-1) @ self.workspace_slopes
        xy = self.camera_origin[:2] + slope * (z - self.camera_origin[2])
        xy = (xy - mean[:, :2]) / scale[:, :2]
        return torch.cat((xy, prediction), dim=-1)


@torch.no_grad()
def workspace_supervision(encoder, token_count, labels):
    from twin_geometry import CameraModel, load_camera_spec

    camera = CameraModel.from_spec(load_camera_spec())
    width, height = WORKSPACE_JPEG
    image = torch.ones((1, 3, height, width), device=encoder.runner.device)
    key = "observation.images." + encoder.runner.camera_map["workspace"]
    image = encoder.policy.prepare_images({key: image})[0][0][0, 0]
    y, x = (image > 0).nonzero(as_tuple=True)
    left, top = int(x.min()), int(y.min())
    content_width, content_height = int(x.max()) - left + 1, int(y.max()) - top + 1
    if camera.width * content_height != camera.height * content_width:
        raise ValueError("Workspace preprocessing changed the calibrated image aspect ratio")
    origin = np.array([left, top], dtype=float)
    scales = np.array([content_width / camera.width, content_height / camera.height])
    side = math.isqrt(token_count)
    canvas_height, canvas_width = image.shape
    if side ** 2 != token_count or canvas_height != canvas_width:
        raise ValueError("Calibration requires a square projected workspace grid")
    patch_size = canvas_width / side
    yy, xx = np.mgrid[:side, :side]
    centers = (np.column_stack((xx.ravel(), yy.ravel())) + 0.5) * patch_size
    pixels = (centers - origin) / scales - 0.5
    valid = np.all((pixels >= -0.5) & (pixels < [camera.width - 0.5, camera.height - 0.5]),
                   axis=1)
    slopes = np.zeros((token_count, 2))
    for index in np.flatnonzero(valid):
        _, direction = camera.ray(*pixels[index])
        if direction[2] >= -1e-6:
            valid[index] = False
        else:
            slopes[index] = direction[:2] / direction[2]

    def project(point):
        pixel = camera.project(point[:3])
        if pixel is None:
            raise ValueError("A training TCP pose lies behind the calibrated workspace camera")
        return (np.asarray(pixel) + 0.5) * scales + origin

    projected = np.asarray([[project(point) for point in row] for row in labels.numpy()])
    squared_cells = ((projected[:, :, None] - centers) ** 2).sum(axis=-1) / patch_size ** 2
    heat = torch.from_numpy(-0.5 * squared_cells / HEATMAP_SIGMA_CELLS ** 2).float()
    valid = torch.from_numpy(valid)
    heat = heat.masked_fill(~valid, -torch.inf).softmax(dim=-1)
    buffers = {
        "camera_origin": torch.tensor(camera.t, dtype=torch.float32),
        "workspace_slopes": torch.tensor(slopes, dtype=torch.float32),
        "workspace_valid": valid,
    }
    report = {
        "camera_size_px": [camera.width, camera.height],
        "encoder_canvas_px": [canvas_width, canvas_height],
        "encoder_content_px": [content_width, content_height],
        "encoder_padding_left_top_px": [left, top],
        "patch_grid_side": side, "valid_workspace_patches": int(valid.sum()),
        "heatmap_sigma_cells": HEATMAP_SIGMA_CELLS, "heatmap_loss_weight": HEATMAP_WEIGHT,
        "workspace_pose_decoder": "Expected world XY ray slope at predicted world Z.",
    }
    return (buffers, heat), report


def stack_features(examples):
    images, text = zip(*examples)
    return torch.stack(images), torch.stack(text)


def feature_batch(features, at, device):
    return tuple(tensor[at].to(device=device, dtype=torch.float32) for tensor in features)


def poses(rows):
    return torch.tensor([[row[name][POSE_KEY] for name in POSES] for row in rows],
                        dtype=torch.float32)


@torch.no_grad()
def predict_raw(head, features, mean, scale):
    head.eval()
    device = next(head.parameters()).device
    mean_dev, scale_dev = mean.to(device), scale.to(device)
    chunks = []
    for start in range(0, features[0].shape[0], 16):
        raw, logits = head(*feature_batch(features, slice(start, start + 16), device))
        chunks.append(head.normalized_pose(raw, logits, mean_dev, scale_dev).cpu())
    return torch.cat(chunks) * scale + mean


def train_head(variant, dims, features, labels, fit, val, epochs, device, progress,
               workspace=None):
    torch.manual_seed(SEED)
    head = PoseHead(variant, **dims).to(device)
    if variant == "calibrated":
        buffers, heat = workspace
        for name, value in buffers.items():
            head.get_buffer(name).copy_(value)
        heat = heat.to(device)
    fit_labels = labels[fit]
    mean = fit_labels.mean(dim=0)
    scale = fit_labels.std(dim=0, unbiased=False).clamp_min(
        torch.tensor([0.015, 0.015, 0.005, 0.1, 0.1, 0.1])
    )
    targets = ((labels - mean) / scale).to(device)
    mean_dev, scale_dev = mean.to(device), scale.to(device)
    weights = torch.tensor([3.0, 3.0, 1.0, 0.3, 0.3, 0.3], device=device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    rng = torch.Generator().manual_seed(SEED)
    val_features = tuple(tensor[val] for tensor in features) if val else None
    best_epoch = 0
    best_score = float("inf")
    best_state = None
    best_xy = None
    for epoch in range(1, epochs + 1):
        head.train()
        permutation = torch.randperm(len(fit), generator=rng).tolist()
        for start in range(0, len(fit), 12):
            batch = [fit[i] for i in permutation[start:start + 12]]
            raw, logits = head(*feature_batch(features, batch, device))
            prediction = head.normalized_pose(raw, logits, mean_dev, scale_dev)
            loss = (F.smooth_l1_loss(prediction, targets[batch], reduction="none",
                                     beta=0.5) * weights).mean()
            if logits is not None:
                heat_loss = -(heat[batch] * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
                loss = loss + HEATMAP_WEIGHT * heat_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            optimizer.step()

        if epoch == 1 or epoch == epochs or epoch % 8 == 0:
            print(f"POSE_HEAD {variant} epoch={epoch}/{epochs} loss={loss.item():.5f}",
                  flush=True)
        if not val:
            continue
        delta = predict_raw(head, val_features, mean, scale) - labels[val]
        xy = (delta[..., :2].norm(dim=-1).mean(dim=0) * 1000).tolist()
        score = sum(xy)
        if score < best_score:
            best_score, best_epoch, best_xy = score, epoch, xy
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            progress(variant, {"epochs_done": epoch, "best_epoch": best_epoch,
                               "mean_xy_mm": dict(zip(POSES, best_xy))})
        if epoch - best_epoch >= 16:
            break

    if val:
        if best_state is None:
            raise RuntimeError(f"{variant} validation never produced a finite score")
        head.load_state_dict(best_state)
    result = {
        "epochs_done": epoch,
        "best_epoch": best_epoch or epoch,
        "parameter_count": sum(value.numel() for value in head.parameters()),
    }
    if best_xy is not None:
        result["mean_xy_mm"] = dict(zip(POSES, best_xy))
        result["xy_sum_mm"] = best_score
    return head, mean, scale, result


def save_checkpoint(path, head, mean, scale, dims):
    temp = path.with_suffix(".tmp")
    torch.save({
        "version": 1, "backbone": CHECKPOINT.as_posix(), "variant": head.variant,
        "dims": dims, "mean": mean, "scale": scale,
        "head": {name: value.detach().cpu() for name, value in head.state_dict().items()},
    }, temp)
    temp.replace(path)


def metrics(predictions, labels):
    delta = predictions - labels
    xy_mm = delta[..., :2].norm(dim=-1) * 1000
    z_mm = delta[..., 2].abs() * 1000

    def quaternion(rotvec):
        angles = rotvec.norm(dim=-1, keepdim=True)
        imag = rotvec * (0.5 * torch.sinc(angles / (2 * math.pi)))
        return torch.cat(((angles / 2).cos(), imag), dim=-1)

    dot = (quaternion(predictions[..., 3:]) * quaternion(labels[..., 3:])).sum(dim=-1)
    rotation_deg = torch.rad2deg(2 * dot.abs().clamp_max(1).acos())
    return {
        name: {
            "mean_xy_mm": float(xy_mm[:, index].mean()),
            "median_xy_mm": float(xy_mm[:, index].quantile(0.5)),
            "p90_xy_mm": float(xy_mm[:, index].quantile(0.9)),
            "within_25_mm": int((xy_mm[:, index] <= 25).sum()),
            "median_abs_z_mm": float(z_mm[:, index].quantile(0.5)),
            "median_rotation_deg": float(rotation_deg[:, index].quantile(0.5)),
        }
        for index, name in enumerate(POSES)
    }


def layouts(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["layout_seed"]].append(i)
    return groups


def nearest_scores(row, xy):
    audit = row["audit_only"]
    candidates = audit["layout_positions_m_and_yaw_rad"]
    names = [entry[0] for entry in candidates]
    distances = (torch.tensor([entry[1:3] for entry in candidates]) - xy).norm(dim=-1)
    return names[int(distances.argmin())], audit["target"]


def paired_metrics(holdout, features, predictions, labels, encoder, head, mean, scale):
    pairs = []
    for layout, indices in sorted(layouts(holdout).items()):
        first = indices[0]
        a = holdout[first]
        for second in indices[1:]:
            b = holdout[second]
            if (a["audit_only"]["target"] != b["audit_only"]["target"]
                    and a["task"] != b["task"]
                    and a["audit_only"]["layout_positions_m_and_yaw_rad"]
                    == b["audit_only"]["layout_positions_m_and_yaw_rad"]):
                pairs.append((layout, first, second))
                break
    if not pairs:
        return []
    swapped = (
        torch.stack([features[0][first] for _, first, _ in pairs]),
        torch.stack([encoder.language(holdout[second]["task"]) for _, _, second in pairs]),
    )
    swap_predictions = predict_raw(head, swapped, mean, scale)
    results = []
    for (layout, first, second), switched in zip(pairs, swap_predictions):
        members = []
        for index, prediction in ((first, predictions[first]), (second, switched)):
            nearest, target = nearest_scores(holdout[index], prediction[0, :2])
            error_mm = float((prediction[0, :2] - labels[index, 0, :2]).norm() * 1000)
            members.append({
                "seed": holdout[index]["seed"], "task": holdout[index]["task"],
                "nearest_object": nearest, "target": target, "pick_xy_error_mm": error_mm,
                "pass": nearest == target and error_mm <= PICK_LIMIT_MM,
            })
        results.append({
            "layout_seed": layout, "rgb_seed": holdout[first]["seed"], "members": members,
            "pick_change_mm": float((predictions[first, 0, :2] - switched[0, :2]).norm() * 1000),
            "pass": all(member["pass"] for member in members),
        })
    return results


def train(args):
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / "model-report.json"
    model_path = args.out / "model.pt"
    report = {
        "completed": False, "native_gate": False, "smoke": args.smoke,
        "phase": "loading", "backbone": CHECKPOINT.as_posix(), "variants": {},
    }

    def persist():
        report["elapsed_s"] = round(time.monotonic() - started, 1)
        write_json(report_path, report)

    persist()
    rows = list(jsonl(args.data / NEXT / "KIT-KEYPOSES.jsonl"))
    train_rows = [r for r in rows if r["split"] == "train"]
    holdout = [r for r in rows if r["split"] == "validation"]
    if not train_rows or not holdout or layouts(train_rows).keys() & layouts(holdout).keys():
        raise RuntimeError("Training and holdout must both exist and use disjoint layout seeds")
    if args.smoke:
        train_rows, holdout = (
            [row for row in split if row["layout_seed"] in set(list(layouts(split))[:2])]
            for split in (train_rows, holdout)
        )
    groups = layouts(train_rows)
    layout_order = list(groups)
    random.Random(SEED).shuffle(layout_order)
    if len(layout_order) < 2:
        raise RuntimeError("Training requires at least two layouts")
    val_seeds = set(layout_order[:max(1, len(layout_order) // 5)])
    fit = [i for seed, indices in groups.items() if seed not in val_seeds for i in indices]
    val = [i for seed, indices in groups.items() if seed in val_seeds for i in indices]
    labels = poses(train_rows)
    report["split_counts"] = {
        "train_rows": len(train_rows), "train_layouts": len(groups),
        "internal_validation_rows": len(val), "internal_validation_layouts": len(val_seeds),
        "holdout_rows": len(holdout), "holdout_layouts": len(layouts(holdout)),
    }
    report["internal_validation_layout_seeds"] = sorted(val_seeds)
    report["device"] = args.device
    report["head_device"] = args.head_device or args.device
    if torch.device(report["head_device"]).type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    if torch.device(args.device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)

    def extract(encoder, split, phase):
        report["phase"] = phase
        report["features_progress"] = {"done": 0, "total": len(split)}
        persist()
        features = []
        for i, row in enumerate(split, start=1):
            features.append(encoder.example(row["initial_rgb"], row["task"]))
            if i == 1 or i % 16 == 0 or i == len(split):
                report["features_progress"]["done"] = i
                print(f"POSE_FEATURES {phase} {i}/{len(split)}", flush=True)
                persist()
        return stack_features(features)

    def progress(variant, metrics):
        report["variants"][variant] = metrics
        persist()

    with TemporaryDirectory(prefix="vrs-keypose-config-") as snapshot:
        encoder = FrozenFeatures(args.data, args.device, Path(snapshot))
        features = extract(encoder, train_rows, "train_features")
        dims = {
            "image_dim": features[0].shape[-1], "token_count": features[0].shape[-2],
            "text_dim": features[1].shape[-1],
        }
        report["feature_dimensions"] = dims
        workspace, report["workspace_calibration"] = workspace_supervision(
            encoder, dims["token_count"], labels
        )
        report["phase"] = "selecting_head"
        best_score = float("inf")
        selected = None
        for variant in VARIANTS:
            head, mean, scale, result = train_head(
                variant, dims, features, labels, fit, val,
                min(2, args.epochs) if args.smoke else args.epochs, report["head_device"], progress,
                workspace,
            )
            if result["xy_sum_mm"] < best_score:
                selected, best_score = variant, result["xy_sum_mm"]
                report["selected_variant"] = selected
                save_checkpoint(model_path, head, mean, scale, dims)
            progress(variant, result)
        report["phase"] = "refitting_heads"
        persist()
        models = {}
        for variant in VARIANTS:
            head, mean, scale, refit = train_head(
                variant, dims, features, labels, list(range(len(train_rows))), [],
                report["variants"][variant]["best_epoch"], report["head_device"], progress,
                workspace,
            )
            models[variant] = (head, mean, scale)
            report["variants"][variant]["refit"] = refit
            if variant == selected:
                save_checkpoint(model_path, head, mean, scale, dims)
                report["refit"] = refit
            persist()
        holdout_features = extract(encoder, holdout, "holdout_features")
        holdout_labels = poses(holdout)
        report["phase"] = "scoring_holdout"
        report["variant_holdout"] = {}
        for variant, (head, mean, scale) in models.items():
            prediction = predict_raw(head, holdout_features, mean, scale)
            if not torch.isfinite(prediction).all():
                raise RuntimeError(f"{variant} head produced non-finite holdout poses")
            summary = metrics(prediction, holdout_labels)
            nearest_correct = sum(
                nearest == target
                for nearest, target in (nearest_scores(row, xy) for row, xy in
                                        zip(holdout, prediction[:, 0, :2]))
            )
            summary["nearest_audited_object"] = {"correct": nearest_correct, "rows": len(holdout)}
            variant_pairs = paired_metrics(holdout, holdout_features, prediction, holdout_labels,
                                           encoder, head, mean, scale)
            report["variant_holdout"][variant] = {
                **summary, "paired_passes": sum(pair["pass"] for pair in variant_pairs),
                "eligible_pairs": len(variant_pairs),
            }
            if variant == selected:
                report["holdout"] = summary
                report["paired_holdout"] = variant_pairs
            persist()
        paired = report["paired_holdout"]
        pair_passes = sum(pair["pass"] for pair in paired)
        pair_rate = pair_passes / max(1, len(paired))
        median_place_xy = report["holdout"]["place"]["median_xy_mm"]
        report["native_gate_details"] = {
            "minimum_eligible_pairs": MIN_PAIRED_LAYOUTS, "eligible_pairs": len(paired),
            "pair_rule": "Both commands on identical RGB must select their respective nearest "
                         "audited object and meet the pick XY error limit.",
            "denominator": "One different-target, different-command pair per eligible holdout "
                           "layout with matching audited object positions.",
            "pair_passes": pair_passes, "pair_pass_rate": pair_rate,
            "minimum_pair_pass_rate": MIN_PAIR_PASS_RATE, "pick_xy_limit_mm": PICK_LIMIT_MM,
            "holdout_median_place_xy_mm": median_place_xy,
            "maximum_median_place_xy_mm": PLACE_LIMIT_MM,
        }
        report["native_gate"] = (
            not args.smoke and len(paired) >= MIN_PAIRED_LAYOUTS
            and pair_rate >= MIN_PAIR_PASS_RATE and median_place_xy <= PLACE_LIMIT_MM
        )
    if torch.device(args.device).type == "cuda":
        report["cuda_peak_allocated_mib"] = round(
            torch.cuda.max_memory_allocated(args.device) / 1024 ** 2, 1
        )
    report["phase"] = "complete"
    report["completed"] = True
    persist()
    print(f"POSE_HEAD_COMPLETE {report['selected_variant']} native_gate={report['native_gate']}",
          flush=True)


def predict(args):
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    if checkpoint["version"] != 1 or checkpoint["backbone"] != CHECKPOINT.as_posix():
        raise ValueError("Unsupported pose head checkpoint")
    head = PoseHead(checkpoint["variant"], **checkpoint["dims"]).eval()
    head.load_state_dict(checkpoint["head"])
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.manifest.resolve() == args.out.resolve():
        raise ValueError("Manifest and output paths must differ")
    with TemporaryDirectory(prefix="vrs-keypose-config-") as snapshot:
        encoder = FrozenFeatures(args.data, args.device, Path(snapshot))
        with args.out.open("w", encoding="utf-8") as out:
            for row in jsonl(args.manifest):
                images, text = encoder.example(row["initial_rgb"], row["task"])
                result = predict_raw(head, (images[None], text[None]),
                                     checkpoint["mean"], checkpoint["scale"])[0]
                output = {"seed": int(row["seed"]), **dict(zip(POSES, result.tolist()))}
                out.write(json.dumps(output, allow_nan=False) + "\n")
                out.flush()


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
            sub.add_argument("--epochs", type=int, default=64)
            sub.add_argument("--head-device", help="Head training device, defaults to --device")
            sub.add_argument("--smoke", action="store_true", help="Use two layouts per split")
        else:
            sub.add_argument("--manifest", type=Path, required=True)
            sub.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train" and args.epochs < 1:
        parser.error("--epochs must be positive")
    args.action(args)


if __name__ == "__main__":
    main()
