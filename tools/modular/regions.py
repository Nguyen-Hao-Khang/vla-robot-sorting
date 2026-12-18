"""Prepare labels for calibrated RGB region proposals in the fixed KIT workspace."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np


HEIGHT, WIDTH = 240, 320
TABLE_Z = 0.74
PICK_PLANE_Z = 0.76
PICK_LAB_THRESHOLD = 20
PICK_LABEL_DISTANCE_M = 0.020
PLACE_LABEL_DISTANCE_M = 0.017
CAMERA_SOURCE = Path("DAMH-Bridge/incoming/vrs-fixed-rate-scoped.0Z2B7gfe/source/tools/twin")

# Fixed KIT fixture dimensions, in metres. See sorting_task.py (CONTAINER_X,
# INNER_HALF, WALL_HEIGHT and to_level) and twin_scene.py (CONTAINER_ROW_Y,
# FLOOR_T and WALL_T) at CAMERA_SOURCE. The RGB frame determines which fixtures
# are visible, then either configured landing offset fits inside that footprint.
TRAY_ROW_Y = -0.20
TRAY_LAYOUTS = {2: (("left", -0.12), ("right", 0.12)),
                3: (("left", -0.18), ("middle", 0.0), ("right", 0.18))}
TRAY_HALF = {"round": (0.050, 0.050), "square": (0.050, 0.050),
             "rectangle": (0.070, 0.045)}
TRAY_HEIGHTS = {"shallow": 0.020, "deep": 0.060}
FLOOR_T = 0.004
WALL_T = 0.006


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot decode the workspace RGB image at {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def workspace_lab(image_rgb: np.ndarray) -> np.ndarray:
    if image_rgb.shape != (HEIGHT, WIDTH, 3) or image_rgb.dtype != np.uint8:
        raise ValueError(f"Expected a {WIDTH}x{HEIGHT} uint8 workspace RGB frame")
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)


class RegionProposer:
    """Propose pick and tray regions using only a workspace frame and fixed calibration."""

    def __init__(self, background_lab, intrinsics, rotation, origin, camera_size):
        self.background_lab = background_lab
        self.intrinsics = intrinsics
        self.rotation = rotation
        self.origin = origin
        self.camera_size = camera_size
        self.resize = np.asarray(camera_size) / (WIDTH, HEIGHT)
        self.kernel = np.ones((3, 3), dtype=np.uint8)

        v, u = np.mgrid[:HEIGHT, :WIDTH]
        table_xy = self.pixel_to_plane(np.stack((u, v), axis=-1), 0.77)
        x, y = table_xy.transpose(2, 0, 1)
        self.pick_mask = (abs(x) <= 0.259) & (y >= -0.108) & (y <= 0.06)
        self.tray_templates = {
            x: [self.tray_template(x, outline, depth)
                for outline in TRAY_HALF for depth in TRAY_HEIGHTS]
            for layout in TRAY_LAYOUTS.values() for _, x in layout
        }

    @classmethod
    def fit(cls, data: Path, training_rows: list) -> RegionProposer:
        if not training_rows or any(row["split"] != "train" for row in training_rows):
            raise ValueError("Background fitting requires a nonempty training-only manifest")
        source = data / CAMERA_SOURCE
        sys.path.insert(0, str(source))
        try:
            from twin_geometry import CameraModel, load_camera_spec
        finally:
            sys.path.pop(0)
        camera_config = source.parents[1] / "configs" / "twin_cameras.json"
        if not camera_config.is_file():
            raise FileNotFoundError(camera_config)
        camera = CameraModel.from_spec(load_camera_spec(camera_config))
        frames = [workspace_lab(read_rgb(data / row["initial_rgb"]["workspace"]))
                  for row in training_rows]
        # float32 retains half-integer medians for an even number of frames.
        background = np.median(np.stack(frames), axis=0).astype(np.float32)
        return cls(background, camera.K, camera.R, camera.t, (camera.width, camera.height))

    def save(self, path: Path) -> None:
        with path.open("wb") as file:
            np.savez_compressed(file, background_lab=self.background_lab, intrinsics=self.intrinsics,
                                rotation=self.rotation, origin=self.origin, camera_size=self.camera_size)

    @classmethod
    def load(cls, data: Path, path: Path) -> RegionProposer:
        """Load the saved background and calibration for the dataset rooted at data."""
        if not path.is_absolute() and not path.is_file():
            path = data / path
        with np.load(path, allow_pickle=False) as model:
            return cls(**model)

    def pixel_to_plane(self, uv: np.ndarray, z: float) -> np.ndarray:
        camera_uv = (uv + 0.5) * self.resize - 0.5
        normalized = (camera_uv - self.intrinsics[:2, 2]) / self.intrinsics.diagonal()[:2]
        rays = np.concatenate((normalized, np.ones_like(normalized[..., :1])), axis=-1)
        rays = rays @ self.rotation.T
        return self.origin[:2] + rays[..., :2] * ((z - self.origin[2]) / rays[..., 2:3])

    def project(self, xyz: np.ndarray) -> np.ndarray:
        local = (xyz - self.origin) @ self.rotation
        camera_uv = self.intrinsics[:2, 2] + local[:, :2] / local[:, 2:3] * self.intrinsics.diagonal()[:2]
        return (camera_uv + 0.5) / self.resize - 0.5

    def tray_template(self, x: float, outline: str, depth: str) -> dict:
        hx, hy = TRAY_HALF[outline]
        if outline == "round":
            theta = np.linspace(0, 2 * np.pi, 60, endpoint=False)
            unit_outline = np.column_stack((np.cos(theta), np.sin(theta)))
        else:
            unit_outline = np.array([(-1, -1), (-1, 1), (1, 1), (1, -1)])

        z = TABLE_Z + FLOOR_T + TRAY_HEIGHTS[depth]
        xy = unit_outline * (hx + WALL_T, hy + WALL_T) + (x, TRAY_ROW_Y)
        rim = self.project(np.column_stack((xy, np.full(len(xy), z))))
        foot = self.project(np.column_stack((xy, np.full(len(xy), TABLE_Z))))
        points = np.rint(np.concatenate((rim, foot))).astype(np.int32)
        rim_pixels = np.zeros((HEIGHT, WIDTH), np.uint8)
        cv2.polylines(rim_pixels, [points[:len(rim)]], True, 1)
        bounds = np.array(cv2.boundingRect(points)) + (-2, -2, 4, 4)
        pitch = 0.035 if outline == "rectangle" else 0.025
        return {
            "rim_yx": np.nonzero(rim_pixels),
            "box_xywh_px": bounds.tolist(),
            "xy_m": [x, TRAY_ROW_Y],
            "visual_outline": outline,
            "visual_depth": depth,
            "slot_xy_m": [[round(x - pitch, 3), TRAY_ROW_Y], [round(x + pitch, 3), TRAY_ROW_Y]],
        }

    def pick_regions(self, lab: np.ndarray) -> list[dict]:
        distance = np.linalg.norm(lab - self.background_lab, axis=-1)
        binary = (self.pick_mask & (distance >= PICK_LAB_THRESHOLD)).astype(np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self.kernel)
        _, _, statistics, centres = cv2.connectedComponentsWithStats(binary, connectivity=8)
        area = statistics[1:, cv2.CC_STAT_AREA]
        chosen = (area >= 14) & (area <= 1200)
        positions = self.pixel_to_plane(centres[1:][chosen], PICK_PLANE_Z)
        return [{"box_xywh_px": box.tolist(), "xy_m": xy.round(6).tolist()}
                for box, xy in zip(statistics[1:, :4][chosen], positions, strict=True)]

    def place_regions(self, lab: np.ndarray) -> list[dict]:
        # Use lightness and chroma gradients to support both white-on-white
        # trays and materials whose boundary is stronger in chroma than lightness.
        smooth = cv2.GaussianBlur(lab, (3, 3), 0)
        dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
        edge = cv2.dilate(np.sqrt((dx**2 + dy**2).sum(axis=-1)), self.kernel)
        scored = {}
        for x, templates in self.tray_templates.items():
            scores = [float(np.sqrt(edge[template["rim_yx"]]).mean()) for template in templates]
            best = int(np.argmax(scores))
            scored[x] = scores[best], templates[best]

        def layout_score(layout):
            return float(np.mean([scored[x][0] for _, x in layout]))

        layout = max(TRAY_LAYOUTS.values(), key=layout_score)
        regions = []
        for _, x in layout:
            score, template = scored[x]
            if score >= 2.0:
                regions.append({
                    "box_xywh_px": template["box_xywh_px"].copy(),
                    "xy_m": template["xy_m"].copy(),
                    "visual_outline": template["visual_outline"],
                    "visual_depth": template["visual_depth"],
                    "slot_xy_m": [slot.copy() for slot in template["slot_xy_m"]],
                })
        return regions

    def propose(self, image_rgb: np.ndarray) -> dict[str, list[dict]]:
        lab = workspace_lab(image_rgb)
        return {"pick": self.pick_regions(lab), "place": self.place_regions(lab)}


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def frame_paths(data: Path, run: Path, row: dict) -> dict:
    # Filenames are emitted locally by native.py. Preserve paths relative to DATA
    # when possible so the manifest also resolves after the Ubuntu remount.
    paths = {camera: (run / "live-rgb" / f"{row['seed']}-{camera}.jpg").resolve()
             for camera in row["initial_rgb"]}
    return {camera: (path.relative_to(data).as_posix() if path.is_relative_to(data) else path.as_posix())
            for camera, path in paths.items()}


def nearest(regions, goal, kind):
    if not regions:
        return None, None
    distances = [float(np.linalg.norm(np.asarray(region.get("slot_xy_m", [region["xy_m"]]))
                                      - goal, axis=-1).min()) for region in regions]
    index = int(np.argmin(distances))
    limit = PICK_LABEL_DISTANCE_M if kind == "pick" else PLACE_LABEL_DISTANCE_M
    return (index if distances[index] <= limit else None), distances[index]


def add_audit_attributes(proposals: dict, row: dict, meta: dict) -> None:
    scene = meta["scene"]
    objects = {obj["name"]: obj for obj in scene["objects"]}
    claims = defaultdict(list)
    for name, x, y, _ in row["audit_only"]["layout_positions_m_and_yaw_rad"]:
        index, distance = nearest(proposals["pick"], [x, y], "pick")
        if index is not None:
            claims[index].append((distance, objects[name]))
    for index, matches in claims.items():
        if len(matches) == 1:
            proposals["pick"][index]["audit_attributes"] = {
                key: matches[0][1][key] for key in ("colour", "size", "shape")
            }

    containers = {container["position"]: container for container in scene["containers"]}
    true_positions = {x: containers[position] for position, x in TRAY_LAYOUTS[len(containers)]}
    for region in proposals["place"]:
        container = true_positions.get(region["xy_m"][0])
        if container:
            region["audit_attributes"] = {
                key: container[key] for key in ("colour", "depth", "outline", "position")
            }


def label_regions(proposer: RegionProposer, row: dict, meta: dict, workspace: Path) -> dict:
    proposals = proposer.propose(read_rgb(workspace))
    add_audit_attributes(proposals, row, meta)
    output = dict(row, pick_reference=meta["object_reference"], place_reference=meta["container_reference"])
    for kind, regions in proposals.items():
        goal = row[kind]["tcp_world_xyz_m_rotvec_rad"][:2]
        index, error = nearest(regions, goal, kind)
        # Assign a placement label only when the geometry identifies the target
        # container as well as an inner slot close to the archived label.
        if kind == "place" and index is not None:
            destination = next(container for container in meta["scene"]["containers"]
                               if container["name"] == meta["destination"])
            if regions[index].get("audit_attributes", {}).get("position") != destination["position"]:
                index = None
        output[f"{kind}_regions"] = regions
        output[f"{kind}_index"] = index
        output[f"{kind}_nearest_mm"] = None if error is None else round(error * 1000, 3)
    return output


def coverage(rows: list[dict], kind: str) -> dict:
    errors = [row[f"{kind}_nearest_mm"] for row in rows if row[f"{kind}_nearest_mm"] is not None]
    labelled = [row for row in rows if row[f"{kind}_index"] is not None]
    target_errors = [float(np.linalg.norm(np.asarray(row[f"{kind}_regions"][row[f"{kind}_index"]]["xy_m"])
                                          - row[kind]["tcp_world_xyz_m_rotvec_rad"][:2]) * 1000)
                     for row in labelled]
    return {
        "n": len(rows),
        "labelled": len(labelled),
        "covered_10mm": sum(error <= 10 for error in errors),
        "covered_25mm": sum(error <= 25 for error in errors),
        "median_nearest_mm": round(float(np.median(errors)), 3) if errors else None,
        "median_labelled_region_center_mm": round(float(np.median(target_errors)), 3) if target_errors else None,
        "mean_regions": round(float(np.mean([len(row[f"{kind}_regions"]) for row in rows])), 3) if rows else None,
    }


def tray_inventory(rows: list[dict], metas: dict) -> dict:
    expected = [len(metas[row["seed"]]["scene"]["containers"]) for row in rows]
    detections = [row["place_regions"] for row in rows]
    matched = [region for regions in detections for region in regions if "audit_attributes" in region]
    return {
        "expected_trays": sum(expected),
        "rgb_detections": sum(map(len, detections)),
        "correct_layout": sum(sum("audit_attributes" in region for region in regions) == count == len(regions)
                              for count, regions in zip(expected, detections, strict=True)),
        "correct_outline": sum(region["visual_outline"] == region["audit_attributes"]["outline"]
                               for region in matched),
        "correct_depth": sum(region["visual_depth"] == region["audit_attributes"]["depth"]
                             for region in matched),
    }


def paired_pick_coverage(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["layout_seed"]].append(row)
    pairs = covered_10 = covered_25 = 0
    for group in groups.values():
        first = group[0]
        second = next((row for row in group[1:]
                       if row["task"] != first["task"]
                       and row["audit_only"]["target"] != first["audit_only"]["target"]
                       and row["audit_only"]["layout_positions_m_and_yaw_rad"]
                       == first["audit_only"]["layout_positions_m_and_yaw_rad"]), None)
        if second is None:
            continue
        pairs += 1
        if len(first["pick_regions"]) < 2:
            continue
        xy = np.asarray([region["xy_m"] for region in first["pick_regions"]])
        goals = [row["pick"]["tcp_world_xyz_m_rotvec_rad"][:2] for row in (first, second)]
        distances = np.linalg.norm(xy[:, None] - goals, axis=-1)
        indices = distances.argmin(axis=0)
        if indices[0] != indices[1]:
            error = distances[indices, [0, 1]].max()
            covered_10 += int(error <= 0.010)
            covered_25 += int(error <= 0.025)
    return {"pairs": pairs, "distinct_near_both_10mm": covered_10, "distinct_near_both_25mm": covered_25}


def prepare(data: Path, labels: Path, out: Path, run: Path | None) -> dict:
    data = data.resolve()
    rows = read_rows(labels)
    training = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    if (not validation or len(rows) != len(training) + len(validation)
            or {row["layout_seed"] for row in training} & {row["layout_seed"] for row in validation}):
        raise ValueError("Expected separate, disjoint training and validation layout seeds")

    proposer = RegionProposer.fit(data, training)
    metas = {}
    for row in rows:
        source = data / row["initial_rgb"]["workspace"]
        metas[row["seed"]] = json.loads((source.parents[1] / "meta.json").read_text(encoding="utf-8"))
    enriched = [label_regions(proposer, row, metas[row["seed"]], data / row["initial_rgb"]["workspace"])
                for row in rows]
    groups = {split: [row for row in enriched if row["split"] == split]
              for split in ("train", "validation")}

    if run is not None:
        live = []
        by_seed = {row["seed"]: row for row in validation}
        for capture in read_rows(run / "live.jsonl"):
            row = by_seed[capture["seed"]]
            if (row["layout_seed"], row["task"]) != (capture["layout_seed"], capture["task"]):
                raise ValueError(f"Live manifest does not match held-out seed {capture['seed']}")
            paths = frame_paths(data, run, capture)
            live.append(label_regions(proposer, dict(row, initial_rgb=paths), metas[row["seed"]],
                                      data / paths["workspace"]))
        groups["live"] = live

    out.mkdir(parents=True, exist_ok=True)
    proposer.save(out / "regions.npz")
    write_rows(out / "training-regions.jsonl", enriched)
    if "live" in groups:
        write_rows(out / "live-regions.jsonl", groups["live"])

    report = {
        "background_training_frames": len(training),
        "pick_lab_threshold": PICK_LAB_THRESHOLD,
        "pick_plane_z_m": PICK_PLANE_Z,
        "place_distance": "nearest calibrated inner landing slot over RGB-detected trays",
        "place_label": "correct tray identity and inner slot within 17 mm of the expert TCP",
        "scores": {name: {**{kind: coverage(group, kind) for kind in ("pick", "place")},
                          "tray_inventory": tray_inventory(group, metas),
                          "same_image_pick_candidate_coverage": paired_pick_coverage(group)}
                   for name, group in groups.items()},
    }
    (out / "proposal-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="Prepare audited regions for archived and live RGB")
    prepare_parser.add_argument("--data", type=Path, required=True)
    prepare_parser.add_argument("--labels", type=Path, required=True)
    prepare_parser.add_argument("--out", type=Path, required=True)
    prepare_parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.data, args.labels, args.out, args.run), indent=2))


if __name__ == "__main__":
    main()
