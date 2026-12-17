"""RGB proposals for the extended tabletop, independent of scene inventory."""
from functools import lru_cache

import cv2
import numpy as np
import json

from regions import PICK_PLANE_Z, RegionProposer, TRAY_LAYOUTS, TRAY_ROW_Y


@lru_cache(maxsize=4)
def calibrated_proposer(recipe_json):
    recipe = json.loads(recipe_json)
    return RegionProposer(None, np.asarray(recipe['K']), np.asarray(recipe['R']),
                          np.asarray(recipe['origin']), tuple(recipe['size']))


def directional_pick(regions, scores, side):
    # Use the same x-axis convention as the calibrated tray labels.
    direction = -1 if side == 'left' else 1
    plausible = [int(i) for i in np.flatnonzero(scores >= .38)]
    if len(plausible) < 2:
        return None
    plausible.sort(key=lambda i: direction * regions[i]['xy_m'][0], reverse=True)
    first, second = plausible[:2]
    if scores[first] < .60 or abs(regions[first]['xy_m'][0] - regions[second]['xy_m'][0]) < .035:
        return None
    return first


def split_component(mask):
    """Split a narrow bridge only when it connects distinct foreground cores."""
    padded = np.pad(mask.astype(np.uint8), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    n, labels, stats, centres = cv2.connectedComponentsWithStats(
        (distance >= 4).astype(np.uint8), connectivity=8)
    valid = [j for j in range(1, n) if stats[j, cv2.CC_STAT_AREA] >= 8]
    if not 2 <= len(valid) <= 4:
        return [mask]
    points = centres[valid]
    pairwise = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    if np.min(pairwise[np.triu_indices(len(valid), 1)]) < 11:
        return [mask]
    y, x = np.where(mask)
    assignment = np.argmin(np.square(np.column_stack((x, y))[:, None] - points).sum(-1), axis=1)
    parts = []
    for j in range(len(valid)):
        part = np.zeros_like(mask)
        keep = assignment == j
        part[y[keep], x[keep]] = True
        if part.sum() < 35:
            return [mask]
        parts.append(part)
    return parts


def pick_regions(proposer, lab):
    v, u = np.indices(lab.shape[:2])
    xy = proposer.pixel_to_plane(np.stack((u, v), axis=-1), PICK_PLANE_Z)
    work = (abs(xy[..., 0]) <= .260) & (xy[..., 1] >= -.109) & (xy[..., 1] <= .175)
    delta = lab - proposer.background_lab
    foreground = work & ((np.linalg.norm(delta, axis=-1) >= 20)
                         | (np.linalg.norm(delta[..., 1:], axis=-1) >= 13))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8), connectivity=8)
    results = []
    for label in range(1, n):
        x, y, w, h, area = map(int, stats[label])
        if not 24 <= area <= 3200 or min(w, h) < 4:
            continue
        mask = labels[y:y+h, x:x+w] == label
        for part in split_component(mask):
            ys, xs = np.where(part)
            if not 24 <= len(xs) <= 1050 or np.ptp(xs) < 3 or np.ptp(ys) < 3:
                continue
            centroid = [x + xs.mean(), y + ys.mean()]
            results.append({'box_xywh_px': [x + int(xs.min()), y + int(ys.min()),
                                            int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1],
                            'xy_m': proposer.pixel_to_plane(np.array(centroid), PICK_PLANE_Z).tolist()})
    return results


@lru_cache(maxsize=1)
def rim_offsets(proposer):
    """Approximate a small XY shift at the projected rim height."""
    offsets = {}
    for x, templates in proposer.tray_templates.items():
        options = []
        for template in templates:
            height = .744 + (.060 if template['visual_depth'] == 'deep' else .020)
            origin = proposer.project(np.array([[x, TRAY_ROW_Y, height]]))[0]
            for dx in (-.016, -.008, 0., .008, .016):
                for dy in (-.012, -.006, 0., .006, .012):
                    shifted = proposer.project(np.array([[x+dx, TRAY_ROW_Y+dy, height]]))[0]
                    ix, iy = np.rint(shifted - origin).astype(int)
                    rows, cols = template['rim_yx']
                    rows, cols = rows + iy, cols + ix
                    ok = (rows >= 0) & (rows < 240) & (cols >= 0) & (cols < 320)
                    if ok.mean() >= .95:
                        options.append((template, dx, dy, ix, iy, rows[ok], cols[ok]))
        offsets[x] = options
    return offsets


def place_regions(proposer, lab):
    smooth = cv2.GaussianBlur(lab, (3, 3), 0)
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    edge = cv2.dilate(np.sqrt((dx**2 + dy**2).sum(axis=-1)), proposer.kernel)
    offsets = rim_offsets(proposer)
    best = {}
    for anchor, options in offsets.items():
        def evidence(option):
            _, sx, sy, _, _, rows, cols = option
            values = np.sqrt(edge[rows, cols])
            return .70 * values.mean() + .30 * np.quantile(values, .25) - 8 * np.hypot(sx, sy)
        winner = max(options, key=evidence)
        best[anchor] = evidence(winner), winner
    layout = max(TRAY_LAYOUTS.values(), key=lambda items: np.mean([best[x][0] for _, x in items]))
    regions = []
    for _, anchor in layout:
        score, (template, sx, sy, ix, iy, _, _) = best[anchor]
        if score < 2.0:
            continue
        x, y, w, h = template['box_xywh_px']
        left, top = max(0, x+ix), max(0, y+iy)
        regions.append({'box_xywh_px': [left, top, min(320, x+ix+w)-left, min(240, y+iy+h)-top],
                        'xy_m': [anchor+sx, TRAY_ROW_Y+sy],
                        'visual_outline': template['visual_outline'], 'visual_depth': template['visual_depth'],
                        'slot_xy_m': [[x+sx, y+sy] for x, y in template['slot_xy_m']]})
    return regions
