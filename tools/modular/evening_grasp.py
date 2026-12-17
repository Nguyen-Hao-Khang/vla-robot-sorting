"""Refine a learned pick orientation using the measured half-cylinder silhouette."""
from __future__ import annotations

import cv2
import numpy as np

import attribute_probe as attributes
from regions import PICK_PLANE_Z, TABLE_Z, workspace_lab


# Measured kit-v0 dimensions. The flat face lies on the tabletop and the jaw
# closes along the extrusion axis of the half cylinder.
RADIUS_M = 0.0175
HALF_THICKNESS_M = 0.015
BASE_XY = np.array([0.0, -0.45])
ARC = np.linspace(0, np.pi, 13)
VERTICES = np.array([(RADIUS_M * np.cos(a), y, RADIUS_M * np.sin(a))
                     for y in (-HALF_THICKNESS_M, HALF_THICKNESS_M) for a in ARC])
HEADINGS = np.arange(0, 180, 5)
TEMPLATES = np.stack([
    VERTICES @ cv2.Rodrigues(np.array([0.0, 0.0, np.radians(heading)]))[0].T
    for heading in HEADINGS
])


def silhouette(proposer, prepared, region, *, templates=TEMPLATES, headings=HEADINGS, use_lightness=False):
    """Fit an axial heading from an image region and the matching empty table."""
    x, y, w, h = region["box_xywh_px"]
    lab = workspace_lab(prepared.rgb)[y:y + h, x:x + w].astype(np.float32)
    change = lab - prepared.background_lab[y:y + h, x:x + w]
    chroma = np.linalg.norm(change if use_lightness else change[..., 1:], axis=-1)
    mask = (chroma >= max(12, np.percentile(chroma, 90) * 0.26)).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    component = max(contours, key=cv2.contourArea)
    if cv2.contourArea(component) < 32:
        return None
    border = 9
    mask = np.zeros((h + 2 * border, w + 2 * border), np.uint8)
    cv2.drawContours(mask, [component + border], -1, 1, cv2.FILLED)
    observed = np.array(np.nonzero(mask)[::-1]).mean(axis=1)
    origin = np.array([x - border, y - border])
    centre_xy = proposer.pixel_to_plane(observed + origin, PICK_PLANE_Z)
    projected = proposer.project((templates + np.r_[centre_xy, TABLE_Z]).reshape(-1, 3))
    scores, centres = [], []
    for shape in projected.reshape(len(headings), templates.shape[1], 2):
        hull = cv2.convexHull(shape.astype(np.float32)).reshape(-1, 2)
        centre = cv2.moments(hull)
        centroid = np.array([centre["m10"], centre["m01"]]) / centre["m00"]
        centres.append(centroid)
        polygon = np.rint((hull + observed - centroid) * 16).astype(np.int32)
        template = np.zeros_like(mask)
        cv2.fillConvexPoly(template, polygon, 1, shift=4)
        scores.append(np.count_nonzero(template & mask) / np.count_nonzero(template | mask))
    best = int(np.argmax(scores))
    observed_xy, template_xy = proposer.pixel_to_plane(
        np.stack([observed + origin, centres[best]]), PICK_PLANE_Z,
    )
    return float(headings[best]), float(scores[best]), centre_xy + observed_xy - template_xy


def orient(heading, xy, tilt_deg=70):
    """Keep the jaw horizontal and lean the tool away from the robot base."""
    axis = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(heading)]))[0]
    radial = np.asarray(xy) - BASE_XY
    if np.dot(axis[:2, 0], radial) < 0:
        axis[:, :2] *= -1
    tilt = cv2.Rodrigues(np.array([0.0, np.radians(tilt_deg), 0.0]))[0]
    return cv2.Rodrigues(axis @ tilt)[0].ravel()


def refine(proposer, prepared, visual, region, row, mode, contact_z, *, reachability=False):
    """Apply a bounded adjustment based only on the selected RGB region."""
    if row['pick'] is None:
        return {"refinement": "missing-learned-pick"}
    pose = np.asarray(row['pick'], dtype=float)
    original = pose.copy()
    feature = attributes.local_features(workspace_lab(prepared.rgb).astype(np.float32),
                                        prepared.background_lab, region, "pick")
    confidence = float(visual['shape'].classify([feature['shape']])[0].get('half cylinder', 0.0))
    if confidence < 0.75:
        return {"refinement": "other-or-uncertain-shape", "half_cylinder_score": confidence}
    fit = silhouette(proposer, prepared, region)
    if fit is None:
        return {"refinement": "no-silhouette"}
    heading, overlap, centre = fit
    shift = float(np.linalg.norm(centre - pose[:2]))
    diagnostic = {"silhouette_overlap": overlap, "fitted_heading_deg": heading,
                  "centre_shift_mm": shift * 1000}
    if overlap < 0.85 or shift > 0.020:
        return {**diagnostic, "refinement": "uncertain-silhouette"}
    if mode == "pose":
        pose[:3] = [*centre, contact_z]
    pose[3:] = orient(heading, pose[:2])
    row['pick'] = pose.tolist()
    if reachability:
        # These are alternatives for pre-motion IK only. A physical miss never
        # gets another attempt and the original learned pose remains available.
        row['pick_fallbacks'] = [[*pose[:3], *orient(heading, pose[:2], tilt)]
                                 for tilt in (55, 85)] + [original.tolist()]
    return {**diagnostic, "refinement": mode}


def contact_height(training_rows):
    values = [row['pick']['tcp_world_xyz_m_rotvec_rad'][2] for row in training_rows
              if row['split'] == 'train' and row['pick_index'] is not None
              and row['pick_regions'][row['pick_index']]['audit_attributes'].get('shape') == 'half cylinder']
    if not values:
        raise ValueError("No training contact heights for the half cylinder")
    return float(np.median(values))
