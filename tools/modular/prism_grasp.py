"""Estimate horizontal jaw directions for the upright simulated kit-v0 prism."""
from __future__ import annotations

import cv2
import numpy as np

import attribute_probe as attributes
from evening_grasp import orient, silhouette
from regions import workspace_lab


HEADINGS = np.arange(0, 120, 3)
CORNERS = np.radians([90, 210, 330])


def templates(radius):
    xy = radius * np.column_stack([np.cos(CORNERS), np.sin(CORNERS)])
    vertices = np.array([[x, y, z] for z in (0, .030) for x, y in xy])
    return np.stack([vertices @ cv2.Rodrigues(np.array([0., 0., np.radians(h)]))[0].T for h in HEADINGS])


TEMPLATES = [templates(radius) for radius in (.0242, .0300)]


def proposals(proposer, frame, visual, region, pick):
    """Keep predicted contact XYZ and choose rotation from the fitted face normals."""
    lab = workspace_lab(frame.rgb).astype(np.float32)
    features = attributes.local_features(lab, frame.background_lab, region, "pick")
    shape = visual['shape'].classify([features['shape']])[0].get('triangular prism', 0.)
    if shape < .60:
        return [], {"reason": "shape confidence", "shape_score": float(shape)}
    fits = [silhouette(proposer, frame, region, templates=t, headings=HEADINGS, use_lightness=True)
            for t in TEMPLATES]
    valid = [fit for fit in fits if fit is not None]
    if not valid:
        return [], {"reason": "no silhouette", "shape_score": float(shape)}
    heading, overlap, centre = max(valid, key=lambda fit: fit[1])
    shift = float(np.linalg.norm(centre - pick[:2]))
    info = {"shape_score": float(shape), "overlap": overlap, "yaw_degrees": heading, "shift_m": shift}
    if overlap < .82 or shift > .025:
        return [], {**info, "reason": "uncertain fit"}

    rotation = cv2.Rodrigues(np.asarray(pick[3:]))[0]
    # Rank poses by change from the learned wrist pose. Native IK can reject
    # a proposal before any motion, with the original policy as last option.
    chosen = [orient(heading + offset, pick[:2]) for offset in (0, 60, 120)]
    chosen.sort(key=lambda angle: float(np.trace(rotation.T @ cv2.Rodrigues(angle)[0])), reverse=True)
    return [[*pick[:3], *angle.tolist()] for angle in chosen], info


def refine(proposer, frame, visual, region, prediction):
    options, diagnostics = proposals(proposer, frame, visual, region, prediction['pick'])
    if options:
        prediction['pick_fallbacks'] = [*options[1:], prediction['pick']]
        prediction['pick'] = options[0]
    return {**diagnostics, 'applied': bool(options)}
