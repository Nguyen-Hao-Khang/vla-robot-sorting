"""Live RGB inference with the frozen wood-kit recipe, in the LeRobot environment."""
from __future__ import annotations

import argparse
from copy import copy
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import traceback

import numpy as np

import dense_regions
import evening_grasp
import formal_grounding as grounding
import live_commands
import live_domain
import live_geometry as geometry
import prism_grasp
from regions import PICK_PLANE_Z
import robust_input as rgb
import wood_grasp


class Policy:
    def __init__(self, data, regions, directory, device='cuda'):
        self.data = data
        self.proposer, self.vision, self.language = rgb.load_picker(data, regions)
        self.processor = rgb.WorkspaceInput(self.proposer)
        domain_path = os.getenv('VRS_ADAPTED_VISION')
        self.domain_vision = live_domain.from_file(self.vision, Path(domain_path)) if domain_path else None
        self.encoder = rgb.PoseSession(data, regions / 'region-policy.pt', device, directory)
        training = rgb.attributes.read_rows(regions / 'training-regions.jsonl')
        self.height = evening_grasp.contact_height(training)
        self.pose_prior = geometry_pose_prior(training)
        self.frame = directory / 'workspace.png'
        self.marks = []

    def mark(self, stage):
        self.marks.append((stage, time.perf_counter()))

    def finalize_prediction(self, row, status, prediction):
        self.mark('refine')
        if self.domain_vision is not None and row.get('dense_workspace') and row.get('guard'):
            existing = prediction.get('pick_fallbacks', [])
            # Only propose extra IK plans at the same contact and closing axis.
            prediction['pick_fallbacks'] = [*existing, *geometry.approach_tilts(prediction['pick'])]
            status['adapted_rgb_attributes'] = not row.get('frozen_attributes_baseline', False)
        return {**status, **prediction, 'status': 'ready'}

    def predict(self, row):
        """Run one request and attach the wall time of each stage in milliseconds."""
        self.marks = [('start', time.perf_counter())]
        result = self.predict_stages(row)
        self.mark('end')
        timing = {stage: round(1000 * (now - before), 2)
                  for (_, before), (stage, now) in zip(self.marks, self.marks[1:])}
        timing['total'] = round(1000 * (self.marks[-1][1] - self.marks[0][1]), 2)
        return {**result, 'timing_ms': timing}

    def geometry_pose(self, frame, proposer, vision, proposals, indices, seed):
        """Pick and place poses from region geometry and training medians, without SmolVLA features.

        Position: centre of the selected pick region and of the selected tray.
        Height: median training contact height for the classified shape (pick) and median place height.
        Orientation: the same tilted top-down grasp as the geometric refiners, with the jaw closing
        across the principal axis of the region's foreground pixels on the table plane.
        """
        pick, place = indices
        region = proposals['pick'][pick]
        lab = rgb.workspace_lab(frame.rgb).astype(np.float32)
        feature = rgb.attributes.local_features(lab, frame.background_lab, region, 'pick')
        scores = vision['pick']['shape'].classify([feature['shape']])[0]
        shape = max(scores, key=scores.get) if scores else None
        heading = region_heading(proposer, lab, frame.background_lab, region)
        pick_xy = np.asarray(region['xy_m'], dtype=float)
        place_xy = np.asarray(proposals['place'][place]['xy_m'], dtype=float)
        pick_z = self.pose_prior['pick_z'].get(shape, self.pose_prior['pick_z_all'])
        pick_pose = np.r_[pick_xy, pick_z, evening_grasp.orient(heading, pick_xy)]
        place_pose = np.r_[place_xy, self.pose_prior['place_z'], evening_grasp.orient(heading, place_xy)]
        prediction = rgb.prediction_row(seed, [(pick, pick_pose), (place, place_pose)])
        prediction['geometry_pose'] = {'shape': shape, 'heading_deg': heading}
        return prediction

    def predict_stages(self, row):
        task = row['task']
        guarded = row.get('guard', False)
        image_only = bool(row.get('image_only_baseline'))
        group = row.get('group', False)
        side = None
        if image_only:
            if not guarded or not row.get('dense_workspace') or group:
                return {'status': 'invalid-command'}
            task = 'Pick up the object and put it into the tray.'
        if guarded and not image_only:
            task, group, error = live_commands.check(task, group)
            if error:
                return {'status': error, 'normalised_task': task}
            side = live_commands.pick_side(task)
            if side and (side == 'conflict' or group or not row.get('dense_workspace')):
                return {'status': 'invalid-command', 'normalised_task': task}
        self.mark('parse')
        frame = rgb.calibrated_row(self.data, row, self.processor, 'calibrated')
        self.mark('frame')
        proposer = self.proposer
        use_adapted_attributes = (guarded and row.get('dense_workspace') and self.domain_vision
                                  and not row.get('frozen_attributes_baseline'))
        vision = self.domain_vision if use_adapted_attributes else self.vision
        if guarded and row.get('dense_workspace'):
            if 'workspace_calibration' in row:
                proposer = dense_regions.calibrated_proposer(json.dumps(row['workspace_calibration'], sort_keys=True))
            tray_calibration = proposer
            proposer = copy(proposer)
            proposer.background_lab = frame.background_lab
            lab = rgb.workspace_lab(frame.rgb).astype(np.float32)
            proposals = {'pick': dense_regions.pick_regions(proposer, lab),
                         'place': dense_regions.place_regions(tray_calibration, lab)}
            indices = [None, None]
        else:
            proposals, indices = rgb.choose(proposer, frame, vision, self.language, task, 'pick-and-place')
        self.mark('proposals')
        status = {'candidate_counts': {role: len(values) for role, values in proposals.items()}}
        roofs = {}
        if image_only:
            for i, (role, point) in enumerate(zip(rgb.PHASES, ((0., -.04), (0., -.20)), strict=True)):
                if not proposals[role]:
                    return {**status, 'status': 'none-visible' if role == 'pick' else 'no-tray'}
                indices[i] = min(range(len(proposals[role])),
                                 key=lambda j: np.linalg.norm(np.asarray(proposals[role][j]['xy_m']) - point))
            status['selector'] = 'image-only-spatial-prior'
        if guarded and not image_only:
            if not proposals['pick']:
                return {**status, 'status': 'none-visible'}
            if not proposals['place']:
                return {**status, 'status': 'no-tray'}
            status['normalised_task'] = task
            lab = rgb.workspace_lab(frame.rgb).astype(np.float32)
            for i, (role, requested) in enumerate(zip(rgb.PHASES, live_commands.requested_attributes(task), strict=True)):
                regions = proposals[role]
                features = [rgb.attributes.local_features(lab, frame.background_lab, region, role) for region in regions]
                visual = rgb.attributes.visual_scores(vision[role], features)
                if role == 'pick':
                    if row.get('measured_prisms'):
                        for index, region in enumerate(regions):
                            fit = geometry.roof(proposer, frame, region)
                            if fit:
                                roofs[index] = fit
                                visual['shape'][index] = {'triangular prism': fit[1]}
                    status['roof_indices'] = list(roofs)
                    if requested.get('shape') == 'cylinder':
                        for j, region in enumerate(regions):
                            if (j not in roofs and visual['colour'][j].get('natural', 0) >= .60
                                    and geometry.round_column(proposer, frame, region)):
                                visual['shape'][j] = {'cylinder': 1.0}
                                status.setdefault('column_indices', []).append(j)
                evidence = {k: grounding.attribute_probabilities(role, regions, visual, k, v)
                            for k, v in requested.items()}
                probs = np.minimum.reduce(list(evidence.values()))
                status[f'{role}_match_scores'] = probs.round(4).tolist()
                strong = np.flatnonzero(probs >= (0.60 if role == 'pick' else 0.48))
                if role == 'pick' and group and row.get('group_preflight'):
                    blocked = row.get('excluded_pick_xy', [])
                    strong = np.asarray([int(j) for j in strong
                                         if all(np.linalg.norm(np.asarray(regions[j]['xy_m']) - point) > .024
                                                for point in blocked)], dtype=int)
                if (role == 'pick' and requested == {'colour': 'yellow'} and not group
                        and not len(strong) and np.count_nonzero(probs >= .30) == 1):
                    supported = [j for j, region in enumerate(regions) if geometry.yellow(frame.rgb, region)]
                    if supported == [int(np.argmax(probs))] and max(probs) >= .40:
                        strong = np.asarray(supported)
                        status['colour_check'] = 'unique-yellow-rgb'
                if role == 'pick' and row.get('dense_workspace') and not group and not side and not len(strong):
                    confirmed = geometry.confirm_colour(frame, regions, requested, evidence)
                    if confirmed is not None:
                        strong = np.asarray([confirmed])
                        status['colour_check'] = 'unique-painted-rgb'
                if not len(strong):
                    rejection = 'ambiguous' if max(probs) >= 0.30 else ('none-visible' if role == 'pick' else 'no-tray')
                    return {**status, 'status': rejection}
                if role == 'pick' and side:
                    selected = dense_regions.directional_pick(regions, probs, side)
                    if selected is None:
                        return {**status, 'status': 'ambiguous'}
                    indices[i] = selected
                    continue
                if (role == 'place' or not group) and np.count_nonzero(probs >= 0.38) > 1:
                    return {**status, 'status': 'ambiguous'}
                if indices[i] not in strong:
                    scores = rgb.attributes.rank(*self.language.query(task), role, visual, len(features))
                    scores = grounding.rerank(task, role, regions, visual, scores, include_pick=True)
                    indices[i] = int(strong[np.argmax(scores[strong])])
        self.mark('selection')
        if None in indices:
            return {**status, 'status': 'missing-region'}
        if row.get('geometry_pose_baseline'):
            # Ablation: replace the learned pose head with a pose built from the selected regions only.
            prediction = self.geometry_pose(frame, proposer, vision, proposals, indices, row['seed'])
            status['pose_source'] = 'geometry-baseline'
        else:
            self.encoder.features.scenes.clear()  # The temporary PNG path is reused for each live frame.
            self.encoder.features.encoder.images.clear()
            rgb.write_image(self.frame, frame.rgb)
            sample = {'seed': row['seed'], 'task': task, 'initial_rgb': {'workspace': str(self.frame)},
                      **{f'{role}_regions': values for role, values in proposals.items()}}
            prediction = rgb.prediction_row(row['seed'], self.encoder.predict([sample], [indices])[0])
            status['pose_source'] = 'pose-head'
        self.mark('pose')
        if prediction['pick'] is None or prediction['place'] is None:
            return {**status, 'status': 'missing-pose'}
        pick, place = indices
        status['pick_xy_m'] = list(proposals['pick'][pick]['xy_m'])
        status['place_xy_m'] = list(proposals['place'][place]['xy_m'])
        status['tray_slots_m'] = proposals['place'][place]['slot_xy_m']
        # Same order as robust_input -> prism_confirm -> wood_confirm for the frozen variant.
        if guarded:
            lab = rgb.workspace_lab(frame.rgb).astype(np.float32)
            fit = roofs.get(pick)
            if fit is None and pick not in status.get('column_indices', []):
                region = proposals['pick'][pick]
                feature = rgb.attributes.local_features(lab, frame.background_lab, region, 'pick')
                shape = vision['pick']['shape'].classify([feature['shape']])[0]
                if shape.get('cuboid', 0.) >= .80:
                    fit = geometry.small_box(proposer, frame, region)
            correction = geometry.adjust(prediction, fit, pick in roofs)
            if correction:
                return self.finalize_prediction(row, {**status, 'geometry': correction}, prediction)
        status['contact'] = evening_grasp.refine(
            proposer, frame, vision['pick'], proposals['pick'][pick], prediction,
            'pose', self.height, reachability=True)
        status['prism'] = prism_grasp.refine(
            proposer, frame, vision['pick'], proposals['pick'][pick], prediction)
        if not status['prism']['applied']:
            prediction, status['wood'] = wood_grasp.refine(
                proposer, frame, vision, proposals, indices, task, prediction, large_only=True)
        return self.finalize_prediction(row, status, prediction)


def geometry_pose_prior(training_rows):
    """Median training heights for the geometry-only pose baseline."""
    rows = [row for row in training_rows if row['split'] == 'train' and row['pick_index'] is not None]
    by_shape = {}
    for row in rows:
        shape = row['pick_regions'][row['pick_index']]['audit_attributes'].get('shape')
        by_shape.setdefault(shape, []).append(row['pick']['tcp_world_xyz_m_rotvec_rad'][2])
    return {'pick_z': {shape: float(np.median(values)) for shape, values in by_shape.items()},
            'pick_z_all': float(np.median([row['pick']['tcp_world_xyz_m_rotvec_rad'][2] for row in rows])),
            'place_z': float(np.median([row['place']['tcp_world_xyz_m_rotvec_rad'][2] for row in rows]))}


def region_heading(proposer, lab, background_lab, region):
    """Principal axis (degrees, 0 to 180) of a region's foreground pixels projected onto the table."""
    x, y, w, h = region['box_xywh_px']
    delta = lab[y:y + h, x:x + w] - background_lab[y:y + h, x:x + w]
    mask = ((np.linalg.norm(delta, axis=-1) >= 20) | (np.linalg.norm(delta[..., 1:], axis=-1) >= 13))
    v, u = np.nonzero(mask)
    if len(u) < 3:
        return 0.0
    xy = proposer.pixel_to_plane(np.stack((u + x, v + y), axis=-1).astype(float), PICK_PLANE_Z)
    centred = xy - xy.mean(axis=0)
    _, vectors = np.linalg.eigh(centred.T @ centred)
    major = vectors[:, -1]
    return float(np.degrees(np.arctan2(major[1], major[0])) % 180.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--regions', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    protocol = sys.stdout
    with TemporaryDirectory(prefix='vla-live-model-') as location, redirect_stdout(sys.stderr):
        model = Policy(args.data, args.regions, Path(location), args.device)
        print(json.dumps({'status': 'worker-ready'}), file=protocol, flush=True)
        for line in sys.stdin:
            request_seed = None
            try:
                row = json.loads(line)
                request_seed = row['seed']
                result = model.predict(row)
                reply = json.dumps({**result, 'request_seed': request_seed}, allow_nan=False)
            except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
                traceback.print_exc()
                reply = json.dumps({'status': 'inference-error', 'error': str(exc), 'request_seed': request_seed})
            print(reply, file=protocol, flush=True)


if __name__ == '__main__':
    main()
