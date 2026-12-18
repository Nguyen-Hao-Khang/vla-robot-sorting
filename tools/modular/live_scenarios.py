"""Validate and run new tabletop scenes through the graphical live policy."""
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import select
import shutil
import sys
from unittest.mock import patch

import numpy as np

MATERIALS = {
    'white': (223, 221, 215), 'grey': (127, 127, 125), 'black': (58, 58, 56),
    'light-wood': (178, 153, 122), 'medium-wood': (140, 113, 85), 'dark-wood': (98, 77, 62),
}
LIGHTS = {
    'diffuse': (.49, .40, (0, .25, -1), (1, 1, 1)),
    'window-left': (.29, .66, (-.82, .45, -1), (.91, 1, 1.09)),
    'window-right': (.31, .63, (.82, .45, -1), (.91, 1, 1.09)),
    'warm': (.38, .54, (.25, -.35, -1), (1.17, 1, .78)),
    'mixed': (.30, .66, (-.65, -.45, -1), (1.13, 1, .82)),
}
COUNTS = (4, 4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1)
ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, low, high, description):
    require(type(value) in (float, int) and math.isfinite(value) and low <= value <= high,
            f'{description} must be within [{low}, {high}]')
    return float(value)


def arrange(rng, dims, training_band=False):
    """Generate single-layer placements using footprint bounds and clearance."""
    ordered = sorted(dims, key=lambda key: -math.hypot(*dims[key][:2]))
    radii = {key: math.hypot(*dims[key][:2]) for key in ordered}
    for _ in range(250):
        placed = {}
        for key in ordered:
            radius = radii[key]
            for _ in range(180):
                x_limit = min(.22, .252 - radius) if training_band else .252 - radius
                y_min = max(-.07, -.108 + radius) if training_band else -.108 + radius
                y_max = .01 if training_band else .164 - radius
                x = rng.uniform(-x_limit, x_limit)
                y = rng.uniform(y_min, y_max)
                if all(math.dist((x, y), pose[:2]) >= radius + radii[other] + .005
                       for other, pose in placed.items()):
                    placed[key] = (x, y, rng.uniform(-math.pi, math.pi))
                    break
            if key not in placed:
                break
        if len(placed) == len(ordered):
            return placed
    raise ValueError('Packing failed. Reduce clutter or choose a new development seed.')


def compile_card(card, te):
    """Compile a reusable scene, validating metadata before loading a renderer."""
    st = te.st
    name = card['id']
    require(isinstance(name, str) and ID.fullmatch(name), 'Invalid card ID')
    seed = int(number(card['seed'], 0, 999999999, f'{name} seed'))
    require(seed == card['seed'], f'{name} seed must be an integer')
    rng = random.Random(seed)
    pieces = card['objects']
    require(1 <= len(pieces) <= 22, f'{name}: expected 1 to 22 pieces')
    require(card['surface'] in MATERIALS and card['light'] in LIGHTS, f'{name}: unknown appearance')
    require(card.get('camera', 'nominal') in ('nominal', 'shift', 'rectified'), f'{name}: unknown camera mode')
    for flag in ('sensor', 'measured_prisms', 'training_band', 'optics'):
        require(type(card.get(flag, False)) is bool, f'{name}: {flag} must be true or false')
    number(card.get('mass_scale', 1.), .8, 1.25, 'mass scale')
    number(card.get('friction_scale', 1.), .65, 1.1, 'grip friction scale')
    if 'camera_shift_mm' in card:
        axes = card['camera_shift_mm']
        require(len(axes) == 3 and card.get('camera') in ('shift', 'rectified'), 'Invalid camera perturbation')
        for value, limit in zip(axes, (25, 16, 15), strict=True):
            number(value, -limit, limit, 'camera translation mm')
    number(card.get('camera_aim_y_mm', 0.), -15, 15, 'camera aim offset mm')
    counts = Counter()
    dims = {}
    for item in pieces:
        key = item['id']
        model = item['kit']
        require(isinstance(key, str) and ID.fullmatch(key) and key not in dims, f'{name}: invalid object ID')
        require(type(model) is int and 1 <= model <= len(COUNTS), f'{name}: invalid kit index')
        counts[model] += 1
        require(counts[model] <= COUNTS[model-1], f'{name}: kit inventory exceeded at K{model:02d}')
        shape, size, _ = st.KIT_V0_CATALOGUE[model-1]
        dims[key] = st.KIT_V0_DIMS[shape, size]
    has_pose = ['pose' in item for item in pieces]
    require(all(has_pose) or not any(has_pose), f'{name}: supply every pose or omit all poses')
    if all(has_pose):
        poses = {}
        for item in pieces:
            x, y, yaw = item['pose']
            radius = math.hypot(*dims[item['id']][:2])
            x = number(x, -.252 + radius, .252 - radius, 'object x')
            y = number(y, -.108 + radius, .164 - radius, 'object y')
            yaw = number(yaw, -math.pi, math.pi, 'object yaw')
            require(all(math.dist((x, y), pose[:2]) >= radius + math.hypot(*dims[k][:2]) + .005
                        for k, pose in poses.items()), f'{name}: object clearance too small')
            poses[item['id']] = (x, y, yaw)
    else:
        placement_rng = random.Random(int(number(card['placement_seed'], 0, 999999999, 'placement seed'))) \
            if 'placement_seed' in card else rng
        poses = arrange(placement_rng, dims, card.get('training_band', False))

    objects = []
    for item in pieces:
        shape, size, colour = st.KIT_V0_CATALOGUE[item['kit']-1]
        x, y, angle = poses[item['id']]
        objects.append(st.SceneObject(item['id'], shape, colour, size, (x, y), angle, family='kit-v0'))

    bins = card['trays']
    require(len(bins) in (2, 3), f'{name}: expected two or three trays')
    anchors = st.CONTAINER_X[len(bins)]
    positions = ('left', 'middle', 'right') if len(bins) == 3 else ('left', 'right')
    trays = []
    tray_ids = set()
    for item, x, position in zip(bins, anchors, positions, strict=True):
        key = item['id']
        require(isinstance(key, str) and ID.fullmatch(key) and key not in tray_ids | dims.keys(),
                f'{name}: invalid tray ID')
        require(item['shape'] in st.INNER_HALF and item['depth'] in st.WALL_HEIGHT
                and item['colour'] in ('white', 'black', 'grey', 'brown'), f'{name}: invalid tray')
        dx = number(item.get('dx', rng.uniform(-.010, .010)), -.016, .016, 'tray dx')
        dy = number(item.get('dy', rng.uniform(-.006, .006)), -.012, .012, 'tray dy')
        trays.append(st.SceneContainer(key, item['colour'], item['shape'], item['depth'], position,
                                       (x + dx, -.20 + dy)))
        tray_ids.add(key)
    for left, right in zip(trays, trays[1:]):
        half_width = st.INNER_HALF[left.outline][0] + st.INNER_HALF[right.outline][0]
        require(right.xy[0] - left.xy[0] >= half_width + .020, f'{name}: tray rims too close')
    require(1 <= len(card['turns']) <= 8, f'{name}: expected one to eight turns')
    picked = set()
    occupancy = Counter()
    for turn in card['turns']:
        text = turn['text']
        require(isinstance(text, str) and 4 <= len(text.strip()) <= 240 and not text.lstrip().startswith('/'),
                f'{name}: invalid operator text')
        if 'refusal' in turn:
            require(turn['refusal'] in ('ambiguous', 'none-visible', 'no-tray', 'invalid-command')
                    and 'targets' not in turn and 'tray' not in turn, f'{name}: invalid refusal')
        else:
            targets = turn['targets']
            require(isinstance(targets, list) and 1 <= len(targets) <= 2 and len(set(targets)) == len(targets)
                    and set(targets) <= dims.keys() - picked and turn['tray'] in tray_ids, f'{name}: invalid gold goal')
            occupancy[turn['tray']] += len(targets)
            require(occupancy[turn['tray']] <= 2, f'{name}: two live slots per tray')
            picked.update(targets)
    scene = st.Scene(tuple(objects), tuple(trays))
    return te.EpisodePlan(seed, scene, st.Command('', 'en', 'object', (), trays[0].name, (), ('position', 'left')),
                          f'{seed}/live-scenario', ''), poses


def load(path, te):
    content = path.read_bytes()
    manifest = json.loads(content)
    require(manifest['version'] == 1, 'Expected manifest version 1')
    require(manifest['purpose'] in ('development', 'blind', 'holdout'), 'Invalid manifest purpose')
    cards = manifest['cards']
    require(isinstance(cards, list) and cards, 'The manifest is empty')
    require(len({card['id'] for card in cards}) == len(cards), 'Duplicate card IDs')
    require(len({card['seed'] for card in cards}) == len(cards), 'Duplicate seeds')
    return content, manifest, [(card, *compile_card(card, te)) for card in cards]


def appearance_spec(appearance, seed, card):
    spec = appearance.appearance_spec('varied', seed)
    rng = random.Random(f'{seed}/live-appearance')
    ambient, key, direction, tint = LIGHTS[card['light']]
    spec['table_texture']['base_rgb'] = MATERIALS[card['surface']]
    spec['table_texture']['grain_gain'] = 1.0 if card['surface'].endswith('wood') else .13
    spec['ambient_rgb'] = [ambient * rng.uniform(.93, 1.07)] * 3
    spec['directional_rgb'] = [key * channel * rng.uniform(.94, 1.06) for channel in tint]
    spec['point_light_gains'] = [rng.uniform(.27, .48), rng.uniform(.27, .48)]
    spec['stress_direction'] = [direction[0] + rng.uniform(-.1, .1), direction[1], direction[2]]
    spec['surface'] = card['surface']
    spec['light'] = card['light']
    return spec


def overview_camera(spec):
    return replace(spec, position=(spec.position[0], spec.position[1], spec.position[2] + .14),
                   look_at=(spec.look_at[0], -.065, spec.look_at[2]))


def camera_recipe(camera):
    from twin_geometry import CameraModel

    model = CameraModel.from_spec(camera)
    return {'K': model.K.tolist(), 'R': model.R.tolist(), 'origin': model.t.tolist(),
            'size': [model.width, model.height]}


def rests_in_tray(twin, te, piece, tray_key, xyz, quat):
    from itertools import product
    from twin_geometry import quat_to_mat

    obj = twin.level.object(piece)
    tray = twin.level.container(tray_key)
    if obj.shape in ('halfcyl', 'prism'):
        vertices = np.asarray(te.ts.mesh_vertices(obj))
    elif obj.shape == 'cylinder':
        vertices = np.asarray([(obj.radius * math.cos(angle), obj.radius * math.sin(angle), z)
                               for angle in np.linspace(0, 2*math.pi, 36, endpoint=False)
                               for z in (-obj.half_height, obj.half_height)])
    else:
        half = obj.half_extents or (obj.radius, obj.radius, obj.half_height)
        vertices = np.asarray(list(product(*[(-dimension, dimension) for dimension in half])))
    world = vertices @ quat_to_mat(quat).T + xyz
    xy = world[:, :2] - tray.xy
    if tray.outline == 'round':
        inside = np.all(np.linalg.norm(xy, axis=1) <= tray.inner_half[0] + .002)
    else:
        inside = np.all(np.abs(xy) <= np.asarray(tray.inner_half) + .002)
    floor = te.ts.floor_top(tray, twin.table_top)
    return bool(inside and abs(world[:, 2].min() - floor) <= .008)


def score_turn(turn, record, initial, after, prior, tolerance=.015):
    rounds = record['rounds']
    if 'refusal' in turn:
        moved = any(math.dist(initial[key], after[key]) > .002 for key in initial)
        return record['status'] == turn['refusal'] and not any(step.get('stages') is not None for step in rounds) and not moved
    targets = set(turn['targets'])
    lifted = {name for step in rounds for name in step.get('result', {}).get('lifted', ())}
    if not targets <= lifted or any(record['final'][key] != turn['tray'] for key in targets):
        return False
    if any(record['final'][key] != tray for key, tray in prior.items()):
        return False
    if any(record['final'][key] != 'table' or math.dist(initial[key], after[key]) > tolerance
           for key in initial.keys() - targets - prior.keys()):
        return False
    motion = [step['result'] for step in rounds if 'result' in step]
    return bool(motion and motion[-1].get('gripper_released')
                and record['status'] in ('deposited', 'none-visible')
                and not any(any(result.get(key) for key in
                                ('execution_error', 'safety_stop', 'time_limit_reached', 'action_budget_exhausted'))
                            for result in motion))


def operator_prompt(session, text, paraphrase=False):
    request = 'Use your own words for this goal, or /quit' if paraphrase else 'Enter the frozen command or /quit'
    print(f'{request}: {text}', flush=True)
    while True:
        while not select.select([sys.stdin], [], [], .04)[0]:
            session.render()
        line = sys.stdin.readline()
        if not line or line.strip() == '/quit':
            return None
        submitted = line.strip()
        if submitted == text or (paraphrase and 4 <= len(submitted) <= 240 and not submitted.startswith('/')):
            return submitted
        print('Invalid input or text does not match the frozen card. Enter it verbatim or /quit.', flush=True)


def reset_card(session, te, card, plan, poses):
    session.scenario = card
    profile = {'nominal': 'reference', 'shift': 'camera-25',
               'rectified': 'camera-25-rectified'}[card.get('camera', 'nominal')]
    with patch.object(te.ts, 'jittered_spawns', lambda *_: poses.copy()):
        session.reset(te, plan, profile, plan.seed)
    return profile


def finish_card(session, worker, te, tk, de, card, plan, poses, results, operator):
    profile = reset_card(session, te, card, plan, poses)
    return run_turns(session, worker, te, tk, de, card, plan, poses, results, operator, profile)


def run(session, worker, te, tk, de, *, manifest_path, operator=False):
    content, manifest, cases = load(manifest_path, te)
    out = session.args.out
    (out / 'scenario-manifest.json').write_bytes(content)
    image_only = os.getenv('VRS_LIVE_IMAGE_BASELINE') == '1'
    frozen_attributes = os.getenv('VRS_LIVE_FROZEN_ATTRIBUTES') == '1'
    geometry_pose = os.getenv('VRS_LIVE_GEOMETRY_POSE') == '1'
    require(image_only + frozen_attributes + geometry_pose <= 1, 'Choose one baseline per run')
    policy_mode = ('image-only' if image_only else 'frozen-attributes' if frozen_attributes
                   else 'geometry-pose' if geometry_pose else 'language')
    (out / 'scenario-protocol.json').write_text(json.dumps({
        'manifest_sha256': hashlib.sha256(content).hexdigest(), 'purpose': manifest['purpose'],
        'operator': operator, 'headless': session.display is None, 'device': getattr(session.args, 'device', None),
        'operator_paraphrase': operator and os.getenv('VRS_SCENARIO_PARAPHRASE') == '1',
        'policy_mode': policy_mode,
        'group_reacquisition': os.getenv('VRS_GROUP_REACQUIRE') == '1',
        'group_preflight': os.getenv('VRS_GROUP_PREFLIGHT') == '1',
        'planned_turns': sum(len(card['turns']) for card, _, _ in cases),
        'planned_positive': sum('refusal' not in turn for card, _, _ in cases for turn in card['turns']),
        'planned_negative': sum('refusal' in turn for card, _, _ in cases for turn in card['turns']),
    }, indent=2), encoding='ascii')
    results = out / 'scenario-results.jsonl'
    print(f'SCENARIOS {len(cases)} | {manifest["purpose"]}', flush=True)
    for card, plan, poses in cases:
        if shutil.disk_usage(out).free < 512 * 1024**2:
            raise OSError('DATA free space dropped below 512 MiB')
        with ExitStack() as stack:
            if card.get('measured_prisms'):
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'vla-sim-next'))
                from sim import geometry_overlay

                stack.enter_context(geometry_overlay(te, te.ts))
            if card.get('friction_scale', 1.) != 1.:
                grip_friction = te.ts.grip_friction
                scale = card['friction_scale']
                stack.enter_context(patch.object(te.ts, 'grip_friction', lambda obj: scale * grip_friction(obj)))
            if finish_card(session, worker, te, tk, de, card, plan, poses, results, operator) is False:
                return


def positive_diagnostics(turn, record, before, twin):
    rounds = record['rounds']
    first = rounds[0]['prediction'] if rounds else {}
    targets = set(turn['targets'])
    observed_lifts = {name for item in rounds for name in item.get('result', {}).get('lifted', ())}
    picked = first.get('pick_xy_m')
    placed = first.get('place_xy_m')
    eligible = {name: xyz for name, xyz in before.items()
                if rounds and rounds[0]['before'].get(name) == 'table'}
    nearest = min(eligible, key=lambda name: math.dist(picked, eligible[name][:2])) if picked and eligible else None
    return {
        'first_correct_pick_region': nearest in targets and math.dist(picked, before[nearest][:2]) <= .035,
        'first_correct_tray_region': placed is not None and math.dist(placed, twin.level.container(turn['tray']).xy) <= .045,
        'all_targets_lifted': targets <= observed_lifts,
        'unexpected_lift': bool(observed_lifts - targets),
        'motion_started': any('stages' in item for item in rounds),
    }


def run_turns(session, worker, te, tk, de, card, plan, poses, results, operator, profile):
    import native
    from live_commands import GROUP

    initial = session.twin.objects_xyz()
    if set(initial) != set(poses) or any(math.dist(initial[key][:2], pose[:2]) > .012
                                         for key, pose in poses.items()):
        raise ValueError(f'Invalid initial placement after settling: {card["id"]}')
    if session.display:
        session.check_display(card['id'], 1.0)
    prior = {}
    for index, turn in enumerate(card['turns'], start=1):
        text = turn['text'].strip()
        label = f'{card["id"]}.{index}'
        negative = 'refusal' in turn
        envelope = {'id': label, 'scene': card['id'], 'seed': plan.seed, 'text': text,
                    'density': len(poses), 'condition': profile, 'negative': negative,
                    'cohort': card.get('cohort', 'development'), 'language': turn.get('language', 'unspecified'),
                    'expected': {key: turn[key] for key in ('targets', 'tray', 'refusal') if key in turn},
                    'requested_initial_poses': poses if index == 1 else None}
        if operator:
            submitted = operator_prompt(session, text, os.getenv('VRS_SCENARIO_PARAPHRASE') == '1')
            if submitted is None:
                return False
            envelope['declared_text'] = text
            text = submitted
        print(f'{label} {text}', flush=True)
        before = session.twin.objects_xyz()
        record = session.run(worker, te, tk, de, plan, text, bool(GROUP.search(text)), retain_slots=True)
        after = session.twin.objects_xyz()
        placements = {}
        if not negative and any('result' in step for step in record['rounds']):
            session.twin._settle(60)
            settled = session.twin.objects_xyz()
            # SAPIEN returns single-precision NumPy scalars in its quaternion tuples.
            rotations = {name: [float(component) for component in quat]
                         for name, quat in session.twin.orientations().items()}
            record['final'] = te.locations(session.twin)
            for key, tray in {**prior, **dict.fromkeys(turn['targets'], turn['tray'])}.items():
                placements[key] = (math.dist(after[key], settled[key]) <= .004
                                   and rests_in_tray(session.twin, te, key, tray, settled[key], rotations[key]))
            after = settled
        success = score_turn(turn, record, before, after, prior) and (negative or bool(placements) and all(placements.values()))
        if not negative and all('prediction' in item for item in record['rounds']):
            record['diagnostics'] = positive_diagnostics(turn, record, before, session.twin)
        record['resting_inside'] = placements
        if placements:
            record['after_quaternions'] = rotations
        native.append(results, {**envelope, **record, 'success': success, 'before_xyz': before, 'after_xyz': after})
        print(f'{label} {"PASS" if success else "FAIL"} {record["status"]}', flush=True)
        if record['status'] == 'operator-stop':
            return False
        if success and not negative:
            prior.update(dict.fromkeys(turn['targets'], turn['tray']))
        if not success and (not negative or record.get('status') == 'operator-stop'
                            or any(step.get('stages') is not None for step in record['rounds'])):
            for later, skipped in enumerate(card['turns'][index:], start=index+1):
                native.append(results, {'id': f'{card["id"]}.{later}', 'scene': card['id'],
                                        'text': skipped['text'], 'negative': 'refusal' in skipped,
                                        'cohort': card.get('cohort', 'development'),
                                        'language': skipped.get('language', 'unspecified'),
                                        'status': 'sequence-blocked', 'success': False})
            break
