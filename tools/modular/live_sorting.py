"""Run the frozen wood-kit policy in SAPIEN with typed commands or a fixed stress suite."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
import gc
import json
import hashlib
import os
from pathlib import Path
from queue import Empty, Queue
import random
import select
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
import traceback
from unittest.mock import patch
import unicodedata

import numpy as np

import native
import native_appearance as appearance
import live_commands

PACKAGE = Path(__file__).resolve().parent
PROFILES = ('reference', 'reference-live', 'prism', 'tabletop', 'lighting', 'camera-10', 'camera-25', 'camera-45',
            'camera-25-rectified', 'tray-jitter', 'wood-colour', 'sensor', 'contact', 'combined')
GROUP = live_commands.GROUP


class StopDemo(KeyboardInterrupt):
    pass


class SceneError(RuntimeError):
    """A setup failure invalidates the current session, not an individual score."""


def fatal_runtime_error(exc):
    text = str(exc).lower()
    return isinstance(exc, SceneError) or 'out of memory' in text or 'vulkan' in text


def interpreter_path(path):
    # Passing the venv symlink itself lets Python locate the adjacent pyvenv.cfg.
    return Path(os.path.abspath(os.path.expanduser(path)))


class Worker:
    def __init__(self, args):
        self.log_path = args.out / 'model.log'
        self.log = self.log_path.open('w', encoding='utf8')
        self.process = subprocess.Popen(
            [str(args.model_python), '-B', '-u', str(PACKAGE / 'live_policy.py'),
             '--data', str(args.data), '--regions', str(PACKAGE / 'region-windows'), '--device', args.device],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, encoding='utf8',
        )
        self.lines = Queue()
        Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def wait(self, render, seconds=90):
        deadline = monotonic() + seconds
        while monotonic() < deadline:
            try:
                line = self.lines.get(timeout=0.04)
            except Empty:
                render()
                continue
            if line is None:
                details = self.log_path.read_text(encoding='utf8', errors='replace').splitlines()
                raise RuntimeError(f'Model Python {self.process.args[0]} exited. ' + ' '.join(details[-4:]))
            try:
                reply = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(reply, dict) and 'status' in reply:
                return reply
        raise TimeoutError('Model response timed out. See model.log.')

    def predict(self, row, render):
        try:
            self.process.stdin.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            self.process.stdin.flush()
            reply = self.wait(render, seconds=180)
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            raise SceneError(f'Model request failed: {exc}') from exc
        if reply.get('request_seed') != row['seed']:
            raise SceneError(f"Model reply does not match request {row['seed']}")
        if reply['status'] == 'inference-error':
            raise SceneError(f"Model inference failed: {reply.get('error', 'See model.log.')}")
        if reply['status'] == 'ready':
            try:
                for key, length in (('pick', 6), ('place', 6), ('pick_xy_m', 2), ('place_xy_m', 2)):
                    values = np.asarray(reply[key], dtype=float)
                    if values.shape != (length,) or not np.isfinite(values).all():
                        raise ValueError(f'Invalid {key} shape or non-finite values')
                if row.get('group'):
                    slots = np.asarray(reply['tray_slots_m'], dtype=float)
                    if slots.ndim != 2 or not len(slots) or slots.shape[1] != 2 or not np.isfinite(slots).all():
                        raise ValueError('Invalid tray slots')
                for option in reply.get('pick_fallbacks', ()):
                    native.pose_values(option)
            except (KeyError, TypeError, ValueError) as exc:
                raise SceneError(f'Malformed model action response: {exc}') from exc
        return reply

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()


def table_rectification(camera, shifted, table_top):
    import cv2
    from twin_geometry import CameraModel

    corners = [(x, y, table_top) for x, y in ((-.25, -.27), (.25, -.27), (.25, .10), (-.25, .10))]

    def pixels(config):
        model = CameraModel.from_spec(config)
        scale = np.asarray(native.SIZE) / [config.width, config.height]
        return (np.asarray([model.project(point) for point in corners]) * scale).astype(np.float32)

    return cv2.getPerspectiveTransform(pixels(shifted), pixels(camera))


def stress_scene(twin, profile, layout_seed, directory, scenario=None):
    spec = appearance.appearance_spec('varied' if profile != 'clean' else 'clean', layout_seed)
    if scenario is not None:
        from live_scenarios import appearance_spec

        spec = appearance_spec(appearance, layout_seed, scenario)
    spec['profile'] = profile
    if profile in ('tabletop', 'combined'):
        spec['table_texture'].update(base_rgb=[148, 113, 78] if layout_seed % 2 else [177, 174, 161], period_px=17)
    if profile in ('lighting', 'combined'):
        spec['ambient_rgb'] = [0.26, 0.23, 0.20]
        spec['directional_rgb'] = [0.70, 0.62, 0.50]
    if scenario is None:
        appearance.apply_appearance(twin, spec, directory)
    else:
        original_texture = appearance.texture_rgb

        def texture(recipe):
            base = np.asarray(recipe['base_rgb'])
            return np.uint8(np.clip(base + recipe['grain_gain'] * (original_texture(recipe)-base), 0, 255))

        with patch.object(appearance, 'texture_rgb', texture):
            appearance.apply_appearance(twin, spec, directory)
    if scenario is not None or profile in ('lighting', 'combined'):
        import sapien

        direction = spec.get('stress_direction', [0.8 if layout_seed % 2 else -0.8, 0.5, -1.0])
        # The RoboTwin raster scene already owns one shadow-casting directional light.
        light, = twin.task.direction_light_lst
        light.pose = sapien.Pose(light.pose.p, sapien.math.shortest_rotation([1, 0, 0], direction))
        spec['stress_direction'] = direction
    if scenario is not None:
        import sapien
        from live_scenarios import camera_recipe, overview_camera

        nominal = overview_camera(twin.camera_spec)
        actual = nominal
        if scenario.get('camera', 'nominal') != 'nominal':
            default_dx = random.Random(f'{layout_seed}/camera-side').choice((-1, 1)) * 25
            offset = np.asarray(scenario.get('camera_shift_mm', [default_dx, 0, 0]), dtype=float) / 1000
            aim = scenario.get('camera_aim_y_mm', 0.) / 1000
            actual = replace(nominal, position=tuple(np.asarray(nominal.position) + offset),
                             look_at=(nominal.look_at[0], nominal.look_at[1] + aim, nominal.look_at[2]))
            spec['workspace_camera_offset_m'] = offset.tolist()
            spec['workspace_camera_aim_offset_m'] = aim
        twin.workspace_camera.entity.set_pose(sapien.Pose(list(actual.position), list(actual.quaternion)))
        spec['workspace_calibration'] = camera_recipe(actual if scenario.get('camera') == 'rectified' else nominal)
        spec['camera_calibrated_for_actual_pose'] = scenario.get('camera') != 'shift'
    elif profile.startswith('camera-') or profile == 'combined':
        import sapien

        camera = twin.camera_spec
        magnitude = 25 if profile == 'combined' else int(profile.split('-')[1])
        rng = random.Random(f'{layout_seed}/camera-side')
        dx = rng.choice((-1, 1)) * magnitude / 1000
        position = (camera.position[0] + dx, *camera.position[1:])
        shifted = replace(camera, position=position)
        twin.workspace_camera.entity.set_pose(sapien.Pose(list(position), list(shifted.quaternion)))
        spec['workspace_camera_shift_m'] = dx
        if profile.endswith('rectified'):
            spec['frame_to_model_px'] = table_rectification(camera, shifted, twin.table_top).tolist()
    if profile in ('sensor', 'combined') or (scenario is not None and scenario.get('sensor')):
        spec['sensor_effects'] = {'rgb_gains': [0.91, 1.00, 1.12], 'noise_sigma': 2.0, 'blur_sigma': 0.6}
    if scenario is not None and scenario.get('optics'):
        from live_optics import optics_recipe, zoom_calibration

        spec['optics'] = optics_recipe(layout_seed)
        if spec['camera_calibrated_for_actual_pose']:
            spec['workspace_calibration'] = zoom_calibration(spec['workspace_calibration'], spec['optics']['zoom'])
    return spec


class Session:
    def __init__(self, args, directory):
        from twin_console import Twin  # Available after native.imports.

        self.args, self.directory = args, directory
        self.twin = Twin(args.robotwin, native.BASE_SEED, 0, 'free', 1, headless=True)
        self.display = None
        self.scenario = None
        if args.mode in ('live', 'rehearsal') or (args.mode == 'scenarios' and not args.headless):
            from live_display import Display

            self.display = Display()
        self.scene_key = None
        self.blank_path = self.directory / 'blank-workspace.jpg'
        self.sequence = max((int(p.stem) for p in (args.out / 'policy-inputs').glob('*.jpg')
                             if p.stem.isdigit()), default=0)
        self.abort = False
        self.playback_speed = 1.0 if self.display else None
        self.tray_reservations = []

    def reset(self, te, plan, profile, layout_seed, expected=None):
        try:
            self.reset_scene(te, plan, profile, layout_seed, expected)
        except (ValueError, RuntimeError, OSError, AttributeError, TypeError) as exc:
            raise SceneError(f'Scene setup failed (seed {plan.seed}, profile {profile}): {exc}') from exc

    def reset_scene(self, te, plan, profile, layout_seed, expected):
        from twin_record import seed_everything

        self.abort = False
        self.camera_home = None
        self.tray_reservations.clear()
        key = (plan.scene, layout_seed, plan.layout_rng_seed, profile)
        same_scene = self.scene_key == key and self.twin.task is not None
        if same_scene:
            self.reset_layout(plan, expected, seed_everything)
            if self.display:
                self.display.stop = False
            self.render(force=True)
            return

        self.release_scene()
        level = te.st.to_level(plan.scene)
        if profile in ('tray-jitter', 'combined'):
            rng = random.Random(f'{layout_seed}/tray-jitter')
            trays = tuple(replace(tray, xy=(tray.xy[0] + rng.uniform(-0.015, 0.015),
                                          tray.xy[1] + rng.uniform(-0.012, 0.012))) for tray in level.containers)
            level = replace(level, containers=trays)
        if profile in ('wood-colour', 'combined'):
            rng = random.Random(f'{layout_seed}/wood-colour')
            objects = tuple(replace(obj, rgb=tuple(float(v) for v in np.clip(
                np.asarray(obj.rgb) * rng.uniform(.78, 1.04) * [1.07, .97, .90], 0, 1))) for obj in level.objects)
            level = replace(level, objects=objects)
        if profile in ('contact', 'combined'):
            level = replace(level, objects=tuple(replace(obj, mass=obj.mass * 1.25) for obj in level.objects))
        scene_recipe = getattr(self, 'scenario', None)
        if scene_recipe is not None and scene_recipe.get('mass_scale', 1.) != 1.:
            multiplier = scene_recipe['mass_scale']
            level = replace(level, objects=tuple(replace(obj, mass=obj.mass * multiplier) for obj in level.objects))
        self.twin.custom_level = level
        self.twin.setup()
        self.reset_layout(plan, expected, seed_everything)
        scene_recipe = getattr(self, 'scenario', None)
        if scene_recipe is None:
            self.appearance = stress_scene(self.twin, profile, layout_seed, self.directory)
        else:
            self.appearance = stress_scene(self.twin, profile, layout_seed, self.directory, scene_recipe)
            self.appearance['contact'] = {'mass_multiplier': scene_recipe.get('mass_scale', 1.),
                                          'object_friction_multiplier': scene_recipe.get('friction_scale', 1.)}
            self.appearance['measured_prisms'] = scene_recipe.get('measured_prisms', False)
        self.appearance['tray_xy_m'] = {item.name: item.xy for item in level.containers}
        if profile in ('contact', 'combined'):
            self.appearance['contact'] = {'mass_multiplier': 1.25, 'object_friction_multiplier': 0.65}
        if self.display:
            self.display.attach(self.twin)
        # Capture the same viewer overlays and sensor response as the policy input.
        blank = self.sensor_frame(capture_blank(self.twin))
        appearance.save_rgb(self.blank_path, blank)
        self.scene_key = key
        print(f'SCENE_READY {layout_seed} {profile}', flush=True)

    def reset_layout(self, plan, expected, seed_everything):
        spawns = self.twin.reset_layout(random.Random(plan.layout_rng_seed))
        if expected is not None and native.layout_signature(spawns) != expected:
            raise ValueError('Live reset did not reproduce the pinned demo layout')
        seed_everything(f'eval/{plan.seed}')

    def render(self, force=False):
        if self.display and self.display.viewer is not None:
            self.display.render(self.twin, force)
            if self.display.viewer.closed:
                raise StopDemo('Viewer closed')

    def check_display(self, phase, seconds):
        try:
            viewer_frames, camera_frames = self.display.preflight(self.twin, seconds)
        except (RuntimeError, ValueError, OSError, AttributeError, KeyError) as exc:
            raise SceneError(f'Display preflight failed during {phase}: {exc}') from exc
        print(f'GUI_PREFLIGHT PASS {phase}: viewer={viewer_frames} workspace={camera_frames} wrist={camera_frames}',
              flush=True)

    def sensor_frame(self, frame):
        if self.appearance.get('optics'):
            from live_optics import transform

            return transform(frame, self.appearance['optics'])
        if self.appearance.get('sensor_effects'):
            import cv2

            noise = np.random.default_rng(self.appearance['layout_seed']).normal(0, 2.0, frame.shape)
            frame = cv2.GaussianBlur(np.uint8(np.clip(frame * [0.91, 1.00, 1.12] + noise, 0, 255)), (3, 3), 0.6)
        return frame

    def observe(self, text, group, guarded):
        self.sequence += 1
        frame = self.sensor_frame(appearance.workspace_rgb(self.twin))
        path = appearance.save_rgb(self.directory / 'workspace.jpg', frame)
        row = {'seed': self.sequence, 'task': text, 'group': group, 'guard': guarded,
               'initial_rgb': {'workspace': str(path)}, 'blank_rgb': {'workspace': str(self.blank_path)}}
        if getattr(self, 'scenario', None) is not None:
            row['dense_workspace'] = True
            row['workspace_calibration'] = self.appearance['workspace_calibration']
            if os.getenv('VRS_LIVE_IMAGE_BASELINE') == '1':
                row['image_only_baseline'] = True
            if os.getenv('VRS_LIVE_FROZEN_ATTRIBUTES') == '1':
                row['frozen_attributes_baseline'] = True
            if os.getenv('VRS_LIVE_GEOMETRY_POSE') == '1':
                row['geometry_pose_baseline'] = True
        row['measured_prisms'] = (self.appearance.get('measured_prisms', False)
                                  or self.appearance.get('profile') in ('prism', 'combined'))
        if 'frame_to_model_px' in self.appearance:
            row['frame_to_model_px'] = self.appearance['frame_to_model_px']
        return row

    def rollout(self, te, tk, de, plan, prediction, trace, prepared=None):
        twin = self.twin
        # The frozen controller takes a harness plan. An empty target set disables the
        # harness's ground-truth early-stop predicate. Only scoring sees expected objects.
        execution = replace(plan, command=replace(plan.command, targets=(), destination=twin.level.containers[0].name))
        state = te.measured_joint_state(twin.task.robot)
        run_actions = te.run_actions
        last_dispatch = None
        started = monotonic()

        def with_viewer(twin, plan, action, *args, **kwargs):
            def observed(state, images):
                nonlocal last_dispatch
                if self.display:
                    self.render()
                    if last_dispatch is not None and self.playback_speed is not None:
                        deadline = last_dispatch + 1.0 / (native.FPS * self.playback_speed)
                        while monotonic() < deadline and not self.display.stop:
                            sleep(min(.01, max(0., deadline - monotonic())))
                            self.render()
                    if self.display.stop:
                        self.abort = True
                        return None
                    last_dispatch = monotonic()
                return action(state, images)

            return run_actions(twin, plan, observed, *args, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(patch.object(te, 'run_actions', with_viewer))
            stack.enter_context(patch.object(twin.task, '_step_scene', twin.task._step_scene))
            if prepared is not None and state is not None and np.max(np.abs(prepared[0].start - state[:6])) < .002:
                stack.enter_context(patch.object(native, 'pick_plan', return_value=prepared))
            clock = te.StepClock(twin.task, twin.step_dt())
            result = native.rollout(twin, te, tk, de, clock, execution, state,
                                    prediction['pick'], prediction['place'], trace,
                                    pick_fallbacks=[native.pose_values(p) for p in prediction.get('pick_fallbacks', ())])
        return {**result, 'wall_motion_s': round(monotonic() - started, 3), 'display_speed': self.playback_speed}

    def select_feasible(self, worker, te, tk, de, observed, prediction, tray, slot):
        from live_group import plan_candidate

        attempted = []
        for _ in range(3):
            if prediction['status'] != 'ready' or np.linalg.norm(
                    np.asarray(prediction['place_xy_m']) - tray) > .020:
                break
            command = {**prediction, 'place': [*slot, *prediction['place'][2:]]}
            try:
                controller = plan_candidate(te, tk, de, self.twin, command)
                return command, controller, attempted
            except ValueError as exc:
                attempted.append({'xy_m': prediction['pick_xy_m'], 'error': str(exc)})
            request = {**observed, 'excluded_pick_xy': [*observed.get('excluded_pick_xy', []),
                                                        *(candidate['xy_m'] for candidate in attempted)]}
            prediction = worker.predict(request, self.render)
        return None, None, attempted

    def recapture_home(self, te, tk, de, plan):
        # Keep native scene resets and force_home out of a policy rollout.
        from live_reacquire import return_to_view_pose

        return return_to_view_pose(self, te, tk, de, plan, self.camera_home)

    def run(self, worker, te, tk, de, plan, text, group, guarded=True, retain_slots=False):
        twin = self.twin
        self.abort = False
        record = {'text': text, 'group': group, 'seed': plan.seed, 'appearance': self.appearance, 'rounds': []}
        selected_tray = None
        used_slots = self.tray_reservations if retain_slots else []
        use_slots = group or retain_slots
        park_enabled = os.getenv('VRS_GROUP_REACQUIRE') == '1'
        reobserve = park_enabled and group
        plan_group = group and guarded and os.getenv('VRS_GROUP_PREFLIGHT') == '1'
        removed = []
        if park_enabled and getattr(self, 'camera_home', None) is None:
            self.camera_home = te.measured_joint_state(twin.task.robot)
        for _ in range(6 if group else 1):
            before = te.locations(twin)
            observed = self.observe(text, group, guarded)
            if plan_group:
                observed.update(group_preflight=True, excluded_pick_xy=removed)
            workspace = observed.get('initial_rgb', {}).get('workspace')
            image_hash = hashlib.sha256(Path(workspace).read_bytes()).hexdigest() if workspace else None
            if workspace and self.args.mode in ('rehearsal', 'rehearsal-auto', 'scenarios'):
                archive = self.args.out / 'policy-inputs'
                archive.mkdir(exist_ok=True)
                stem = str(self.sequence)
                (archive / (stem + '.jpg')).write_bytes(Path(workspace).read_bytes())
                (archive / (stem + '-blank.jpg')).write_bytes(self.blank_path.read_bytes())
                record['input_prefix'] = record.get('input_prefix', []) + [stem]
            started = monotonic()
            prediction = worker.predict(observed, self.render)
            status = prediction['status']
            step = {'prediction': prediction, 'before': before, 'workspace_sha256': image_hash,
                    'predict_wall_s': round(monotonic() - started, 4)}
            record['rounds'].append(step)
            if status != 'ready':
                break
            tray = np.asarray(prediction['place_xy_m'])
            if selected_tray is not None and np.linalg.norm(tray - selected_tray) > 0.045:
                status = 'tray-changed'
                break
            selected_tray = tray
            if use_slots:
                if (getattr(self, 'scenario', None) is not None and not group
                        and all(np.linalg.norm(tray - used) >= .075 for used in used_slots)):
                    # A single deposit into an empty tray maximizes clearance from its rim.
                    slots = [tray.tolist()]
                else:
                    slots = [point for point in prediction['tray_slots_m']
                             if all(np.linalg.norm(np.asarray(point) - used) > 0.025 for used in used_slots)]
                if not slots:
                    status = 'tray-capacity'
                    break
                slot = min(slots, key=lambda point: np.linalg.norm(np.asarray(point) - prediction['place'][:2]))
                prediction = {**prediction, 'place': [*slot, *prediction['place'][2:]]}
                step['group_place_xy_m'] = slot
            prepared = None
            if plan_group:
                chosen, prepared, rejected = self.select_feasible(worker, te, tk, de, observed, prediction, tray, slot)
                step['preflight_rejects'] = rejected
                if chosen is None:
                    status = 'group-unreachable'
                    break
                prediction = chosen
                step['prediction'] = prediction
            trace = []
            step['stages'] = trace
            try:
                kwargs = {'prepared': prepared} if prepared is not None else {}
                started = monotonic()
                result = self.rollout(te, tk, de, plan, prediction, trace, **kwargs)
                step['rollout_wall_s'] = round(monotonic() - started, 4)
            except ValueError as exc:
                result = {'execution_error': str(exc)}
            if result.get('execution_error') and fatal_runtime_error(RuntimeError(result['execution_error'])):
                raise SceneError(result['execution_error'])
            after = te.locations(twin)
            step.update(result=result, after=after)
            deposited = any(before[name] == 'table' and location not in ('table', 'off table')
                            and name in result.get('lifted', ()) for name, location in after.items())
            if self.abort:
                status = 'operator-stop'
            elif any(result.get(key) for key in ('execution_error', 'safety_stop', 'time_limit_reached',
                                                 'action_budget_exhausted')):
                status = 'motion-stopped'
            elif not (deposited and result.get('gripper_released')):
                status = 'no-progress'
            else:
                if use_slots:
                    used_slots.append(np.asarray(slot))
                status = 'deposited'
                if plan_group:
                    removed.append(prediction['pick_xy_m'])
                if reobserve:
                    try:
                        step['reacquisition'] = self.recapture_home(te, tk, de, plan)
                    except (ValueError, RuntimeError) as exc:
                        step['reacquisition'] = {'execution_error': str(exc)}
                    reacquisition = step['reacquisition']
                    if self.abort:
                        status = 'operator-stop'
                        break
                    if any(reacquisition.get(key) for key in ('execution_error', 'safety_stop',
                                                              'time_limit_reached', 'action_budget_exhausted')):
                        status = 'reacquisition-stopped'
                        break
                continue
            break
        record.update(status=status, final=te.locations(twin))
        return record

    def release_scene(self):
        if self.display:
            self.display.detach()
        if self.twin.task is None:
            return
        self.twin.task.close_env()
        self.twin.task = None
        self.twin.workspace_camera = None
        self.twin.actors.clear()
        gc.collect()
        torch = sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def close(self):
        try:
            self.release_scene()
        finally:
            if self.display:
                self.display.close()


def capture_blank(twin):
    """Capture all three images through the same camera without advancing physics."""
    initial = appearance.workspace_rgb(twin).copy()
    entities = [wrapper.actor for wrapper in twin.actors.values()]
    if not entities:
        return initial
    # Warm up and copy each frame. Parking avoids changing render-component masks.
    initial = appearance.workspace_rgb(twin).copy()
    with appearance.parked_kit(entities):
        appearance.workspace_rgb(twin)
        blank = appearance.workspace_rgb(twin).copy()
    appearance.workspace_rgb(twin)
    restored = appearance.workspace_rgb(twin).copy()
    difference = np.abs(restored.astype(np.int16) - blank)
    restoration_error = float(np.mean(np.abs(initial.astype(np.int16) - restored)))
    if restoration_error > .3 or np.count_nonzero(difference.max(axis=2) > 10) < 30:
        raise SceneError(f'Workspace blank validation failed (restore error {restoration_error:.4f})')
    return blank


def score(record, plan, te, twin):
    command = plan.command
    final = record['final']
    initial = record['rounds'][0]['before']
    # Plan labels and simulator state are used here, after execution.
    dest = twin.level.container(command.destination)
    xyz = twin.objects_xyz()
    placed = [name for name in command.targets if initial[name] == 'table'
              and final[name] == command.destination
              and xyz[name][2] <= te.ts.floor_top(dest, twin.table_top) + twin.level.object(name).half_height + 0.01]
    intruders = [name for name, location in final.items() if location not in ('table', 'off table')
                 and initial[name] != location and name not in command.targets]
    lifted = [name for step in record['rounds'] for name in step.get('result', {}).get('lifted', ())]
    first = record['rounds'][0]['prediction']
    pick_hit = False
    if 'pick_xy_m' in first:
        point = np.asarray(first['pick_xy_m'])
        nearest = min(twin.level.objects, key=lambda obj: np.linalg.norm(point - initial_xy(record, obj.name)))
        pick_hit = nearest.name in command.targets and np.linalg.norm(point - initial_xy(record, nearest.name)) <= 0.035
    tray_hit = ('place_xy_m' in first and np.linalg.norm(np.asarray(first['place_xy_m']) - dest.xy) <= 0.045)
    complete = (len(placed) == len(command.targets) and set(placed).issubset(lifted) and not intruders
                and te.measured_gripper_opening(twin.task.robot) is not None
                and te.measured_gripper_opening(twin.task.robot) >= 0.9
                and record['status'] in ('deposited', 'none-visible'))
    return {'success': complete, 'correct_lift': bool(lifted and lifted[0] in command.targets),
            'pick_region_matches': bool(pick_hit), 'tray_region_matches': bool(tray_hit), 'placed': placed,
            'expected_targets': list(command.targets), 'expected_tray': command.destination, 'intruders': intruders}


def initial_xy(record, name):
    return np.asarray(record['initial_xyz'][name][:2])


def demo_cases(args, te, collector, batch2):
    selection = argparse.Namespace(data=args.data, case_manifest=PACKAGE / 'WOOD-DEMO-CASES.json', limit=None)
    return appearance.select_cases(selection, collector, batch2, te)[0]


def motion_preflight(session, worker, te, tk, de, case):
    entry, _, plan, _, expected = case
    try:
        session.reset(te, plan, 'clean', entry['layout_seed'], expected)
        initial = session.twin.objects_xyz()
        record = session.run(worker, te, tk, de, plan, plan.command.text, False, guarded=False)
        record['initial_xyz'] = initial
        record.update(score(record, plan, te, session.twin))
        native.append(session.args.out / 'motion-preflight.jsonl', record)
        round_result = record['rounds'][0]
        if record['status'] == 'operator-stop':
            raise StopDemo('Motion preflight stopped by the operator')
        if round_result['prediction']['status'] != 'ready' or not round_result.get('result', {}).get('nominal_episode_time_s'):
            raise SceneError(f"Smoke trial did not exercise the action path: {record['status']}; see motion-preflight.jsonl")
    except SceneError:
        raise
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise SceneError(f'Motion preflight failed: {exc}') from exc
    print(f"MOTION_PREFLIGHT PASS request, pose, and action path; task completed={record['success']}", flush=True)


def assay_cases(te):
    singles, groups = [], []
    for language, start in (('en', 931810000), ('vi', 931820000)):
        counts = {'prism': 0, 'other': 0}
        for seed in range(start, start + 100):
            plan = te.plan_episode(seed, language, 0, {}, 0, 'kit-v0')
            kind = 'prism' if 'triangular prism' in plan.command.targets[0] else 'other'
            if counts[kind] < 2:
                singles.append(plan)
                counts[kind] += 1
            if min(counts.values()) == 2:
                break
        counts_by_criterion = {'colour': 0, 'shape': 0, 'size': 0}
        for seed in range(start + 200, start + 1500):
            plan = te.plan_episode(seed, language, 1, {}, 0, 'kit-v0')
            command = plan.command
            criterion = command.object_reference[0][0]
            if len(command.targets) != 2 or counts_by_criterion[criterion] >= (2 if criterion == 'colour' else 1):
                continue
            dest = next(item for item in plan.scene.containers if item.name == command.destination)
            obj = te.st.describe_object(command.object_reference, language, definite=True).removeprefix('the ')
            tray = te.st.describe_container(command.container_reference, dest, language)
            plural = {'half cylinder': 'half cylinders', 'triangular prism': 'triangular prisms',
                      'cylinder': 'cylinders', 'cube': 'cubes', 'cuboid': 'cuboids'}.get(obj, f'{obj}s')
            phrase = f'H\xe3y g\u1eafp t\u1ea5t c\u1ea3 {obj} v\xe0o {tray}.' if language == 'vi' else f'Put all {plural} into the {tray}.'
            groups.append(replace(plan, command=replace(command, text=phrase)))
            counts_by_criterion[criterion] += 1
            if sum(counts_by_criterion.values()) == 4:
                break
        if min(counts.values()) != 2 or sum(counts_by_criterion.values()) != 4:
            raise ValueError(f'Incomplete diagnostic cohort for {language}')
    return singles, groups


def parity(worker, args):
    demo = args.data / 'DAMH-Bridge/incoming/vla-wood-final-20261209-205429-R5Z4uh/demo'
    rows = native.by_seed(native.rows(demo / 'predictions-combined.jsonl'))
    records = []
    for row in native.rows(demo / 'live.jsonl'):
        result = worker.predict(row, lambda: None)
        ref = rows[row['seed']]
        checks = [result['status'] == 'ready' and result.get(f'{role}_index') == ref[f'{role}_index']
                  and result.get(role) is not None and ref[role] is not None
                  and np.allclose(result[role], ref[role], atol=0.0005, rtol=0)
                  for role in ('pick', 'place')]
        actual_fallbacks, expected_fallbacks = result.get('pick_fallbacks', []), ref.get('pick_fallbacks', [])
        match = bool(all(checks) and len(actual_fallbacks) == len(expected_fallbacks)
                     and np.allclose(actual_fallbacks, expected_fallbacks, atol=0.0005, rtol=0))
        records.append({'seed': row['seed'], 'match': match, 'model': result, 'expected': ref})
        native.append(args.out / 'parity.jsonl', records[-1])
    print(f'POSE_PARITY {sum(row["match"] for row in records)}/{len(rows)}', flush=True)
    return len(records) == len(rows) == 4 and all(row['match'] for row in records)


def benchmark(session, worker, te, tk, de):
    path = session.args.out / 'assay.jsonl'
    singles, groups = assay_cases(te)
    matrix = [(profile, plan) for profile in PROFILES for plan in singles]
    matrix.extend(('group', plan) for plan in groups)
    (session.args.out / 'matrix.json').write_text(json.dumps(
        [{'profile': profile, 'seed': plan.seed, 'text': plan.command.text, 'language': plan.command.language,
          'targets': plan.command.targets, 'destination': plan.command.destination} for profile, plan in matrix],
        ensure_ascii=False, indent=2), encoding='utf8')
    sys.path.insert(0, str(PACKAGE.parent / 'vla-sim-next'))
    from sim import geometry_overlay

    for profile, plan in matrix:
        if shutil.disk_usage(session.args.out).free < 512 * 1024**2:
            raise OSError('DATA free space dropped below 512 MiB')
        try:
            with ExitStack() as stack:
                if profile in ('prism', 'combined'):
                    stack.enter_context(geometry_overlay(te, te.ts))
                if profile in ('contact', 'combined'):
                    friction = te.ts.grip_friction
                    stack.enter_context(patch.object(te.ts, 'grip_friction', lambda obj: .65 * friction(obj)))
                session.reset(te, plan, 'reference' if profile == 'group' else profile, plan.seed)
                initial = session.twin.objects_xyz()
                record = session.run(worker, te, tk, de, plan, plan.command.text, profile == 'group',
                                     guarded=profile in ('group', 'reference-live'))
                record['initial_xyz'] = initial
                record.update(score(record, plan, te, session.twin))
                if not record['success']:
                    shutil.copyfile(session.directory / 'workspace.jpg',
                                    session.args.out / f'fail-{profile}-{plan.seed}.jpg')
        except (ValueError, RuntimeError, OSError, KeyError, AttributeError) as exc:
            traceback.print_exc()
            record = {'seed': plan.seed, 'status': 'harness-error', 'error': str(exc), 'success': False}
            if fatal_runtime_error(exc) or isinstance(exc, (BrokenPipeError, TimeoutError)):
                native.append(path, {**record, 'profile': profile})
                raise
        native.append(path, {**record, 'profile': profile, 'language': plan.command.language})
        print(profile, plan.seed, record['status'], 'PASS' if record['success'] else 'FAIL', flush=True)


def language_probes(session, worker, te, cases):
    """Score the inferred region without sending any robot motion on the probe scenes."""
    output = session.args.out / 'language.jsonl'
    by_layout = {}
    for case in cases:
        by_layout.setdefault(case[0]['layout_seed'], []).append(case)
    for seed, pair in by_layout.items():
        _, _, base, _, expected = pair[0]
        session.reset(te, base, 'clean', seed, expected)
        initial = session.twin.objects_xyz()
        frame = session.observe(base.command.text, False, True)
        for _, _, plan, _, _ in pair:
            result = worker.predict({**frame, 'task': plan.command.text}, session.render)
            status = result['status']
            distances = {name: float(np.linalg.norm(np.asarray(result.get('pick_xy_m', [9, 9])) - xyz[:2]))
                         for name, xyz in initial.items()}
            nearest = min(distances, key=distances.get)
            tray = session.twin.level.container(plan.command.destination)
            match = (status == 'ready' and nearest in plan.command.targets and distances[nearest] <= .035
                     and np.linalg.norm(np.asarray(result['place_xy_m']) - tray.xy) <= .045)
            native.append(output, {'test': 'same-rgb-changed-command', 'text': plan.command.text,
                                   'status': status, 'pass': bool(match), 'seed': plan.seed})
    for pair in by_layout.values():
        _, _, plan, _, expected = pair[0]
        language = plan.command.language
        session.reset(te, plan, 'clean', pair[0][0]['layout_seed'], expected)
        absent = next(colour for colour in ('red', 'blue', 'purple', 'yellow')
                      if colour not in {obj.colour for obj in plan.scene.objects})
        from formal_grounding import PICK

        colour = PICK['colour'][absent]
        checks = [('invalid-syntax', 'cube left' if language == 'en' else 'kh\u1ed1i l\u1eadp ph\u01b0\u01a1ng tr\xe1i', {'invalid-command'}),
                  ('negation', "Don't move the cube into the left tray." if language == 'en'
                   else '\u0110\u1eebng g\u1eafp kh\u1ed1i l\u1eadp ph\u01b0\u01a1ng v\xe0o khay tr\xe1i.', {'invalid-command'}),
                  ('absent-object', f'Pick the {absent} object into the left tray.' if language == 'en'
                   else f'G\u1eafp v\u1eadt m\xe0u {colour} v\xe0o khay tr\xe1i.', {'none-visible', 'ambiguous'}),
                  ('missing-destination', 'Pick the cylinder.' if language == 'en'
                   else 'G\u1eafp kh\u1ed1i tr\u1ee5.', {'invalid-command'})]
        if len(plan.scene.containers) == 2:
            checks.append(('absent-tray', 'G\u1eafp kh\u1ed1i h\u1ed9p ch\u1eef nh\u1eadt v\xe0o khay gi\u1eefa.', {'no-tray', 'ambiguous'}))
        original = plan.command.text
        typo = original.replace('cylinder', 'cylidner') if language == 'en' else original.replace('ph\u1ea3i', 'ph\xe3i')
        if typo != original:
            baseline = worker.predict(session.observe(original, False, True), session.render)
            result = worker.predict(session.observe(typo, False, True), session.render)
            match = baseline['status'] == result['status'] == 'ready' and all(
                np.allclose(baseline[role], result[role], rtol=0, atol=.0005) for role in ('pick', 'place'))
            native.append(output, {'test': 'typo-recovery', 'text': typo, 'status': result['status'], 'pass': match})
        for test, text, allowed in checks:
            result = worker.predict(session.observe(text, False, True), session.render)
            native.append(output, {'test': test, 'text': text, 'status': result['status'], 'pass': result['status'] in allowed})
        empty = replace(plan, scene=replace(plan.scene, objects=()))
        session.reset(te, empty, 'clean', pair[0][0]['layout_seed'])
        text = 'Put all red objects in the left tray.' if language == 'en' else 'G\u1eafp t\u1ea5t c\u1ea3 c\xe1c v\u1eadt m\xe0u \u0111\u1ecf v\xe0o khay tr\xe1i.'
        result = worker.predict(session.observe(text, True, True), session.render)
        native.append(output, {'test': 'empty-table', 'text': text, 'status': result['status'],
                               'pass': result['status'] == 'none-visible'})
    _, groups = assay_cases(te)
    for plan in (p for p in groups if p.command.object_reference[0][0] == 'colour'):
        # Ask for one object on a layout deliberately containing two of the requested colour.
        text = (plan.command.text.replace('all ', '').replace(' objects ', ' object ')
                if plan.command.language == 'en' else plan.command.text.replace('t\u1ea5t c\u1ea3 ', ''))
        session.reset(te, plan, 'clean', plan.seed)
        result = worker.predict(session.observe(text, False, True), session.render)
        native.append(output, {'test': 'ambiguous-single', 'text': text, 'status': result['status'],
                               'pass': result['status'] == 'ambiguous'})


def shuffled_plan(st, plan, seed):
    rng = random.Random(seed)
    scene = plan.scene
    positions = st._sample_positions(rng, len(scene.objects))
    objects = tuple(replace(obj, xy=xy, yaw=rng.uniform(-np.pi, np.pi))
                    for obj, xy in zip(scene.objects, positions, strict=True))
    trays = tuple(replace(tray, xy=(tray.xy[0] + rng.uniform(-.010, .010),
                                   tray.xy[1] + rng.uniform(-.010, .010))) for tray in scene.containers)
    return replace(plan, seed=seed, scene=replace(scene, objects=objects, containers=trays),
                   layout_rng_seed=f'{seed}/sandbox-layout')


def interactive(session, worker, te, tk, de, cases):
    sys.path.insert(0, str(PACKAGE.parent / 'vla-sim-next'))
    from rehearsal import build
    from sim import geometry_overlay

    layouts = {0: cases[0], 1: next(case for case in cases if case[0]['layout_seed'] != cases[0][0]['layout_seed'])}
    _, groups = assay_cases(te)
    for index, plan in enumerate([p for p in groups if p.command.object_reference[0][0] == 'colour'], start=2):
        layouts[index] = ({'layout_seed': plan.seed}, None, plan, None, None)
    entry, _, base, _, _ = layouts[0]
    layouts[6] = (entry, None, replace(base, scene=replace(base.scene, objects=())), None, None)
    deck = {trial.scene: trial for trial in build(te) if trial.slot == 1}
    layout, deck_number, profile = 'demo-0', None, 'clean'
    entry, _, plan, _, expected = layouts[0]
    layout_seed = entry['layout_seed']
    base = plan

    def reset_scene():
        with ExitStack() as stack:
            if profile in ('prism', 'combined'):
                stack.enter_context(geometry_overlay(te, te.ts))
            if profile in ('contact', 'combined'):
                friction = te.ts.grip_friction
                stack.enter_context(patch.object(te.ts, 'grip_friction', lambda obj: .65 * friction(obj)))
            session.reset(te, plan, profile, layout_seed, expected)

    reset_scene()
    print('SAPIEN READY. /scene 0-6 | /deck 1-30 | /next | /new [seed] | /shuffle [seed]', flush=True)
    print('/profile NAME | /speed 0.25-2 | /status | /reset | /quit | Escape stops the current motion.', flush=True)
    print('Type a command or start it with /all for one colour, shape or size.', flush=True)
    while True:
        print(f'scene {layout}> ', end='', flush=True)
        while not select.select([sys.stdin], [], [], 0.04)[0]:
            session.render()
        raw = sys.stdin.readline()
        line = unicodedata.normalize('NFC', raw.strip())
        if line == '/quit' or not raw:
            return
        if line == '/reset':
            reset_scene()
            continue
        if line == '/status':
            print(f'{layout} | seed={layout_seed} | profile={profile} | display={session.playback_speed:g}x', flush=True)
            print(te.locations(session.twin), flush=True)
            continue
        if line.startswith('/scene '):
            index = line.split(maxsplit=1)[1]
            if index.isdecimal() and int(index) in layouts:
                entry, _, plan, _, expected = layouts[int(index)]
                layout, deck_number, profile = f'demo-{index}', None, 'clean'
                layout_seed, base = entry['layout_seed'], plan
                reset_scene()
                if 2 <= int(index) <= 5:
                    print(f'Example on this layout: {plan.command.text}', flush=True)
            else:
                print('Choose scene 0 to 6.', flush=True)
            continue
        if line == '/next' or line.startswith('/deck '):
            choice = str((deck_number or 0) % len(deck) + 1) if line == '/next' else line.split(maxsplit=1)[1]
            if not choice.isdecimal() or int(choice) not in deck:
                print('Choose a deck scene from 1 to 30.', flush=True)
                continue
            deck_number = int(choice)
            trial = deck[deck_number]
            plan = base = trial.plan
            layout, layout_seed, profile, expected = f'deck-{deck_number:02d}', plan.seed, trial.profile, None
            reset_scene()
            continue
        command, _, argument = line.partition(' ')
        if command in ('/new', '/shuffle'):
            if argument and (not argument.isascii() or not argument.isdecimal() or len(argument) > 9):
                print('Use an optional seed of up to nine digits.', flush=True)
                continue
            seed = int(argument) if argument else random.SystemRandom().randrange(934000000, 935000000)
            if command == '/new':
                base = te.plan_episode(seed, 'en', 0, None, 0, 'kit-v0')
            plan = shuffled_plan(te.st, base, seed)
            layout, layout_seed, expected = f'custom-{seed}', seed, None
            reset_scene()
            continue
        if command == '/profile':
            if argument not in ('clean', *PROFILES):
                print('Available profiles:', 'clean', *PROFILES, flush=True)
                continue
            profile = argument
            reset_scene()
            continue
        if command == '/speed':
            try:
                speed = float(argument)
            except ValueError:
                speed = 0.0
            if .25 <= speed <= 2.0:
                session.playback_speed = speed
                print(f'Display speed: {speed:g}x', flush=True)
            else:
                print('Choose a display speed from 0.25 to 2.', flush=True)
            continue
        if line.startswith('/') and not line.startswith('/all '):
            print('Unknown control. Use /status, /reset, /scene, /deck, /next, /new, /shuffle, /profile, /speed, or /quit.', flush=True)
            continue
        group = line.startswith('/all ') or bool(GROUP.search(line))
        text = line.removeprefix('/all ').strip()
        record = session.run(worker, te, tk, de, plan, text, group, retain_slots=True)
        native.append(session.args.out / 'live-commands.jsonl', {**record, 'layout': layout})
        print(record['status'], '| rounds:', len(record['rounds']), '| final:', record['final'], flush=True)
        if record['status'] == 'invalid-command':
            print('Give one action, a supported object description and a tray description.', flush=True)
        elif record['status'] in ('motion-stopped', 'operator-stop', 'no-progress'):
            print('Use /reset before retrying.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('live', 'assay', 'parity', 'rehearsal', 'rehearsal-auto', 'scenarios'))
    for option in ('data', 'robotwin', 'out'):
        parser.add_argument(f'--{option}', type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument('--model-python', type=interpreter_path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--import-rehearsal', type=Path)
    parser.add_argument('--scenario-manifest', type=Path)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--operator', action='store_true')
    args = parser.parse_args()
    if args.mode == 'scenarios' and (args.scenario_manifest is None or (args.headless and args.operator)):
        parser.error('Scenarios require a manifest and an operator run requires the viewer')

    def terminate(_signal, _frame):
        raise SystemExit(124)

    signal.signal(signal.SIGTERM, terminate)
    worker = Worker(args)
    try:
        if worker.wait(lambda: None, seconds=150)['status'] != 'worker-ready':
            raise RuntimeError('Model worker did not initialise')
        if not parity(worker, args):
            print('POSE_PARITY_FAILED. No downstream metrics produced.', flush=True)
            return 2
        if args.mode == 'parity':
            return 0
        collector, batch2, de, te, tk = native.imports(args.data)
        cases = demo_cases(args, te, collector, batch2)
        if any(case[0]['replay']['robotwin_source_sha256'] != te.simulator_fingerprint(args.robotwin)
               or case[0]['replay']['source_sha256'] != te.source_fingerprint() for case in cases):
            raise RuntimeError('Simulator fingerprint differs from the pinned demo')
        with TemporaryDirectory(prefix='vla-live-sapien-') as directory:
            session = Session(args, Path(directory))
            try:
                if args.mode == 'live':
                    interactive(session, worker, te, tk, de, cases)
                elif args.mode == 'scenarios':
                    import live_scenarios

                    try:
                        if os.getenv('VRS_SCENARIO_SANDBOX') == '1':
                            from live_sandbox import run

                            if session.display is None:
                                raise ValueError('Sandbox needs the graphical simulator')
                            run(session, worker, te, tk, de, args.scenario_manifest)
                        else:
                            live_scenarios.run(session, worker, te, tk, de, manifest_path=args.scenario_manifest,
                                               operator=args.operator)
                    except (ValueError, TypeError, KeyError, OSError) as exc:
                        raise SceneError(f'Scenario run stopped: {exc}') from exc
                elif args.mode in ('rehearsal', 'rehearsal-auto'):
                    sys.path.insert(0, str(PACKAGE.parent / 'vla-sim-next'))
                    import rehearsal

                    rehearsal.run(session, worker, te, tk, de, manual=args.mode == 'rehearsal',
                                  score_trial=score, is_fatal=fatal_runtime_error,
                                  preflight=lambda: motion_preflight(session, worker, te, tk, de, cases[0]))
                else:
                    try:
                        language_probes(session, worker, te, cases)
                    except (RuntimeError, ValueError, OSError, AttributeError, KeyError) as exc:
                        if fatal_runtime_error(exc):
                            raise
                        native.append(args.out / 'language.jsonl', {'test': 'probe-harness', 'status': str(exc), 'pass': False})
                        traceback.print_exc()
                    benchmark(session, worker, te, tk, de)
            finally:
                session.close()
    except StopDemo as exc:
        print(str(exc), flush=True)
    except SceneError as exc:
        message = f'STOP_SCENE: {exc}'
        print(message, flush=True)
        (args.out / 'scene-error.txt').write_text(message + '\n', encoding='utf8')
        return 2
    finally:
        worker.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
