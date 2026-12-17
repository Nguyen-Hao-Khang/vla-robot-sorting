"""One raster SAPIEN viewer and one side-by-side native camera panel."""
from contextlib import suppress
from dataclasses import replace
from time import monotonic, sleep

import numpy as np


PANEL = 'Panthera-HT Cameras'


class Display:
    def __init__(self):
        import cv2

        gui = next((line.split(':', 1)[1].strip() for line in cv2.getBuildInformation().splitlines()
                    if line.lstrip().startswith('GUI:')), 'NONE')
        if gui == 'NONE':
            raise RuntimeError('OpenCV has no GUI backend in the RoboTwin environment')
        self.cv2 = cv2
        self.cv2.namedWindow(PANEL, self.cv2.WINDOW_AUTOSIZE)
        self.viewer = None
        self.stop = False
        self.last_camera = float('-inf')
        self.last_viewer = float('-inf')
        self.camera_frames = 0
        self.viewer_frames = 0
        self.last_images = {}

    def attach(self, twin):
        if self.viewer is not None:
            raise RuntimeError('Close the previous SAPIEN viewer before opening a new scene')
        import sapien
        from sapien.utils.viewer import Viewer
        from twin_view import force_raster_shaders

        restore = force_raster_shaders()
        try:
            # The SAPIEN setter resolves the preset name. Viewer expects a path if one is supplied.
            self.viewer = Viewer(twin.task.renderer, resolutions=(960, 600))
        finally:
            for undo in restore:
                undo()
        self.viewer.set_scene(twin.task.scene)
        # SAPIEN 3 owns the toggle on ControlWindow, not on Viewer.
        control = getattr(self.viewer, 'control_window', None)
        toggle_camera_lines = getattr(control, 'toggle_camera_lines', None)
        if not callable(toggle_camera_lines):
            toggle_camera_lines = getattr(self.viewer, 'toggle_camera_lines', None)
        if callable(toggle_camera_lines):
            toggle_camera_lines(False)
            if getattr(control, 'show_camera_linesets', None) is True:
                raise RuntimeError('SAPIEN camera frustums are still enabled')
            print('VIEWER_CAMERA_FRUSTUMS_DISABLED', flush=True)
        overview = replace(twin.camera_spec, position=(.65, .50, 1.25), look_at=(0., -.12, twin.table_top))
        self.viewer.set_camera_pose(sapien.Pose(list(overview.position), list(overview.quaternion)))
        self.last_camera = self.last_viewer = float('-inf')
        self.stop = False
        self.render(twin, force=True)

    def render(self, twin, force=False):
        if self.viewer is None:
            return
        now = monotonic()
        if self.viewer.closed:
            return
        if force or now - self.last_camera >= .20:
            from twin_cameras import tile

            _, images = twin.record_frame((320, 240))
            keys = ('workspace', 'wrist')
            if not all(key in images for key in keys):
                raise RuntimeError(f'Camera panel requires workspace and wrist RGB; received {sorted(images)}')
            labels = ('Workspace Camera', 'Wrist Camera')
            canvas, offsets = tile([(label, images[key]) for label, key in zip(labels, keys, strict=True)], 240)
            bgr = np.ascontiguousarray(canvas[:, :, ::-1])
            for label, x in zip(labels, offsets, strict=True):
                for colour, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                    self.cv2.putText(bgr, label, (x + 7, 22), self.cv2.FONT_HERSHEY_SIMPLEX, .6, colour, thickness)
            self.cv2.imshow(PANEL, bgr)
            self.last_camera = now
            self.camera_frames += 1
            self.last_images = images
        if force or now - self.last_viewer >= .055:
            self.viewer.render()
            self.last_viewer = now
            self.viewer_frames += 1
        self.stop |= self.cv2.waitKey(1) == 27
        if not self.viewer.closed:
            self.stop |= self.viewer.window.key_down('escape')

    def preflight(self, twin, seconds):
        from twin_cameras import to_uint8_rgb

        if self.viewer is None or self.viewer.closed:
            raise RuntimeError('SAPIEN viewer is not open')
        initial_cameras, initial_viewer = self.camera_frames, self.viewer_frames
        previous_cameras = initial_cameras
        deadline = monotonic() + seconds
        while monotonic() < deadline:
            self.render(twin)
            if self.viewer.closed or self.stop:
                raise RuntimeError('Display closed or stopped during the preflight')
            with suppress(self.cv2.error):
                if self.cv2.getWindowProperty(PANEL, self.cv2.WND_PROP_VISIBLE) == 0:
                    raise RuntimeError('Camera panel closed during the preflight')
            if self.camera_frames != previous_cameras:
                for key in ('workspace', 'wrist'):
                    frame = to_uint8_rgb(self.last_images[key])
                    if frame.shape != (240, 320, 3) or np.ptp(frame, axis=(0, 1)).max() < 3:
                        raise RuntimeError(f'{key} camera returned an invalid or blank RGB frame')
                previous_cameras = self.camera_frames
            sleep(.01)
        camera_count = self.camera_frames - initial_cameras
        viewer_count = self.viewer_frames - initial_viewer
        if min(camera_count, viewer_count) < 3:
            raise RuntimeError(f'Too few updates during display preflight: viewer={viewer_count}, cameras={camera_count}')
        return viewer_count, camera_count

    def detach(self):
        if self.viewer is not None:
            if not self.viewer.closed:
                self.viewer.close()
            self.viewer = None

    def close(self):
        self.detach()
        with suppress(self.cv2.error):
            self.cv2.destroyWindow(PANEL)
            self.cv2.waitKey(1)
