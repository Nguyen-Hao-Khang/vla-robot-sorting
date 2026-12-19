"""Unit tests for Zhang camera calibration, coordinate projection, and stream sync."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from vla_robot_sorting.calibration import (
    CalibrationRecord,
    CameraCaptureStream,
    CameraIntrinsics,
    ExtrinsicCalibration,
    calibrate_intrinsics_zhang,
    evaluate_independent_checkpoints,
    match_frame_to_joint_state,
    project_pixel_to_plane,
    project_table_point_to_pixel,
    wrist_camera_pose_in_base,
)
from vla_robot_sorting.contracts.motion import JointState, MotionFailureCode
from vla_robot_sorting.safety import panthera


def test_zhang_calibration_recovers_intrinsics_below_half_pixel() -> None:
    cols, rows, sq = 7, 5, 0.025
    width, height = 640, 480
    k_true = np.array([[520.0, 0.0, 318.0], [0.0, 518.0, 242.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_true = np.array([0.04, -0.06, 0.001, -0.002, 0.01], dtype=np.float64)

    objp = np.zeros((cols * rows, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq

    poses = [
        (np.array([0.10, -0.08, 0.05]), np.array([-0.08, -0.06, 0.55])),
        (np.array([-0.15, 0.12, -0.10]), np.array([-0.06, -0.05, 0.60])),
        (np.array([0.20, 0.10, 0.25]), np.array([-0.09, -0.04, 0.65])),
        (np.array([-0.20, -0.14, 0.18]), np.array([-0.07, -0.07, 0.52])),
        (np.array([0.05, 0.22, -0.22]), np.array([-0.08, -0.05, 0.58])),
        (np.array([-0.12, -0.20, 0.30]), np.array([-0.05, -0.06, 0.62])),
        (np.array([0.24, -0.12, -0.15]), np.array([-0.10, -0.05, 0.56])),
        (np.array([0.02, 0.04, 0.40]), np.array([-0.07, -0.04, 0.64])),
    ]
    views = []
    for rvec, tvec in poses:
        pts, _ = cv2.projectPoints(objp, rvec, tvec, k_true, dist_true)
        views.append([(float(p[0, 0]), float(p[0, 1])) for p in pts])

    intr = calibrate_intrinsics_zhang(
        image_points_views=views,
        board_cols=cols,
        board_rows=rows,
        square_size_m=sq,
        image_size=(width, height),
        camera_id="overview",
        calibration_id="synth-zhang-1",
    )
    assert intr.reprojection_error_px < 0.5
    assert intr.fx == pytest.approx(520.0, rel=0.01)
    assert intr.fy == pytest.approx(518.0, rel=0.01)
    assert intr.cx == pytest.approx(318.0, abs=1.0)
    assert intr.cy == pytest.approx(242.0, abs=1.0)


def test_crop_resize_updates_intrinsics_and_projection_round_trips() -> None:
    native = CameraIntrinsics(
        camera_id="overview",
        calibration_id="native-720p",
        width=1280,
        height=720,
        fx=900.0,
        fy=900.0,
        cx=640.0,
        cy=360.0,
    )
    # Center-crop 960x720 (offset x=160, y=0) then resize to 320x240 (scale 1/3)
    scaled = native.scale_for_crop_resize(160, 0, 960, 720, 320, 240)
    assert (scaled.width, scaled.height) == (320, 240)
    assert scaled.fx == pytest.approx(300.0)
    assert scaled.fy == pytest.approx(300.0)
    assert scaled.cx == pytest.approx(160.0)
    assert scaled.cy == pytest.approx(120.0)

    # Camera looking straight down from (0.35, 0.0, 0.90) onto table plane z = 0.0
    # Cam x -> +table y, cam y -> +table x, cam z -> -table z
    rot_table_from_cam = (
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
    )
    ext = ExtrinsicCalibration(
        rotation_table_from_cam=rot_table_from_cam,
        camera_center_table_m=(0.35, 0.0, 0.90),
        plane_normal=(0.0, 0.0, 1.0),
        plane_offset_d=0.0,
    )
    checkpoints = [
        (0.35, 0.0, 0.0),
        (0.20, -0.20, 0.0),
        (0.20, 0.20, 0.0),
        (0.50, -0.20, 0.0),
        (0.50, 0.20, 0.0),
    ]
    uvs = [project_table_point_to_pixel(pt, scaled, ext) for pt in checkpoints]
    report = evaluate_independent_checkpoints(checkpoints, uvs, scaled, ext)
    assert report.passed
    assert report.max_error_mm < 1e-6

    # Parallel ray raises ValueError
    parallel_ext = ExtrinsicCalibration(
        rotation_table_from_cam=((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
        camera_center_table_m=(0.0, 0.0, 0.5),
        plane_normal=(0.0, 0.0, 1.0),
        plane_offset_d=0.0,
    )
    with pytest.raises(ValueError, match="parallel"):
        project_pixel_to_plane(scaled.cx, scaled.cy, scaled, parallel_ext)


def test_wrist_camera_fk_and_timestamp_matching() -> None:
    q = (0.2, 1.2, 0.6, 0.4, -0.3, 0.5)
    eye = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    pose_ee = wrist_camera_pose_in_base(q, eye)
    expected_pos = panthera.tool_position(q)
    assert (pose_ee[0][3], pose_ee[1][3], pose_ee[2][3]) == pytest.approx(expected_pos)

    hand_eye_offset = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.04],
        [0.0, 0.0, 0.0, 1.0],
    ]
    pose_cw = wrist_camera_pose_in_base(q, hand_eye_offset)
    dist = math.sqrt(sum((pose_cw[i][3] - pose_ee[i][3]) ** 2 for i in range(3)))
    assert dist == pytest.approx(0.04)

    states = [
        JointState(panthera.JOINT_NAMES, q, timestamp_s=1.000),
        JointState(panthera.JOINT_NAMES, q, timestamp_s=1.067),
        JointState(panthera.JOINT_NAMES, q, timestamp_s=1.133),
    ]
    matched, err = match_frame_to_joint_state(1.075, states, max_skew_s=0.03)
    assert err is None and matched is not None and matched.timestamp_s == pytest.approx(1.067)

    missed, err_stale = match_frame_to_joint_state(1.250, states, max_skew_s=0.03)
    assert missed is None and err_stale is not None
    assert err_stale.code is MotionFailureCode.TRANSFORM_STALE


def test_camera_capture_stream_and_calibration_record_round_trip(tmp_path: Path) -> None:
    dummy = np.zeros((240, 320, 3), dtype=np.uint8)
    stream = CameraCaptureStream(
        source=0,
        camera_id="overview",
        calibration_id="cal-01",
        frame_provider=lambda: (dummy, 12.5),
    )
    stream.open()
    sample = stream.read()
    stream.close()
    assert sample.camera_id == "overview"
    assert sample.calibration_id == "cal-01"
    assert sample.timestamp_s == pytest.approx(12.5)
    assert sample.image.shape == (240, 320, 3)

    intr = CameraIntrinsics("overview", "cal-01", 320, 240, 300.0, 300.0, 160.0, 120.0)
    record = CalibrationRecord(
        camera_id="overview",
        native_resolution=(1280, 720),
        crop_region=(160, 0, 960, 720),
        intrinsics=intr,
        exposure=100.0,
        white_balance=4500.0,
        reprojection_error_px=0.28,
        checkpoint_error_max_mm=1.8,
        reference_table_image_sha256="a" * 64,
    )
    out_file = tmp_path / "calibration_record.json"
    record.save_json(out_file)
    loaded = CalibrationRecord.load_json(out_file)
    assert loaded == record
