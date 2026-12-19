"""Camera calibration, pixel-to-table projection, wrist-camera FK, and capture wrapper.

Implements Zhang's planar calibration (``cv2.calibrateCamera``), intrinsic updates under
crop/resize, ray-plane intersection in the task frame, independent checkpoint validation,
time-synchronized wrist-camera pose ``T_{B<-Cw}(t)`` via the Panthera-HT URDF chain, and
a buffered-1 ``cv2.VideoCapture`` wrapper ready for real laboratory cameras.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vla_robot_sorting.contracts.motion import (
    JointState,
    MotionFailure,
    MotionFailureCode,
)
from vla_robot_sorting.safety import panthera

Mat3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
Vec3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    """Pinhole intrinsic parameters and distortion coefficients for one camera stream."""

    camera_id: str
    calibration_id: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    reprojection_error_px: float = 0.0

    def __post_init__(self) -> None:
        if not self.camera_id.strip() or not self.calibration_id.strip():
            raise ValueError("camera_id and calibration_id must be non-empty")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError("fx and fy must be positive")
        if not all(math.isfinite(v) for v in (self.cx, self.cy, self.reprojection_error_px)):
            raise ValueError("principal point and reprojection error must be finite")
        if self.reprojection_error_px < 0.0 or any(not math.isfinite(d) for d in self.dist_coeffs):
            raise ValueError("dist_coeffs must be finite and reprojection_error_px >= 0")

    def matrix(self) -> Mat3:
        return (
            (self.fx, 0.0, self.cx),
            (0.0, self.fy, self.cy),
            (0.0, 0.0, 1.0),
        )

    def scale_for_crop_resize(
        self,
        crop_x: int,
        crop_y: int,
        crop_w: int,
        crop_h: int,
        out_w: int,
        out_h: int,
        calibration_id: str | None = None,
    ) -> CameraIntrinsics:
        """Update intrinsics after cropping ``[crop_x:crop_x+crop_w, crop_y:crop_y+crop_h]``
        and resizing to ``(out_w, out_h)`` (e.g., 320x240 model input).
        """
        if crop_w <= 0 or crop_h <= 0 or out_w <= 0 or out_h <= 0:
            raise ValueError("crop and output dimensions must be positive")
        if (
            crop_x < 0
            or crop_y < 0
            or crop_x + crop_w > self.width
            or crop_y + crop_h > self.height
        ):
            raise ValueError("crop region falls outside native image dimensions")
        sx = out_w / float(crop_w)
        sy = out_h / float(crop_h)
        return CameraIntrinsics(
            camera_id=self.camera_id,
            calibration_id=calibration_id or f"{self.calibration_id}_crop_{out_w}x{out_h}",
            width=out_w,
            height=out_h,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=(self.cx - crop_x) * sx,
            cy=(self.cy - crop_y) * sy,
            dist_coeffs=self.dist_coeffs,
            reprojection_error_px=self.reprojection_error_px,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "calibration_id": self.calibration_id,
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "dist_coeffs": list(self.dist_coeffs),
            "reprojection_error_px": self.reprojection_error_px,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraIntrinsics:
        return cls(
            camera_id=str(data["camera_id"]),
            calibration_id=str(data["calibration_id"]),
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            dist_coeffs=tuple(float(v) for v in data.get("dist_coeffs", (0.0,) * 5)),
            reprojection_error_px=float(data.get("reprojection_error_px", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class ExtrinsicCalibration:
    """Camera-to-table pose and task plane ``n^T x = d`` in the table/base frame (metres)."""

    rotation_table_from_cam: Mat3
    camera_center_table_m: Vec3
    plane_normal: Vec3 = (0.0, 0.0, 1.0)
    plane_offset_d: float = 0.0

    def __post_init__(self) -> None:
        if len(self.rotation_table_from_cam) != 3 or any(
            len(row) != 3 or not all(math.isfinite(v) for v in row)
            for row in self.rotation_table_from_cam
        ):
            raise ValueError("rotation_table_from_cam must be a finite 3x3 matrix")
        if len(self.camera_center_table_m) != 3 or not all(
            math.isfinite(v) for v in self.camera_center_table_m
        ):
            raise ValueError("camera_center_table_m must have 3 finite values")
        if len(self.plane_normal) != 3 or not all(math.isfinite(v) for v in self.plane_normal):
            raise ValueError("plane_normal must have 3 finite values")
        if math.sqrt(sum(v * v for v in self.plane_normal)) < 1e-9:
            raise ValueError("plane_normal must be non-zero")
        if not math.isfinite(self.plane_offset_d):
            raise ValueError("plane_offset_d must be finite")


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _mat_vec(m: Mat3, v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _transpose(m: Mat3) -> Mat3:
    return (
        (m[0][0], m[1][0], m[2][0]),
        (m[0][1], m[1][1], m[2][1]),
        (m[0][2], m[1][2], m[2][2]),
    )


def calibrate_intrinsics_zhang(
    image_points_views: Sequence[Sequence[tuple[float, float]]],
    board_cols: int,
    board_rows: int,
    square_size_m: float,
    image_size: tuple[int, int],
    camera_id: str = "overview",
    calibration_id: str = "zhang-v1",
) -> CameraIntrinsics:
    """Estimate pinhole intrinsics and radial/tangential distortion using Zhang's method."""
    import cv2
    import numpy as np

    if board_cols < 2 or board_rows < 2 or square_size_m <= 0.0:
        raise ValueError("chessboard dimensions and square_size_m must be valid")
    if len(image_points_views) < 3:
        raise ValueError("Zhang calibration requires at least 3 planar views")
    width, height = int(image_size[0]), int(image_size[1])
    if width <= 0 or height <= 0:
        raise ValueError("image_size must be positive")

    expected_pts = board_cols * board_rows
    objp = np.zeros((expected_pts, 3), dtype=np.float32)
    grid = np.mgrid[0:board_cols, 0:board_rows].T.reshape(-1, 2)
    objp[:, :2] = grid * float(square_size_m)

    obj_points = []
    img_points = []
    for idx, view in enumerate(image_points_views):
        arr = np.asarray(view, dtype=np.float32).reshape(-1, 2)
        if arr.shape[0] != expected_pts:
            raise ValueError(f"view {idx} has {arr.shape[0]} points, expected {expected_pts}")
        obj_points.append(objp)
        img_points.append(arr)

    rms, mtx, dist, _rvecs, _tvecs = cv2.calibrateCamera(
        obj_points, img_points, (width, height), None, None
    )
    return CameraIntrinsics(
        camera_id=camera_id,
        calibration_id=calibration_id,
        width=width,
        height=height,
        fx=float(mtx[0, 0]),
        fy=float(mtx[1, 1]),
        cx=float(mtx[0, 2]),
        cy=float(mtx[1, 2]),
        dist_coeffs=tuple(float(v) for v in dist.ravel()),
        reprojection_error_px=float(rms),
    )


def project_pixel_to_plane(
    u: float,
    v: float,
    intrinsics: CameraIntrinsics,
    extrinsic: ExtrinsicCalibration,
) -> Vec3:
    """Intersect camera ray ``x(s) = C + s R K^-1 u_tilde`` with task plane ``n^T x = d``."""
    ray_cam: Vec3 = ((u - intrinsics.cx) / intrinsics.fx, (v - intrinsics.cy) / intrinsics.fy, 1.0)
    ray_world = _mat_vec(extrinsic.rotation_table_from_cam, ray_cam)
    denom = _dot(extrinsic.plane_normal, ray_world)
    if abs(denom) < 1e-9:
        raise ValueError("camera ray is parallel to the task plane")
    s = extrinsic.plane_offset_d - _dot(extrinsic.plane_normal, extrinsic.camera_center_table_m)
    s /= denom
    if s <= 0.0:
        raise ValueError("plane intersection lies behind the camera center")
    c = extrinsic.camera_center_table_m
    return (c[0] + s * ray_world[0], c[1] + s * ray_world[1], c[2] + s * ray_world[2])


def project_table_point_to_pixel(
    xyz: Vec3,
    intrinsics: CameraIntrinsics,
    extrinsic: ExtrinsicCalibration,
) -> tuple[float, float]:
    """Project a 3D table-frame point back into pixel coordinates (for table-marker checks)."""
    c = extrinsic.camera_center_table_m
    delta: Vec3 = (xyz[0] - c[0], xyz[1] - c[1], xyz[2] - c[2])
    p_cam = _mat_vec(_transpose(extrinsic.rotation_table_from_cam), delta)
    if p_cam[2] <= 1e-9:
        raise ValueError("point lies behind the camera")
    u = intrinsics.fx * (p_cam[0] / p_cam[2]) + intrinsics.cx
    v = intrinsics.fy * (p_cam[1] / p_cam[2]) + intrinsics.cy
    return (u, v)


@dataclass(frozen=True, slots=True)
class CheckpointErrorReport:
    """Validation errors measured on independent table points not used for calibration."""

    per_point_error_mm: tuple[float, ...]
    median_error_mm: float
    max_error_mm: float
    passed: bool


def evaluate_independent_checkpoints(
    measured_table_xyz: Sequence[Vec3],
    observed_uv: Sequence[tuple[float, float]],
    intrinsics: CameraIntrinsics,
    extrinsic: ExtrinsicCalibration,
    max_allowed_error_mm: float = 5.0,
) -> CheckpointErrorReport:
    """Measure pixel-to-table projection error across independent table checkpoints."""
    if not measured_table_xyz or len(measured_table_xyz) != len(observed_uv):
        raise ValueError("measured_table_xyz and observed_uv must be non-empty and equal length")
    errors_mm: list[float] = []
    for xyz, (u, v) in zip(measured_table_xyz, observed_uv, strict=True):
        pred = project_pixel_to_plane(u, v, intrinsics, extrinsic)
        dist_m = math.sqrt(sum((a - b) ** 2 for a, b in zip(pred, xyz, strict=True)))
        errors_mm.append(dist_m * 1000.0)
    ordered = sorted(errors_mm)
    mid = len(ordered) // 2
    median = ordered[mid] if len(ordered) % 2 == 1 else 0.5 * (ordered[mid - 1] + ordered[mid])
    worst = ordered[-1]
    return CheckpointErrorReport(
        per_point_error_mm=tuple(errors_mm),
        median_error_mm=median,
        max_error_mm=worst,
        passed=worst <= max_allowed_error_mm,
    )


def _matmul_4x4(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def wrist_camera_pose_in_base(
    joint_positions: Sequence[float],
    hand_eye_4x4: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Compute ``T_{B<-Cw}(t) = T_{B<-E}(q(t)) @ T_{E<-Cw}`` using the URDF chain."""
    if len(joint_positions) < len(panthera.JOINTS):
        raise ValueError(f"expected {len(panthera.JOINTS)} joints, got {len(joint_positions)}")
    if len(hand_eye_4x4) != 4 or any(len(row) != 4 for row in hand_eye_4x4):
        raise ValueError("hand_eye_4x4 must be a 4x4 matrix")

    r_mat: Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    p_vec: Vec3 = (0.0, 0.0, 0.0)
    for (offset, axis), angle in zip(panthera.JOINTS, joint_positions, strict=False):
        d = _mat_vec(r_mat, offset)
        p_vec = (p_vec[0] + d[0], p_vec[1] + d[1], p_vec[2] + d[2])
        rot = panthera._rotation(axis, float(angle))
        r_mat = panthera._matmul(r_mat, rot)

    tool_d = _mat_vec(r_mat, panthera.TOOL)
    p_ee = (p_vec[0] + tool_d[0], p_vec[1] + tool_d[1], p_vec[2] + tool_d[2])
    t_be = [
        [r_mat[0][0], r_mat[0][1], r_mat[0][2], p_ee[0]],
        [r_mat[1][0], r_mat[1][1], r_mat[1][2], p_ee[1]],
        [r_mat[2][0], r_mat[2][1], r_mat[2][2], p_ee[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
    return _matmul_4x4(t_be, hand_eye_4x4)


def match_frame_to_joint_state(
    frame_timestamp_s: float,
    joint_states: Sequence[JointState],
    max_skew_s: float = 0.03,
) -> tuple[JointState | None, MotionFailure | None]:
    """Pair a wrist-camera frame with the closest timestamped joint state."""
    if not math.isfinite(frame_timestamp_s) or frame_timestamp_s < 0.0:
        raise ValueError("frame_timestamp_s must be finite and non-negative")
    if max_skew_s <= 0.0:
        raise ValueError("max_skew_s must be positive")
    timestamped = [s for s in joint_states if s.timestamp_s is not None]
    if not timestamped:
        return None, MotionFailure(
            MotionFailureCode.TRANSFORM_STALE,
            "no timestamped joint states available to match camera frame",
            recoverable=True,
        )
    closest = min(timestamped, key=lambda s: abs(float(s.timestamp_s) - frame_timestamp_s))
    skew = abs(float(closest.timestamp_s) - frame_timestamp_s)
    if skew > max_skew_s:
        return None, MotionFailure(
            MotionFailureCode.TRANSFORM_STALE,
            f"frame-to-joint timestamp skew {skew:.4f} s exceeds {max_skew_s:.4f} s",
            recoverable=True,
        )
    return closest, None


@dataclass(frozen=True, slots=True)
class FrameSample:
    """Single captured frame tagged with camera metadata and monotonic timestamp."""

    image: Any
    timestamp_s: float
    camera_id: str
    calibration_id: str


class CameraCaptureStream:
    """OpenCV ``VideoCapture`` wrapper with ``CAP_PROP_BUFFERSIZE=1`` and injectable provider."""

    def __init__(
        self,
        source: int | str,
        camera_id: str,
        calibration_id: str,
        frame_provider: Callable[[], tuple[Any, float]] | None = None,
    ) -> None:
        self.source = source
        self.camera_id = camera_id
        self.calibration_id = calibration_id
        self._frame_provider = frame_provider
        self._cap: Any | None = None

    def open(self) -> None:
        if self._frame_provider is not None:
            return
        import cv2

        cap = cv2.VideoCapture(self.source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"failed to open camera source {self.source!r}")
        self._cap = cap

    def read(self) -> FrameSample:
        if self._frame_provider is not None:
            image, ts = self._frame_provider()
            return FrameSample(
                image=image,
                timestamp_s=float(ts),
                camera_id=self.camera_id,
                calibration_id=self.calibration_id,
            )
        if self._cap is None:
            raise RuntimeError("camera stream is not open")
        ok, frame = self._cap.read()
        ts = time.monotonic()
        if not ok or frame is None:
            raise RuntimeError(f"failed to read frame from camera {self.camera_id!r}")
        return FrameSample(
            image=frame,
            timestamp_s=ts,
            camera_id=self.camera_id,
            calibration_id=self.calibration_id,
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


@dataclass(frozen=True, slots=True)
class CalibrationRecord:
    """Persistent calibration manifest matching the items in report Table 4.3."""

    camera_id: str
    native_resolution: tuple[int, int]
    crop_region: tuple[int, int, int, int]
    intrinsics: CameraIntrinsics
    exposure: float
    white_balance: float
    reprojection_error_px: float
    checkpoint_error_max_mm: float
    reference_table_image_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "native_resolution": list(self.native_resolution),
            "crop_region": list(self.crop_region),
            "intrinsics": self.intrinsics.to_dict(),
            "exposure": self.exposure,
            "white_balance": self.white_balance,
            "reprojection_error_px": self.reprojection_error_px,
            "checkpoint_error_max_mm": self.checkpoint_error_max_mm,
            "reference_table_image_sha256": self.reference_table_image_sha256,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationRecord:
        res = data["native_resolution"]
        crop = data["crop_region"]
        return cls(
            camera_id=str(data["camera_id"]),
            native_resolution=(int(res[0]), int(res[1])),
            crop_region=(int(crop[0]), int(crop[1]), int(crop[2]), int(crop[3])),
            intrinsics=CameraIntrinsics.from_dict(data["intrinsics"]),
            exposure=float(data["exposure"]),
            white_balance=float(data["white_balance"]),
            reprojection_error_px=float(data["reprojection_error_px"]),
            checkpoint_error_max_mm=float(data["checkpoint_error_max_mm"]),
            reference_table_image_sha256=str(data["reference_table_image_sha256"]),
        )

    def save_json(self, path: Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    @classmethod
    def load_json(cls, path: Path) -> CalibrationRecord:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
