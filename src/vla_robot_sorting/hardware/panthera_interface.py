"""Panthera-HT real-arm control loop behind the runtime safety layer.

Defines the transport boundary, the joint and gripper convention mapping, the
timestamp and transform freshness checks, the static pose check against the URDF chain,
and an in-memory transport for unit tests. The ROS 2 transports for the vendor stack
are in :mod:`vla_robot_sorting.hardware.ros2_transport`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from vla_robot_sorting.contracts.motion import (
    ExecutionFeedback,
    ExecutionStatus,
    JointState,
    MotionFailure,
    MotionFailureCode,
    Trajectory,
)
from vla_robot_sorting.safety import panthera
from vla_robot_sorting.safety.action_filter import (
    ActionSafetyFilter,
    Decision,
    SafetyConfig,
    Status,
)


class PantheraTransportError(RuntimeError):
    """Raised when a physical or simulated hardware backend is unavailable or fails."""

    def __init__(self, code: MotionFailureCode, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class ArmObservation:
    """Raw feedback snapshot read from the arm controller."""

    joint_state: JointState
    gripper_position: float
    timestamp_s: float
    transform_revision: str = "nominal"

    def __post_init__(self) -> None:
        if not math.isfinite(self.gripper_position):
            raise ValueError("gripper_position must be finite")
        if not math.isfinite(self.timestamp_s) or self.timestamp_s < 0.0:
            raise ValueError("timestamp_s must be finite and non-negative")
        if not self.transform_revision.strip():
            raise ValueError("transform_revision must be non-empty")


@dataclass(frozen=True, slots=True)
class JointConvention:
    """Bidirectional mapping between raw hardware readings and model/URDF joint conventions."""

    joint_names: tuple[str, ...] = panthera.JOINT_NAMES
    signs: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    offsets_rad: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    gripper_raw_closed: float = 0.0
    gripper_raw_open: float = 1.0

    def __post_init__(self) -> None:
        n = len(panthera.JOINT_NAMES)
        if len(self.joint_names) != n or len(set(self.joint_names)) != n:
            raise ValueError(f"joint_names must have {n} unique names")
        if len(self.signs) != n or any(s not in (-1.0, 1.0) for s in self.signs):
            raise ValueError("signs must have 6 elements each equal to -1.0 or +1.0")
        if len(self.offsets_rad) != n or not all(math.isfinite(v) for v in self.offsets_rad):
            raise ValueError("offsets_rad must have 6 finite values")
        if (
            not math.isfinite(self.gripper_raw_closed)
            or not math.isfinite(self.gripper_raw_open)
            or math.isclose(self.gripper_raw_open, self.gripper_raw_closed)
        ):
            raise ValueError("gripper_raw_open and gripper_raw_closed must be finite and distinct")

    def raw_to_model(
        self, raw_positions: Sequence[float], raw_gripper: float
    ) -> tuple[tuple[float, ...], float]:
        """Convert raw actuator joint angles and gripper reading into model convention."""
        if len(raw_positions) != len(self.joint_names):
            raise ValueError(f"expected {len(self.joint_names)} joints, got {len(raw_positions)}")
        q = tuple(
            s * (float(r) - o)
            for s, r, o in zip(self.signs, raw_positions, self.offsets_rad, strict=True)
        )
        span = self.gripper_raw_open - self.gripper_raw_closed
        g = (float(raw_gripper) - self.gripper_raw_closed) / span
        return q, g

    def model_to_raw(
        self, model_positions: Sequence[float], model_gripper: float
    ) -> tuple[tuple[float, ...], float]:
        """Convert model/URDF joint targets and normalized [0, 1] gripper to actuator targets."""
        if len(model_positions) != len(self.joint_names):
            raise ValueError(f"expected {len(self.joint_names)} joints, got {len(model_positions)}")
        raw_q = tuple(
            s * float(m) + o
            for s, m, o in zip(self.signs, model_positions, self.offsets_rad, strict=True)
        )
        span = self.gripper_raw_open - self.gripper_raw_closed
        raw_g = self.gripper_raw_closed + float(model_gripper) * span
        return raw_q, raw_g


class PantheraTransport(Protocol):
    """Hardware transport boundary implemented by ROS 2, SDK, or mock backends."""

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def read_observation(self) -> ArmObservation: ...

    def send_joint_target(
        self, positions: tuple[float, ...], gripper: float, duration_s: float
    ) -> None: ...

    def hold_position(self) -> None: ...

    def trigger_hardware_estop(self, reason: str) -> None: ...


@dataclass
class MockPantheraTransport:
    """In-memory Panthera-HT transport for testing control, safety, and failure handling."""

    joint_names: tuple[str, ...] = panthera.JOINT_NAMES
    initial_positions: tuple[float, ...] = (0.0, 0.8, 1.4, -0.4, 0.0, 0.0)
    initial_gripper: float = 1.0
    timestamp_s: float = 0.0
    transform_revision: str = "nominal"
    connected: bool = False
    estop_reason: str | None = None
    hold_count: int = 0
    sent_commands: list[tuple[tuple[float, ...], float, float]] = field(default_factory=list)
    _positions: tuple[float, ...] = field(init=False)
    _gripper: float = field(init=False)

    def __post_init__(self) -> None:
        self._positions = tuple(float(v) for v in self.initial_positions)
        self._gripper = float(self.initial_gripper)

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def set_observation(
        self,
        *,
        positions: tuple[float, ...] | None = None,
        gripper: float | None = None,
        timestamp_s: float | None = None,
        transform_revision: str | None = None,
    ) -> None:
        if positions is not None:
            self._positions = tuple(float(v) for v in positions)
        if gripper is not None:
            self._gripper = float(gripper)
        if timestamp_s is not None:
            self.timestamp_s = float(timestamp_s)
        if transform_revision is not None:
            self.transform_revision = transform_revision

    def read_observation(self) -> ArmObservation:
        if not self.connected:
            raise PantheraTransportError(
                MotionFailureCode.BACKEND_UNAVAILABLE, "mock transport is not connected"
            )
        state = JointState(
            joint_names=self.joint_names,
            positions=self._positions,
            timestamp_s=self.timestamp_s,
        )
        return ArmObservation(
            joint_state=state,
            gripper_position=self._gripper,
            timestamp_s=self.timestamp_s,
            transform_revision=self.transform_revision,
        )

    def send_joint_target(
        self, positions: tuple[float, ...], gripper: float, duration_s: float
    ) -> None:
        if not self.connected:
            raise PantheraTransportError(
                MotionFailureCode.BACKEND_UNAVAILABLE, "mock transport is not connected"
            )
        if self.estop_reason is not None:
            raise PantheraTransportError(
                MotionFailureCode.BACKEND_UNAVAILABLE,
                f"hardware e-stop active: {self.estop_reason}",
            )
        self.sent_commands.append((positions, float(gripper), float(duration_s)))
        self._positions = positions
        self._gripper = float(gripper)
        self.timestamp_s += float(duration_s)

    def hold_position(self) -> None:
        self.hold_count += 1

    def trigger_hardware_estop(self, reason: str) -> None:
        self.estop_reason = reason


@dataclass(frozen=True, slots=True)
class StepOutcome:
    """Result of validating and dispatching one 15 Hz control target."""

    decision: Decision | None
    failure: MotionFailure | None
    sent_raw_target: tuple[float, ...] | None = None
    sent_raw_gripper: float | None = None

    @property
    def accepted(self) -> bool:
        return (
            self.failure is None and self.decision is not None and self.decision.action is not None
        )


@dataclass
class SafePantheraController:
    """Closes the loop between policy targets, ``ActionSafetyFilter``, and ``PantheraTransport``."""

    transport: PantheraTransport
    safety_filter: ActionSafetyFilter
    convention: JointConvention = field(default_factory=JointConvention)
    max_state_age_s: float = 0.25
    expected_transform_revision: str = "nominal"

    @classmethod
    def from_safety_file(
        cls,
        transport: PantheraTransport,
        safety_path: Path,
        profile: str = "real",
        convention: JointConvention | None = None,
        max_state_age_s: float = 0.25,
        expected_transform_revision: str = "nominal",
    ) -> SafePantheraController:
        """Build a controller loading a named profile (default ``real``) from JSON."""
        cfg = SafetyConfig.load(safety_path, profile)
        return cls(
            transport=transport,
            safety_filter=ActionSafetyFilter(cfg),
            convention=convention or JointConvention(),
            max_state_age_s=max_state_age_s,
            expected_transform_revision=expected_transform_revision,
        )

    def step(self, action: Sequence[float], now_s: float) -> StepOutcome:
        """Validate ``action`` at time ``now_s`` against safety, freshness, and transform state."""
        watchdog = self.safety_filter.check_watchdog(now_s)
        if watchdog is not None:
            reason = watchdog.reasons[0] if watchdog.reasons else "watchdog timeout"
            self.transport.hold_position()
            self.transport.trigger_hardware_estop(reason)
            return StepOutcome(
                decision=watchdog,
                failure=MotionFailure(MotionFailureCode.TIMEOUT, reason, recoverable=False),
            )

        try:
            obs = self.transport.read_observation()
        except PantheraTransportError as exc:
            self.transport.hold_position()
            return StepOutcome(
                decision=None,
                failure=MotionFailure(exc.code, str(exc), recoverable=False),
            )

        age_s = now_s - obs.timestamp_s
        if age_s > self.max_state_age_s or obs.timestamp_s > now_s + 1e-6:
            self.transport.hold_position()
            return StepOutcome(
                decision=None,
                failure=MotionFailure(
                    MotionFailureCode.EXECUTION_STALE,
                    f"stale joint observation (age={age_s:.3f} s)",
                    recoverable=True,
                ),
            )

        if obs.transform_revision != self.expected_transform_revision:
            self.transport.hold_position()
            return StepOutcome(
                decision=None,
                failure=MotionFailure(
                    MotionFailureCode.TRANSFORM_STALE,
                    (
                        f"transform revision mismatch: got {obs.transform_revision!r}, "
                        f"expected {self.expected_transform_revision!r}"
                    ),
                    recoverable=False,
                ),
            )

        measured_q, _ = self.convention.raw_to_model(
            obs.joint_state.positions, obs.gripper_position
        )
        decision = self.safety_filter.filter(action, measured_q, time_s=now_s)

        if decision.status in (Status.PASS, Status.LIMITED) and decision.action is not None:
            n = self.safety_filter.config.dof
            target_q = decision.action[:n]
            target_g = decision.action[n] if len(decision.action) > n else 0.0
            raw_q, raw_g = self.convention.model_to_raw(target_q, target_g)
            self.transport.send_joint_target(
                raw_q, raw_g, duration_s=self.safety_filter.config.control_dt
            )
            return StepOutcome(
                decision=decision,
                failure=None,
                sent_raw_target=raw_q,
                sent_raw_gripper=raw_g,
            )

        reason = "; ".join(decision.reasons) if decision.reasons else decision.status.value
        if decision.status is Status.STOPPED:
            self.transport.trigger_hardware_estop(reason)
            return StepOutcome(
                decision=decision,
                failure=MotionFailure(
                    MotionFailureCode.DYNAMIC_LIMIT_FAILED, reason, recoverable=False
                ),
            )

        self.transport.hold_position()
        return StepOutcome(
            decision=decision,
            failure=MotionFailure(MotionFailureCode.DYNAMIC_LIMIT_FAILED, reason, recoverable=True),
        )

    def execute_trajectory(
        self,
        trajectory: Trajectory,
        gripper_targets: Sequence[float],
        clock_fn: Callable[[], float],
        segment_id: str = "traj-0",
    ) -> ExecutionFeedback:
        """Stream a time-parameterized trajectory through ``step`` and report execution status."""
        if len(gripper_targets) != len(trajectory.waypoints):
            raise ValueError("gripper_targets must match trajectory waypoints length")
        executed_until = 0.0
        for wp, grip in zip(trajectory.waypoints, gripper_targets, strict=True):
            outcome = self.step((*wp.positions, float(grip)), now_s=clock_fn())
            if outcome.failure is not None:
                return ExecutionFeedback(
                    segment_id=segment_id,
                    status=ExecutionStatus.FAILED,
                    executed_until_s=executed_until,
                    replan_required=outcome.failure.recoverable,
                    reason=outcome.failure.message,
                )
            executed_until = wp.time_from_start_s
        return ExecutionFeedback(
            segment_id=segment_id,
            status=ExecutionStatus.COMPLETED,
            executed_until_s=executed_until,
        )

    def verify_static_poses(
        self,
        reference_poses_rad: Sequence[Sequence[float]],
        max_error_deg: float = 1.0,
    ) -> tuple[bool, float]:
        """Check static joint agreement against URDF reference poses (bring-up check #1)."""
        if not reference_poses_rad:
            raise ValueError("reference_poses_rad must be non-empty")
        obs = self.transport.read_observation()
        measured_q, _ = self.convention.raw_to_model(
            obs.joint_state.positions, obs.gripper_position
        )
        worst_deg = 0.0
        for ref in reference_poses_rad:
            if len(ref) != len(measured_q):
                raise ValueError("reference pose length must match DOF")
            err_rad = max(abs(m - r) for m, r in zip(measured_q, ref, strict=True))
            worst_deg = max(worst_deg, math.degrees(err_rad))
        return worst_deg <= max_error_deg, worst_deg

    def emergency_stop(self, reason: str, now_s: float) -> Decision:
        decision = self.safety_filter.emergency_stop(reason=reason, time_s=now_s)
        self.transport.hold_position()
        self.transport.trigger_hardware_estop(reason)
        return decision

    def reset(self) -> None:
        self.safety_filter.reset()
