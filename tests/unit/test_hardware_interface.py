"""Unit tests for the hardware-ready Panthera-HT control interface."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from vla_robot_sorting.contracts.motion import (
    ExecutionStatus,
    MotionFailureCode,
    Trajectory,
    TrajectoryWaypoint,
)
from vla_robot_sorting.hardware import (
    JointConvention,
    MockPantheraTransport,
    SafePantheraController,
)
from vla_robot_sorting.safety import Status, panthera

ROOT = Path(__file__).resolve().parents[2]
SAFETY_JSON = ROOT / "configs" / "safety.json"
Q_SAFE = (0.0, 1.4, 0.4, 0.6, 0.0, 0.0)


def _make_controller(
    *,
    convention: JointConvention | None = None,
    initial_positions: tuple[float, ...] = Q_SAFE,
    initial_gripper: float = 1.0,
) -> tuple[MockPantheraTransport, SafePantheraController]:
    transport = MockPantheraTransport(
        initial_positions=initial_positions,
        initial_gripper=initial_gripper,
    )
    transport.connect()
    ctrl = SafePantheraController.from_safety_file(
        transport=transport,
        safety_path=SAFETY_JSON,
        profile="real",
        convention=convention,
    )
    return transport, ctrl


def test_real_profile_accepts_safe_step_and_applies_joint_convention() -> None:
    conv = JointConvention(
        signs=(1.0, -1.0, 1.0, 1.0, -1.0, 1.0),
        offsets_rad=(0.05, 0.0, -0.02, 0.0, 0.0, 0.1),
        gripper_raw_closed=10.0,
        gripper_raw_open=50.0,
    )
    raw_q0, raw_g0 = conv.model_to_raw(Q_SAFE, 0.5)
    back_q0, back_g0 = conv.raw_to_model(raw_q0, raw_g0)
    assert back_q0 == pytest.approx(Q_SAFE)
    assert back_g0 == pytest.approx(0.5)

    transport, ctrl = _make_controller(
        convention=conv,
        initial_positions=raw_q0,
        initial_gripper=raw_g0,
    )
    target_model = (*[q + 0.005 for q in Q_SAFE], 0.8)
    outcome = ctrl.step(target_model, now_s=0.0)

    assert outcome.accepted
    assert outcome.decision is not None and outcome.decision.status is Status.PASS
    expected_raw_q, expected_raw_g = conv.model_to_raw(target_model[:6], 0.8)
    assert outcome.sent_raw_target == pytest.approx(expected_raw_q)
    assert outcome.sent_raw_gripper == pytest.approx(expected_raw_g)
    assert len(transport.sent_commands) == 1


def test_real_profile_rejects_unsafe_commands_and_latches_estop_after_three() -> None:
    transport, ctrl = _make_controller()
    dt = ctrl.safety_filter.config.control_dt

    # 1. Jump larger than real.reject_step (0.20 rad) -> REJECTED + hold
    out1 = ctrl.step((Q_SAFE[0] + 0.25, *Q_SAFE[1:], 0.5), now_s=0.0)
    assert not out1.accepted
    assert out1.decision is not None and out1.decision.status is Status.REJECTED
    assert out1.failure is not None
    assert out1.failure.code is MotionFailureCode.DYNAMIC_LIMIT_FAILED
    assert out1.failure.recoverable is True
    assert transport.hold_count == 1
    assert transport.estop_reason is None

    # 2. NaN target -> REJECTED + hold
    transport.set_observation(timestamp_s=dt)
    out2 = ctrl.step((*Q_SAFE[:5], math.nan, 0.5), now_s=dt)
    assert not out2.accepted
    assert out2.decision is not None and out2.decision.status is Status.REJECTED
    assert transport.hold_count == 2

    # 3. Link below real.min_link_z (0.08 m) or out-of-range joint -> 3rd consecutive -> STOPPED
    transport.set_observation(timestamp_s=2 * dt)
    out3 = ctrl.step((*Q_SAFE[:5], 3.0, 0.5), now_s=2 * dt)
    assert not out3.accepted
    assert out3.decision is not None and out3.decision.status is Status.STOPPED
    assert out3.failure is not None and out3.failure.recoverable is False
    assert transport.estop_reason is not None

    # Operator reset clears latch
    ctrl.reset()
    transport.estop_reason = None
    transport.set_observation(timestamp_s=3 * dt)
    out4 = ctrl.step((*Q_SAFE, 0.5), now_s=3 * dt)
    assert out4.accepted


def test_watchdog_timeout_and_stale_checks() -> None:
    transport, ctrl = _make_controller()
    assert ctrl.step((*Q_SAFE, 0.5), now_s=0.0).accepted

    # Stale joint observation (> max_state_age_s=0.25) while within watchdog (0.5 s)
    out_stale = ctrl.step((*Q_SAFE, 0.5), now_s=0.35)
    assert not out_stale.accepted
    assert out_stale.failure is not None
    assert out_stale.failure.code is MotionFailureCode.EXECUTION_STALE
    assert transport.hold_count == 1

    # Transform revision mismatch
    transport.set_observation(timestamp_s=0.35, transform_revision="shifted-mount")
    out_tf = ctrl.step((*Q_SAFE, 0.5), now_s=0.35)
    assert out_tf.failure is not None
    assert out_tf.failure.code is MotionFailureCode.TRANSFORM_STALE
    assert out_tf.failure.recoverable is False

    # Watchdog timeout (> 0.5 s since last action at t=0.35)
    transport.set_observation(timestamp_s=1.0, transform_revision="nominal")
    out_wd = ctrl.step((*Q_SAFE, 0.5), now_s=1.0)
    assert out_wd.failure is not None
    assert out_wd.failure.code is MotionFailureCode.TIMEOUT
    assert transport.estop_reason is not None


def test_execute_trajectory_and_static_pose_verification() -> None:
    transport, ctrl = _make_controller()
    ok, err_deg = ctrl.verify_static_poses([Q_SAFE], max_error_deg=1.0)
    assert ok and err_deg == pytest.approx(0.0)

    far_pose = (Q_SAFE[0] + math.radians(2.5), *Q_SAFE[1:])
    ok_far, err_far = ctrl.verify_static_poses([far_pose], max_error_deg=1.0)
    assert not ok_far and err_far == pytest.approx(2.5)

    dt = ctrl.safety_filter.config.control_dt
    traj = Trajectory(
        joint_names=panthera.JOINT_NAMES,
        waypoints=(
            TrajectoryWaypoint(0.0, Q_SAFE),
            TrajectoryWaypoint(dt, (Q_SAFE[0] + 0.005, *Q_SAFE[1:])),
            TrajectoryWaypoint(2 * dt, (Q_SAFE[0] + 0.010, *Q_SAFE[1:])),
        ),
        source="unit-test",
    )
    times = iter([0.0, dt, 2 * dt])
    fb = ctrl.execute_trajectory(traj, [0.8, 0.6, 0.4], clock_fn=lambda: next(times))
    assert fb.status is ExecutionStatus.COMPLETED
    assert fb.executed_until_s == pytest.approx(2 * dt)
    assert len(transport.sent_commands) == 3

    # Trajectory aborted cleanly when a waypoint jumps past reject_step
    bad_traj = Trajectory(
        joint_names=panthera.JOINT_NAMES,
        waypoints=(
            TrajectoryWaypoint(0.0, (Q_SAFE[0] + 0.010, *Q_SAFE[1:])),
            TrajectoryWaypoint(dt, (Q_SAFE[0] + 0.500, *Q_SAFE[1:])),
        ),
        source="unit-test-bad",
    )
    times_bad = iter([3 * dt, 4 * dt])
    fb_bad = ctrl.execute_trajectory(bad_traj, [0.4, 0.4], clock_fn=lambda: next(times_bad))
    assert fb_bad.status is ExecutionStatus.FAILED
    assert fb_bad.replan_required is True
