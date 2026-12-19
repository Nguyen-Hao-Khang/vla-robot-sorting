"""Unit tests for the ROS 2 transports against an in-memory ROS graph."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vla_robot_sorting.contracts.motion import MotionFailureCode
from vla_robot_sorting.hardware import (
    VENDOR_ROS2_CONVENTION,
    ArmControlNodeTransport,
    PantheraTransportError,
    RclpyGraph,
    Ros2ControlTransport,
    SafePantheraController,
)

ROOT = Path(__file__).resolve().parents[2]
SAFETY_JSON = ROOT / "configs" / "safety.json"
Q_SAFE = (0.0, 1.4, 0.4, 0.6, 0.0, 0.0)
NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")


@dataclass
class FakeGraph:
    """Records what a transport would send over ROS 2 and replays subscriptions."""

    time_s: float = 0.0
    subscriptions: dict[str, tuple[str, Callable[[Any], None]]] = field(default_factory=dict)
    published: list[tuple[str, str, dict[str, Any]]] = field(default_factory=list)
    goals: list[tuple[str, tuple[str, ...], tuple[float, ...], float]] = field(default_factory=list)
    cancelled: list[str] = field(default_factory=list)
    calls: list[tuple[str, str, dict[str, Any]]] = field(default_factory=list)
    replies: dict[str, dict[str, Any]] = field(default_factory=dict)
    unavailable: set[str] = field(default_factory=set)

    def now_s(self) -> float:
        return self.time_s

    def subscribe(self, topic: str, msg_type: str, callback: Callable[[Any], None]) -> None:
        self.subscriptions[topic] = (msg_type, callback)

    def publish(self, topic: str, msg_type: str, fields: Mapping[str, Any]) -> None:
        self.published.append((topic, msg_type, dict(fields)))

    def send_trajectory(
        self,
        action: str,
        joint_names: Sequence[str],
        positions: Sequence[float],
        time_from_start_s: float,
    ) -> None:
        self.goals.append((action, tuple(joint_names), tuple(positions), time_from_start_s))

    def cancel_trajectories(self, action: str) -> None:
        self.cancelled.append(action)

    def call_service(
        self, name: str, srv_type: str, fields: Mapping[str, Any], timeout_s: float
    ) -> Mapping[str, Any]:
        if name in self.unavailable:
            raise PantheraTransportError(MotionFailureCode.BACKEND_UNAVAILABLE, name)
        self.calls.append((name, srv_type, dict(fields)))
        return self.replies.get(name, {})

    def close(self) -> None:
        pass

    def emit(self, topic: str, msg: Any) -> None:
        self.subscriptions[topic][1](msg)


def joint_state(positions: Sequence[float], gripper: float, t: float) -> SimpleNamespace:
    sec = int(t)
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=int((t - sec) * 1e9))),
        name=[*NAMES, "L_finger_joint"],
        position=[*positions, gripper],
    )


def arm_status(*, enabled: bool = True, faults: Sequence[int] = (0,) * 6) -> SimpleNamespace:
    return SimpleNamespace(
        arm_enabled=enabled,
        motion_status=0,
        error_message="",
        motor_faults=list(faults),
        gripper_fault=0,
    )


def test_ros2_control_streams_targets_through_the_safety_filter() -> None:
    graph = FakeGraph()
    transport = Ros2ControlTransport(graph)
    transport.connect()
    assert graph.subscriptions["/joint_states"][0] == "sensor_msgs/msg/JointState"

    with pytest.raises(PantheraTransportError) as no_state:
        transport.read_observation()
    assert no_state.value.code is MotionFailureCode.EXECUTION_STALE

    graph.emit("/joint_states", joint_state(Q_SAFE, 0.04, 10.0))
    ctrl = SafePantheraController.from_safety_file(
        transport, SAFETY_JSON, profile="real", convention=VENDOR_ROS2_CONVENTION
    )
    outcome = ctrl.step((*Q_SAFE, 0.5), now_s=10.05)
    assert outcome.accepted

    arm_goal, grip_goal = graph.goals
    assert arm_goal[0] == "/arm_controller/follow_joint_trajectory"
    assert arm_goal[1] == NAMES
    assert arm_goal[2] == pytest.approx(Q_SAFE)
    assert arm_goal[3] == pytest.approx(ctrl.safety_filter.config.control_dt)
    assert grip_goal[:2] == ("/gripper_controller/follow_joint_trajectory", ("L_finger_joint",))
    assert grip_goal[2][0] == pytest.approx(0.02)

    # An unchanged gripper target is not resent.
    graph.emit("/joint_states", joint_state(Q_SAFE, 0.02, 10.1))
    assert ctrl.step((*Q_SAFE, 0.5), now_s=10.12).accepted
    assert [g[0] for g in graph.goals].count("/gripper_controller/follow_joint_trajectory") == 1


def test_ros2_control_stale_state_and_estop_latch() -> None:
    graph = FakeGraph()
    transport = Ros2ControlTransport(graph)
    transport.connect()
    graph.emit("/joint_states", joint_state(Q_SAFE, 0.04, 5.0))
    ctrl = SafePantheraController.from_safety_file(
        transport, SAFETY_JSON, profile="real", convention=VENDOR_ROS2_CONVENTION
    )

    stale = ctrl.step((*Q_SAFE, 1.0), now_s=6.0)
    assert stale.failure is not None
    assert stale.failure.code is MotionFailureCode.EXECUTION_STALE
    assert graph.cancelled == ["/arm_controller/follow_joint_trajectory"]  # hold_position

    ctrl.emergency_stop("operator button", now_s=6.0)
    assert transport.estop_reason == "operator button"
    assert "/gripper_controller/follow_joint_trajectory" in graph.cancelled
    with pytest.raises(PantheraTransportError):
        transport.send_joint_target(Q_SAFE, 0.04, 0.0667)

    transport.clear_estop()
    transport.send_joint_target(Q_SAFE, 0.04, 0.0667)
    with pytest.raises(PantheraTransportError) as bad:
        transport.send_joint_target(Q_SAFE[:5], 0.04, 0.0667)
    assert bad.value.code is MotionFailureCode.INVALID_GOAL


def test_arm_control_node_enables_commands_and_stops() -> None:
    graph = FakeGraph(
        replies={
            "/enable_srv": {"enable_response": True},
            "/gripper_srv": {"code": 0, "status": True},
            "/stop_srv": {"success": True, "message": ""},
        }
    )
    transport = ArmControlNodeTransport(graph)
    transport.connect()
    assert graph.calls[0] == (
        "/enable_srv",
        "panthera_interfaces/srv/Enable",
        {"enable_request": True},
    )
    assert graph.subscriptions["/arm_status"][0] == "panthera_interfaces/msg/ArmStatus"

    graph.emit("/joint_states_single", joint_state(Q_SAFE, 0.04, 1.0))
    graph.emit("/arm_status", arm_status())
    obs = transport.read_observation()
    assert obs.joint_state.positions == pytest.approx(Q_SAFE)
    assert obs.gripper_position == pytest.approx(0.04)

    transport.send_joint_target(Q_SAFE, 0.03, 0.5)
    topic, msg_type, fields = graph.published[-1]
    assert (topic, msg_type) == ("/arm_joint_cmd", "example_interfaces/msg/Float64MultiArray")
    assert fields["data"] == pytest.approx(list(Q_SAFE))
    name, _, grip = graph.calls[-1]
    assert name == "/gripper_srv"
    assert grip["gripper_angle"] == pytest.approx(0.03)
    assert grip["gripper_code"] == 0

    transport.trigger_hardware_estop("watchdog")
    assert graph.published[-1] == ("/enable_flag", "example_interfaces/msg/Bool", {"data": False})
    assert graph.calls[-1][0] == "/stop_srv"
    with pytest.raises(PantheraTransportError):
        transport.send_joint_target(Q_SAFE, 0.03, 0.5)


def test_arm_control_node_reports_faults_and_refusals() -> None:
    graph = FakeGraph(replies={"/enable_srv": {"enable_response": False}})
    with pytest.raises(PantheraTransportError):
        ArmControlNodeTransport(graph).connect()

    graph = FakeGraph(
        replies={
            "/panthera/enable_srv": {"enable_response": True},
            "/panthera/gripper_srv": {"code": -2},
        }
    )
    transport = ArmControlNodeTransport(graph, namespace="panthera")
    transport.connect()
    assert graph.calls[0][0] == "/panthera/enable_srv"
    graph.emit("/panthera/joint_states_single", joint_state(Q_SAFE, 0.04, 1.0))

    graph.emit("/panthera/arm_status", arm_status(faults=(0, 0, 3, 0, 0, 0)))
    with pytest.raises(PantheraTransportError, match="fault"):
        transport.read_observation()

    graph.emit("/panthera/arm_status", arm_status())
    with pytest.raises(PantheraTransportError, match="gripper_srv"):
        transport.send_joint_target(Q_SAFE, 0.01, 0.5)

    graph.unavailable.add("/panthera/stop_srv")
    transport.trigger_hardware_estop("cable unplugged")  # enable_flag still goes out
    assert graph.published[-1][0] == "/panthera/enable_flag"


def test_rclpy_graph_reports_a_missing_ros_install() -> None:
    try:
        import rclpy  # noqa: F401
    except ImportError:
        with pytest.raises(PantheraTransportError) as exc:
            RclpyGraph()
        assert exc.value.code is MotionFailureCode.BACKEND_UNAVAILABLE
    else:
        pytest.skip("rclpy is installed; this test covers machines without ROS 2")
