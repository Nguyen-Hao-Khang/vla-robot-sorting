"""ROS 2 transports for the vendor Panthera-HT stack.

The interfaces follow ``HighTorque-Robotics/Panthera-HT_ROS2`` at commit ``afcdc21``:

* ``panthera_bringup`` runs ``ros2_control`` with ``arm_controller`` and
  ``gripper_controller`` (both ``JointTrajectoryController``) and a
  ``joint_state_broadcaster`` publishing ``/joint_states``.
* ``panthera_sdk_control`` runs ``arm_control_node``, which wraps the C++ SDK over
  CAN and exposes ``joint_states_single``, ``arm_status``, ``arm_joint_cmd``,
  ``enable_flag``, ``stop_srv`` and ``gripper_srv``.

Both transports talk to ROS through the small :class:`RosGraph` boundary.
:class:`RclpyGraph` implements it with ``rclpy``; unit tests use an in-memory graph.
Nothing in this module has been run against the physical arm.
"""

from __future__ import annotations

import contextlib
import importlib
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from vla_robot_sorting.contracts.motion import JointState, MotionFailureCode
from vla_robot_sorting.safety import panthera

from .panthera_interface import ArmObservation, PantheraTransportError

GRIPPER_JOINT = "L_finger_joint"
GRIPPER_OPEN_M = 0.04  # gripper_srv: target position in metres, 0.0 to 0.04


class RosGraph(Protocol):
    """Minimal ROS 2 surface the transports need."""

    def now_s(self) -> float: ...

    def subscribe(self, topic: str, msg_type: str, callback: Callable[[Any], None]) -> None: ...

    def publish(self, topic: str, msg_type: str, fields: Mapping[str, Any]) -> None: ...

    def send_trajectory(
        self,
        action: str,
        joint_names: Sequence[str],
        positions: Sequence[float],
        time_from_start_s: float,
    ) -> None: ...

    def cancel_trajectories(self, action: str) -> None: ...

    def call_service(
        self, name: str, srv_type: str, fields: Mapping[str, Any], timeout_s: float
    ) -> Mapping[str, Any]: ...

    def close(self) -> None: ...


def _stamp_s(header: Any) -> float:
    stamp = header.stamp
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


@dataclass
class _JointStateCache:
    """Latest joint positions by name, written from ROS callbacks."""

    positions: dict[str, float] = field(default_factory=dict)
    stamp_s: float | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def update(self, msg: Any) -> None:
        names = list(msg.name)
        values = list(msg.position)
        if len(names) != len(values):
            return
        with self.lock:
            for n, v in zip(names, values, strict=True):
                self.positions[str(n)] = float(v)
            self.stamp_s = _stamp_s(msg.header)

    def snapshot(self, joint_names: Sequence[str]) -> tuple[tuple[float, ...], float | None, float]:
        with self.lock:
            if self.stamp_s is None:
                raise PantheraTransportError(
                    MotionFailureCode.EXECUTION_STALE, "no joint state received yet"
                )
            missing = [n for n in joint_names if n not in self.positions]
            if missing:
                raise PantheraTransportError(
                    MotionFailureCode.EXECUTION_STALE,
                    f"joint state is missing {', '.join(missing)}",
                )
            q = tuple(self.positions[n] for n in joint_names)
            return q, self.positions.get(GRIPPER_JOINT), self.stamp_s


@dataclass
class Ros2ControlTransport:
    """Streams joint targets to ``arm_controller`` through ``FollowJointTrajectory``.

    Each target is sent as a one-point trajectory whose ``time_from_start`` equals the
    control period, so a new goal pre-empts the previous one. ``ros2_control`` has no
    hardware e-stop service; ``trigger_hardware_estop`` cancels both controllers' goals
    and latches the transport until :meth:`clear_estop` is called.
    """

    graph: RosGraph
    arm_action: str = "/arm_controller/follow_joint_trajectory"
    gripper_action: str = "/gripper_controller/follow_joint_trajectory"
    joint_states_topic: str = "/joint_states"
    joint_names: tuple[str, ...] = panthera.JOINT_NAMES
    transform_revision: str = "nominal"
    _cache: _JointStateCache = field(default_factory=_JointStateCache, init=False)
    _connected: bool = field(default=False, init=False)
    _last_gripper: float | None = field(default=None, init=False)
    estop_reason: str | None = field(default=None, init=False)

    def connect(self) -> None:
        if not self._connected:
            self.graph.subscribe(
                self.joint_states_topic, "sensor_msgs/msg/JointState", self._cache.update
            )
            self._connected = True

    def disconnect(self) -> None:
        if self._connected:
            self.graph.cancel_trajectories(self.arm_action)
            self.graph.cancel_trajectories(self.gripper_action)
        self._connected = False

    def _require(self) -> None:
        if not self._connected:
            raise PantheraTransportError(
                MotionFailureCode.BACKEND_UNAVAILABLE, "ros2_control transport is not connected"
            )

    def read_observation(self) -> ArmObservation:
        self._require()
        q, gripper, stamp = self._cache.snapshot(self.joint_names)
        state = JointState(joint_names=self.joint_names, positions=q, timestamp_s=stamp)
        return ArmObservation(
            joint_state=state,
            gripper_position=0.0 if gripper is None else gripper,
            timestamp_s=stamp,
            transform_revision=self.transform_revision,
        )

    def send_joint_target(
        self, positions: tuple[float, ...], gripper: float, duration_s: float
    ) -> None:
        self._require()
        if self.estop_reason is not None:
            raise PantheraTransportError(
                MotionFailureCode.BACKEND_UNAVAILABLE, f"e-stop latched: {self.estop_reason}"
            )
        if len(positions) != len(self.joint_names):
            raise PantheraTransportError(
                MotionFailureCode.INVALID_GOAL,
                f"expected {len(self.joint_names)} joint targets, got {len(positions)}",
            )
        if not math.isfinite(duration_s) or duration_s <= 0.0:
            raise PantheraTransportError(
                MotionFailureCode.INVALID_GOAL, "duration_s must be positive and finite"
            )
        self.graph.send_trajectory(self.arm_action, self.joint_names, positions, duration_s)
        if self._last_gripper is None or not math.isclose(
            gripper, self._last_gripper, abs_tol=1e-4
        ):
            self.graph.send_trajectory(
                self.gripper_action, (GRIPPER_JOINT,), (float(gripper),), duration_s
            )
            self._last_gripper = float(gripper)

    def hold_position(self) -> None:
        self._require()
        self.graph.cancel_trajectories(self.arm_action)
        q, _, _ = self._cache.snapshot(self.joint_names)
        self.graph.send_trajectory(self.arm_action, self.joint_names, q, 0.1)

    def trigger_hardware_estop(self, reason: str) -> None:
        self.estop_reason = reason
        self.graph.cancel_trajectories(self.arm_action)
        self.graph.cancel_trajectories(self.gripper_action)

    def clear_estop(self) -> None:
        self.estop_reason = None


@dataclass
class ArmControlNodeTransport:
    """Drives the vendor ``arm_control_node`` (C++ SDK over CAN) through its ROS 2 API.

    ``arm_joint_cmd`` makes the node move to the target at its own ``max_velocity``
    and blocks until it arrives, so this transport suits point-to-point waypoints, not
    15 Hz streaming. The gripper is set through ``gripper_srv`` in metres; the e-stop
    calls ``stop_srv`` and publishes ``enable_flag = false``.
    """

    graph: RosGraph
    namespace: str = ""
    joint_names: tuple[str, ...] = panthera.JOINT_NAMES
    transform_revision: str = "nominal"
    service_timeout_s: float = 2.0
    gripper_effort: float = 0.5
    _cache: _JointStateCache = field(default_factory=_JointStateCache, init=False)
    _status: Any = field(default=None, init=False)
    _connected: bool = field(default=False, init=False)
    _last_gripper: float | None = field(default=None, init=False)
    estop_reason: str | None = field(default=None, init=False)

    def _name(self, base: str) -> str:
        ns = self.namespace.strip("/")
        return f"/{ns}/{base}" if ns else f"/{base}"

    def _store_status(self, msg: Any) -> None:
        self._status = msg

    def connect(self) -> None:
        if self._connected:
            return
        self.graph.subscribe(
            self._name("joint_states_single"), "sensor_msgs/msg/JointState", self._cache.update
        )
        self.graph.subscribe(
            self._name("arm_status"), "panthera_interfaces/msg/ArmStatus", self._store_status
        )
        reply = self.graph.call_service(
            self._name("enable_srv"),
            "panthera_interfaces/srv/Enable",
            {"enable_request": True},
            self.service_timeout_s,
        )
        if not reply.get("enable_response", False):
            raise PantheraTransportError(
                MotionFailureCode.BACKEND_UNAVAILABLE, "arm_control_node refused to enable"
            )
        self._connected = True

    def disconnect(self) -> None:
        if self._connected:
            self.graph.publish(
                self._name("enable_flag"), "example_interfaces/msg/Bool", {"data": False}
            )
        self._connected = False

    def _require(self) -> None:
        if not self._connected:
            raise PantheraTransportError(
                MotionFailureCode.BACKEND_UNAVAILABLE, "arm_control_node transport is not connected"
            )

    def _check_status(self) -> None:
        status = self._status
        if status is None:
            return
        faults = [int(f) for f in status.motor_faults]
        if any(faults) or int(status.motion_status) == 2 or int(status.gripper_fault):
            detail = str(status.error_message) or f"motor faults {faults}"
            raise PantheraTransportError(
                MotionFailureCode.BACKEND_UNAVAILABLE, f"arm reports a fault: {detail}"
            )
        if not bool(status.arm_enabled):
            raise PantheraTransportError(
                MotionFailureCode.BACKEND_UNAVAILABLE, "arm is not enabled"
            )

    def read_observation(self) -> ArmObservation:
        self._require()
        self._check_status()
        q, gripper, stamp = self._cache.snapshot(self.joint_names)
        state = JointState(joint_names=self.joint_names, positions=q, timestamp_s=stamp)
        return ArmObservation(
            joint_state=state,
            gripper_position=0.0 if gripper is None else gripper,
            timestamp_s=stamp,
            transform_revision=self.transform_revision,
        )

    def send_joint_target(
        self, positions: tuple[float, ...], gripper: float, duration_s: float
    ) -> None:
        del duration_s  # the node uses its own max_velocity
        self._require()
        if self.estop_reason is not None:
            raise PantheraTransportError(
                MotionFailureCode.BACKEND_UNAVAILABLE, f"e-stop latched: {self.estop_reason}"
            )
        self._check_status()
        if len(positions) != len(self.joint_names):
            raise PantheraTransportError(
                MotionFailureCode.INVALID_GOAL,
                f"expected {len(self.joint_names)} joint targets, got {len(positions)}",
            )
        self.graph.publish(
            self._name("arm_joint_cmd"),
            "example_interfaces/msg/Float64MultiArray",
            {"data": [float(v) for v in positions]},
        )
        if self._last_gripper is None or not math.isclose(
            gripper, self._last_gripper, abs_tol=1e-4
        ):
            width = min(max(float(gripper), 0.0), GRIPPER_OPEN_M)
            reply = self.graph.call_service(
                self._name("gripper_srv"),
                "panthera_interfaces/srv/GripperSrv",
                {
                    "gripper_angle": width,
                    "gripper_effort": self.gripper_effort,
                    "gripper_code": 0,
                    "set_zero": False,
                },
                self.service_timeout_s,
            )
            if int(reply.get("code", -1)) != 0:
                raise PantheraTransportError(
                    MotionFailureCode.BACKEND_UNAVAILABLE,
                    f"gripper_srv failed with code {reply.get('code')}",
                )
            self._last_gripper = float(gripper)

    def hold_position(self) -> None:
        # arm_joint_cmd is blocking on the node side; sending the measured pose stops
        # further motion once the current command finishes.
        self._require()
        q, _, _ = self._cache.snapshot(self.joint_names)
        self.graph.publish(
            self._name("arm_joint_cmd"),
            "example_interfaces/msg/Float64MultiArray",
            {"data": list(q)},
        )

    def trigger_hardware_estop(self, reason: str) -> None:
        self.estop_reason = reason
        self.graph.publish(
            self._name("enable_flag"), "example_interfaces/msg/Bool", {"data": False}
        )
        # enable_flag already stops the motors if stop_srv is unreachable.
        with contextlib.suppress(PantheraTransportError):
            self.graph.call_service(
                self._name("stop_srv"), "std_srvs/srv/Trigger", {}, self.service_timeout_s
            )

    def clear_estop(self) -> None:
        self.estop_reason = None


def _resolve_type(type_name: str) -> Any:
    pkg, kind, name = type_name.split("/")
    return getattr(importlib.import_module(f"{pkg}.{kind}"), name)


def _fill(obj: Any, fields: Mapping[str, Any]) -> Any:
    for key, value in fields.items():
        setattr(obj, key, value)
    return obj


def _to_dict(msg: Any) -> dict[str, Any]:
    return {key: getattr(msg, key) for key in msg.get_fields_and_field_types()}


class RclpyGraph:
    """:class:`RosGraph` backed by ``rclpy`` with a background executor thread."""

    def __init__(self, node_name: str = "vrs_panthera_bridge") -> None:
        try:
            import rclpy
            from rclpy.action import ActionClient
            from rclpy.executors import MultiThreadedExecutor
        except ImportError as exc:
            raise PantheraTransportError(
                MotionFailureCode.BACKEND_UNAVAILABLE,
                "rclpy is not installed; source a ROS 2 Humble environment first",
            ) from exc
        self._rclpy = rclpy
        self._action_client_cls = ActionClient
        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node(node_name)
        self._executor = MultiThreadedExecutor()
        self._executor.add_node(self._node)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()
        self._publishers: dict[str, Any] = {}
        self._action_clients: dict[str, Any] = {}
        self._goal_handles: dict[str, list[Any]] = {}
        self._lock = threading.Lock()

    def now_s(self) -> float:
        return self._node.get_clock().now().nanoseconds * 1e-9

    def subscribe(self, topic: str, msg_type: str, callback: Callable[[Any], None]) -> None:
        self._node.create_subscription(_resolve_type(msg_type), topic, callback, 10)

    def publish(self, topic: str, msg_type: str, fields: Mapping[str, Any]) -> None:
        cls = _resolve_type(msg_type)
        pub = self._publishers.get(topic)
        if pub is None:
            pub = self._node.create_publisher(cls, topic, 10)
            self._publishers[topic] = pub
        pub.publish(_fill(cls(), fields))

    def _action_client(self, action: str) -> Any:
        client = self._action_clients.get(action)
        if client is None:
            cls = _resolve_type("control_msgs/action/FollowJointTrajectory")
            client = self._action_client_cls(self._node, cls, action)
            if not client.wait_for_server(timeout_sec=2.0):
                raise PantheraTransportError(
                    MotionFailureCode.BACKEND_UNAVAILABLE, f"action server {action} not available"
                )
            self._action_clients[action] = client
        return client

    def send_trajectory(
        self,
        action: str,
        joint_names: Sequence[str],
        positions: Sequence[float],
        time_from_start_s: float,
    ) -> None:
        client = self._action_client(action)
        goal_cls = _resolve_type("control_msgs/action/FollowJointTrajectory").Goal
        point_cls = _resolve_type("trajectory_msgs/msg/JointTrajectoryPoint")
        duration_cls = _resolve_type("builtin_interfaces/msg/Duration")
        sec = int(time_from_start_s)
        nanosec = round((time_from_start_s - sec) * 1e9)
        point = point_cls(
            positions=[float(v) for v in positions],
            time_from_start=duration_cls(sec=sec, nanosec=nanosec),
        )
        goal = goal_cls()
        goal.trajectory.joint_names = list(joint_names)
        goal.trajectory.points = [point]
        future = client.send_goal_async(goal)

        def _keep(done: Any) -> None:
            handle = done.result()
            if handle is not None and handle.accepted:
                with self._lock:
                    self._goal_handles.setdefault(action, []).append(handle)

        future.add_done_callback(_keep)

    def cancel_trajectories(self, action: str) -> None:
        with self._lock:
            handles = self._goal_handles.pop(action, [])
        for handle in handles:
            handle.cancel_goal_async()

    def call_service(
        self, name: str, srv_type: str, fields: Mapping[str, Any], timeout_s: float
    ) -> Mapping[str, Any]:
        cls = _resolve_type(srv_type)
        client = self._node.create_client(cls, name)
        try:
            if not client.wait_for_service(timeout_sec=timeout_s):
                raise PantheraTransportError(
                    MotionFailureCode.BACKEND_UNAVAILABLE, f"service {name} not available"
                )
            done = threading.Event()
            future = client.call_async(_fill(cls.Request(), fields))
            future.add_done_callback(lambda _f: done.set())
            if not done.wait(timeout_s) or future.result() is None:
                raise PantheraTransportError(
                    MotionFailureCode.TIMEOUT, f"service {name} did not answer"
                )
            return _to_dict(future.result())
        finally:
            self._node.destroy_client(client)

    def close(self) -> None:
        self._executor.shutdown()
        self._node.destroy_node()
        if self._rclpy.ok():
            self._rclpy.shutdown()
