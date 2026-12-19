"""Control adapters for the Panthera-HT arm (not yet run on the physical arm)."""

from .panthera_interface import (
    ArmObservation,
    JointConvention,
    MockPantheraTransport,
    PantheraTransport,
    PantheraTransportError,
    SafePantheraController,
    StepOutcome,
)
from .ros2_transport import (
    GRIPPER_OPEN_M,
    ArmControlNodeTransport,
    RclpyGraph,
    Ros2ControlTransport,
    RosGraph,
)

VENDOR_ROS2_CONVENTION = JointConvention(gripper_raw_closed=0.0, gripper_raw_open=GRIPPER_OPEN_M)
"""Joint and gripper convention for the vendor ROS 2 stack: gripper width 0 to 0.04 m."""

__all__ = [
    "GRIPPER_OPEN_M",
    "VENDOR_ROS2_CONVENTION",
    "ArmControlNodeTransport",
    "ArmObservation",
    "JointConvention",
    "MockPantheraTransport",
    "PantheraTransport",
    "PantheraTransportError",
    "RclpyGraph",
    "Ros2ControlTransport",
    "RosGraph",
    "SafePantheraController",
    "StepOutcome",
]
