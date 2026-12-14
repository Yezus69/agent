"""Gate 1 Self-Supervised 3D Embodied Visuomotor Foundation (Subproblem A)."""

from couch.brain.motor.arm import (
    Gate1HybridArm,
    Gate1MotorArm,
    Gate1MpcArm,
    Gate1PolicyArm,
    Gate2NavArm,
    load_gate1_checkpoint,
    save_gate1_checkpoint,
)
from couch.brain.motor.body_schema import (
    SensorimotorAvatarDiscovery,
    discover_control_effects,
    stick_vec,
    stick_vecs_batch,
)
from couch.brain.motor.dynamics import HORIZON, ActionEffect3DNet
from couch.brain.motor.policy import MotorPolicy3D
from couch.brain.motor.tracker3d import TargetTracker3D, build_goal_tensors, extract_ego_vec

__all__ = [
    "ActionEffect3DNet",
    "Gate1HybridArm",
    "Gate1MotorArm",
    "Gate1MpcArm",
    "Gate1PolicyArm",
    "Gate2NavArm",
    "HORIZON",
    "MotorPolicy3D",
    "SensorimotorAvatarDiscovery",
    "TargetTracker3D",
    "build_goal_tensors",
    "discover_control_effects",
    "extract_ego_vec",
    "load_gate1_checkpoint",
    "save_gate1_checkpoint",
    "stick_vec",
    "stick_vecs_batch",
]
