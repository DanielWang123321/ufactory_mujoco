"""MuJoCo simulation suite for UFACTORY arms, grippers and depth cameras.

The top level exports the user-facing API. Lower-level constants and helpers
remain importable from their submodules (for example ``ufactory_mujoco.trajectory_check``,
``ufactory_mujoco.collision_detection``, or ``ufactory_mujoco.servo_lag``).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from .viewer import configure_backend

# MuJoCo imports GLFW while importing its rendering modules.
configure_backend()

if TYPE_CHECKING:
    from .bio_g2 import BioGripperG2Controller as BioGripperG2Controller
    from .calibration import (
        CalibrationError as CalibrationError,
        KinematicsCalibration as KinematicsCalibration,
        load_kinematics_calibration as load_kinematics_calibration,
    )
    from .collision_detection import (
        ERROR_COLLISION as ERROR_COLLISION,
        BatchedCurrentCollisionDetector as BatchedCurrentCollisionDetector,
        CurrentCollisionDetector as CurrentCollisionDetector,
    )
    from .collision_monitor import (
        ArmCollisionMonitor as ArmCollisionMonitor,
        ArmCollisionMonitorConfig as ArmCollisionMonitorConfig,
        CollisionMonitorError as CollisionMonitorError,
        CollisionWarning as CollisionWarning,
    )
    from .compose import (
        COMPOSED_MODELS as COMPOSED_MODELS,
        available_models as available_models,
        compose_model as compose_model,
        compose_spec as compose_spec,
        export_model as export_model,
        load_model as load_model,
        resolve_model_path as resolve_model_path,
    )
    from .config import (
        ConfigError as ConfigError,
        TaskConfig as TaskConfig,
        load_task_config as load_task_config,
        resolve_arm_scene as resolve_arm_scene,
    )
    from .dynamics import ArmDynamics as ArmDynamics, attach_payload as attach_payload
    from .ft_sensor import (
        AI1500Reader as AI1500Reader,
        SensorReading as SensorReading,
        apply_ft_sensor_wrench as apply_ft_sensor_wrench,
        clear_ft_sensor_wrench as clear_ft_sensor_wrench,
        is_hardware_ft_sensor_enabled as is_hardware_ft_sensor_enabled,
        read_hardware_ft_sensor as read_hardware_ft_sensor,
        read_hardware_ft_sensor_config as read_hardware_ft_sensor_config,
    )
    from .g2 import G2Controller as G2Controller
    from .gripper_protocol import (
        SimGripperProtocol as SimGripperProtocol,
        create_sim_gripper as create_sim_gripper,
    )
    from .grippers import (
        GRIPPER_SPECS as GRIPPER_SPECS,
        GraspError as GraspError,
        GripperActuationKind as GripperActuationKind,
        GripperSpec as GripperSpec,
        get_gripper_spec as get_gripper_spec,
        identify_gripper as identify_gripper,
        list_grippers as list_grippers,
    )
    from .joint_dynamics import (
        DynamicsCalibration as DynamicsCalibration,
        JointDynamicsSelection as JointDynamicsSelection,
        JointDynamicsValues as JointDynamicsValues,
        inject_joint_dynamics as inject_joint_dynamics,
        kt_output as kt_output,
        load_dynamics_calibration as load_dynamics_calibration,
        resolve_joint_dynamics as resolve_joint_dynamics,
    )
    from .kinematics import (
        fk_pose as fk_pose,
        manipulability as manipulability,
        pose_jacobian as pose_jacobian,
        quat_error as quat_error,
        site_jacobian as site_jacobian,
        solve_ik as solve_ik,
        solve_joint_velocity as solve_joint_velocity,
    )
    from .linear_motor import (
        AL0700_STROKE_MM as AL0700_STROKE_MM,
        DragChain as DragChain,
        RailConfig as RailConfig,
        RailController as RailController,
        RailSimulation as RailSimulation,
        RailViewer as RailViewer,
        has_linear_motor as has_linear_motor,
        move_to_rail_position as move_to_rail_position,
    )
    from .planning import (
        CollisionChecker as CollisionChecker,
        PlanningError as PlanningError,
        optimize_path_clearance as optimize_path_clearance,
        plan_collision_free as plan_collision_free,
        shortcut_path as shortcut_path,
    )
    from .robot_interface import RobotInterface as RobotInterface
    from .robotiq import RobotiqController as RobotiqController
    from .robots import (
        ARMS as ARMS,
        MODEL_CATEGORIES as MODEL_CATEGORIES,
        MODELS_ROOT as MODELS_ROOT,
        SCENES as SCENES,
        WHEEL_EXCLUDED_CAMERAS as WHEEL_EXCLUDED_CAMERAS,
        ArmSpec as ArmSpec,
        ModelResourceError as ModelResourceError,
        model_dir as model_dir,
    )
    from .safety import MotionApproval as MotionApproval, SafetyGateError as SafetyGateError
    from .servo_lag import (
        SERVO_LAG_PRESETS as SERVO_LAG_PRESETS,
        ServoLagConfig as ServoLagConfig,
        ServoLagFilter as ServoLagFilter,
    )
    from .sim_robot import SimRobot as SimRobot
    from .torque_monitor import (
        ArmTorqueMonitor as ArmTorqueMonitor,
        TorqueOverloadError as TorqueOverloadError,
        TorqueOverloadEvent as TorqueOverloadEvent,
        TorqueOverloadSummary as TorqueOverloadSummary,
        TorqueOverloadWarning as TorqueOverloadWarning,
    )
    from .trajectory import (
        JointTrajectory as JointTrajectory,
        plan_cartesian_line as plan_cartesian_line,
        plan_joint_waypoints as plan_joint_waypoints,
        plan_ptp_lspb as plan_ptp_lspb,
        plan_ptp_quintic as plan_ptp_quintic,
    )
    from .xarm_robot import XArmRobot as XArmRobot

__version__ = "0.3.0"

_EXPORTS_BY_MODULE: dict[str, tuple[str, ...]] = {
    ".sim_robot": ("SimRobot",),
    ".xarm_robot": ("XArmRobot",),
    ".robot_interface": ("RobotInterface",),
    ".robots": (
        "ARMS", "ArmSpec", "SCENES", "MODELS_ROOT", "MODEL_CATEGORIES",
        "WHEEL_EXCLUDED_CAMERAS", "model_dir", "ModelResourceError",
    ),
    ".config": ("resolve_arm_scene", "TaskConfig", "load_task_config", "ConfigError"),
    ".compose": (
        "resolve_model_path", "load_model", "available_models", "COMPOSED_MODELS",
        "compose_spec", "compose_model", "export_model",
    ),
    ".kinematics": (
        "fk_pose", "solve_ik", "quat_error", "site_jacobian",
        "pose_jacobian", "solve_joint_velocity", "manipulability",
    ),
    ".trajectory": (
        "JointTrajectory", "plan_ptp_quintic", "plan_ptp_lspb",
        "plan_joint_waypoints", "plan_cartesian_line",
    ),
    ".dynamics": ("ArmDynamics", "attach_payload"),
    ".torque_monitor": (
        "ArmTorqueMonitor", "TorqueOverloadError", "TorqueOverloadEvent",
        "TorqueOverloadSummary", "TorqueOverloadWarning",
    ),
    ".collision_detection": ("ERROR_COLLISION", "CurrentCollisionDetector", "BatchedCurrentCollisionDetector"),
    ".collision_monitor": (
        "ArmCollisionMonitor", "ArmCollisionMonitorConfig", "CollisionMonitorError", "CollisionWarning",
    ),
    ".servo_lag": ("SERVO_LAG_PRESETS", "ServoLagConfig", "ServoLagFilter"),
    ".joint_dynamics": (
        "JointDynamicsSelection", "JointDynamicsValues", "DynamicsCalibration",
        "load_dynamics_calibration", "resolve_joint_dynamics", "inject_joint_dynamics", "kt_output",
    ),
    ".ft_sensor": (
        "AI1500Reader", "SensorReading",
        "apply_ft_sensor_wrench", "clear_ft_sensor_wrench",
        "is_hardware_ft_sensor_enabled", "read_hardware_ft_sensor", "read_hardware_ft_sensor_config",
    ),
    ".planning": (
        "CollisionChecker",
        "plan_collision_free",
        "shortcut_path",
        "optimize_path_clearance",
        "PlanningError",
    ),
    ".g2": ("G2Controller",),
    ".bio_g2": ("BioGripperG2Controller",),
    ".robotiq": ("RobotiqController",),
    ".grippers": (
        "GripperActuationKind", "GRIPPER_SPECS", "GripperSpec",
        "get_gripper_spec", "list_grippers", "identify_gripper", "GraspError",
    ),
    ".gripper_protocol": ("SimGripperProtocol", "create_sim_gripper"),
    ".safety": ("MotionApproval", "SafetyGateError"),
    ".calibration": ("KinematicsCalibration", "load_kinematics_calibration", "CalibrationError"),
    ".linear_motor": (
        "AL0700_STROKE_MM", "DragChain", "RailConfig", "RailController",
        "RailSimulation", "RailViewer", "has_linear_motor", "move_to_rail_position",
    ),
}

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    name: (mod, name)
    for mod, names in _EXPORTS_BY_MODULE.items()
    for name in names
}

__all__ = ["__version__", *_LAZY_EXPORTS]


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
