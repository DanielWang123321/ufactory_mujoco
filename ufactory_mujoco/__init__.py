"""MuJoCo simulation suite for UFACTORY arms, grippers and depth cameras.

The top level exports the user-facing API. Lower-level constants and helpers
remain importable from their submodules (for example ``ufactory_mujoco.preflight``,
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
    )
    from .calibration import (
        KinematicsCalibration as KinematicsCalibration,
    )
    from .calibration import (
        load_kinematics_calibration as load_kinematics_calibration,
    )
    from .collision_detection import (
        ERROR_COLLISION as ERROR_COLLISION,
    )
    from .collision_detection import (
        BatchedCurrentCollisionDetector as BatchedCurrentCollisionDetector,
    )
    from .collision_detection import (
        CurrentCollisionDetector as CurrentCollisionDetector,
    )
    from .collision_monitor import (
        ArmCollisionMonitor as ArmCollisionMonitor,
    )
    from .collision_monitor import (
        ArmCollisionMonitorConfig as ArmCollisionMonitorConfig,
    )
    from .collision_monitor import (
        CollisionMonitorError as CollisionMonitorError,
    )
    from .collision_monitor import (
        CollisionWarning as CollisionWarning,
    )
    from .compose import (
        COMPOSED_MODELS as COMPOSED_MODELS,
    )
    from .compose import (
        available_models as available_models,
    )
    from .compose import (
        compose_model as compose_model,
    )
    from .compose import (
        compose_spec as compose_spec,
    )
    from .compose import (
        export_model as export_model,
    )
    from .compose import (
        load_model as load_model,
    )
    from .compose import (
        resolve_model_path as resolve_model_path,
    )
    from .config import (
        ConfigError as ConfigError,
    )
    from .config import (
        TaskConfig as TaskConfig,
    )
    from .config import (
        load_task_config as load_task_config,
    )
    from .config import (
        resolve_arm_scene as resolve_arm_scene,
    )
    from .dynamics import ArmDynamics as ArmDynamics
    from .dynamics import attach_payload as attach_payload
    from .ft_sensor import (
        AI1500Reader as AI1500Reader,
    )
    from .ft_sensor import (
        FTSensorReader as FTSensorReader,
    )
    from .ft_sensor import (
        SensorReading as SensorReading,
    )
    from .ft_sensor import (
        apply_ft_sensor_wrench as apply_ft_sensor_wrench,
    )
    from .ft_sensor import (
        clear_ft_sensor_wrench as clear_ft_sensor_wrench,
    )
    from .ft_sensor import (
        is_hardware_ft_sensor_enabled as is_hardware_ft_sensor_enabled,
    )
    from .ft_sensor import (
        read_hardware_ft_sensor as read_hardware_ft_sensor,
    )
    from .ft_sensor import (
        read_hardware_ft_sensor_config as read_hardware_ft_sensor_config,
    )
    from .g2 import G2Controller as G2Controller
    from .gripper_protocol import (
        SimGripperProtocol as SimGripperProtocol,
    )
    from .gripper_protocol import (
        create_sim_gripper as create_sim_gripper,
    )
    from .grippers import (
        GRIPPER_SPECS as GRIPPER_SPECS,
    )
    from .grippers import (
        GraspError as GraspError,
    )
    from .grippers import (
        GripperActuationKind as GripperActuationKind,
    )
    from .grippers import (
        GripperSpec as GripperSpec,
    )
    from .grippers import (
        get_gripper_spec as get_gripper_spec,
    )
    from .grippers import (
        identify_gripper as identify_gripper,
    )
    from .grippers import (
        list_grippers as list_grippers,
    )
    from .joint_dynamics import (
        DynamicsCalibration as DynamicsCalibration,
    )
    from .joint_dynamics import (
        JointDynamicsSelection as JointDynamicsSelection,
    )
    from .joint_dynamics import (
        JointDynamicsValues as JointDynamicsValues,
    )
    from .joint_dynamics import (
        inject_joint_dynamics as inject_joint_dynamics,
    )
    from .joint_dynamics import (
        kt_output as kt_output,
    )
    from .joint_dynamics import (
        load_dynamics_calibration as load_dynamics_calibration,
    )
    from .joint_dynamics import (
        resolve_joint_dynamics as resolve_joint_dynamics,
    )
    from .kinematics import (
        fk_pose as fk_pose,
    )
    from .kinematics import (
        manipulability as manipulability,
    )
    from .kinematics import (
        pose_jacobian as pose_jacobian,
    )
    from .kinematics import (
        quat_error as quat_error,
    )
    from .kinematics import (
        site_jacobian as site_jacobian,
    )
    from .kinematics import (
        solve_ik as solve_ik,
    )
    from .kinematics import (
        solve_joint_velocity as solve_joint_velocity,
    )
    from .linear_motor import (
        AL0700_STROKE_MM as AL0700_STROKE_MM,
    )
    from .linear_motor import (
        DragChain as DragChain,
    )
    from .linear_motor import (
        RailConfig as RailConfig,
    )
    from .linear_motor import (
        RailController as RailController,
    )
    from .linear_motor import (
        RailSimulation as RailSimulation,
    )
    from .linear_motor import (
        RailViewer as RailViewer,
    )
    from .linear_motor import (
        create_rail_viewer as create_rail_viewer,
    )
    from .linear_motor import (
        has_linear_motor as has_linear_motor,
    )
    from .linear_motor import (
        move_to_rail_position as move_to_rail_position,
    )
    from .planning import (
        CollisionChecker as CollisionChecker,
    )
    from .planning import (
        PlanningError as PlanningError,
    )
    from .planning import (
        plan_collision_free as plan_collision_free,
    )
    from .planning import (
        shortcut_path as shortcut_path,
    )
    from .robot_interface import RobotInterface as RobotInterface
    from .robotiq import RobotiqController as RobotiqController
    from .robots import (
        ARMS as ARMS,
    )
    from .robots import (
        MODEL_CATEGORIES as MODEL_CATEGORIES,
    )
    from .robots import (
        MODELS_ROOT as MODELS_ROOT,
    )
    from .robots import (
        SCENES as SCENES,
    )
    from .robots import (
        WHEEL_EXCLUDED_CAMERAS as WHEEL_EXCLUDED_CAMERAS,
    )
    from .robots import (
        ArmSpec as ArmSpec,
    )
    from .robots import (
        ModelResourceError as ModelResourceError,
    )
    from .robots import (
        model_dir as model_dir,
    )
    from .safety import MotionApproval as MotionApproval
    from .safety import SafetyGateError as SafetyGateError
    from .servo_lag import (
        SERVO_LAG_PRESETS as SERVO_LAG_PRESETS,
    )
    from .servo_lag import (
        ServoLagConfig as ServoLagConfig,
    )
    from .servo_lag import (
        ServoLagFilter as ServoLagFilter,
    )
    from .sim_robot import SimRobot as SimRobot
    from .torque_monitor import (
        ArmTorqueMonitor as ArmTorqueMonitor,
    )
    from .torque_monitor import (
        TorqueOverloadError as TorqueOverloadError,
    )
    from .torque_monitor import (
        TorqueOverloadEvent as TorqueOverloadEvent,
    )
    from .torque_monitor import (
        TorqueOverloadSummary as TorqueOverloadSummary,
    )
    from .torque_monitor import (
        TorqueOverloadWarning as TorqueOverloadWarning,
    )
    from .trajectory import (
        JointTrajectory as JointTrajectory,
    )
    from .trajectory import (
        plan_cartesian_line as plan_cartesian_line,
    )
    from .trajectory import (
        plan_joint_waypoints as plan_joint_waypoints,
    )
    from .trajectory import (
        plan_ptp_lspb as plan_ptp_lspb,
    )
    from .trajectory import (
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
        "AI1500Reader", "FTSensorReader", "SensorReading",
        "apply_ft_sensor_wrench", "clear_ft_sensor_wrench",
        "is_hardware_ft_sensor_enabled", "read_hardware_ft_sensor", "read_hardware_ft_sensor_config",
    ),
    ".planning": ("CollisionChecker", "plan_collision_free", "shortcut_path", "PlanningError"),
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
        "RailSimulation", "RailViewer", "create_rail_viewer", "has_linear_motor", "move_to_rail_position",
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
