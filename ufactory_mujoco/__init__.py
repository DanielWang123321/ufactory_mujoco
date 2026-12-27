"""MuJoCo simulation suite for UFACTORY arms, grippers and depth cameras.

The top level exports the user-facing API. Lower-level helpers stay importable
from their submodules (for example ``ufactory_mujoco.preflight``).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from .viewer import configure_backend

# MuJoCo imports GLFW while importing its rendering modules.
configure_backend()

if TYPE_CHECKING:
    from .bio_g2 import BioGripperG2Controller
    from .calibration import CalibrationError, KinematicsCalibration, load_kinematics_calibration
    from .collision_detection import (
        C31_CREDIT_GOAL,
        C31_MIN_JOINT_SPEED_RAD_S,
        C31_REFERENCE_FREQ_HZ,
        C31_ROBOT_COEFFICIENTS,
        C31_SENSITIVITY_TABLE,
        C31_THEORY_TORQUE_RATIO,
        DEFAULT_COLLISION_SENSITIVITY,
        ERROR_COLLISION,
        MAX_COLLISION_SENSITIVITY,
        MIN_COLLISION_SENSITIVITY,
        BatchedCollisionCheckResult,
        BatchedCurrentCollisionDetector,
        CollisionCheckResult,
        CollisionJointCoefficients,
        CollisionSensitivityParams,
        CurrentCollisionDetector,
        RobotCollisionGroupSpec,
        resolve_joint_coefficients,
    )
    from .collision_monitor import (
        ArmCollisionMonitor,
        ArmCollisionMonitorConfig,
        CollisionMonitorError,
        CollisionWarning,
        collision_result_to_event_dict,
    )
    from .compose import (
        COMPOSED_MODELS,
        available_models,
        compose_model,
        compose_spec,
        export_model,
        load_model,
        resolve_model_path,
    )
    from .config import ConfigError, TaskConfig, load_task_config, resolve_arm_scene
    from .dynamics import ArmDynamics, attach_payload
    from .ft_sensor import (
        AI1500Reader,
        FTSensorReader,
        SensorReading,
        apply_ft_sensor_wrench,
        clear_ft_sensor_wrench,
        is_hardware_ft_sensor_enabled,
        read_hardware_ft_sensor,
        read_hardware_ft_sensor_config,
    )
    from .g2 import G2Controller
    from .gripper_protocol import SimGripperProtocol, create_sim_gripper
    from .grippers import (
        GRIPPER_SPECS,
        GraspError,
        GripperActuationKind,
        GripperSpec,
        get_gripper_spec,
        identify_gripper,
        list_grippers,
    )
    from .joint_dynamics import (
        DynamicsCalibration,
        JointDynamicsSelection,
        JointDynamicsValues,
        find_dynamics_calibration_yaml,
        inject_joint_dynamics,
        kt_output,
        load_dynamics_calibration,
        resolve_dynamics_calibration_path,
        resolve_joint_dynamics,
    )
    from .kinematics import (
        fk_pose,
        manipulability,
        pose_jacobian,
        quat_error,
        site_jacobian,
        solve_ik,
        solve_joint_velocity,
    )
    from .linear_motor import (
        AL0700_STROKE_MM,
        DragChain,
        RailConfig,
        RailController,
        RailSimulation,
        RailViewer,
        create_rail_viewer,
        has_linear_motor,
        move_to_rail_position,
    )
    from .planning import CollisionChecker, PlanningError, plan_collision_free, shortcut_path
    from .robot_interface import RobotInterface
    from .robotiq import RobotiqController
    from .robots import (
        ARMS,
        MODEL_CATEGORIES,
        MODELS_ROOT,
        SCENES,
        WHEEL_EXCLUDED_CAMERAS,
        ArmSpec,
        ModelResourceError,
        model_dir,
    )
    from .safety import MotionApproval, SafetyGateError
    from .servo_lag import (
        SERVO_LAG_MODES,
        SERVO_LAG_PRESETS,
        ServoLagConfig,
        ServoLagFilter,
        ServoLagOutput,
        ServoLagPreset,
        apply_mujoco_actuator_delay,
        extract_pd_tau_s,
        resolve_servo_lag_config,
        resolve_servo_lag_preset,
        seed_mujoco_actuator_history,
    )
    from .sim_robot import SimRobot
    from .torque_monitor import (
        ArmTorqueMonitor,
        TorqueOverloadError,
        TorqueOverloadEvent,
        TorqueOverloadSummary,
        TorqueOverloadWarning,
    )
    from .trajectory import (
        JointTrajectory,
        plan_cartesian_line,
        plan_joint_waypoints,
        plan_ptp_lspb,
        plan_ptp_quintic,
    )
    from .xarm_robot import XArmRobot

__version__ = "0.2.3"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SimRobot": (".sim_robot", "SimRobot"),
    "XArmRobot": (".xarm_robot", "XArmRobot"),
    "RobotInterface": (".robot_interface", "RobotInterface"),
    "ARMS": (".robots", "ARMS"),
    "ArmSpec": (".robots", "ArmSpec"),
    "SCENES": (".robots", "SCENES"),
    "resolve_arm_scene": (".config", "resolve_arm_scene"),
    "MODELS_ROOT": (".robots", "MODELS_ROOT"),
    "MODEL_CATEGORIES": (".robots", "MODEL_CATEGORIES"),
    "WHEEL_EXCLUDED_CAMERAS": (".robots", "WHEEL_EXCLUDED_CAMERAS"),
    "model_dir": (".robots", "model_dir"),
    "resolve_model_path": (".compose", "resolve_model_path"),
    "load_model": (".compose", "load_model"),
    "available_models": (".compose", "available_models"),
    "COMPOSED_MODELS": (".compose", "COMPOSED_MODELS"),
    "compose_spec": (".compose", "compose_spec"),
    "compose_model": (".compose", "compose_model"),
    "export_model": (".compose", "export_model"),
    "fk_pose": (".kinematics", "fk_pose"),
    "solve_ik": (".kinematics", "solve_ik"),
    "quat_error": (".kinematics", "quat_error"),
    "site_jacobian": (".kinematics", "site_jacobian"),
    "pose_jacobian": (".kinematics", "pose_jacobian"),
    "solve_joint_velocity": (".kinematics", "solve_joint_velocity"),
    "manipulability": (".kinematics", "manipulability"),
    "JointTrajectory": (".trajectory", "JointTrajectory"),
    "plan_ptp_quintic": (".trajectory", "plan_ptp_quintic"),
    "plan_ptp_lspb": (".trajectory", "plan_ptp_lspb"),
    "plan_joint_waypoints": (".trajectory", "plan_joint_waypoints"),
    "plan_cartesian_line": (".trajectory", "plan_cartesian_line"),
    "ArmDynamics": (".dynamics", "ArmDynamics"),
    "attach_payload": (".dynamics", "attach_payload"),
    "ArmTorqueMonitor": (".torque_monitor", "ArmTorqueMonitor"),
    "TorqueOverloadError": (".torque_monitor", "TorqueOverloadError"),
    "TorqueOverloadEvent": (".torque_monitor", "TorqueOverloadEvent"),
    "TorqueOverloadSummary": (".torque_monitor", "TorqueOverloadSummary"),
    "TorqueOverloadWarning": (".torque_monitor", "TorqueOverloadWarning"),
    "ERROR_COLLISION": (".collision_detection", "ERROR_COLLISION"),
    "C31_CREDIT_GOAL": (".collision_detection", "C31_CREDIT_GOAL"),
    "C31_MIN_JOINT_SPEED_RAD_S": (".collision_detection", "C31_MIN_JOINT_SPEED_RAD_S"),
    "C31_REFERENCE_FREQ_HZ": (".collision_detection", "C31_REFERENCE_FREQ_HZ"),
    "C31_ROBOT_COEFFICIENTS": (".collision_detection", "C31_ROBOT_COEFFICIENTS"),
    "C31_SENSITIVITY_TABLE": (".collision_detection", "C31_SENSITIVITY_TABLE"),
    "C31_THEORY_TORQUE_RATIO": (".collision_detection", "C31_THEORY_TORQUE_RATIO"),
    "MIN_COLLISION_SENSITIVITY": (".collision_detection", "MIN_COLLISION_SENSITIVITY"),
    "MAX_COLLISION_SENSITIVITY": (".collision_detection", "MAX_COLLISION_SENSITIVITY"),
    "DEFAULT_COLLISION_SENSITIVITY": (".collision_detection", "DEFAULT_COLLISION_SENSITIVITY"),
    "CollisionSensitivityParams": (".collision_detection", "CollisionSensitivityParams"),
    "RobotCollisionGroupSpec": (".collision_detection", "RobotCollisionGroupSpec"),
    "CollisionJointCoefficients": (".collision_detection", "CollisionJointCoefficients"),
    "CollisionCheckResult": (".collision_detection", "CollisionCheckResult"),
    "BatchedCollisionCheckResult": (".collision_detection", "BatchedCollisionCheckResult"),
    "CurrentCollisionDetector": (".collision_detection", "CurrentCollisionDetector"),
    "BatchedCurrentCollisionDetector": (".collision_detection", "BatchedCurrentCollisionDetector"),
    "resolve_joint_coefficients": (".collision_detection", "resolve_joint_coefficients"),
    "ArmCollisionMonitor": (".collision_monitor", "ArmCollisionMonitor"),
    "ArmCollisionMonitorConfig": (".collision_monitor", "ArmCollisionMonitorConfig"),
    "CollisionMonitorError": (".collision_monitor", "CollisionMonitorError"),
    "CollisionWarning": (".collision_monitor", "CollisionWarning"),
    "collision_result_to_event_dict": (".collision_monitor", "collision_result_to_event_dict"),
    "JointDynamicsSelection": (".joint_dynamics", "JointDynamicsSelection"),
    "JointDynamicsValues": (".joint_dynamics", "JointDynamicsValues"),
    "DynamicsCalibration": (".joint_dynamics", "DynamicsCalibration"),
    "find_dynamics_calibration_yaml": (".joint_dynamics", "find_dynamics_calibration_yaml"),
    "load_dynamics_calibration": (".joint_dynamics", "load_dynamics_calibration"),
    "resolve_dynamics_calibration_path": (".joint_dynamics", "resolve_dynamics_calibration_path"),
    "resolve_joint_dynamics": (".joint_dynamics", "resolve_joint_dynamics"),
    "inject_joint_dynamics": (".joint_dynamics", "inject_joint_dynamics"),
    "kt_output": (".joint_dynamics", "kt_output"),
    "AI1500Reader": (".ft_sensor", "AI1500Reader"),
    "FTSensorReader": (".ft_sensor", "FTSensorReader"),
    "SensorReading": (".ft_sensor", "SensorReading"),
    "apply_ft_sensor_wrench": (".ft_sensor", "apply_ft_sensor_wrench"),
    "clear_ft_sensor_wrench": (".ft_sensor", "clear_ft_sensor_wrench"),
    "is_hardware_ft_sensor_enabled": (".ft_sensor", "is_hardware_ft_sensor_enabled"),
    "read_hardware_ft_sensor": (".ft_sensor", "read_hardware_ft_sensor"),
    "read_hardware_ft_sensor_config": (".ft_sensor", "read_hardware_ft_sensor_config"),
    "CollisionChecker": (".planning", "CollisionChecker"),
    "plan_collision_free": (".planning", "plan_collision_free"),
    "shortcut_path": (".planning", "shortcut_path"),
    "PlanningError": (".planning", "PlanningError"),
    "G2Controller": (".g2", "G2Controller"),
    "BioGripperG2Controller": (".bio_g2", "BioGripperG2Controller"),
    "RobotiqController": (".robotiq", "RobotiqController"),
    "GripperActuationKind": (".grippers", "GripperActuationKind"),
    "GRIPPER_SPECS": (".grippers", "GRIPPER_SPECS"),
    "GripperSpec": (".grippers", "GripperSpec"),
    "get_gripper_spec": (".grippers", "get_gripper_spec"),
    "list_grippers": (".grippers", "list_grippers"),
    "identify_gripper": (".grippers", "identify_gripper"),
    "SimGripperProtocol": (".gripper_protocol", "SimGripperProtocol"),
    "create_sim_gripper": (".gripper_protocol", "create_sim_gripper"),
    "GraspError": (".grippers", "GraspError"),
    "TaskConfig": (".config", "TaskConfig"),
    "load_task_config": (".config", "load_task_config"),
    "ConfigError": (".config", "ConfigError"),
    "ModelResourceError": (".robots", "ModelResourceError"),
    "MotionApproval": (".safety", "MotionApproval"),
    "SafetyGateError": (".safety", "SafetyGateError"),
    "KinematicsCalibration": (".calibration", "KinematicsCalibration"),
    "load_kinematics_calibration": (".calibration", "load_kinematics_calibration"),
    "CalibrationError": (".calibration", "CalibrationError"),
    "AL0700_STROKE_MM": (".linear_motor", "AL0700_STROKE_MM"),
    "DragChain": (".linear_motor", "DragChain"),
    "RailConfig": (".linear_motor", "RailConfig"),
    "RailController": (".linear_motor", "RailController"),
    "RailSimulation": (".linear_motor", "RailSimulation"),
    "RailViewer": (".linear_motor", "RailViewer"),
    "create_rail_viewer": (".linear_motor", "create_rail_viewer"),
    "has_linear_motor": (".linear_motor", "has_linear_motor"),
    "move_to_rail_position": (".linear_motor", "move_to_rail_position"),
    "SERVO_LAG_MODES": (".servo_lag", "SERVO_LAG_MODES"),
    "SERVO_LAG_PRESETS": (".servo_lag", "SERVO_LAG_PRESETS"),
    "ServoLagConfig": (".servo_lag", "ServoLagConfig"),
    "ServoLagFilter": (".servo_lag", "ServoLagFilter"),
    "ServoLagOutput": (".servo_lag", "ServoLagOutput"),
    "ServoLagPreset": (".servo_lag", "ServoLagPreset"),
    "apply_mujoco_actuator_delay": (".servo_lag", "apply_mujoco_actuator_delay"),
    "extract_pd_tau_s": (".servo_lag", "extract_pd_tau_s"),
    "resolve_servo_lag_config": (".servo_lag", "resolve_servo_lag_config"),
    "resolve_servo_lag_preset": (".servo_lag", "resolve_servo_lag_preset"),
    "seed_mujoco_actuator_history": (".servo_lag", "seed_mujoco_actuator_history"),
}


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

__all__ = [
    "__version__",
    # robots, models and runtime composition
    "SimRobot",
    "XArmRobot",
    "RobotInterface",
    "ARMS",
    "ArmSpec",
    "SCENES",
    "resolve_arm_scene",
    "MODELS_ROOT",
    "MODEL_CATEGORIES",
    "WHEEL_EXCLUDED_CAMERAS",
    "model_dir",
    "resolve_model_path",
    "load_model",
    "available_models",
    "COMPOSED_MODELS",
    "compose_spec",
    "compose_model",
    "export_model",
    # kinematics
    "fk_pose",
    "solve_ik",
    "quat_error",
    "site_jacobian",
    "pose_jacobian",
    "solve_joint_velocity",
    "manipulability",
    # trajectories
    "JointTrajectory",
    "plan_ptp_quintic",
    "plan_ptp_lspb",
    "plan_joint_waypoints",
    "plan_cartesian_line",
    # dynamics
    "ArmDynamics",
    "attach_payload",
    "ArmTorqueMonitor",
    "TorqueOverloadError",
    "TorqueOverloadEvent",
    "TorqueOverloadSummary",
    "TorqueOverloadWarning",
    # C31 current-dynamics collision detection
    "ERROR_COLLISION",
    "C31_CREDIT_GOAL",
    "C31_MIN_JOINT_SPEED_RAD_S",
    "C31_REFERENCE_FREQ_HZ",
    "C31_ROBOT_COEFFICIENTS",
    "C31_SENSITIVITY_TABLE",
    "C31_THEORY_TORQUE_RATIO",
    "MIN_COLLISION_SENSITIVITY",
    "MAX_COLLISION_SENSITIVITY",
    "DEFAULT_COLLISION_SENSITIVITY",
    "CollisionSensitivityParams",
    "RobotCollisionGroupSpec",
    "CollisionJointCoefficients",
    "CollisionCheckResult",
    "BatchedCollisionCheckResult",
    "CurrentCollisionDetector",
    "BatchedCurrentCollisionDetector",
    "resolve_joint_coefficients",
    "ArmCollisionMonitor",
    "ArmCollisionMonitorConfig",
    "CollisionMonitorError",
    "CollisionWarning",
    "collision_result_to_event_dict",
    # servo lag
    "SERVO_LAG_MODES",
    "SERVO_LAG_PRESETS",
    "ServoLagConfig",
    "ServoLagFilter",
    "ServoLagOutput",
    "ServoLagPreset",
    "apply_mujoco_actuator_delay",
    "extract_pd_tau_s",
    "resolve_servo_lag_config",
    "resolve_servo_lag_preset",
    "seed_mujoco_actuator_history",
    "JointDynamicsSelection",
    "JointDynamicsValues",
    "DynamicsCalibration",
    "find_dynamics_calibration_yaml",
    "load_dynamics_calibration",
    "resolve_dynamics_calibration_path",
    "resolve_joint_dynamics",
    "inject_joint_dynamics",
    "kt_output",
    # force/torque sensor
    "AI1500Reader",
    "FTSensorReader",
    "SensorReading",
    "apply_ft_sensor_wrench",
    "clear_ft_sensor_wrench",
    "is_hardware_ft_sensor_enabled",
    "read_hardware_ft_sensor",
    "read_hardware_ft_sensor_config",
    # collision-free planning
    "CollisionChecker",
    "plan_collision_free",
    "shortcut_path",
    "PlanningError",
    # grippers
    "G2Controller",
    "BioGripperG2Controller",
    "RobotiqController",
    "GripperActuationKind",
    "GRIPPER_SPECS",
    "GripperSpec",
    "get_gripper_spec",
    "list_grippers",
    "identify_gripper",
    "SimGripperProtocol",
    "create_sim_gripper",
    "GraspError",
    # task configuration
    "TaskConfig",
    "load_task_config",
    "ConfigError",
    "ModelResourceError",
    # hardware
    "MotionApproval",
    "SafetyGateError",
    "KinematicsCalibration",
    "load_kinematics_calibration",
    "CalibrationError",
    # linear motor
    "AL0700_STROKE_MM",
    "DragChain",
    "RailConfig",
    "RailController",
    "RailSimulation",
    "RailViewer",
    "create_rail_viewer",
    "has_linear_motor",
    "move_to_rail_position",
]
