"""MuJoCo simulation suite for UFACTORY arms, grippers and depth cameras.

The top level exports the user-facing API. Lower-level helpers stay importable
from their submodules (for example ``ufactory_mujoco.preflight``).
"""

from .viewer import configure_backend

# MuJoCo imports GLFW while importing its rendering modules.
configure_backend()

from .bio_g2 import BioGripperG2Controller
from .calibration import CalibrationError, KinematicsCalibration, load_kinematics_calibration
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
from .grippers import GraspError, GripperSpec, identify_gripper
from .joint_dynamics import (
    DynamicsCalibration,
    JointDynamicsSelection,
    JointDynamicsValues,
    inject_joint_dynamics,
    kt_output,
    load_dynamics_calibration,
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
    "JointDynamicsSelection",
    "JointDynamicsValues",
    "DynamicsCalibration",
    "load_dynamics_calibration",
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
    "GripperSpec",
    "identify_gripper",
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
