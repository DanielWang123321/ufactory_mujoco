"""Model registry: resource roots, arm specs, and the data used to assemble composite models.

This module holds data only and imports nothing else from the package. ``compose`` builds
models from it with ``MjSpec.attach``; ``config`` resolves task scenes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
CONFIGS_ROOT = _PACKAGE / "configs"
MODELS_ROOT = Path(os.environ.get("UFACTORY_MUJOCO_MODELS", _PACKAGE / "models")).expanduser()

MODEL_CATEGORIES: dict[str, tuple[str, ...]] = {
    "robots": ("lite6", "uf850", "xarm5", "xarm6", "xarm7"),
    "end_effectors": (
        "bio_gripper_g2",
        "gripper_g2",
        "lite6_gripper",
        "lite6_vacuum_gripper",
        "robotiq_2f_140",
        "robotiq_2f_85",
        "vacuum_gripper",
    ),
    "cameras": ("d405", "d435", "gemini_305", "zed_x_nano"),
    "mounts": (
        "camera_stand",
        "lite6_base_plate",
        "robotiq_mounting",
        "uf850_base_plate",
        "xarm_base_plate",
    ),
    "accessories": ("al0700", "ft_sensor"),
}
PART_CATEGORY: dict[str, str] = {
    name: category
    for category, names in MODEL_CATEGORIES.items()
    for name in names
}


def model_dir(name: str, root: Path | None = None) -> Path:
    """Return the directory of atomic model ``name`` under ``root`` (default ``MODELS_ROOT``)."""
    base = MODELS_ROOT if root is None else Path(root)
    category = PART_CATEGORY.get(name)
    if category is not None:
        return base / category / name
    for cat in MODEL_CATEGORIES:
        candidate = base / cat / name
        if candidate.is_dir():
            return candidate
    return base / name

SCENES = ("scene", "obstacles", "pick_place", "box_pack")
TASK_SCENES = ("pick_place", "box_pack")
AL0700_ACTUATOR = "al0700_position"
AL0700_SLIDE_JOINT = "al0700_slide"


def is_valid_serial_number(sn: object) -> bool:
    """Return True when ``sn`` is a non-empty string with at least 8 stripped characters."""
    return isinstance(sn, str) and len(sn.strip()) >= 8


class ConfigError(ValueError):
    """A task configuration failed strict validation."""


class ModelResourceError(ConfigError):
    """A valid task selection refers to a missing model resource."""


@dataclass(frozen=True)
class ArmSpec:
    """Arm identity. ``grippers`` is the compatible set, not the built assets."""

    key: str
    dof: int
    tcp_site: str
    grippers: tuple[str, ...]


_XARM_SERIES = ("xarm5", "xarm6", "xarm7", "uf850")
RAIL_ARMS = ("xarm5", "xarm6", "xarm7")
# Gripper keys accepted by the xArm series and UF850, and the model-name suffix of each.
_XARM_GRIPPER_SUFFIXES = {
    "gripper_g2": "with_gripper",
    "bio_gripper_g2": "with_bio_gripper",
    "robotiq_2f_85": "with_robotiq_2f_85",
    "robotiq_2f_140": "with_robotiq_2f_140",
    "vacuum_gripper": "with_vacuum_gripper",
    "ft_sensor": "with_ft_sensor",
    "ft_sensor_and_gripper": "with_ft_sensor_and_gripper",
    "ft_sensor_and_vacuum_gripper": "with_ft_sensor_and_vacuum_gripper",
}
_LITE6_GRIPPER_SUFFIXES = {"lite6_gripper": "with_gripper", "lite6_vacuum_gripper": "with_vacuum_gripper"}

ARMS: dict[str, ArmSpec] = {
    "lite6": ArmSpec("lite6", 6, "attachment_site", tuple(_LITE6_GRIPPER_SUFFIXES)),
    **{arm: ArmSpec(arm, dof, "attachment_site", tuple(_XARM_GRIPPER_SUFFIXES))
       for arm, dof in (("xarm5", 5), ("xarm6", 6), ("xarm7", 7), ("uf850", 6))},
}

# Firmware / URDF variant keys of the same arms.
ROBOT_KEY_ALIASES = {"xarm5_1305": "xarm5", "xarm6_1305": "xarm6", "xarm7_1305": "xarm7"}


def resolve_robot_alias(raw_key: object, *, case_insensitive: bool = False) -> str | None:
    """Resolve an arm key or variant alias (e.g. ``xarm6_1305``) to ``ARMS``, or ``None``."""
    if not isinstance(raw_key, str):
        return None
    cleaned = raw_key.strip()
    if case_insensitive:
        cleaned = cleaned.lower()
    if not cleaned:
        return None
    mapped = ROBOT_KEY_ALIASES.get(cleaned, cleaned)
    return mapped if mapped in ARMS else None

# Controller ``device_type`` of each arm as reported by firmware v2.8.x together with ``axis``
# (xArm6, Lite 6 and UF850 all report 6 axes; only the device type tells them apart).
CONTROLLER_DEVICE_TYPES = {"xarm5": 5, "xarm6": 6, "xarm7": 7, "lite6": 9, "uf850": 12}

# UFACTORY Studio default TCP offset of each end effector on the bare flange,
# [x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg]. Robotiq values include the 11 mm adapter.
# Real runs compare the controller TCP offset with these (plus FT_SENSOR_LIFT / STAND_FLANGE_LIFT).
TOOL_TCP_OFFSET_MM_DEG: dict[str, tuple[float, float, float, float, float, float]] = {
    "gripper_g2": (0.0, 0.0, 178.6, 0.0, 0.0, 0.0),
    "bio_gripper_g2": (157.64, 0.0, 59.5, 0.0, 0.0, 0.0),
    "robotiq_2f_85": (0.0, 0.0, 173.8, 0.0, 0.0, 0.0),
    "robotiq_2f_140": (0.0, 0.0, 246.1, 0.0, 0.0, 0.0),
    "vacuum_gripper": (0.0, 0.0, 126.0, 0.0, 0.0, 0.0),
    "lite6_gripper": (0.0, 0.0, 75.3, 0.0, 0.0, 0.0),
    "lite6_vacuum_gripper": (0.0, 0.0, 61.0, 0.0, 0.0, 0.0),
}
FT_SENSOR_LIFT = 0.0586  # AI1500 output face above the arm flange (m)
# End effectors that mount on the AI1500 output face (every xArm-flange tool).
FT_SENSOR_TOOLS = ("gripper_g2", "vacuum_gripper", "bio_gripper_g2", "robotiq_2f_85", "robotiq_2f_140")

# Default gripper of the pick-place and box-pack task scenes of each arm.
TASK_GRIPPERS = {"lite6": "lite6_gripper", **{arm: "gripper_g2" for arm in _XARM_SERIES}}
# Grippers the task scenes accept (any arm that carries them) and the modes each supports.
# Bio Gripper G2 and the vacuum gripper have no grasp physics in these scenes, so they plan
# (dry-run) and drive a controller but do not simulate. Controller modes are open on every arm
# that carries the gripper: each run is checked against the unit's calibration, the controller TCP,
# trajectory check and program checks, and the sdk-sim replay before real motion.
_ALL_MODES = ("sim", "dry-run", "sdk-sim", "real")
_PLAN_AND_CONTROLLER = ("dry-run", "sdk-sim", "real")
TASK_GRIPPER_MODES: dict[tuple[str, str], tuple[str, ...]] = {
    ("pick_place", "gripper_g2"): _ALL_MODES,
    ("pick_place", "lite6_gripper"): _ALL_MODES,
    ("pick_place", "robotiq_2f_85"): _ALL_MODES,
    ("pick_place", "robotiq_2f_140"): _ALL_MODES,
    ("pick_place", "bio_gripper_g2"): _PLAN_AND_CONTROLLER,
    ("pick_place", "vacuum_gripper"): _PLAN_AND_CONTROLLER,
    ("box_pack", "gripper_g2"): _ALL_MODES,
    ("box_pack", "lite6_gripper"): _ALL_MODES,
    ("box_pack", "robotiq_2f_85"): _ALL_MODES,
    ("box_pack", "robotiq_2f_140"): _ALL_MODES,
}


def combo_name(robot: str, gripper: str) -> str:
    """Model name of ``robot`` with gripper key ``gripper`` (e.g. ``xarm6_with_gripper``)."""
    suffixes = _LITE6_GRIPPER_SUFFIXES if robot == "lite6" else _XARM_GRIPPER_SUFFIXES
    return f"{robot}_{suffixes[gripper]}"


# ----------------------------------------------------------------------------
# Composite model assemblies
# ----------------------------------------------------------------------------

CAMERAS = MODEL_CATEGORIES["cameras"]
# Third-party camera CAD excluded from PyPI wheel/sdist builds; available in source checkouts
# or via UFACTORY_MUJOCO_MODELS.
WHEEL_EXCLUDED_CAMERAS: tuple[str, ...] = ("gemini_305", "zed_x_nano")


@dataclass(frozen=True)
class ModelAssembly:
    """Parts of a composite model. A camera is always carried by the camera stand."""

    arm: str | None
    tool: str | None = None
    ft_sensor: bool = False
    camera: str | None = None
    base_plate: bool = False
    linear_motor: bool = False


def _model_assemblies() -> dict[str, ModelAssembly]:
    assemblies = {f"camera_stand_with_{cam}": ModelAssembly(None, camera=cam) for cam in CAMERAS}
    assemblies.update({f"{arm}_with_base_plate": ModelAssembly(arm, base_plate=True) for arm in ARMS})
    assemblies.update({f"{arm}_with_al0700": ModelAssembly(arm, linear_motor=True) for arm in RAIL_ARMS})
    assemblies["lite6_with_gripper"] = ModelAssembly("lite6", "lite6_gripper")
    assemblies["lite6_with_vacuum_gripper"] = ModelAssembly("lite6", "lite6_vacuum_gripper")
    assemblies["lite6_with_d435"] = ModelAssembly("lite6", camera="d435")
    assemblies["lite6_with_gripper_and_d435"] = ModelAssembly("lite6", "lite6_gripper", camera="d435")
    for arm in _XARM_SERIES:
        assemblies[f"{arm}_with_gripper"] = ModelAssembly(arm, "gripper_g2")
        assemblies[f"{arm}_with_bio_gripper"] = ModelAssembly(arm, "bio_gripper_g2")
        assemblies[f"{arm}_with_robotiq_2f_85"] = ModelAssembly(arm, "robotiq_2f_85")
        assemblies[f"{arm}_with_robotiq_2f_140"] = ModelAssembly(arm, "robotiq_2f_140")
        assemblies[f"{arm}_with_vacuum_gripper"] = ModelAssembly(arm, "vacuum_gripper")
        assemblies[f"{arm}_with_d435"] = ModelAssembly(arm, camera="d435")
        assemblies[f"{arm}_with_gripper_and_d435"] = ModelAssembly(arm, "gripper_g2", camera="d435")
        assemblies[f"{arm}_with_ft_sensor"] = ModelAssembly(arm, ft_sensor=True)
        assemblies[f"{arm}_with_ft_sensor_and_gripper"] = ModelAssembly(arm, "gripper_g2", ft_sensor=True)
        assemblies[f"{arm}_with_ft_sensor_and_vacuum_gripper"] = ModelAssembly(
            arm, "vacuum_gripper", ft_sensor=True
        )
    assemblies["xarm6_with_robotiq_2f_85_and_d435"] = ModelAssembly("xarm6", "robotiq_2f_85", camera="d435")
    assemblies["xarm6_with_robotiq_2f_140_and_d435"] = ModelAssembly("xarm6", "robotiq_2f_140", camera="d435")
    for cam in CAMERAS:
        assemblies.setdefault(f"xarm6_with_gripper_and_{cam}", ModelAssembly("xarm6", "gripper_g2", camera=cam))
    return dict(sorted(assemblies.items()))


MODEL_ASSEMBLIES: dict[str, ModelAssembly] = _model_assemblies()


# ----------------------------------------------------------------------------
# Mounting data (values of the validated 0.1.7 assemblies)
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Tool:
    """How an end effector part is mounted on the arm flange.

    ``tcp`` is the part's site that becomes ``attachment_site``; ``None`` adds one at
    ``suction_site``. Exclude pairs may use ``{flange}``, ``{prev}`` (the flange's parent
    link) and ``{root}``.
    """

    root: str
    tcp: str | None = "link_tcp"
    actuator: str | None = None
    adapter: str | None = None
    mesh_prefix: str = ""
    drop_root_excludes: bool = False
    excludes: tuple[tuple[str, str], ...] = (("{flange}", "{root}"),)


_LITE6_TOOL_EXCLUDES = (("link4", "link6"), ("{flange}", "{root}"), ("{prev}", "{root}"), ("link4", "{root}"))
ROBOTIQ_MOUNTING_LIFT = 0.011  # UFACTORY 11 mm xArm-to-Robotiq flange adapter height

TOOLS: dict[str, Tool] = {
    "gripper_g2": Tool("xarm_gripper_base_link", actuator="gripper", mesh_prefix="g2_", drop_root_excludes=True),
    "bio_gripper_g2": Tool("bio_gripper_g2_base_link"),
    "robotiq_2f_85": Tool("robotiq_2f_85_base_link", adapter="robotiq_mounting"),
    "robotiq_2f_140": Tool("robotiq_2f_140_base_link", adapter="robotiq_mounting"),
    "vacuum_gripper": Tool("xarm_vacuum_gripper_link", tcp=None,
                           excludes=(("{flange}", "{root}"), ("{prev}", "{root}"))),
    "lite6_gripper": Tool("uflite_gripper_link", excludes=_LITE6_TOOL_EXCLUDES),
    "lite6_vacuum_gripper": Tool("uflite_vacuum_gripper_link", tcp=None, excludes=_LITE6_TOOL_EXCLUDES),
}

# `ready` arm pose of anything mounted on these flanges: the zero-roll IK pose that puts the
# Gripper G2 TCP at (300, 0, 300) mm, pointing down. `home` stays all-zero joints.
COMBO_READY: dict[str, tuple[float, ...]] = {
    "xarm5": (0, -0.63088336, -0.837867545, 1.468750905, 0),
    "xarm6": (0, -0.63088336, -0.837867545, 0, 1.468750905, 0),
    "xarm7": (0, -0.612697406, 0, 0.831413847, 0, 1.444111253, 0),
    "uf850": (0, 0.305871495, -0.534714507, 0, -0.840586002, 0),
}
# At all-zero joints a tool on these flanges reaches below the floor, so their combinations
# also get an `init` keyframe (the `ready` pose) to start from.
COMBO_INIT_ARMS = frozenset({"xarm5", "xarm6", "xarm7"})


def needs_combo_init(assembly: ModelAssembly | None) -> bool:
    """True when a mounted composite reaches below the floor at all-zero joints (adds ``init``)."""
    if assembly is None:
        return False
    mounted = assembly.tool is not None or assembly.camera is not None or assembly.ft_sensor
    if not mounted or assembly.arm is None or assembly.arm not in COMBO_READY:
        return False
    # UF850+robotiq_2f_140+11 mm adapter reaches 246.1 mm down vs 238 mm home flange height.
    return assembly.arm in COMBO_INIT_ARMS or (assembly.arm == "uf850" and assembly.tool == "robotiq_2f_140")

# Scene statistic (center, extent) of arms carrying a tool or camera.
COMBO_STATISTIC = {"lite6": ((0.25, 0, 0.25), 0.7), **{arm: ((0.3, 0, 0.3), 0.9) for arm in _XARM_SERIES}}

# Bio Gripper G2 flange mount (pos, quat), shared across all xArm-flange robots.
_BIO_GRIPPER_XARM_MOUNT = ((0.022642, 0.000814, 0.002516), (0.99999506177, 0, 0, -0.0031426798269))
BIO_GRIPPER_MOUNT: dict[str, tuple[tuple[float, ...], tuple[float, ...] | None]] = {
    arm: _BIO_GRIPPER_XARM_MOUNT for arm in _XARM_SERIES
}

# Base plate part, least-squares fit of link_base on the plate (pos, yaw) per arm.
_XARM_BASE_PLATE_FIT = ("xarm_base_plate", (-0.00012433, -0.00038722, -0.00001016), 0.000002356)
BASE_PLATE_MOUNT: dict[str, tuple[str, tuple[float, float, float], float]] = {
    "xarm5": _XARM_BASE_PLATE_FIT,
    "xarm6": _XARM_BASE_PLATE_FIT,
    "xarm7": _XARM_BASE_PLATE_FIT,
    "uf850": ("uf850_base_plate", (-0.00001021, 0.00000350, 0.00000420), 0.0),
    "lite6": ("lite6_base_plate", (0.00298920, 0.00001614, 0.0), 0.000000298),
}

# AL0700 700 mm linear rail arm mount (pos, quat) on al0700_carriage (yaw -90 deg).
AL0700_ARM_MOUNT: tuple[tuple[float, float, float], tuple[float, float, float, float]] = (
    (0.0, 0.0, 0.107),
    (0.707106781186548, 0.0, 0.0, -0.707106781186548),
)
AL0700_STATISTIC = ((0.35, 0.0, 0.40), 1.5)

# Camera stand on a flange, and cameras on the stand (camera_stand coordinates).
STAND_FLANGE_QUAT = (0.707106781, 0.707106781, 0, 0)
STAND_FLANGE_LIFT = 0.003  # the stand's flange plate raises the gripper or TCP by 3 mm
STAND_MOUNT_TARGET = (0.0675, 0.003, 0.0)
_R_STANDARD = ((0, 1, 0), (0, 0, 1), (1, 0, 0))
_R_GEMINI = ((0, 0, 1), (0, -1, 0), (1, 0, 0))
# camera -> (mount site offset in the camera body, clearance along stand y, rotation)
CAMERA_MOUNT = {
    "d405": ((0.0, 0.0, -0.023), 0.0, _R_STANDARD),
    "d435": ((0.0, 0.0, -0.025), 0.000055, _R_STANDARD),
    "gemini_305": ((0.018348755, 0.023076703, -0.017177002), 0.0, _R_GEMINI),
    "zed_x_nano": ((0.0, 0.0, 0.0), 0.0, _R_STANDARD),
}

# Task scene geometry that is not part of the hashed task configuration.
TASK_STATISTIC_CENTER = {
    **{(arm, "pick_place"): (0.30, 0, 0.15) for arm in ("lite6", *_XARM_SERIES)},
    ("lite6", "box_pack"): (0.20, 0.02, 0.15),
    **{(arm, "box_pack"): (x, 0, 0.15)
       for arm, x in (("xarm5", 0.28), ("xarm6", 0.3), ("xarm7", 0.32), ("uf850", 0.35))},
}
TASK_STATISTIC_EXTENT = 0.9
# Cube stands (box half sizes) raise the Lite 6 box-pack feed cubes by 20 mm.
TASK_STANDS = {"lite6": {"box_pack": (0.016, 0.016, 0.01)}}
