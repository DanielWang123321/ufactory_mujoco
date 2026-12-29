"""Arm joint dynamics profiles, per-unit calibration, and runtime injection.

Model-level values live in ``configs/joint_dynamics.yaml`` (the same numbers as ufactory_genesis
07b6d83). They are written into every arm model the package compiles; the joint attributes in the
static MJCF files are a legacy baseline and stay unchanged.

Profiles:

* ``compensated`` (default): physical armature and damping, frictionloss 0, because the
  controller servo compensates dry friction.
* ``raw``: ``compensated`` plus the physical Coulomb frictionloss.

A per-unit calibration (schema-v1 YAML, the ufactory_genesis format) is bound to one robot model
and one complete serial number. It overrides armature and damping in both profiles and
frictionloss only under ``raw``.

Torque comparisons: the controller's estimated joint torque already subtracts the firmware
friction model, so it matches rigid-body plus armature torque. Motor current times
``kt_output_nm_per_a`` also contains damping and Coulomb friction; at standstill the friction can
be anywhere within +-frictionloss.
"""

from __future__ import annotations

import functools
import hashlib
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from .robots import ARMS, CONFIGS_ROOT, RECIPES, ConfigError, is_valid_serial_number, resolve_robot_alias

PROFILE_COMPENSATED = "compensated"
PROFILE_RAW = "raw"
PROFILES = (PROFILE_COMPENSATED, PROFILE_RAW)
TORQUE_SOURCE_ESTIMATED = "estimated"
TORQUE_SOURCE_CURRENT = "current"
TORQUE_SOURCES = (TORQUE_SOURCE_ESTIMATED, TORQUE_SOURCE_CURRENT)
JOINT_DYNAMICS_YAML = CONFIGS_ROOT / "joint_dynamics.yaml"
STANDSTILL_TOL_RAD_S = 1e-3
DYNAMICS_CALIBRATION_ENV = "XARM_DYNAMICS_CALIBRATION"
DYNAMICS_CALIBRATION_DIR_ENV = "XARM_DYNAMICS_CALIBRATION_DIR"
DYNAMICS_CALIBRATION_AUTO = "auto"
DEFAULT_CALIBRATIONS_DIR = Path("calibrations")
# Local per-unit calibrations at the repository root (source checkouts only, gitignored).
REPO_CALIBRATIONS_DIR = Path(__file__).resolve().parents[1] / "calibrations"

_FIELDS = ("armature", "damping", "frictionloss")
_CONFIG_ROOT_KEYS = frozenset({"schema_version", "source", "arms"})
_CONFIG_ARM_KEYS = frozenset({"kt_output_nm_per_a", "profiles"})
_CALIBRATION_ROOT_KEYS = frozenset(
    {"schema_version", "robot_key", "serial_number", "joints", "source", "temperatures_c_ref"}
)


class JointDynamicsError(ConfigError):
    """A joint dynamics configuration, calibration, or injection failed strict validation."""


def canonical_arm_key(raw_key: str) -> str:
    """Map an arm key or firmware variant key (``xarm6_1305``) to an ``ARMS`` key."""
    if not isinstance(raw_key, str) or not raw_key.strip():
        raise JointDynamicsError("robot key must be a non-empty string")
    key = resolve_robot_alias(raw_key, case_insensitive=False)
    if key is None:
        raise JointDynamicsError(f"unknown robot key: {raw_key!r}")
    return key


def _number(value: Any, *, field: str, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise JointDynamicsError(f"{field} must be a number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0 or (positive and out == 0.0):
        kind = "positive" if positive else "non-negative"
        raise JointDynamicsError(f"{field} must be finite and {kind}, got {value!r}")
    return out


def _numbers(raw: Any, *, field: str, size: int, positive: bool = False) -> tuple[float, ...]:
    if isinstance(raw, str | bytes) or not isinstance(raw, Sequence) or len(raw) != size:
        raise JointDynamicsError(f"{field} must be a list of {size} numbers")
    return tuple(_number(v, field=field, positive=positive) for v in raw)


@dataclass(frozen=True)
class JointDynamicsValues:
    """Per-joint armature (kg*m^2), damping (N*m*s/rad) and frictionloss (N*m)."""

    armature: tuple[float, ...]
    damping: tuple[float, ...]
    frictionloss: tuple[float, ...]

    def __post_init__(self) -> None:
        dof = len(self.armature)
        for name in _FIELDS:
            values = getattr(self, name)
            if len(values) != dof:
                raise JointDynamicsError(f"joint dynamics {name} has {len(values)} values, expected {dof}")
            object.__setattr__(self, name, tuple(_number(v, field=name) for v in values))

    @property
    def dof(self) -> int:
        return len(self.armature)

    def as_dict(self) -> dict[str, list[float]]:
        return {name: list(getattr(self, name)) for name in _FIELDS}


@dataclass(frozen=True)
class ArmJointDynamics:
    """Model-level joint dynamics of one arm."""

    kt_output_nm_per_a: tuple[float, ...]
    profiles: Mapping[str, JointDynamicsValues]


@dataclass(frozen=True)
class JointDynamicsConfig:
    """Validated ``configs/joint_dynamics.yaml``."""

    source: str
    sha256: str
    path: str
    arms: Mapping[str, ArmJointDynamics]


@functools.lru_cache(maxsize=4)
def _load_config(path_str: str) -> JointDynamicsConfig:
    path = Path(path_str)
    raw_bytes = path.read_bytes()
    data = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(data, Mapping):
        raise JointDynamicsError(f"{path}: root must be a mapping")
    unknown = sorted(set(data) - _CONFIG_ROOT_KEYS)
    if unknown:
        raise JointDynamicsError(f"{path}: unknown top-level field(s): {unknown}")
    if data.get("schema_version") != 1 or isinstance(data.get("schema_version"), bool):
        raise JointDynamicsError(f"{path}: schema_version must be 1")
    source = data.get("source")
    if not isinstance(source, str) or not source.strip():
        raise JointDynamicsError(f"{path}: source is required")
    arms_raw = data.get("arms")
    if not isinstance(arms_raw, Mapping) or set(arms_raw) != set(ARMS):
        raise JointDynamicsError(f"{path}: arms must list exactly {sorted(ARMS)}")
    arms: dict[str, ArmJointDynamics] = {}
    for arm, entry in arms_raw.items():
        context = f"{path}: arms.{arm}"
        if not isinstance(entry, Mapping) or set(entry) != _CONFIG_ARM_KEYS:
            raise JointDynamicsError(f"{context} must have exactly {sorted(_CONFIG_ARM_KEYS)}")
        dof = ARMS[arm].dof
        kt = _numbers(entry["kt_output_nm_per_a"], field=f"{context}.kt_output_nm_per_a", size=dof, positive=True)
        profiles_raw = entry["profiles"]
        if not isinstance(profiles_raw, Mapping) or set(profiles_raw) != set(PROFILES):
            raise JointDynamicsError(f"{context}.profiles must define exactly {list(PROFILES)}")
        profiles: dict[str, JointDynamicsValues] = {}
        for profile, values in profiles_raw.items():
            if not isinstance(values, Mapping) or set(values) != set(_FIELDS):
                raise JointDynamicsError(f"{context}.profiles.{profile} must define exactly {list(_FIELDS)}")
            profiles[profile] = JointDynamicsValues(
                *(_numbers(values[name], field=f"{context}.profiles.{profile}.{name}", size=dof) for name in _FIELDS)
            )
        arms[arm] = ArmJointDynamics(kt_output_nm_per_a=kt, profiles=profiles)
    return JointDynamicsConfig(
        source=source.strip(), sha256=hashlib.sha256(raw_bytes).hexdigest(), path=str(path), arms=arms
    )


def load_joint_dynamics_config(path: str | Path | None = None) -> JointDynamicsConfig:
    """Load and validate the model-level joint dynamics configuration (cached per path)."""
    resolved = Path(path).expanduser().resolve() if path is not None else JOINT_DYNAMICS_YAML
    return _load_config(str(resolved))


def profile_values(robot: str, profile: str = PROFILE_COMPENSATED) -> JointDynamicsValues:
    """Model-level values of ``profile`` for ``robot``."""
    if profile not in PROFILES:
        raise JointDynamicsError(f"unknown dynamics profile {profile!r}; expected one of {list(PROFILES)}")
    return load_joint_dynamics_config().arms[canonical_arm_key(robot)].profiles[profile]


def kt_output(robot: str) -> np.ndarray:
    """Official output-side torque constants (N*m/A): motor kt times gear ratio."""
    return np.asarray(load_joint_dynamics_config().arms[canonical_arm_key(robot)].kt_output_nm_per_a)


@dataclass(frozen=True)
class JointDynamicsOverride:
    """Optional per-joint values of a per-unit calibration."""

    armature: float | None = None
    damping: float | None = None
    frictionloss: float | None = None


@dataclass(frozen=True)
class DynamicsCalibration:
    """Per-unit joint dynamics calibration bound to one robot model and one serial number."""

    robot_key: str
    raw_robot_key: str
    serial_number: str
    joints: Mapping[str, JointDynamicsOverride]
    sha256: str
    source_path: str
    source: str | None = None
    temperatures_c_ref: tuple[float, ...] | None = None

    def validate_serial(self, serial_number: str | None) -> None:
        """Raise when a reported controller serial number differs from the calibration's."""
        if serial_number is None:
            return
        actual = str(serial_number).strip()
        if actual and actual != self.serial_number:
            raise JointDynamicsError(
                f"dynamics calibration {self.source_path} is for SN {self.serial_number!r}, "
                f"but the connected robot reported {actual!r}"
            )


def load_dynamics_calibration(
    path: str | Path, *, robot: str, serial_number: str | None = None
) -> DynamicsCalibration:
    """Load a schema-v1 per-unit dynamics calibration with strict robot and serial checks."""
    resolved = Path(path).expanduser().resolve()
    try:
        raw_bytes = resolved.read_bytes()
    except OSError as exc:
        raise JointDynamicsError(f"cannot read dynamics calibration {resolved}: {exc}") from exc
    try:
        data = yaml.safe_load(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise JointDynamicsError(f"{resolved}: invalid YAML: {exc}") from exc
    if not isinstance(data, Mapping):
        raise JointDynamicsError(f"{resolved}: dynamics calibration root must be a mapping")
    if data.get("schema_version") != 1 or isinstance(data.get("schema_version"), bool):
        raise JointDynamicsError(f"{resolved}: schema_version must be 1")
    unknown = sorted(set(data) - _CALIBRATION_ROOT_KEYS)
    if unknown:
        raise JointDynamicsError(f"{resolved}: unknown top-level field(s): {unknown}")

    expected = canonical_arm_key(robot)
    raw_robot_key = data.get("robot_key")
    if not isinstance(raw_robot_key, str) or not raw_robot_key.strip():
        raise JointDynamicsError(f"{resolved}: robot_key is required")
    file_robot = canonical_arm_key(raw_robot_key)
    if file_robot != expected:
        raise JointDynamicsError(f"{resolved}: robot_key mismatch (file={file_robot!r}, expected={expected!r})")

    serial = data.get("serial_number")
    if not is_valid_serial_number(serial):
        raise JointDynamicsError(f"{resolved}: serial_number must be a complete hardware serial number")
    assert isinstance(serial, str)
    serial = serial.strip()
    if serial_number is not None and str(serial_number).strip() and serial != str(serial_number).strip():
        raise JointDynamicsError(
            f"{resolved}: serial_number mismatch (file={serial!r}, expected={str(serial_number).strip()!r})"
        )

    dof = ARMS[expected].dof
    names = [f"joint{i}" for i in range(1, dof + 1)]
    joints_raw = data.get("joints")
    if not isinstance(joints_raw, Mapping):
        raise JointDynamicsError(f"{resolved}: joints must be a mapping")
    missing = [n for n in names if n not in joints_raw]
    extra = sorted(set(joints_raw) - set(names))
    if missing or extra:
        raise JointDynamicsError(f"{resolved}: joint set mismatch; missing={missing}, extra={extra}")
    joints: dict[str, JointDynamicsOverride] = {}
    for name in names:
        entry = joints_raw[name]
        if not isinstance(entry, Mapping):
            raise JointDynamicsError(f"{resolved}: joints.{name} must be a mapping")
        unknown_fields = sorted(set(entry) - set(_FIELDS))
        if unknown_fields:
            raise JointDynamicsError(f"{resolved}: unknown field(s) in joints.{name}: {unknown_fields}")
        joints[name] = JointDynamicsOverride(
            **{
                key: None if entry.get(key) is None else _number(entry[key], field=f"{resolved}: joints.{name}.{key}")
                for key in _FIELDS
            }
        )

    temps: tuple[float, ...] | None = None
    if data.get("temperatures_c_ref") is not None:
        raw_temps = data["temperatures_c_ref"]
        if isinstance(raw_temps, str | bytes) or not isinstance(raw_temps, Sequence) or len(raw_temps) != dof:
            raise JointDynamicsError(f"{resolved}: temperatures_c_ref must have {dof} finite values")
        temps = tuple(float(t) for t in raw_temps)
        if not all(math.isfinite(t) for t in temps):
            raise JointDynamicsError(f"{resolved}: temperatures_c_ref must contain only finite values")

    source = data.get("source")
    return DynamicsCalibration(
        robot_key=expected,
        raw_robot_key=raw_robot_key.strip(),
        serial_number=serial,
        joints=joints,
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        source_path=str(resolved),
        source=None if source is None else str(source).strip(),
        temperatures_c_ref=temps,
    )


def resolve_joint_dynamics(
    robot: str,
    profile: str = PROFILE_COMPENSATED,
    calibration: DynamicsCalibration | None = None,
    *,
    zero_frictionloss: bool = False,
) -> JointDynamicsValues:
    """Effective values: the profile, then the per-unit calibration, then an optional zero-friction override.

    The calibration overrides armature and damping in both profiles and frictionloss only under ``raw``.
    """
    key = canonical_arm_key(robot)
    base = profile_values(key, profile)
    armature, damping, frictionloss = list(base.armature), list(base.damping), list(base.frictionloss)
    if calibration is not None:
        if calibration.robot_key != key:
            raise JointDynamicsError(
                f"dynamics calibration is for {calibration.robot_key!r}, not {key!r}: {calibration.source_path}"
            )
        for i in range(base.dof):
            override = calibration.joints[f"joint{i + 1}"]
            if override.armature is not None:
                armature[i] = override.armature
            if override.damping is not None:
                damping[i] = override.damping
            if profile == PROFILE_RAW and override.frictionloss is not None:
                frictionloss[i] = override.frictionloss
    if zero_frictionloss:
        frictionloss = [0.0] * base.dof
    return JointDynamicsValues(tuple(armature), tuple(damping), tuple(frictionloss))


@dataclass(frozen=True)
class JointDynamicsSelection:
    """What to inject: a profile, an optional per-unit calibration, and an optional zero-friction override."""

    profile: str = PROFILE_COMPENSATED
    calibration: DynamicsCalibration | None = None
    zero_frictionloss: bool = False

    def __post_init__(self) -> None:
        if self.profile not in PROFILES:
            raise JointDynamicsError(f"unknown dynamics profile {self.profile!r}; expected one of {list(PROFILES)}")

    @property
    def is_default(self) -> bool:
        return self == DEFAULT_JOINT_DYNAMICS

    def values(self, robot: str) -> JointDynamicsValues:
        return resolve_joint_dynamics(
            robot, self.profile, self.calibration, zero_frictionloss=self.zero_frictionloss
        )

    def physical_values(self, robot: str) -> JointDynamicsValues:
        """``raw`` values with this selection's calibration: the reference for motor-current comparisons."""
        return resolve_joint_dynamics(robot, PROFILE_RAW, self.calibration)

    def record(self, robot: str | None = None) -> dict[str, Any]:
        """JSON-ready description for reports."""
        config = load_joint_dynamics_config()
        out: dict[str, Any] = {
            "profile": self.profile,
            "zero_frictionloss": self.zero_frictionloss,
            "config_source": config.source,
            "config_sha256": config.sha256,
            "calibration": None
            if self.calibration is None
            else {
                "path": self.calibration.source_path,
                "sha256": self.calibration.sha256,
                "serial_number": self.calibration.serial_number,
            },
        }
        if robot is not None:
            out["robot"] = canonical_arm_key(robot)
            out["values"] = self.values(robot).as_dict()
        return out


DEFAULT_JOINT_DYNAMICS = JointDynamicsSelection()


def _dynamics_calibration_search_dirs(calibration_dir: str | Path | None = None) -> list[Path]:
    raw_dirs: list[Path] = []
    if calibration_dir is not None and str(calibration_dir).strip():
        raw_dirs.append(Path(calibration_dir).expanduser())
    env_dir = (os.environ.get(DYNAMICS_CALIBRATION_DIR_ENV) or "").strip()
    if env_dir:
        raw_dirs.append(Path(env_dir).expanduser())
    raw_dirs.extend((DEFAULT_CALIBRATIONS_DIR, REPO_CALIBRATIONS_DIR))
    out: list[Path] = []
    seen: set[Path] = set()
    for root in raw_dirs:
        resolved = root.resolve()
        if resolved not in seen:
            seen.add(resolved)
            out.append(resolved)
    return out


def find_dynamics_calibration_yaml(
    robot: str,
    *,
    serial_number: str | None = None,
    calibration_dir: str | Path | None = None,
) -> Path | None:
    """Locate a per-unit dynamics calibration YAML by full serial number, or return None.

    Searches ``calibration_dir``, ``XARM_DYNAMICS_CALIBRATION_DIR``, ``./calibrations`` and
    ``<repo>/calibrations`` for ``dynamics_calibration_<SN>.yaml``, ``<arm>_dynamics_<SN>.yaml``,
    or ``<arm>_dynamics_<SN[-6:]>.yaml``. Returns None without a valid serial number.
    """
    key = canonical_arm_key(robot)
    sn = (serial_number or "").strip()
    if not is_valid_serial_number(sn):
        return None
    filenames = (
        f"dynamics_calibration_{sn}.yaml",
        f"{key}_dynamics_{sn}.yaml",
        f"{key}_dynamics_{sn[-6:]}.yaml",
    )
    for root in _dynamics_calibration_search_dirs(calibration_dir):
        for name in filenames:
            candidate = root / name
            if candidate.is_file():
                return candidate
    return None


def resolve_dynamics_calibration_path(
    calibration_path: str | Path | None = None,
    *,
    robot: str | None = None,
    serial_number: str | None = None,
    calibration_dir: str | Path | None = None,
    auto_sn_hint: str | None = None,
) -> Path | None:
    """Resolve an explicit path, ``"auto"``, or ``XARM_DYNAMICS_CALIBRATION`` into a file path.

    Never auto-loads implicitly when neither ``calibration_path`` nor ``XARM_DYNAMICS_CALIBRATION``
    is set: returns ``None`` so callers stay on the reproducible model-level ``joint_dynamics.yaml``.
    """
    raw: str | Path | None = calibration_path
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        env_val = (os.environ.get(DYNAMICS_CALIBRATION_ENV) or "").strip()
        raw = env_val or None
    if raw is None:
        return None

    text = str(raw).strip()
    if text.lower() == DYNAMICS_CALIBRATION_AUTO:
        if auto_sn_hint == "unsupported":
            raise JointDynamicsError(
                "--dynamics-calibration auto is not supported by this offline command "
                "(no serial-number source); pass an explicit YAML path or filename"
            )
        if robot is None:
            raise JointDynamicsError("--dynamics-calibration auto needs a known robot")
        key = canonical_arm_key(robot)
        sn = (serial_number or "").strip()
        if not is_valid_serial_number(sn):
            hint = auto_sn_hint or (
                "connect with --ip, supply a kinematic calibration YAML, or pass an explicit file path"
            )
            raise JointDynamicsError(
                f"--dynamics-calibration auto requires a known robot serial number ({hint})"
            )
        found = find_dynamics_calibration_yaml(key, serial_number=sn, calibration_dir=calibration_dir)
        if found is None:
            searched = ", ".join(str(d) for d in _dynamics_calibration_search_dirs(calibration_dir))
            raise JointDynamicsError(
                f"cannot find per-unit dynamics calibration for {key} SN {sn!r} "
                f"(searched: {searched}; expected dynamics_calibration_{sn}.yaml)"
            )
        return found

    candidate = Path(text).expanduser()
    is_bare_filename = (
        not candidate.is_absolute()
        and "/" not in text
        and "\\" not in text
        and not text.startswith("~")
        and len(candidate.parts) == 1
    )
    if is_bare_filename:
        for root in _dynamics_calibration_search_dirs(calibration_dir):
            alt = root / candidate.name
            if alt.is_file():
                return alt.resolve()
    return candidate.resolve()


def selection_from_args(
    profile: str | None,
    calibration_path: str | Path | None,
    *,
    robot: str | None,
    serial_number: str | None = None,
    calibration_dir: str | Path | None = None,
    zero_frictionloss: bool = False,
    auto_sn_hint: str | None = None,
) -> JointDynamicsSelection:
    """Build a selection from CLI values; the calibration needs the robot it is checked against."""
    resolved_path = resolve_dynamics_calibration_path(
        calibration_path,
        robot=robot,
        serial_number=serial_number,
        calibration_dir=calibration_dir,
        auto_sn_hint=auto_sn_hint,
    )
    calibration = None
    if resolved_path is not None:
        if robot is None:
            raise JointDynamicsError("--dynamics-calibration needs a known robot")
        calibration = load_dynamics_calibration(resolved_path, robot=robot, serial_number=serial_number)
    return JointDynamicsSelection(
        profile=profile or PROFILE_COMPENSATED, calibration=calibration, zero_frictionloss=zero_frictionloss
    )


def model_name(model: mujoco.MjModel | mujoco.MjSpec) -> str:
    """The MJCF model name (``<mujoco model=...>``), which compiled models keep."""
    if isinstance(model, mujoco.MjSpec):
        return model.modelname or ""
    return bytes(model.names).split(b"\0", 1)[0].decode("utf-8", errors="replace")


def arm_for_model_name(name: str) -> str | None:
    """Arm of a package model name, or None.

    Accepted: ``<arm>``, a recipe name, a custom composition ``<arm>_with_<parts>``, and task
    scenes ``<recipe> <task>``, each optionally followed by `` scene``.
    """
    stem = (name or "").strip().removesuffix(" scene").split(" ", 1)[0]
    if stem in ARMS:
        return stem
    recipe = RECIPES.get(stem)
    if recipe is not None:
        return recipe.arm
    return next((arm for arm in ARMS if stem.startswith(f"{arm}_with_")), None)


def apply_joint_dynamics(model: mujoco.MjModel, robot: str, values: JointDynamicsValues) -> None:
    """Write ``values`` to the arm joints ``joint1..N`` of a compiled model and refresh its constants."""
    key = canonical_arm_key(robot)
    dof = ARMS[key].dof
    if values.dof != dof:
        raise JointDynamicsError(f"{key} has {dof} joints, joint dynamics values have {values.dof}")
    for i in range(dof):
        name = f"joint{i + 1}"
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0 or model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
            raise JointDynamicsError(f"model {model_name(model)!r} has no hinge arm joint {name!r}")
        adr = int(model.jnt_dofadr[joint_id])
        model.dof_armature[adr] = values.armature[i]
        model.dof_damping[adr] = values.damping[i]
        model.dof_frictionloss[adr] = values.frictionloss[i]
    # Armature changes M(qpos0): recompute the constants the compiler derives from it.
    mujoco.mj_setConst(model, mujoco.MjData(model))


def apply_joint_dynamics_to_spec(spec: mujoco.MjSpec, robot: str, values: JointDynamicsValues) -> None:
    """Write ``values`` to the arm joints of an ``MjSpec`` (exported XML gets per-joint attributes)."""
    key = canonical_arm_key(robot)
    dof = ARMS[key].dof
    if values.dof != dof:
        raise JointDynamicsError(f"{key} has {dof} joints, joint dynamics values have {values.dof}")
    for i in range(dof):
        name = f"joint{i + 1}"
        joint = spec.joint(name)
        if joint is None:
            raise JointDynamicsError(f"spec {spec.modelname!r} has no arm joint {name!r}")
        joint.armature = values.armature[i]
        damping = np.array(joint.damping, dtype=np.float64)
        damping[0] = values.damping[i]
        joint.damping = damping
        joint.frictionloss = values.frictionloss[i]


def _target_arm(
    target: mujoco.MjModel | mujoco.MjSpec, selection: JointDynamicsSelection, robot: str | None
) -> str | None:
    arm = canonical_arm_key(robot) if robot is not None else arm_for_model_name(model_name(target))
    if arm is None and not selection.is_default:
        raise JointDynamicsError(
            f"cannot identify the arm of model {model_name(target)!r}; pass robot= to apply joint dynamics"
        )
    if arm is not None and selection.calibration is not None and selection.calibration.robot_key != arm:
        raise JointDynamicsError(
            f"dynamics calibration is for {selection.calibration.robot_key!r}, model arm is {arm!r}"
        )
    return arm


def inject_joint_dynamics(
    model: mujoco.MjModel,
    selection: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS,
    *,
    robot: str | None = None,
) -> JointDynamicsValues | None:
    """Apply ``selection`` to a compiled model; the arm comes from ``robot`` or the model name.

    Returns the applied values, or None for ``selection=None`` or a model without a known arm
    under the default selection (a non-default selection raises instead).
    """
    if selection is None:
        return None
    arm = _target_arm(model, selection, robot)
    if arm is None:
        return None
    values = selection.values(arm)
    apply_joint_dynamics(model, arm, values)
    return values


def inject_joint_dynamics_into_spec(
    spec: mujoco.MjSpec,
    selection: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS,
    *,
    robot: str | None = None,
) -> JointDynamicsValues | None:
    """``inject_joint_dynamics`` for an ``MjSpec`` (used by model export)."""
    if selection is None:
        return None
    arm = _target_arm(spec, selection, robot)
    if arm is None:
        return None
    values = selection.values(arm)
    apply_joint_dynamics_to_spec(spec, arm, values)
    return values


def measured_torque_model(
    rigid_tau: Sequence[float] | np.ndarray,
    qd: Sequence[float] | np.ndarray,
    *,
    source: str,
    values: JointDynamicsValues | None = None,
    standstill_tol_rad_s: float = STANDSTILL_TOL_RAD_S,
) -> tuple[np.ndarray, np.ndarray]:
    """``(center, half_band)`` of the joint torque a measurement source should read.

    ``rigid_tau`` is M(q) qdd + C(q, qd) qd + g(q) with armature in M. ``estimated`` (controller
    estimated torque, firmware friction already removed): center = rigid_tau, band 0. ``current``
    (``kt_output * current``): center adds damping * qd and frictionloss * sign(qd) on moving joints;
    joints at standstill get a +-frictionloss band instead.
    """
    rigid = np.asarray(rigid_tau, dtype=np.float64).reshape(-1)
    if source == TORQUE_SOURCE_ESTIMATED:
        return rigid.copy(), np.zeros_like(rigid)
    if source != TORQUE_SOURCE_CURRENT:
        raise JointDynamicsError(f"unknown torque source {source!r}; expected one of {list(TORQUE_SOURCES)}")
    if values is None:
        raise JointDynamicsError("the current torque source needs joint dynamics values")
    n = rigid.size
    vel = np.asarray(qd, dtype=np.float64).reshape(-1)[:n]
    damping = np.asarray(values.damping[:n], dtype=np.float64)
    friction = np.asarray(values.frictionloss[:n], dtype=np.float64)
    moving = np.abs(vel) > standstill_tol_rad_s
    center = rigid + damping * vel + np.where(moving, friction * np.sign(vel), 0.0)
    band = np.where(moving, 0.0, friction)
    return center, band


def band_excess(
    measured: Sequence[float] | np.ndarray,
    center: Sequence[float] | np.ndarray,
    half_band: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Signed amount by which ``measured`` lies outside ``center +- half_band`` (zero inside)."""
    delta = np.asarray(measured, dtype=np.float64) - np.asarray(center, dtype=np.float64)
    band = np.asarray(half_band, dtype=np.float64)
    return delta - np.clip(delta, -band, band)
