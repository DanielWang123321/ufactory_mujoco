"""Per-unit kinematic calibration loader, MuJoCo model patching, and TCP transforms.

Per-unit YAML format:
  robot_key: xarm6_1305   # or standard xarm6 / lite6 / xarm5 / xarm7 / uf850
  serial_number: XI130505L56A01
  units:
    position: m
    angle: rad
  joints:
    joint1..N: {x, y, z, roll, pitch, yaw}
"""

from __future__ import annotations

import hashlib
import ipaddress
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from ._rotations import matrix_to_rpy as matrix_to_rpy, pose_to_se3, rpy_to_matrix as rpy_to_matrix, se3_to_pose
from ._sdk import open_xarm_sdk, parse_tcp_load, strict_int as _strict_int
from .joint_dynamics import arm_for_model_name, model_name
from .robots import ARMS, ConfigError, is_valid_serial_number, resolve_robot_alias

_CALIBRATION_ROOT_KEYS = frozenset({"robot_key", "serial_number", "units", "joints"})
_CALIBRATION_IGNORED_VERSION_KEYS = frozenset({"schema_version", "format_version"})
_JOINT_AXIS_KEYS = frozenset({"x", "y", "z", "roll", "pitch", "yaw"})

# SN positions 3-6 (1-based) = four-digit model code, e.g. XI130505L56A01 -> 1305
XARM_MIN_SN_MODEL_CODE = 1305
LITE6_MIN_SN_MODEL_CODE = 1006


class CalibrationError(ConfigError):
    """Raised when kinematic calibration is missing, invalid, or mismatches hardware."""


@dataclass(frozen=True)
class KinematicsCalibration:
    """Strictly validated, robot-bound kinematic calibration."""

    robot_key: str
    raw_robot_key: str
    serial_number: str
    position_unit: str
    angle_unit: str
    joints: dict[str, dict[str, float]]
    source_path: Path
    sha256: str


def normalize_robot_key(raw_key: str) -> str:
    """Map firmware/URDF variant keys (e.g. ``xarm6_1305``) to ``ARMS`` keys."""
    if not isinstance(raw_key, str) or not raw_key.strip():
        raise CalibrationError("calibration robot_key must be a non-empty string")
    mapped = resolve_robot_alias(raw_key, case_insensitive=False)
    if mapped is None:
        raise CalibrationError(f"unknown calibration robot_key: {raw_key!r}")
    return mapped


def parse_sn_model_code(sn: str) -> int | None:
    """Extract 4-digit model code from SN characters [2:6], or None if non-numeric."""
    text = (sn or "").strip()
    if len(text) >= 6 and text[2:6].isdigit():
        return int(text[2:6])
    return None


def is_supported_hardware_sn(sn: str, robot_name: str) -> bool:
    """Whether ``sn`` belongs to a supported hardware batch for ``robot_name``.

    * ``xarm5`` / ``xarm6`` / ``xarm7``: SN model code ``SN[2:6] >= 1305``
    * ``lite6``: SN model code ``SN[2:6] >= 1006``
    * ``uf850``: all valid SNs supported (no SN batch limit)
    """
    key = normalize_robot_key(robot_name)
    sn_text = (sn or "").strip()
    if not is_valid_serial_number(sn_text):
        return False
    if key == "uf850":
        return True
    code = parse_sn_model_code(sn_text)
    if code is None:
        return False
    if key == "lite6":
        return code >= LITE6_MIN_SN_MODEL_CODE
    if key in ("xarm5", "xarm6", "xarm7"):
        return code >= XARM_MIN_SN_MODEL_CODE
    return False


def validate_supported_hardware_sn(
    sn: str,
    robot_name: str,
    *,
    error_cls: type[Exception] = CalibrationError,
) -> str:
    """Validate SN format and supported hardware batch; return stripped SN or raise ``error_cls``."""
    key = normalize_robot_key(robot_name)
    sn_text = (sn or "").strip()
    if not is_valid_serial_number(sn_text):
        raise error_cls(f"invalid or incomplete serial number for {key}: {sn!r}")
    if is_supported_hardware_sn(sn_text, key):
        return sn_text
    code = parse_sn_model_code(sn_text)
    if key == "lite6":
        raise error_cls(
            f"unsupported {key} hardware SN {sn_text!r} (model code={code!r}); "
            f"requires SN model code >= {LITE6_MIN_SN_MODEL_CODE}"
        )
    if key in ("xarm5", "xarm6", "xarm7"):
        raise error_cls(
            f"unsupported {key} hardware SN {sn_text!r} (model code={code!r}); "
            f"requires SN model code >= {XARM_MIN_SN_MODEL_CODE}"
        )
    raise error_cls(f"unsupported robot {key!r} for hardware SN {sn_text!r}")


def default_calibrations_dir() -> Path:
    """Return the project ``calibrations/`` directory (repo root in a source checkout, else cwd)."""
    repo_root = Path(__file__).resolve().parents[1]
    if (repo_root / "pyproject.toml").is_file():
        return repo_root / "calibrations"
    return Path.cwd() / "calibrations"


def calibration_filename(robot_key: str, serial_number: str) -> str:
    """Return canonical full-SN calibration filename ``<robot>_kinematics_<SN>.yaml``."""
    key = normalize_robot_key(robot_key)
    sn_text = (serial_number or "").strip()
    if not is_valid_serial_number(sn_text):
        raise CalibrationError(f"invalid or incomplete serial number: {serial_number!r}")
    return f"{key}_kinematics_{sn_text}.yaml"


def get_robot_sn(arm: Any) -> str:
    """Read and validate the full serial number from an XArmAPI instance."""
    getter = getattr(arm, "get_robot_sn", None)
    if not callable(getter):
        raise CalibrationError("controller API does not provide get_robot_sn()")
    res = getter()
    if not isinstance(res, (tuple, list)) or len(res) != 2:
        raise CalibrationError(f"failed to read valid serial number from controller (invalid response={res!r})")
    raw_code, sn = res
    code = _strict_int(raw_code)
    if code != 0 or not isinstance(sn, str):
        raise CalibrationError(f"failed to read valid serial number from controller (code={raw_code!r}, sn={sn!r})")
    sn_text = sn.strip().rstrip("\x00")
    if not is_valid_serial_number(sn_text):
        raise CalibrationError(f"failed to read valid serial number from controller (code={code}, sn={sn!r})")
    return sn_text


def _positive_finite_float(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def _normal_report_packet_received(obj: object) -> bool:
    """Return True when SDK ``normal`` report stream shows at least one processed packet.

    In xarm-python-sdk (>= 1.18.20), ``__handle_report_normal`` / ``__handle_report_normal_old``
    populate ``tcp_offset`` and ``tcp_load`` and flip ``_is_first_report`` to ``False`` while
    updating ``_last_update_state_time`` and ``_max_report_interval``, without setting
    ``_first_report_over`` (which is only set by the ``rich`` / polling report paths).
    """
    if bool(getattr(obj, "_first_report_over", False)):
        return True
    if hasattr(obj, "_is_first_report") and getattr(obj, "_is_first_report", True) is not False:
        return False
    has_timing = any(
        _positive_finite_float(getattr(obj, attr, None))
        for attr in ("_last_update_state_time", "_last_update_err_time", "_max_report_interval")
    )
    return has_timing


def _report_stream_status(arm: object) -> tuple[bool, bool, str | None]:
    """Return ``(has_status_fields, ready, disabled_reason)`` for controller report readiness."""
    inner = getattr(arm, "_arm", None)
    has_fields = False
    for obj in (arm, inner):
        if obj is None:
            continue
        if hasattr(obj, "enable_report"):
            has_fields = True
            if obj.enable_report is False:
                return True, False, "controller report stream is disabled (enable_report=False)"
        if hasattr(obj, "_enable_report"):
            has_fields = True
            if obj._enable_report is False:
                return True, False, "controller report stream is disabled (_enable_report=False)"
        report_type = getattr(obj, "_report_type", getattr(obj, "report_type", None))
        if isinstance(report_type, str) and report_type.strip().lower() == "real":
            return True, False, "controller report stream type 'real' does not include tcp_offset or tcp_load"
    for obj in (arm, inner):
        if obj is None:
            continue
        if hasattr(obj, "reported"):
            has_fields = True
            if not bool(getattr(obj, "reported", False)):
                return True, False, None
        report_type = getattr(obj, "_report_type", getattr(obj, "report_type", None))
        is_normal = isinstance(report_type, str) and report_type.strip().lower() == "normal"
        if hasattr(obj, "_first_report_over"):
            has_fields = True
            if is_normal:
                if not _normal_report_packet_received(obj):
                    return True, False, None
            elif not bool(getattr(obj, "_first_report_over", False)):
                return True, False, None
        elif is_normal and hasattr(obj, "_is_first_report"):
            has_fields = True
            if not _normal_report_packet_received(obj):
                return True, False, None
    return has_fields, True, None


def wait_for_report_ready(arm: object, *, timeout_s: float = 2.0, poll_s: float = 0.05) -> None:
    """Wait until controller report flags confirm at least one report packet arrived."""
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        has_fields, ready, disabled_reason = _report_stream_status(arm)
        if disabled_reason is not None:
            raise CalibrationError(disabled_reason)
        if not has_fields or ready:
            return
        if time.monotonic() >= deadline:
            raise CalibrationError(
                "controller report stream did not deliver an initial report before timeout; "
                "refusing to assume zero tcp_offset or tcp_load"
            )
        time.sleep(poll_s)


def _read_offset_attr_raw(arm: Any, field_name: str, *, allow_missing: bool = False) -> np.ndarray:
    raw = getattr(arm, field_name, None)
    if raw is None:
        if allow_missing:
            return np.zeros(6, dtype=np.float64)
        raise CalibrationError(f"controller {field_name} is unreadable or missing")
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if arr.shape != (6,) or not np.all(np.isfinite(arr)):
        raise CalibrationError(f"invalid controller {field_name}: {raw!r}")
    return arr.copy()


def read_tcp_offset(arm: Any) -> np.ndarray:
    """Read 6-DOF controller TCP offset ``[x_mm, y_mm, z_mm, roll_rad, pitch_rad, yaw_rad]``."""
    return _read_offset_attr_raw(arm, "tcp_offset", allow_missing=False)


def read_controller_offset_settled(
    arm: Any,
    *,
    field_name: str = "tcp_offset",
    timeout_s: float = 2.0,
    poll_s: float = 0.05,
    confirm_nonzero: bool = True,
    allow_missing: bool = False,
) -> np.ndarray:
    """Read a 6-element controller offset (``tcp_offset`` or ``world_offset``) once the report settles."""
    if float(timeout_s) < 0.0:
        raise ValueError("timeout_s must be >= 0")
    if float(poll_s) <= 0.0:
        raise ValueError("poll_s must be > 0")
    wait_for_report_ready(arm, timeout_s=timeout_s, poll_s=poll_s)
    deadline = time.monotonic() + float(timeout_s)
    offset = _read_offset_attr_raw(arm, field_name, allow_missing=allow_missing)
    while True:
        if np.any(np.abs(offset) > (0.0 if confirm_nonzero else 1e-6)):
            if not confirm_nonzero:
                return offset
            confirm = _read_offset_attr_raw(arm, field_name, allow_missing=allow_missing)
            if np.allclose(confirm, offset, rtol=0.0, atol=1e-6):
                return confirm
            offset = confirm
        if time.monotonic() >= deadline:
            return offset
        time.sleep(poll_s)
        offset = _read_offset_attr_raw(arm, field_name, allow_missing=allow_missing)


def read_tcp_offset_settled(
    arm: Any,
    *,
    timeout_s: float = 2.0,
    poll_s: float = 0.05,
) -> np.ndarray:
    """Read the controller TCP offset once the SDK report stream has filled it in.

    Right after connecting the SDK can still report zeros. A non-zero offset is returned after a
    second read confirms it; an offset that stays zero until ``timeout_s`` is returned as zero.
    """
    return read_controller_offset_settled(
        arm,
        field_name="tcp_offset",
        timeout_s=timeout_s,
        poll_s=poll_s,
        confirm_nonzero=True,
    )


def _read_tcp_load_raw(arm: Any) -> tuple[float, list[float]]:
    raw_load = getattr(arm, "tcp_load", None)
    parsed = parse_tcp_load(raw_load, require_non_negative=True)
    if parsed is None:
        raise CalibrationError(
            f"controller tcp_load ({raw_load!r}) is unreadable, non-finite, or negative"
        )
    return parsed


def read_tcp_load_settled(
    arm: Any,
    *,
    timeout_s: float = 0.25,
    poll_s: float = 0.05,
) -> tuple[float, list[float]]:
    """Read ``(mass_kg, [cx_mm, cy_mm, cz_mm])`` once the controller report stream is ready."""
    if float(timeout_s) < 0.0:
        raise ValueError("timeout_s must be >= 0")
    if float(poll_s) <= 0.0:
        raise ValueError("poll_s must be > 0")
    wait_for_report_ready(arm, timeout_s=max(2.0, float(timeout_s)), poll_s=poll_s)
    deadline = time.monotonic() + float(timeout_s)
    mass, com = _read_tcp_load_raw(arm)
    while True:
        if mass > 0.0 or any(abs(v) > 0.0 for v in com):
            mass2, com2 = _read_tcp_load_raw(arm)
            if abs(mass2 - mass) <= 1e-6 and np.allclose(com2, com, rtol=0.0, atol=1e-6):
                return mass2, com2
            mass, com = mass2, com2
        if time.monotonic() >= deadline:
            return mass, com
        time.sleep(poll_s)
        mass, com = _read_tcp_load_raw(arm)


def _validate_joints(
    joints: Mapping[str, Any],
    *,
    dof: int,
    source: str,
) -> dict[str, dict[str, float]]:
    expected = tuple(f"joint{i}" for i in range(1, dof + 1))
    actual = set(map(str, joints.keys()))
    if actual != set(expected):
        missing = sorted(set(expected) - actual)
        extra = sorted(actual - set(expected))
        raise CalibrationError(
            f"{source}: calibration joint set mismatch; missing={missing}, extra={extra}"
        )
    validated: dict[str, dict[str, float]] = {}
    for name in expected:
        entry = joints[name]
        if not isinstance(entry, Mapping):
            raise CalibrationError(f"{source}: {name} must be a mapping")
        keys = set(map(str, entry.keys()))
        if keys != _JOINT_AXIS_KEYS:
            raise CalibrationError(
                f"{source}: {name} keys must be {sorted(_JOINT_AXIS_KEYS)}, got {sorted(keys)}"
            )
        axis_map: dict[str, float] = {}
        for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
            val = entry[axis]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise CalibrationError(f"{source}: {name}.{axis} must be numeric")
            fval = float(val)
            if not math.isfinite(fval):
                raise CalibrationError(f"{source}: {name}.{axis} must be finite")
            limit = 2.0 if axis in ("x", "y", "z") else 2.0 * math.pi
            if abs(fval) > limit:
                raise CalibrationError(
                    f"{source}: {name}.{axis}={fval} exceeds bound ±{limit}"
                )
            axis_map[axis] = fval
        validated[name] = axis_map
    return validated


def load_kinematics_calibration(
    yaml_path: str | Path,
    *,
    robot: str | None = None,
    serial_number: str | None = None,
) -> KinematicsCalibration:
    """Load and validate a per-unit kinematic calibration YAML file."""
    if not yaml_path:
        raise CalibrationError("calibration YAML path is required")
    path = Path(yaml_path).expanduser().resolve()
    if not path.is_file():
        raise CalibrationError(f"calibration YAML not found: {path}")
    try:
        raw_bytes = path.read_bytes()
        data = yaml.safe_load(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise CalibrationError(f"failed to read calibration YAML {path}: {exc}") from exc

    if not isinstance(data, Mapping):
        raise CalibrationError(f"{path}: calibration YAML root must be a mapping")
    root_keys = set(map(str, data.keys()))
    if root_keys - _CALIBRATION_IGNORED_VERSION_KEYS != _CALIBRATION_ROOT_KEYS:
        raise CalibrationError(
            f"{path}: root fields must be {sorted(_CALIBRATION_ROOT_KEYS)}, got {sorted(root_keys)}"
        )

    raw_robot_key = str(data["robot_key"]).strip()
    robot_key = normalize_robot_key(raw_robot_key)
    if robot is not None:
        expected_robot = normalize_robot_key(robot)
        if robot_key != expected_robot:
            raise CalibrationError(
                f"{path}: calibration robot_key {robot_key!r} does not match requested {expected_robot!r}"
            )

    file_sn = validate_supported_hardware_sn(str(data["serial_number"]).strip(), robot_key)
    if serial_number is not None:
        expected_sn = str(serial_number).strip()
        if file_sn != expected_sn:
            raise CalibrationError(
                f"{path}: calibration serial_number {file_sn!r} does not match robot {expected_sn!r}"
            )

    units = data["units"]
    if not isinstance(units, Mapping) or set(map(str, units.keys())) != {"position", "angle"}:
        raise CalibrationError(f"{path}: units must contain position and angle")
    if units["position"] != "m" or units["angle"] != "rad":
        raise CalibrationError(f"{path}: units must be position='m' and angle='rad'")

    joints_raw = data["joints"]
    if not isinstance(joints_raw, Mapping):
        raise CalibrationError(f"{path}: joints must be a mapping")
    dof = ARMS[robot_key].dof
    joints = _validate_joints(joints_raw, dof=dof, source=str(path))
    digest = hashlib.sha256(raw_bytes).hexdigest()

    return KinematicsCalibration(
        robot_key=robot_key,
        raw_robot_key=raw_robot_key,
        serial_number=file_sn,
        position_unit="m",
        angle_unit="rad",
        joints=joints,
        source_path=path,
        sha256=digest,
    )


def rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert extrinsic XYZ (URDF/xArm) roll-pitch-yaw (rad) to quaternion ``[w, x, y, z]``."""
    quat = np.empty(4, dtype=np.float64)
    mujoco.mju_euler2Quat(quat, np.array([float(roll), float(pitch), float(yaw)], dtype=np.float64), "XYZ")
    return quat


def quat_wxyz_to_rpy(quat: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert quaternion ``[w, x, y, z]`` to extrinsic XYZ roll-pitch-yaw (rad)."""
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm <= 0.0:
        raise ValueError("quaternion must be non-zero")
    q = q / norm
    mat = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, q)
    return matrix_to_rpy(mat.reshape(3, 3))


def _se3_inv(mat: np.ndarray) -> np.ndarray:
    inv = np.eye(4, dtype=np.float64)
    r_t = mat[:3, :3].T
    inv[:3, :3] = r_t
    inv[:3, 3] = -r_t @ mat[:3, 3]
    return inv


def pose_flange_to_tcp(
    flange_pose_mm_rad: Sequence[float] | np.ndarray,
    tcp_offset_mm_rad: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Transform flange pose ``[x_mm, y_mm, z_mm, r, p, y]`` to controller TCP frame."""
    if tcp_offset_mm_rad is None:
        return np.asarray(flange_pose_mm_rad, dtype=np.float64).reshape(6).copy()
    return se3_to_pose(pose_to_se3(flange_pose_mm_rad) @ pose_to_se3(tcp_offset_mm_rad))


def pose_tcp_to_flange(
    tcp_pose_mm_rad: Sequence[float] | np.ndarray,
    tcp_offset_mm_rad: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Transform controller TCP pose ``[x_mm, y_mm, z_mm, r, p, y]`` back to flange frame."""
    if tcp_offset_mm_rad is None:
        return np.asarray(tcp_pose_mm_rad, dtype=np.float64).reshape(6).copy()
    return se3_to_pose(pose_to_se3(tcp_pose_mm_rad) @ _se3_inv(pose_to_se3(tcp_offset_mm_rad)))


def flange_m_quat_to_tcp_mm_rpy(
    pos_m: Sequence[float] | np.ndarray,
    quat_wxyz: Sequence[float] | np.ndarray,
    tcp_offset_mm_rad: Sequence[float] | np.ndarray | None = None,
    world_offset_mm_rad: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Convert MuJoCo ``attachment_site`` ``(pos_m, quat_wxyz)`` to controller SDK ``[mm, rad]``.

    Applies ``T_sdk = T_world @ T_flange @ T_tcp`` using extrinsic XYZ Euler angles.
    """
    pos_mm = np.asarray(pos_m, dtype=np.float64).reshape(3) * 1000.0
    rpy = quat_wxyz_to_rpy(quat_wxyz)
    flange = np.concatenate([pos_mm, rpy])
    if tcp_offset_mm_rad is None and world_offset_mm_rad is None:
        return flange
    t_pose = pose_to_se3(flange)
    if tcp_offset_mm_rad is not None:
        t_pose = t_pose @ pose_to_se3(tcp_offset_mm_rad)
    if world_offset_mm_rad is not None:
        t_pose = pose_to_se3(world_offset_mm_rad) @ t_pose
    return se3_to_pose(t_pose)


def tcp_mm_rpy_to_flange_m_quat(
    tcp_pose_mm_rad: Sequence[float] | np.ndarray,
    tcp_offset_mm_rad: Sequence[float] | np.ndarray | None = None,
    world_offset_mm_rad: Sequence[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert controller SDK pose ``[mm, rad]`` to MuJoCo ``attachment_site`` ``(pos_m, quat_wxyz)``.

    Applies ``T_flange = inv(T_world) @ T_sdk @ inv(T_tcp)`` using extrinsic XYZ Euler angles.
    """
    if tcp_offset_mm_rad is None and world_offset_mm_rad is None:
        flange = np.asarray(tcp_pose_mm_rad, dtype=np.float64).reshape(6).copy()
    else:
        t_pose = pose_to_se3(tcp_pose_mm_rad)
        if world_offset_mm_rad is not None:
            t_pose = _se3_inv(pose_to_se3(world_offset_mm_rad)) @ t_pose
        if tcp_offset_mm_rad is not None:
            t_pose = t_pose @ _se3_inv(pose_to_se3(tcp_offset_mm_rad))
        flange = se3_to_pose(t_pose)
    pos_m = flange[:3] / 1000.0
    quat = rpy_to_quat_wxyz(float(flange[3]), float(flange[4]), float(flange[5]))
    return pos_m, quat


def apply_calibration_to_model(
    model: mujoco.MjModel,
    calibration: KinematicsCalibration,
    data: mujoco.MjData | None = None,
) -> None:
    """Patch a MuJoCo model in-place with per-unit joint origin calibration."""
    key = normalize_robot_key(calibration.robot_key)
    mname = model_name(model)
    target_arm = arm_for_model_name(mname)
    if target_arm != key:
        raise CalibrationError(
            f"calibration robot_key {key!r} does not match MuJoCo model {mname!r} "
            f"(detected arm {target_arm!r})"
        )
    dof = ARMS[key].dof
    extra_joint = f"joint{dof + 1}"
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, extra_joint) >= 0:
        raise CalibrationError(
            f"MuJoCo model {mname!r} has unexpected joint {extra_joint!r} for {key} (dof={dof})"
        )
    joint_targets: list[tuple[int, dict[str, float]]] = []
    for idx in range(1, dof + 1):
        joint_name = f"joint{idx}"
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise CalibrationError(f"MuJoCo model is missing calibrated joint {joint_name!r}")
        if int(model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            raise CalibrationError(
                f"MuJoCo model joint {joint_name!r} is not a hinge joint "
                f"(type={int(model.jnt_type[joint_id])})"
            )
        joint_targets.append((int(model.jnt_bodyid[joint_id]), calibration.joints[joint_name]))
    for body_id, params in joint_targets:
        model.body_pos[body_id] = (params["x"], params["y"], params["z"])
        model.body_quat[body_id] = rpy_to_quat_wxyz(
            params["roll"], params["pitch"], params["yaw"]
        )
    mujoco.mj_setConst(model, mujoco.MjData(model))
    target_data = data if data is not None else mujoco.MjData(model)
    mujoco.mj_forward(model, target_data)


def validate_ipv4_address(value: str) -> str:
    """Validate and normalize an IPv4 dotted-decimal controller address."""
    try:
        addr = ipaddress.ip_address(value)
    except ValueError as exc:
        raise ValueError(
            f"invalid IPv4 address {value!r}; use dotted-decimal form, e.g. 192.168.1.60"
        ) from exc
    if addr.version != 4:
        raise ValueError(f"IPv6 is not supported by xArm controller: {value!r}")
    return str(addr)


def fetch_robot_sn_from_ip(robot_ip: str) -> str:
    """Connect transiently via XArmAPI (read-only) and return the robot serial number."""
    with open_xarm_sdk(
        robot_ip,
        is_radian=True,
        retry_connect=True,
        import_error_cls=ImportError,
        import_error_msg="No module named 'xarm'",
        connect_error_cls=ConnectionError,
        connect_error_msg=f"cannot connect to {robot_ip}",
    ) as arm:
        return get_robot_sn(arm)

