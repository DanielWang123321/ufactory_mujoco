"""Per-unit kinematic calibration loader, MuJoCo model patching, and TCP transforms.

Schema v1 YAML format (aligned with ufactory_genesis):
  schema_version: 1
  robot_key: xarm6_1305   # or canonical xarm6 / lite6 / xarm5 / xarm7 / uf850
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
import re
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from ._rotations import matrix_to_rpy as matrix_to_rpy
from ._rotations import pose_to_se3, se3_to_pose
from ._rotations import rpy_to_matrix as rpy_to_matrix
from ._sdk import open_xarm_sdk, parse_err_warn_reply
from ._sdk import strict_int as _strict_int
from .robots import ARMS, ConfigError, resolve_robot_alias

_CALIBRATION_ROOT_KEYS = frozenset({"schema_version", "robot_key", "serial_number", "units", "joints"})
_JOINT_AXIS_KEYS = frozenset({"x", "y", "z", "roll", "pitch", "yaw"})

# SN positions 3-6 (1-based) = four-digit model code, e.g. XI130505L56A01 -> 1305
XARM_KINEMATICS_MIN_SN_MODEL_CODE = 1304
LITE6_KINEMATICS_MIN_SN_MODEL_CODE = 1006


class CalibrationError(ConfigError):
    """Raised when kinematic calibration is missing, invalid, or mismatches hardware."""


@dataclass(frozen=True)
class KinematicsCalibration:
    """Strictly validated, robot-bound kinematic calibration."""

    schema_version: int
    robot_key: str
    raw_robot_key: str
    serial_number: str
    position_unit: str
    angle_unit: str
    joints: dict[str, dict[str, float]]
    source_path: Path
    sha256: str


def canonical_robot_key(raw_key: str) -> str:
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


def has_per_unit_kinematics_calibration(sn: str, robot_name: str) -> bool:
    """Whether factory firmware stores per-unit kinematic compensation for this SN."""
    key = canonical_robot_key(robot_name)
    if key == "uf850":
        return True
    code = parse_sn_model_code(sn)
    if code is None:
        return False
    if key == "lite6":
        return code >= LITE6_KINEMATICS_MIN_SN_MODEL_CODE
    if key in ("xarm5", "xarm6", "xarm7"):
        return code >= XARM_KINEMATICS_MIN_SN_MODEL_CODE
    return False


def kinematics_suffix_from_sn(sn: str) -> str:
    """Return the last 6 characters of a valid robot serial number."""
    cleaned = (sn or "").strip()
    if len(cleaned) < 8:
        raise CalibrationError(f"invalid or incomplete serial number: {sn!r}")
    return cleaned[-6:]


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
    if len(sn_text) < 8:
        raise CalibrationError(f"failed to read valid serial number from controller (code={code}, sn={sn!r})")
    return sn_text


# xArm SDK < 1.18.15 report handlers stop updating ``tcp_offset`` while error_code is 1-17:
# ``arm.tcp_offset`` stays all-zero if the error predates connecting (fixed upstream in 1.18.15).
_SDK_UNREPORTED_ERROR_CODES = range(1, 18)
_SDK_FIXED_TCP_OFFSET_VERSION = (1, 18, 15)


def _parse_sdk_version(version_str: str | None) -> tuple[int, int, int] | None:
    if not version_str:
        return None
    parts: list[int] = []
    for token in str(version_str).strip().lstrip("vV").split(".")[:3]:
        match = re.match(r"(\d+)", token)
        if not match:
            return None
        parts.append(int(match.group(1)))
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def _installed_xarm_sdk_version() -> str | None:
    mod = sys.modules.get("xarm")
    if mod is not None:
        ver = getattr(mod, "__version__", None)
        if isinstance(ver, str) and ver:
            return ver
    for dist_name in ("xarm-python-sdk", "xArm-Python-SDK"):
        try:
            return metadata.version(dist_name)
        except metadata.PackageNotFoundError:
            continue
    return None


def _sync_controller_error_once(arm: object, *, field_name: str = "tcp_offset") -> int | None:
    """Query ``get_err_warn_code()`` once on SDK < 1.18.15; fail closed if the RPC fails."""
    getter = getattr(arm, "get_err_warn_code", None)
    if not callable(getter):
        return None
    label = f"get_err_warn_code() before reading {field_name} on xarm-python-sdk < 1.18.15"
    try:
        result = getter()
    except Exception as exc:
        raise CalibrationError(f"failed to query controller error state via {label}: {exc}") from exc
    err_code, _ = parse_err_warn_reply(result, label=label, error_cls=CalibrationError, require_warn=False)
    return err_code


def tcp_offset_unreported_error(arm: object, *, sdk_version: str | None = None) -> int | None:
    """Return controller error code when ``xarm-python-sdk < 1.18.15`` freezes ``tcp_offset``, else ``None``."""
    resolved = sdk_version if sdk_version is not None else _installed_xarm_sdk_version()
    parsed = _parse_sdk_version(resolved)
    if parsed is not None and parsed >= _SDK_FIXED_TCP_OFFSET_VERSION:
        return None
    raw_err = getattr(arm, "error_code", 0) or 0
    code = _strict_int(raw_err)
    if code is None:
        return None
    return code if code in _SDK_UNREPORTED_ERROR_CODES else None


def _raise_if_offset_unreported(
    arm: object,
    *,
    field_name: str = "tcp_offset",
    sdk_version: str | None = None,
    sync_rpc: bool = False,
) -> None:
    resolved = sdk_version if sdk_version is not None else _installed_xarm_sdk_version()
    parsed = _parse_sdk_version(resolved)
    if parsed is not None and parsed >= _SDK_FIXED_TCP_OFFSET_VERSION:
        return
    if hasattr(arm, "error_code"):
        raw_err = arm.error_code
        if raw_err is not None and _strict_int(raw_err) is None:
            raise CalibrationError(
                f"unreadable controller error_code {raw_err!r} before reading {field_name} "
                "on xarm-python-sdk < 1.18.15"
            )
    code = tcp_offset_unreported_error(arm, sdk_version=resolved)
    if code is None and sync_rpc:
        rpc_code = _sync_controller_error_once(arm, field_name=field_name)
        if rpc_code in _SDK_UNREPORTED_ERROR_CODES:
            code = rpc_code
        else:
            code = tcp_offset_unreported_error(arm, sdk_version=resolved)
    if code is not None:
        raise CalibrationError(
            f"controller error code {code}: xarm-python-sdk < 1.18.15 does not report {field_name} while error 1-17 "
            "is active; clear the error in UFACTORY Studio or upgrade xarm-python-sdk >= 1.18.15, then retry"
        )


def _raise_if_tcp_offset_unreported(arm: object, *, sdk_version: str | None = None, sync_rpc: bool = False) -> None:
    _raise_if_offset_unreported(arm, field_name="tcp_offset", sdk_version=sdk_version, sync_rpc=sync_rpc)


def _positive_finite_float(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def _normal_report_packet_received(obj: object) -> bool:
    """Return True when SDK ``normal`` report stream shows at least one processed packet.

    In xArm Python SDK 1.18.4, ``__handle_report_normal`` / ``__handle_report_normal_old``
    populate ``tcp_offset`` and ``tcp_load`` and flip ``_is_first_report`` to ``False`` while
    updating ``_last_update_state_time`` and ``_max_report_interval``, without ever setting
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


def _wait_for_report_ready(arm: object, *, timeout_s: float = 2.0, poll_s: float = 0.05) -> None:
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


def read_tcp_offset(arm: Any, *, sdk_version: str | None = None) -> np.ndarray:
    """Read 6-DOF controller TCP offset ``[x_mm, y_mm, z_mm, roll_rad, pitch_rad, yaw_rad]``."""
    _raise_if_tcp_offset_unreported(arm, sdk_version=sdk_version, sync_rpc=True)
    return _read_offset_attr_raw(arm, "tcp_offset", allow_missing=False)


def read_controller_offset_settled(
    arm: Any,
    *,
    field_name: str = "tcp_offset",
    timeout_s: float = 2.0,
    poll_s: float = 0.05,
    sdk_version: str | None = None,
    confirm_nonzero: bool = True,
    allow_missing: bool = False,
) -> np.ndarray:
    """Read a 6-element controller offset (``tcp_offset`` or ``world_offset``) once the report settles."""
    if float(timeout_s) < 0.0:
        raise ValueError("timeout_s must be >= 0")
    if float(poll_s) <= 0.0:
        raise ValueError("poll_s must be > 0")
    _raise_if_offset_unreported(arm, field_name=field_name, sdk_version=sdk_version, sync_rpc=True)
    _wait_for_report_ready(arm, timeout_s=timeout_s, poll_s=poll_s)
    deadline = time.monotonic() + float(timeout_s)
    offset = _read_offset_attr_raw(arm, field_name, allow_missing=allow_missing)
    while True:
        _raise_if_offset_unreported(arm, field_name=field_name, sdk_version=sdk_version, sync_rpc=False)
        if np.any(np.abs(offset) > (0.0 if confirm_nonzero else 1e-6)):
            if not confirm_nonzero:
                return offset
            confirm = _read_offset_attr_raw(arm, field_name, allow_missing=allow_missing)
            _raise_if_offset_unreported(arm, field_name=field_name, sdk_version=sdk_version, sync_rpc=False)
            if np.allclose(confirm, offset, rtol=0.0, atol=1e-6):
                return confirm
            offset = confirm
        if time.monotonic() >= deadline:
            _raise_if_offset_unreported(arm, field_name=field_name, sdk_version=sdk_version, sync_rpc=False)
            return offset
        time.sleep(poll_s)
        _raise_if_offset_unreported(arm, field_name=field_name, sdk_version=sdk_version, sync_rpc=False)
        offset = _read_offset_attr_raw(arm, field_name, allow_missing=allow_missing)


def read_tcp_offset_settled(
    arm: Any,
    *,
    timeout_s: float = 2.0,
    poll_s: float = 0.05,
    sdk_version: str | None = None,
) -> np.ndarray:
    """Read the controller TCP offset once the SDK report stream has filled it in.

    Right after connecting the SDK can still report zeros. A non-zero offset is returned after a
    second read confirms it; an offset that stays zero until ``timeout_s`` is returned as zero.
    On ``xarm-python-sdk < 1.18.15``, raises ``CalibrationError`` while error 1-17 freezes the report.
    """
    return read_controller_offset_settled(
        arm,
        field_name="tcp_offset",
        timeout_s=timeout_s,
        poll_s=poll_s,
        sdk_version=sdk_version,
        confirm_nonzero=True,
    )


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
    """Load and validate a schema-v1 kinematic calibration YAML file."""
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
    if root_keys != _CALIBRATION_ROOT_KEYS:
        raise CalibrationError(
            f"{path}: root fields must be {sorted(_CALIBRATION_ROOT_KEYS)}, got {sorted(root_keys)}"
        )
    version = data["schema_version"]
    if type(version) is not int or version != 1:
        raise CalibrationError(f"{path}: schema_version must be integer 1")

    raw_robot_key = str(data["robot_key"]).strip()
    robot_key = canonical_robot_key(raw_robot_key)
    if robot is not None:
        expected_robot = canonical_robot_key(robot)
        if robot_key != expected_robot:
            raise CalibrationError(
                f"{path}: calibration robot_key {robot_key!r} does not match requested {expected_robot!r}"
            )

    file_sn = str(data["serial_number"]).strip()
    if file_sn != "NOMINAL" and len(file_sn) < 8:
        raise CalibrationError(f"{path}: serial_number must be complete (>= 8 chars), got {file_sn!r}")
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
        schema_version=1,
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
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    quat = np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)
    return quat / np.linalg.norm(quat)


def quat_wxyz_to_rpy(quat: Sequence[float]) -> np.ndarray:
    """Convert quaternion ``[w, x, y, z]`` to extrinsic XYZ roll-pitch-yaw (rad)."""
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm <= 0.0:
        raise ValueError("quaternion must be non-zero")
    q = q / norm
    mat = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, q)
    return matrix_to_rpy(mat.reshape(3, 3))


def pose_flange_to_tcp(
    flange_pose_mm_rad: Sequence[float],
    tcp_offset_mm_rad: Sequence[float] | None = None,
) -> np.ndarray:
    """Transform flange pose ``[x_mm, y_mm, z_mm, r, p, y]`` to controller TCP frame."""
    if tcp_offset_mm_rad is None:
        return np.asarray(flange_pose_mm_rad, dtype=np.float64).reshape(6).copy()
    return se3_to_pose(pose_to_se3(flange_pose_mm_rad) @ pose_to_se3(tcp_offset_mm_rad))


def pose_tcp_to_flange(
    tcp_pose_mm_rad: Sequence[float],
    tcp_offset_mm_rad: Sequence[float] | None = None,
) -> np.ndarray:
    """Transform controller TCP pose ``[x_mm, y_mm, z_mm, r, p, y]`` back to flange frame."""
    if tcp_offset_mm_rad is None:
        return np.asarray(tcp_pose_mm_rad, dtype=np.float64).reshape(6).copy()
    t_tcp = pose_to_se3(tcp_pose_mm_rad)
    t_offset = pose_to_se3(tcp_offset_mm_rad)
    t_offset_inv = np.eye(4, dtype=np.float64)
    r_T = t_offset[:3, :3].T
    t_offset_inv[:3, :3] = r_T
    t_offset_inv[:3, 3] = -r_T @ t_offset[:3, 3]
    return se3_to_pose(t_tcp @ t_offset_inv)


def flange_m_quat_to_tcp_mm_rpy(
    pos_m: Sequence[float],
    quat_wxyz: Sequence[float],
    tcp_offset_mm_rad: Sequence[float] | None = None,
) -> np.ndarray:
    """Convert MuJoCo ``attachment_site`` ``(pos_m, quat_wxyz)`` to controller TCP ``[mm, rad]``."""
    pos_mm = np.asarray(pos_m, dtype=np.float64).reshape(3) * 1000.0
    rpy = quat_wxyz_to_rpy(quat_wxyz)
    flange = np.concatenate([pos_mm, rpy])
    return pose_flange_to_tcp(flange, tcp_offset_mm_rad)


def tcp_mm_rpy_to_flange_m_quat(
    tcp_pose_mm_rad: Sequence[float],
    tcp_offset_mm_rad: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert controller TCP ``[mm, rad]`` to MuJoCo ``attachment_site`` ``(pos_m, quat_wxyz)``."""
    flange = pose_tcp_to_flange(tcp_pose_mm_rad, tcp_offset_mm_rad)
    pos_m = flange[:3] / 1000.0
    quat = rpy_to_quat_wxyz(float(flange[3]), float(flange[4]), float(flange[5]))
    return pos_m, quat


def apply_calibration_to_model(
    model: mujoco.MjModel,
    calibration: KinematicsCalibration,
    data: mujoco.MjData | None = None,
) -> None:
    """Patch a MuJoCo model in-place with per-unit joint origin calibration."""
    dof = ARMS[calibration.robot_key].dof
    for idx in range(1, dof + 1):
        joint_name = f"joint{idx}"
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise CalibrationError(f"MuJoCo model is missing calibrated joint {joint_name!r}")
        body_id = int(model.jnt_bodyid[joint_id])
        params = calibration.joints[joint_name]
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

