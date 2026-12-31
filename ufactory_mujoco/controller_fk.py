"""Per-unit joint origins identified from the controller's forward kinematics.

The controller's FK is a rigid chain: every joint is a fixed screw axis. With all other joints
at 0, moving one joint shows its axis directly, so the zero pose plus a few single-joint sweeps
identify the whole chain (product of exponentials). This module turns those axes into per-unit
calibration joint origins (``joint<i>: {x, y, z, roll, pitch, yaw}``) for the bare-arm MJCF:

* joints 1..N-1: the nominal joint frame, minimally rotated onto the identified axis, at the
  foot of the perpendicular from the nominal origin;
* joint N: the controller flange frame at q = 0, rotating about its own z.

The controller puts the flange slightly off its last axis (measured 38-240 um, 8-22 mdeg tilt).
Joint origins cannot express that, so the model is exact whenever the last joint is at 0, and its
error grows with |q_N| up to about twice the offset. Every identification is checked against
controller FK at random configurations it did not use.

This replaces copying the port-502 register-8 export, which is wrong on three models: xArm 5
reports different frames, and UF850 / Lite 6 do not compensate the joint-1 tilt in joint 2.
Ported from ufactory_genesis 0.3.11 (``ufactory/kinematics/controller_fk.py``, MIT). The
identification itself takes ``flange_fk(q) -> 4x4`` (metres, base frame) and imports no SDK.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from ._rotations import (
    axis_angle_matrix,
    matrix_to_rpy,
    pose_to_se3,
    rotation_angle,
    rotation_vector,
    rpy_to_matrix,
)
from ._sdk import (
    MIN_XARM_SDK_VERSION_STR,
    connect_xarm_sdk,
    disconnect_xarm_sdk,
    ensure_xarm_sdk_version,
    is_xarm_sdk_instance,
    read_err_warn_code,
    strict_int,
)
from .calibration import (
    CalibrationError,
    KinematicsCalibration,
    calibration_filename,
    default_calibrations_dir,
    get_robot_sn,
    load_kinematics_calibration,
    normalize_robot_key,
    read_controller_offset_settled,
    read_tcp_offset_settled,
    validate_supported_hardware_sn,
    wait_for_report_ready,
)
from .robots import ARMS, model_dir
from .safety import robot_name_for_controller

CALIBRATION_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw")
SWEEP_ANGLES_RAD = (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5)
SAMPLE_SPAN_RAD = 2.5
VERIFICATION_SAMPLES = 100
AUTO_SYNC_VERIFICATION_SAMPLES = 20
VERIFICATION_SEED = 20261126

# Acceptance: the FK validation limits of kinematics-check (PASS_POS_MM / PASS_RPY_DEG).
MAX_MODEL_POSITION_ERROR_M = 1.0e-3
MAX_MODEL_ROTATION_ERROR_RAD = math.radians(0.5)
# The controller FK must be a rigid chain (ufactory_genesis measured <= 1.55 um on four arms).
MAX_RIGID_CHAIN_ERROR_M = 10.0e-6
# Plausibility guard against a wrong model, not an accuracy limit: identified axes and origins,
# accumulated along the chain, versus the nominal model (measured <= 1.46 deg / 5.4 mm).
MAX_AXIS_DEVIATION_RAD = math.radians(5.0)
MAX_ORIGIN_DEVIATION_M = 20.0e-3


class CalibrationIdentificationError(CalibrationError):
    """The controller FK cannot be turned into trustworthy joint origins."""


@dataclass(frozen=True)
class NominalChain:
    """Revolute joint chain ``joint1..N`` in the arm base frame (URDF origin convention)."""

    joint_names: tuple[str, ...]
    origins: np.ndarray  # (N, 6): xyz (m) + rpy (rad)
    axes: np.ndarray  # (N, 3): unit axis in each joint frame
    lower: np.ndarray
    upper: np.ndarray
    ee_body: str


@dataclass(frozen=True)
class ScrewAxis:
    """Joint axis at q = 0 in the base frame: unit direction and the point closest to the origin."""

    direction: np.ndarray
    point: np.ndarray


@dataclass(frozen=True)
class ControllerFkIdentification:
    """Joint origins plus verification residuals against the controller FK."""

    origins: np.ndarray
    identification_samples: int
    verification_samples: int
    rigid_chain_error_m: float
    mean_position_error_m: float
    max_position_error_m: float
    max_rotation_error_rad: float
    flange_axis_offset_m: float
    flange_axis_tilt_rad: float
    max_axis_deviation_rad: float
    max_origin_deviation_m: float

    def joints(self, joint_names: Sequence[str]) -> dict[str, dict[str, float]]:
        """Calibration ``joints`` mapping."""
        return {
            name: {field: float(value) for field, value in zip(CALIBRATION_FIELDS, row, strict=True)}
            for name, row in zip(joint_names, self.origins, strict=True)
        }


# ---------------------------------------------------------------- geometry


def _transform(rotation: np.ndarray | None = None, translation: Sequence[float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    if rotation is not None:
        matrix[:3, :3] = rotation
    matrix[:3, 3] = np.asarray(translation, dtype=np.float64)
    return matrix


def _vector_angle(a: np.ndarray, b: np.ndarray) -> float:
    return math.atan2(float(np.linalg.norm(np.cross(a, b))), float(np.dot(a, b)))


def _minimal_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector ``a`` onto unit vector ``b``."""
    cross = np.cross(a, b)
    norm = float(np.linalg.norm(cross))
    if norm < 1e-15:
        if float(np.dot(a, b)) > 0.0:
            return np.eye(3)
        raise CalibrationIdentificationError("identified joint axis is opposite to the nominal axis")
    return axis_angle_matrix(cross / norm, math.atan2(norm, float(np.dot(a, b))))


def chain_pose(origins: np.ndarray, axes: np.ndarray, q: Sequence[float]) -> np.ndarray:
    """Chain FK: per joint, the fixed origin then a rotation ``q_i`` about the local axis."""
    pose = np.eye(4)
    for row, axis, angle in zip(np.asarray(origins), np.asarray(axes), np.asarray(q, dtype=np.float64), strict=True):
        pose = (
            pose
            @ _transform(rpy_to_matrix(float(row[3]), float(row[4]), float(row[5])), row[:3])
            @ _transform(axis_angle_matrix(axis, float(angle)))
        )
    return pose


def screw_pose(zero_pose: np.ndarray, axes: Sequence[ScrewAxis], q: Sequence[float]) -> np.ndarray:
    """Product-of-exponentials FK of identified screw axes."""
    pose = np.eye(4)
    for axis, angle in zip(axes, np.asarray(q, dtype=np.float64), strict=True):
        rotation = axis_angle_matrix(axis.direction, float(angle))
        pose = pose @ _transform(rotation, (np.eye(3) - rotation) @ axis.point)
    return pose @ zero_pose


def pose_errors(model: Sequence[np.ndarray], reference: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Position (m) and rotation (rad) error per sample."""
    position = np.array([np.linalg.norm(a[:3, 3] - b[:3, 3]) for a, b in zip(model, reference, strict=True)])
    rotation = np.array([rotation_angle(a[:3, :3], b[:3, :3]) for a, b in zip(model, reference, strict=True)])
    return position, rotation


# ---------------------------------------------------------------- nominal model


def load_nominal_chain(robot: str, model: mujoco.MjModel | None = None) -> NominalChain:
    """Nominal ``joint1..N`` chain of the bare-arm MJCF (each joint at its body origin)."""
    key = normalize_robot_key(robot)
    if model is None:
        model = mujoco.MjModel.from_xml_path(str(model_dir(key) / f"{key}.xml"))
    names = tuple(f"joint{i}" for i in range(1, ARMS[key].dof + 1))
    origins, axes, lower, upper = [], [], [], []
    previous_body: int | None = None
    for name in names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0 or int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            raise CalibrationIdentificationError(f"{key}: {name} is not a hinge joint")
        if float(np.linalg.norm(model.jnt_pos[jid])) > 1e-12:
            raise CalibrationIdentificationError(f"{key}: {name} is not at its body origin")
        body = int(model.jnt_bodyid[jid])
        if previous_body is not None and int(model.body_parentid[body]) != previous_body:
            raise CalibrationIdentificationError(f"{key}: {name} does not follow the previous joint directly")
        previous_body = body
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.body_quat[body])
        origins.append([*model.body_pos[body], *(float(v) for v in matrix_to_rpy(rotation.reshape(3, 3)))])
        axis = np.asarray(model.jnt_axis[jid], dtype=np.float64)
        axes.append(axis / np.linalg.norm(axis))
        lo, hi = model.jnt_range[jid] if bool(model.jnt_limited[jid]) else (-math.pi, math.pi)
        lower.append(float(lo))
        upper.append(float(hi))
    assert previous_body is not None
    return NominalChain(
        joint_names=names,
        origins=np.asarray(origins, dtype=np.float64),
        axes=np.asarray(axes, dtype=np.float64),
        lower=np.asarray(lower, dtype=np.float64),
        upper=np.asarray(upper, dtype=np.float64),
        ee_body=model.body(previous_body).name,
    )


# ---------------------------------------------------------------- sampling


def sweep_angles(lower: float, upper: float) -> tuple[float, ...]:
    """Non-zero angles for one joint's sweep, within its limits and +-SAMPLE_SPAN_RAD."""
    lo, hi = max(lower, -SAMPLE_SPAN_RAD), min(upper, SAMPLE_SPAN_RAD)
    values = [value for value in SWEEP_ANGLES_RAD if lo <= value <= hi]
    if len(values) < 4:  # one-sided joint (e.g. xArm5 J3): spread over its range
        values = [float(value) for value in np.linspace(lo, hi, 6) if abs(value) > 0.04]
    if len(values) < 2:
        raise CalibrationIdentificationError(f"joint range [{lower:.3f}, {upper:.3f}] rad is too small to sweep")
    return tuple(values)


def verification_configurations(chain: NominalChain, count: int, seed: int) -> np.ndarray:
    """Held-out joint configurations within the limits and +-SAMPLE_SPAN_RAD."""
    lo = np.maximum(chain.lower, -SAMPLE_SPAN_RAD)
    hi = np.minimum(chain.upper, SAMPLE_SPAN_RAD)
    return np.random.default_rng(seed).uniform(lo, hi, size=(count, len(chain.joint_names)))


# ---------------------------------------------------------------- identification


def identify_screw_axes(zero_pose: np.ndarray, sweeps: Sequence[Sequence[tuple[float, np.ndarray]]]) -> list[ScrewAxis]:
    """Screw axis of each joint from ``sweeps[j] = [(angle, pose with only joint j moved), ...]``."""
    axes: list[ScrewAxis] = []
    zero_inverse = np.linalg.inv(zero_pose)
    for samples in sweeps:
        directions, rows, rhs = [], [], []
        for angle, pose in samples:
            motion = pose @ zero_inverse  # = exp([S_j] angle)
            directions.append(rotation_vector(motion[:3, :3]) / angle)
            rows.append(np.eye(3) - motion[:3, :3])
            rhs.append(motion[:3, 3])
        direction = np.mean(directions, axis=0)
        direction /= np.linalg.norm(direction)
        point = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
        axes.append(ScrewAxis(direction=direction, point=point - float(point @ direction) * direction))
    return axes


def joint_origins_from_axes(
    chain: NominalChain, zero_pose: np.ndarray, axes: Sequence[ScrewAxis]
) -> tuple[np.ndarray, float, float]:
    """Joint origins for identified axes; returns (origins, max axis deviation rad, max origin deviation m)."""
    count = len(chain.joint_names)
    nominal_frames, frame = [], np.eye(4)
    for row in chain.origins:
        frame = frame @ _transform(rpy_to_matrix(float(row[3]), float(row[4]), float(row[5])), row[:3])
        nominal_frames.append(frame.copy())
    frames: list[np.ndarray] = []
    max_axis = max_origin = 0.0
    for index, (nominal, axis) in enumerate(zip(nominal_frames, axes, strict=True)):
        nominal_axis = nominal[:3, :3] @ chain.axes[index]
        axis_deviation = _vector_angle(nominal_axis, axis.direction)
        if index < count - 1:
            rotation = _minimal_rotation(nominal_axis, axis.direction) @ nominal[:3, :3]
            offset = nominal[:3, 3] - axis.point
            position = axis.point + float(offset @ axis.direction) * axis.direction
        else:
            rotation, position = zero_pose[:3, :3], zero_pose[:3, 3]
            axis_deviation = max(axis_deviation, rotation_angle(nominal[:3, :3], rotation))
        origin_deviation = float(np.linalg.norm(position - nominal[:3, 3]))
        if axis_deviation > MAX_AXIS_DEVIATION_RAD or origin_deviation > MAX_ORIGIN_DEVIATION_M:
            raise CalibrationIdentificationError(
                f"{chain.joint_names[index]}: controller axis is {math.degrees(axis_deviation):.3f} deg / "
                f"{origin_deviation * 1e3:.3f} mm from the nominal model (limits "
                f"{math.degrees(MAX_AXIS_DEVIATION_RAD):.1f} deg / {MAX_ORIGIN_DEVIATION_M * 1e3:.0f} mm); "
                "is the controller the same robot model?"
            )
        max_axis, max_origin = max(max_axis, axis_deviation), max(max_origin, origin_deviation)
        frames.append(_transform(rotation, position))
    origins, previous = [], np.eye(4)
    for frame in frames:
        relative = np.linalg.inv(previous) @ frame
        origins.append([*relative[:3, 3], *(float(v) for v in matrix_to_rpy(relative[:3, :3]))])
        previous = frame
    result = np.asarray(origins, dtype=np.float64)
    rebuilt = chain_pose(result, chain.axes, np.zeros(count))
    if (
        float(np.linalg.norm(rebuilt[:3, 3] - zero_pose[:3, 3])) > 1e-9
        or rotation_angle(rebuilt[:3, :3], zero_pose[:3, :3]) > 1e-9
    ):
        raise CalibrationIdentificationError("joint origins do not rebuild the controller zero pose")
    return result, max_axis, max_origin


def identify_from_controller_fk(
    flange_fk: Callable[[np.ndarray], np.ndarray],
    chain: NominalChain,
    *,
    verification_samples: int = VERIFICATION_SAMPLES,
    seed: int = VERIFICATION_SEED,
) -> ControllerFkIdentification:
    """Identify joint origins from controller FK and verify them on held-out configurations.

    Raises ``CalibrationIdentificationError`` when the controller FK is not a rigid chain, the
    geometry is far from the nominal model, or the result misses the FK validation limits on the
    held-out configurations.
    """
    count = len(chain.joint_names)
    zero_pose = np.asarray(flange_fk(np.zeros(count)), dtype=np.float64)
    sweeps: list[list[tuple[float, np.ndarray]]] = []
    for index in range(count):
        samples = []
        for angle in sweep_angles(float(chain.lower[index]), float(chain.upper[index])):
            q = np.zeros(count)
            q[index] = angle
            samples.append((angle, np.asarray(flange_fk(q), dtype=np.float64)))
        sweeps.append(samples)
    axes = identify_screw_axes(zero_pose, sweeps)
    origins, max_axis, max_origin = joint_origins_from_axes(chain, zero_pose, axes)

    configurations = verification_configurations(chain, verification_samples, seed)
    controller = [np.asarray(flange_fk(q), dtype=np.float64) for q in configurations]
    rigid_position, rigid_rotation = pose_errors([screw_pose(zero_pose, axes, q) for q in configurations], controller)
    position, rotation = pose_errors([chain_pose(origins, chain.axes, q) for q in configurations], controller)

    last = axes[-1]
    flange_offset = zero_pose[:3, 3] - last.point
    flange_offset -= float(flange_offset @ last.direction) * last.direction
    result = ControllerFkIdentification(
        origins=origins,
        identification_samples=1 + sum(len(samples) for samples in sweeps),
        verification_samples=len(configurations),
        rigid_chain_error_m=float(rigid_position.max(initial=0.0)),
        mean_position_error_m=float(position.mean()) if position.size else 0.0,
        max_position_error_m=float(position.max(initial=0.0)),
        max_rotation_error_rad=float(rotation.max(initial=0.0)),
        flange_axis_offset_m=float(np.linalg.norm(flange_offset)),
        flange_axis_tilt_rad=_vector_angle(zero_pose[:3, :3] @ chain.axes[-1], last.direction),
        max_axis_deviation_rad=max_axis,
        max_origin_deviation_m=max_origin,
    )
    if result.rigid_chain_error_m > MAX_RIGID_CHAIN_ERROR_M:
        raise CalibrationIdentificationError(
            f"controller FK is not a rigid chain: screw model misses held-out samples by "
            f"{result.rigid_chain_error_m * 1e6:.2f} um (limit {MAX_RIGID_CHAIN_ERROR_M * 1e6:.0f} um, "
            f"rotation {math.degrees(float(rigid_rotation.max(initial=0.0))) * 1e3:.3f} mdeg)"
        )
    if (
        result.max_position_error_m > MAX_MODEL_POSITION_ERROR_M
        or result.max_rotation_error_rad > MAX_MODEL_ROTATION_ERROR_RAD
    ):
        raise CalibrationIdentificationError(
            f"joint origins miss controller FK by {result.max_position_error_m * 1e3:.4f} mm / "
            f"{math.degrees(result.max_rotation_error_rad):.4f} deg "
            f"(limits {MAX_MODEL_POSITION_ERROR_M * 1e3:.1f} mm / "
            f"{math.degrees(MAX_MODEL_ROTATION_ERROR_RAD):.1f} deg); flange is "
            f"{result.flange_axis_offset_m * 1e6:.0f} um off the last axis"
        )
    return result


# ---------------------------------------------------------------- SDK interface and export


def controller_flange_fk(
    arm: Any,
    tcp_offset: Sequence[float],
    world_offset: Sequence[float] | None = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """``q -> flange pose`` (m) from ``arm.get_forward_kinematics`` with offsets removed.

    ``tcp_offset`` and optional ``world_offset`` are ``[x, y, z, roll, pitch, yaw]`` (mm, rad)
    as read from the controller; the SDK returns ``T_world @ T_flange @ T_tcp`` (extrinsic XYZ),
    so ``T_flange = inv(T_world) @ T_sdk @ inv(T_tcp)``.
    """
    remove_world = np.linalg.inv(pose_to_se3(world_offset)) if world_offset is not None else None
    remove_offset = np.linalg.inv(pose_to_se3(tcp_offset))
    get_fk = arm.get_forward_kinematics

    def flange_fk(q: np.ndarray) -> np.ndarray:
        code, pose = get_fk([float(v) for v in q], input_is_radian=True, return_is_radian=True)
        values = np.asarray(pose, dtype=np.float64).reshape(-1)
        if int(code) != 0 or values.shape != (6,) or not np.all(np.isfinite(values)):
            raise RuntimeError(f"controller FK failed (SDK code={code})")
        flange = pose_to_se3(values)
        if remove_world is not None:
            flange = remove_world @ flange
        flange = flange @ remove_offset
        flange[:3, 3] /= 1000.0
        return flange

    return flange_fk


# xarm-python-sdk 1.18.20 (xarm/x3/base.py:1906) still skips updating ``_world_offset`` while
# servo errors 10-17 are active; fail closed when reading world_offset under those errors.
_WORLD_OFFSET_UNREPORTED_ERROR_CODES = range(10, 18)


def _raise_if_world_offset_unreported(arm: Any, *, sync_rpc: bool = False) -> None:
    if hasattr(arm, "error_code"):
        raw_err = arm.error_code
        if raw_err is not None and strict_int(raw_err) is None:
            raise CalibrationError(f"unreadable controller error_code {raw_err!r} before reading world_offset")
    err_code: int
    if sync_rpc:
        try:
            err_code, _ = read_err_warn_code(
                arm,
                label="get_err_warn_code() before reading world_offset",
                error_cls=CalibrationError,
            )
        except CalibrationError:
            raise
        except Exception as exc:
            raise CalibrationError(
                f"failed to query controller error state before reading world_offset: {exc}"
            ) from exc
    else:
        raw_err = getattr(arm, "error_code", 0)
        err_code = 0 if raw_err is None else (strict_int(raw_err) or 0)
    cached_code = strict_int(getattr(arm, "error_code", 0) or 0)
    if err_code in _WORLD_OFFSET_UNREPORTED_ERROR_CODES or cached_code in _WORLD_OFFSET_UNREPORTED_ERROR_CODES:
        code = err_code if err_code in _WORLD_OFFSET_UNREPORTED_ERROR_CODES else cached_code
        raise CalibrationError(
            f"controller error code {code}: xarm-python-sdk does not report world_offset while servo error 10-17 "
            "is active; clear the error in UFACTORY Studio and retry"
        )


def _world_offset_field_status(arm: Any) -> tuple[bool, str | None]:
    """Return ``(populated, fatal_reason)`` for ``world_offset`` availability on ``arm``.

    ``xarm-python-sdk`` initializes ``_world_offset = [0] * 6`` (integers) and only populates
    it with floats inside ``__handle_report_rich`` when ``len(rx_data) >= 312`` (never on
    ``normal``/``real`` report streams or ``< 312``-byte rich packets).
    """
    inner = getattr(arm, "_arm", None)
    for obj in (arm, inner):
        if obj is None:
            continue
        report_type = getattr(obj, "_report_type", getattr(obj, "report_type", None))
        if isinstance(report_type, str) and report_type.strip().lower() != "rich":
            return (
                False,
                f"controller report stream type {report_type.strip()!r} does not include world_offset "
                "(requires 'rich' report >= 312 bytes)",
            )
        if getattr(obj, "_is_old_protocol", False) is True:
            return (
                False,
                "controller legacy report protocol does not include world_offset "
                "(requires 'rich' report >= 312 bytes)",
            )
        rep_data = getattr(obj, "report_data", None)
        total_num = strict_int(getattr(rep_data, "total_num", None)) if rep_data is not None else None
        if total_num is not None and 0 < total_num < 312:
            return (
                False,
                f"controller rich report packet ({total_num} bytes < 312 bytes) does not include world_offset",
            )
        if hasattr(obj, "_world_offset"):
            raw_wo = getattr(obj, "_world_offset", None)
            if not isinstance(raw_wo, (list, tuple)) or len(raw_wo) < 6:
                return False, "controller _world_offset buffer is unreadable or missing"
            if not all(isinstance(v, float) and not isinstance(v, bool) for v in raw_wo[:6]):
                return False, None
    return True, None


def read_world_offset(
    arm: Any,
    *,
    timeout_s: float = 2.0,
    poll_s: float = 0.05,
) -> np.ndarray:
    """Controller world offset ``[mm, rad]``, waiting up to ``timeout_s`` for a settled report."""
    if float(timeout_s) < 0.0:
        raise ValueError("timeout_s must be >= 0")
    if float(poll_s) <= 0.0:
        raise ValueError("poll_s must be > 0")
    _raise_if_world_offset_unreported(arm, sync_rpc=True)
    deadline = time.monotonic() + float(timeout_s)
    populated, fatal_reason = _world_offset_field_status(arm)
    if fatal_reason is not None:
        raise CalibrationError(fatal_reason)
    wait_for_report_ready(arm, timeout_s=timeout_s, poll_s=poll_s)
    while True:
        populated, fatal_reason = _world_offset_field_status(arm)
        if fatal_reason is not None:
            raise CalibrationError(fatal_reason)
        if populated:
            break
        if time.monotonic() >= deadline:
            raise CalibrationError(
                "controller rich report did not include world_offset "
                "(requires firmware rich report >= 312 bytes)"
            )
        time.sleep(poll_s)
    remaining = max(0.0, deadline - time.monotonic())
    values = read_controller_offset_settled(
        arm,
        field_name="world_offset",
        timeout_s=remaining,
        poll_s=poll_s,
        confirm_nonzero=False,
        allow_missing=False,
    )
    _raise_if_world_offset_unreported(arm, sync_rpc=False)
    return values


def _wrapped_angle_diff_rad(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def _joints_match(
    existing_joints: dict[str, dict[str, float]],
    new_joints: dict[str, dict[str, float]],
    *,
    pos_tol_m: float = 1e-6,
    angle_tol_rad: float = 1e-6,
) -> bool:
    if set(existing_joints.keys()) != set(new_joints.keys()):
        return False
    for name, new_row in new_joints.items():
        old_row = existing_joints[name]
        for axis in ("x", "y", "z"):
            if abs(float(old_row[axis]) - float(new_row[axis])) > pos_tol_m:
                return False
        for axis in ("roll", "pitch", "yaw"):
            if _wrapped_angle_diff_rad(float(old_row[axis]), float(new_row[axis])) > angle_tol_rad:
                return False
    return True


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def sync_controller_calibration(
    arm: Any,
    *,
    robot: str | None = None,
    calibrations_dir: str | Path | None = None,
    verification_samples: int = AUTO_SYNC_VERIFICATION_SAMPLES,
    settle_timeout_s: float = 2.0,
    pos_compare_tol_m: float = 1e-6,
    angle_compare_tol_rad: float = 1e-6,
    verbose: bool = False,
) -> tuple[str, KinematicsCalibration, str]:
    """Identify per-unit joint origins from controller FK and sync ``<robot>_kinematics_<SN>.yaml``.

    Read-only with respect to the controller (queries ``get_forward_kinematics`` and never enables
    or moves the arm). Removes both ``world_offset`` and ``tcp_offset``. Compares against any
    existing file in ``calibrations_dir`` (default: project ``calibrations/``) and returns
    ``(serial_number, calibration, status)`` where ``status`` is ``"created"``, ``"unchanged"``,
    or ``"updated"``.
    """
    if not bool(getattr(arm, "connected", False)):
        raise CalibrationError("controller is not connected")
    if is_xarm_sdk_instance(arm):
        ensure_xarm_sdk_version(error_cls=CalibrationError)

    axis, device_type = getattr(arm, "axis", None), getattr(arm, "device_type", None)
    robot_name = robot_name_for_controller(axis, device_type)
    if robot_name is None:
        raise CalibrationError(f"unknown controller model (axis={axis}, device_type={device_type})")
    if robot is not None:
        expected = normalize_robot_key(robot)
        if robot_name != expected:
            raise CalibrationError(
                f"controller reports {robot_name} (axis={axis}, device_type={device_type}) "
                f"but {expected} was selected"
            )

    sn = validate_supported_hardware_sn(get_robot_sn(arm), robot_name, error_cls=CalibrationError)
    world_offset = read_world_offset(arm, timeout_s=settle_timeout_s)
    tcp_offset = read_tcp_offset_settled(arm, timeout_s=settle_timeout_s)
    chain = load_nominal_chain(robot_name)
    result = identify_from_controller_fk(
        controller_flange_fk(arm, tcp_offset, world_offset=world_offset),
        chain,
        verification_samples=verification_samples,
    )

    new_joints = result.joints(chain.joint_names)
    target_dir = (
        Path(calibrations_dir) if calibrations_dir is not None else default_calibrations_dir()
    ).expanduser().resolve()
    out_file = target_dir / calibration_filename(robot_name, sn)

    if out_file.is_file():
        try:
            existing = load_kinematics_calibration(out_file, robot=robot_name, serial_number=sn)
        except CalibrationError:
            existing = None
        if existing is not None and _joints_match(
            existing.joints,
            new_joints,
            pos_tol_m=pos_compare_tol_m,
            angle_tol_rad=angle_compare_tol_rad,
        ):
            if verbose:
                _print_sync_summary(robot_name, sn, world_offset, tcp_offset, result, out_file, "unchanged")
            return sn, existing, "unchanged"
        status = "updated"
    else:
        status = "created"

    calib_data = {
        "robot_key": f"{robot_name}_1305" if robot_name.startswith("xarm") else robot_name,
        "serial_number": sn,
        "units": {"position": "m", "angle": "rad"},
        "joints": new_joints,
    }
    summary = (
        f"held-out max {result.max_position_error_m * 1e3:.4f} mm / "
        f"{math.degrees(result.max_rotation_error_rad):.4f} deg over {result.verification_samples} "
        f"configurations; flange {result.flange_axis_offset_m * 1e6:.0f} um off the last axis"
    )
    header = (
        f"# Identified from controller forward kinematics ({result.identification_samples} queries): "
        f"{summary}.\n"
    )
    content = header + yaml.safe_dump(calib_data, default_flow_style=False, sort_keys=False)
    _atomic_write_text(out_file, content)
    calib = load_kinematics_calibration(out_file, robot=robot_name, serial_number=sn)
    if status == "updated":
        print(
            f"[INFO] updated calibration {out_file} (controller FK changed or existing file invalid)",
            file=sys.stderr,
        )
    if verbose:
        _print_sync_summary(robot_name, sn, world_offset, tcp_offset, result, out_file, status)
    return sn, calib, status


def _print_sync_summary(
    robot_name: str,
    sn: str,
    world_offset: np.ndarray,
    tcp_offset: np.ndarray,
    result: ControllerFkIdentification,
    out_file: Path,
    status: str,
) -> None:
    print(f"robot_name       : {robot_name}")
    print(f"serial_number    : {sn}")
    if np.any(np.abs(world_offset) > 1e-6):
        print(f"world_offset     : {np.round(world_offset, 6).tolist()} (removed)")
    print(f"tcp_offset       : {np.round(tcp_offset, 6).tolist()} (removed)")
    summary = (
        f"held-out max {result.max_position_error_m * 1e3:.4f} mm / "
        f"{math.degrees(result.max_rotation_error_rad):.4f} deg over {result.verification_samples} "
        f"configurations; flange {result.flange_axis_offset_m * 1e6:.0f} um off the last axis"
    )
    print(f"identification   : {summary}")
    if status == "unchanged":
        print(f"[Success] unchanged {out_file}")
    else:
        print(f"[Success] {status} {out_file}")


def export_controller_fk_calibration(
    robot_ip: str | None,
    output_dir: str | Path | None = None,
    *,
    arm: Any | None = None,
    verification_samples: int = VERIFICATION_SAMPLES,
    settle_timeout_s: float = 2.0,
) -> int:
    """Identify and sync a per-unit calibration from controller FK; returns exit code 0/1.

    Read-only: queries ``get_forward_kinematics`` and never enables or moves the arm.
    ``arm`` injects an already connected SDK handle.
    """
    owns = arm is None
    if owns:
        try:
            arm = connect_xarm_sdk(
                robot_ip,
                is_radian=True,
                retry_connect=False,
                import_error_cls=ImportError,
                connect_error_cls=ConnectionError,
                connect_error_msg=f"cannot connect to {robot_ip}: controller is not connected",
            )
        except ImportError:
            print(
                f"[Failed] xarm-python-sdk>={MIN_XARM_SDK_VERSION_STR} ('xarm') is required to read the controller",
                file=sys.stderr,
            )
            return 1
        except Exception as exc:
            print(f"[Failed] cannot connect to {robot_ip}: {exc}", file=sys.stderr)
            return 1
    elif is_xarm_sdk_instance(arm):
        try:
            ensure_xarm_sdk_version(error_cls=CalibrationError)
        except CalibrationError as exc:
            print(f"[Failed] {exc}", file=sys.stderr)
            return 1
    try:
        sync_controller_calibration(
            arm,
            calibrations_dir=output_dir,
            verification_samples=verification_samples,
            settle_timeout_s=settle_timeout_s,
            verbose=True,
        )
        return 0
    except (CalibrationError, RuntimeError) as exc:
        print(f"[Failed] {exc}", file=sys.stderr)
        return 1
    finally:
        if owns:
            disconnect_xarm_sdk(arm)


def export_kinematics_calibration(
    robot_ip: str,
    output_dir: str | Path | None = None,
    *,
    timeout: float | None = None,
    source: str = "fk",
) -> int:
    """Export per-robot kinematics YAML from an xArm controller; returns exit code (0/1).

    ``source="fk"`` (default and only supported source) identifies joint origins from controller
    forward kinematics. ``source="register8"`` is explicitly rejected without silent fallback.
    """
    if source == "fk":
        fk_kwargs = {"settle_timeout_s": timeout} if timeout is not None else {}
        return export_controller_fk_calibration(robot_ip, output_dir, **fk_kwargs)
    if source == "register8":
        raise ValueError(
            "online source='register8' was removed because port-502 register 0x08 is inaccurate on "
            "xArm 5, UF850, and Lite 6; use source='fk' (default) instead"
        )
    raise ValueError(f"source must be 'fk', got {source!r}")
