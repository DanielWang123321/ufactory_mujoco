"""Per-unit joint origins identified from the controller's forward kinematics.

The controller's FK is a rigid chain: every joint is a fixed screw axis. With all other joints
at 0, moving one joint shows its axis directly, so the zero pose plus a few single-joint sweeps
identify the whole chain (product of exponentials). This module turns those axes into schema-v1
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

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time
from typing import Any

import mujoco
import numpy as np
import yaml

from .calibration import (
    CalibrationError,
    canonical_robot_key,
    get_robot_sn,
    has_per_unit_kinematics_calibration,
    kinematics_suffix_from_sn,
    parse_sn_model_code,
    read_tcp_offset_settled,
    rpy_to_matrix,
)
from .robots import ARMS, model_dir
from .safety import robot_name_for_controller

CALIBRATION_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw")
SWEEP_ANGLES_RAD = (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5)
SAMPLE_SPAN_RAD = 2.5
VERIFICATION_SAMPLES = 100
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
    """Joint origins plus the evidence that they reproduce the controller."""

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
        """Schema-v1 ``joints`` mapping."""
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


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = (float(v) for v in vector)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation by ``angle`` about the unit vector ``axis`` (Rodrigues)."""
    k = _skew(np.asarray(axis, dtype=np.float64))
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """Inverse of ``axis_angle_matrix`` (including pi rotations)."""
    r = np.asarray(rotation, dtype=np.float64)
    vee = 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    sin_angle = float(np.linalg.norm(vee))
    cos_angle = (float(np.trace(r)) - 1.0) / 2.0
    angle = math.atan2(sin_angle, cos_angle)
    if sin_angle < 1e-12:
        if cos_angle >= 0.0:
            return np.zeros(3)
        sym = 0.5 * (r + r.T) + np.eye(3)
        col = sym[:, int(np.argmax(np.diag(sym)))]
        norm = float(np.linalg.norm(col))
        if norm <= 0.0:
            return np.array([angle, 0.0, 0.0])
        return (col / norm) * angle
    return vee / sin_angle * angle


def rotation_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Angle (rad) of the rotation taking ``a`` to ``b``."""
    return float(np.linalg.norm(rotation_vector(np.asarray(a).T @ np.asarray(b))))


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


def matrix_rpy(rotation: np.ndarray) -> tuple[float, float, float]:
    """Roll/pitch/yaw of ``rotation`` (R = Rz(yaw) Ry(pitch) Rx(roll)), exact at gimbal lock."""
    r = np.asarray(rotation, dtype=np.float64)
    cos_pitch = math.hypot(float(r[0, 0]), float(r[1, 0]))
    pitch = math.atan2(-float(r[2, 0]), cos_pitch)
    if cos_pitch > 1e-9:
        return math.atan2(float(r[2, 1]), float(r[2, 2])), pitch, math.atan2(float(r[1, 0]), float(r[0, 0]))
    # pitch = +-pi/2: only roll - yaw (or roll + yaw) is defined; take yaw = 0.
    return math.atan2(-float(r[1, 2]), float(r[1, 1])), pitch, 0.0


def pose_mm_rad_to_matrix(pose: Sequence[float]) -> np.ndarray:
    """``[x_mm, y_mm, z_mm, roll, pitch, yaw]`` (SDK convention) to a 4x4 transform in mm."""
    values = np.asarray(pose, dtype=np.float64).reshape(6)
    return _transform(rpy_to_matrix(float(values[3]), float(values[4]), float(values[5])), values[:3])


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
    key = canonical_robot_key(robot)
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
        origins.append([*model.body_pos[body], *matrix_rpy(rotation.reshape(3, 3))])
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
        origins.append([*relative[:3, 3], *matrix_rpy(relative[:3, :3])])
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


# ---------------------------------------------------------------- SDK adapter and export


def controller_flange_fk(arm: Any, tcp_offset: Sequence[float]) -> Callable[[np.ndarray], np.ndarray]:
    """``q -> flange pose`` (m) from ``arm.get_forward_kinematics`` with the controller TCP offset removed.

    ``tcp_offset`` is ``[x, y, z, roll, pitch, yaw]`` (mm, rad) as read from the controller; the
    SDK returns the TCP pose ``T_flange @ T_offset``.
    """
    remove_offset = np.linalg.inv(pose_mm_rad_to_matrix(tcp_offset))
    get_fk = getattr(arm, "get_forward_kinematics")

    def flange_fk(q: np.ndarray) -> np.ndarray:
        code, pose = get_fk([float(v) for v in q], input_is_radian=True, return_is_radian=True)
        values = np.asarray(pose, dtype=np.float64).reshape(-1)
        if int(code) != 0 or values.shape != (6,) or not np.all(np.isfinite(values)):
            raise RuntimeError(f"controller FK failed (SDK code={code})")
        flange = pose_mm_rad_to_matrix(values) @ remove_offset
        flange[:3, 3] /= 1000.0
        return flange

    return flange_fk


def read_world_offset(arm: Any, *, timeout_s: float = 2.0, poll_s: float = 0.05) -> np.ndarray:
    """Controller world offset ``[mm, rad]``, waiting up to ``timeout_s`` for a non-zero report."""
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        raw = getattr(arm, "world_offset", None)
        values = np.zeros(6) if raw is None else np.asarray(raw, dtype=np.float64).reshape(-1)
        if values.shape != (6,) or not np.all(np.isfinite(values)):
            raise CalibrationError(f"invalid controller world_offset: {raw!r}")
        if np.any(np.abs(values) > 1e-6) or time.monotonic() >= deadline:
            return values
        time.sleep(poll_s)


def export_controller_fk_calibration(
    robot_ip: str | None,
    output_dir: str | Path,
    *,
    suffix: str | None = None,
    force: bool = False,
    arm: Any | None = None,
    verification_samples: int = VERIFICATION_SAMPLES,
    settle_timeout_s: float = 2.0,
) -> int:
    """Identify and write a schema-v1 calibration from controller FK; returns exit code 0/1/2.

    Read-only: it queries ``get_forward_kinematics`` 31-43 times plus ``verification_samples``
    times and never enables or moves the arm. ``arm`` injects an already connected SDK handle.
    """
    owns = arm is None
    if owns:
        try:
            from xarm.wrapper import XArmAPI
        except ImportError:
            print("[Failed] xArm-Python-SDK ('xarm') is required to read the controller", file=sys.stderr)
            return 1
        try:
            arm = XArmAPI(robot_ip, is_radian=True)
        except Exception as exc:
            print(f"[Failed] cannot connect to {robot_ip}: {exc}", file=sys.stderr)
            return 1
    try:
        return _export(arm, Path(output_dir), suffix=suffix, force=force,
                       verification_samples=verification_samples, settle_timeout_s=settle_timeout_s)
    finally:
        if owns:
            try:
                arm.disconnect()
            except Exception:
                pass


def _export(arm: Any, output_dir: Path, *, suffix: str | None, force: bool, verification_samples: int,
            settle_timeout_s: float) -> int:
    if not bool(getattr(arm, "connected", False)):
        print("[Failed] controller is not connected", file=sys.stderr)
        return 1
    axis, device_type = getattr(arm, "axis", None), getattr(arm, "device_type", None)
    robot_name = robot_name_for_controller(axis, device_type)
    if robot_name is None:
        print(f"[Failed] unknown controller model (axis={axis}, device_type={device_type})", file=sys.stderr)
        return 1
    try:
        sn = get_robot_sn(arm)
    except CalibrationError as exc:
        print(f"[Failed] {exc}", file=sys.stderr)
        return 1
    resolved_suffix = suffix or kinematics_suffix_from_sn(sn)
    print(f"robot_name       : {robot_name}")
    print(f"serial_number    : {sn}")
    print(f"kinematics_suffix: {resolved_suffix}")
    if not force and not has_per_unit_kinematics_calibration(sn, robot_name):
        print(f"[Skipped] SN model code {parse_sn_model_code(sn)} has no per-unit compensation. "
              "Pass --force to override.", file=sys.stderr)
        return 2
    try:
        world_offset = read_world_offset(arm, timeout_s=settle_timeout_s)
        if np.any(np.abs(world_offset) > 1e-6):
            print(f"[Failed] controller world_offset {np.round(world_offset, 6).tolist()} is not zero; set it to "
                  "zero in UFACTORY Studio, export, then restore it", file=sys.stderr)
            return 1
        tcp_offset = read_tcp_offset_settled(arm, timeout_s=settle_timeout_s)
        chain = load_nominal_chain(robot_name)
        result = identify_from_controller_fk(controller_flange_fk(arm, tcp_offset), chain,
                                             verification_samples=verification_samples)
    except (CalibrationError, RuntimeError) as exc:
        print(f"[Failed] {exc}", file=sys.stderr)
        return 1

    payload = {
        "schema_version": 1,
        "robot_key": f"{robot_name}_1305" if robot_name.startswith("xarm") else robot_name,
        "serial_number": sn,
        "units": {"position": "m", "angle": "rad"},
        "joints": result.joints(chain.joint_names),
    }
    summary = (
        f"held-out max {result.max_position_error_m * 1e3:.4f} mm / "
        f"{math.degrees(result.max_rotation_error_rad):.4f} deg over {result.verification_samples} "
        f"configurations; flange {result.flange_axis_offset_m * 1e6:.0f} um off the last axis"
    )
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{robot_name}_kinematics_{resolved_suffix}.yaml"
    header = (f"# Identified from controller forward kinematics ({result.identification_samples} queries): "
              f"{summary}.\n")
    out_file.write_text(header + yaml.safe_dump(payload, default_flow_style=False, sort_keys=False),
                        encoding="utf-8")
    print(f"tcp_offset       : {np.round(tcp_offset, 6).tolist()} (removed)")
    print(f"identification   : {summary}")
    print(f"[Success] saved to {out_file}")
    return 0
