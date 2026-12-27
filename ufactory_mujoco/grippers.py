"""Jaw and vacuum gripper specs recognized from MJCF body names.

Includes calibrated 4-bar linkage geometry conversions and contact-force helpers
for Gripper G2, Bio Gripper G2, and Robotiq 2F-85 / 2F-140.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

import mujoco
import numpy as np

from .bio_g2 import (
    BIO_G2_CLOSED_GAP_M,
    BIO_G2_OPEN_GAP_M,
    bio_g2_sim_drive_to_gap_m,
)
from .bio_g2 import (
    LEFT_JOINT as BIO_G2_LEFT_JOINT,
)
from .bio_g2 import (
    RIGHT_JOINT as BIO_G2_RIGHT_JOINT,
)
from .bio_g2 import (
    STROKE_PER_FINGER_M as BIO_G2_STROKE_M,
)
from .g2 import (
    G2_LINKAGE_GEOMETRY,
    GRIPPER_G2_SIM_CLOSE_DRIVE,
    GRIPPER_G2_SIM_OPEN_DRIVE,
    G2LinkageGeometry,
    gripper_g2_sim_drive_to_gap_m,
)
from .robotiq import (
    ROBOTIQ_2F_85_OPEN_GAP_M,
    ROBOTIQ_2F_85_SIM_CLOSE_DRIVE,
    ROBOTIQ_2F_85_SIM_OPEN_DRIVE,
    ROBOTIQ_2F_140_OPEN_GAP_M,
    ROBOTIQ_2F_140_SIM_CLOSE_DRIVE,
    ROBOTIQ_2F_140_SIM_OPEN_DRIVE,
    ROBOTIQ_ADAPTERS,
    get_robotiq_spec,
)

_CONTACT_DIST_M = 0.0

# xArm / UF850 vacuum gripper TGPIO outputs (suction, release) per hardware version:
# 1 = plug-in, 2 = contact (ufactory_genesis 0.3.11, validated on xArm 5 with version 1).
VACUUM_IO_PINS: dict[int, tuple[int, int]] = {1: (0, 1), 2: (3, 4)}


def vacuum_io_pins(hardware_version: int) -> tuple[int, int]:
    """``(suction_pin, release_pin)`` TGPIO numbers of vacuum gripper ``hardware_version`` (1 or 2)."""
    if isinstance(hardware_version, bool) or not isinstance(hardware_version, int):
        raise ValueError(f"hardware_version must be the integer 1 or 2, got {hardware_version!r}")
    try:
        return VACUUM_IO_PINS[hardware_version]
    except KeyError as exc:
        raise ValueError(f"unsupported vacuum gripper hardware_version={hardware_version}; expected 1 or 2") from exc

# MJCF actuator names that drive a gripper (excluded from the arm joints).
GRIPPER_ACTUATOR_NAMES = (
    "gripper",
    "gripper_motor",
    "finger_actuator",
    "robotiq_2f_85_motor",
    "robotiq_2f_140_motor",
)


class GripperActuationKind(StrEnum):
    """Actuation taxonomy shared by the gripper capability registry and simulation backends."""

    LINKAGE_SERVO = "linkage_servo"
    LEAD_SCREW_PARALLEL = "lead_screw_parallel"
    PNEUMATIC_BINARY = "pneumatic_binary"
    PNEUMATIC_SUCTION = "pneumatic_suction"


class GraspError(RuntimeError):
    """The gripper is not holding the object, so the arm must not lift."""


@dataclass(frozen=True)
class GripperSpec:
    """One mounted end effector. ``kind`` is ``jaw`` or ``vacuum``."""

    kind: str
    name: str
    left_body: str = ""
    right_body: str = ""
    cup_body: str = ""
    open_gap_m: float = 0.0
    closed_gap_m: float = 0.0
    drive_range_rad: tuple[float, float] = (0.0, 0.0)
    sim_supports_zero_speed_pause: bool = False
    hardware_supports_zero_speed_pause: bool = False
    supports_speed_force: bool = False
    has_calibrated_sim_servo: bool = False
    drive_joint_name: str = ""
    force_percent_min: float = 0.0
    actuation_kind: GripperActuationKind = GripperActuationKind.PNEUMATIC_BINARY
    supports_grasp_sim: bool = False
    actuator_names: tuple[str, ...] = ()

    @property
    def supports_gap_control(self) -> bool:
        """Whether this end effector accepts jaw gap commands in meters."""
        return self.kind == "jaw"


_JAWS = (
    GripperSpec(
        "jaw",
        "gripper_g2",
        "left_finger",
        "right_finger",
        open_gap_m=0.084,
        closed_gap_m=0.0,
        drive_range_rad=(GRIPPER_G2_SIM_OPEN_DRIVE, GRIPPER_G2_SIM_CLOSE_DRIVE),
        sim_supports_zero_speed_pause=True,
        hardware_supports_zero_speed_pause=False,
        supports_speed_force=True,
        has_calibrated_sim_servo=True,
        drive_joint_name="left_driver_joint",
        force_percent_min=1.0,
        actuation_kind=GripperActuationKind.LINKAGE_SERVO,
        supports_grasp_sim=True,
        actuator_names=("gripper", "gripper_motor"),
    ),
    GripperSpec(
        "jaw",
        "bio_gripper_g2",
        "bio_gripper_g2_left_finger",
        "bio_gripper_g2_right_finger",
        open_gap_m=BIO_G2_OPEN_GAP_M,
        closed_gap_m=BIO_G2_CLOSED_GAP_M,
        drive_range_rad=(BIO_G2_STROKE_M, 0.0),
        sim_supports_zero_speed_pause=True,
        hardware_supports_zero_speed_pause=False,
        supports_speed_force=True,
        has_calibrated_sim_servo=True,
        force_percent_min=1.0,
        actuation_kind=GripperActuationKind.LEAD_SCREW_PARALLEL,
        supports_grasp_sim=False,
        actuator_names=("finger_actuator",),
    ),
    GripperSpec(
        "jaw",
        "lite6_gripper",
        "uflite_finger1",
        "uflite_finger2",
        # Nominal datasheet stroke 20..38 mm (XML collision pads measure ~22.5..40.3 mm).
        open_gap_m=0.038,
        closed_gap_m=0.020,
        drive_range_rad=(0.0089, 0.0),
        sim_supports_zero_speed_pause=False,
        hardware_supports_zero_speed_pause=False,
        supports_speed_force=False,
        has_calibrated_sim_servo=False,
        force_percent_min=0.0,
        actuation_kind=GripperActuationKind.PNEUMATIC_BINARY,
        supports_grasp_sim=True,
        actuator_names=("finger_actuator",),
    ),
    GripperSpec(
        "jaw",
        "robotiq_2f_85",
        "robotiq_2f_85_left_finger",
        "robotiq_2f_85_right_finger",
        open_gap_m=ROBOTIQ_2F_85_OPEN_GAP_M,
        closed_gap_m=0.0,
        drive_range_rad=(ROBOTIQ_2F_85_SIM_OPEN_DRIVE, ROBOTIQ_2F_85_SIM_CLOSE_DRIVE),
        sim_supports_zero_speed_pause=True,
        hardware_supports_zero_speed_pause=False,
        supports_speed_force=True,
        has_calibrated_sim_servo=True,
        drive_joint_name="robotiq_2f_85_drive_joint",
        force_percent_min=0.0,
        actuation_kind=GripperActuationKind.LINKAGE_SERVO,
        supports_grasp_sim=True,
        actuator_names=("robotiq_2f_85_motor",),
    ),
    GripperSpec(
        "jaw",
        "robotiq_2f_140",
        "robotiq_2f_140_left_finger",
        "robotiq_2f_140_right_finger",
        open_gap_m=ROBOTIQ_2F_140_OPEN_GAP_M,
        closed_gap_m=0.0,
        drive_range_rad=(ROBOTIQ_2F_140_SIM_OPEN_DRIVE, ROBOTIQ_2F_140_SIM_CLOSE_DRIVE),
        sim_supports_zero_speed_pause=True,
        hardware_supports_zero_speed_pause=False,
        supports_speed_force=True,
        has_calibrated_sim_servo=True,
        drive_joint_name="robotiq_2f_140_drive_joint",
        force_percent_min=0.0,
        actuation_kind=GripperActuationKind.LINKAGE_SERVO,
        supports_grasp_sim=True,
        actuator_names=("robotiq_2f_140_motor",),
    ),
)
_VACUUMS = (
    GripperSpec(
        "vacuum",
        "lite6_vacuum_gripper",
        cup_body="uflite_vacuum_gripper_link",
        actuation_kind=GripperActuationKind.PNEUMATIC_SUCTION,
        supports_grasp_sim=False,
    ),
    GripperSpec(
        "vacuum",
        "vacuum_gripper",
        cup_body="xarm_vacuum_gripper_link",
        actuation_kind=GripperActuationKind.PNEUMATIC_SUCTION,
        supports_grasp_sim=False,
    ),
)

GRIPPER_SPECS: Mapping[str, GripperSpec] = MappingProxyType(
    {spec.name: spec for spec in (*_JAWS, *_VACUUMS)}
)


def get_gripper_spec(name: str) -> GripperSpec:
    """Return the registered :class:`GripperSpec` for end effector ``name``."""
    if not isinstance(name, str) or name not in GRIPPER_SPECS:
        expected = ", ".join(sorted(GRIPPER_SPECS))
        raise ValueError(f"unknown gripper {name!r}; expected one of: {expected}")
    return GRIPPER_SPECS[name]


def list_grippers(
    *,
    kind: str | None = None,
    actuation_kind: GripperActuationKind | str | None = None,
) -> tuple[str, ...]:
    """Return sorted registered gripper names, optionally filtered by kind or actuation kind."""
    if kind is not None and kind not in ("jaw", "vacuum"):
        raise ValueError(f"kind must be 'jaw', 'vacuum', or None; got {kind!r}")
    act_filter: GripperActuationKind | None = None
    if actuation_kind is not None:
        try:
            act_filter = GripperActuationKind(actuation_kind)
        except ValueError as exc:
            valid = ", ".join(item.value for item in GripperActuationKind)
            raise ValueError(
                f"actuation_kind must be one of ({valid}) or None; got {actuation_kind!r}"
            ) from exc
    return tuple(
        name
        for name in sorted(GRIPPER_SPECS)
        if (kind is None or GRIPPER_SPECS[name].kind == kind)
        and (act_filter is None or GRIPPER_SPECS[name].actuation_kind is act_filter)
    )


def _body_names(model: mujoco.MjModel) -> set[str]:
    return {model.body(i).name for i in range(model.nbody)}


def identify_gripper(model: mujoco.MjModel) -> GripperSpec | None:
    """Return the mounted gripper, or None for a bare arm."""
    names = _body_names(model)
    for spec in _JAWS:
        if spec.left_body in names and spec.right_body in names:
            return spec
    for spec in _VACUUMS:
        if spec.cup_body in names:
            return spec
    return None


def gap_to_position(spec: GripperSpec, gap_m: float) -> float:
    """Map a commanded gap onto 0 (open) .. 1 (closed)."""
    if spec.kind != "jaw":
        raise NotImplementedError("vacuum gripper has no jaw gap")
    gap = float(gap_m)
    span = spec.open_gap_m - spec.closed_gap_m
    if (
        not np.isfinite(gap)
        or span <= 0.0
        or gap < spec.closed_gap_m
        or gap > spec.open_gap_m
    ):
        raise ValueError(
            f"gap must be within [{spec.closed_gap_m}, {spec.open_gap_m}] m, got {gap_m}"
        )
    return (spec.open_gap_m - gap) / span


def position_to_gap(spec: GripperSpec, position: float) -> float:
    """Inverse of ``gap_to_position`` for the current command."""
    if spec.kind != "jaw":
        raise NotImplementedError("vacuum gripper has no jaw gap")
    pos = float(np.clip(position, 0.0, 1.0))
    return spec.open_gap_m - pos * (spec.open_gap_m - spec.closed_gap_m)


def drive_to_gap(
    spec: GripperSpec,
    drive_qpos: float,
    *,
    open_ctrl: float | None = None,
    close_ctrl: float | None = None,
) -> float:
    """Map a drive joint/actuator coordinate back to the physical jaw gap (m)."""
    if spec.kind != "jaw":
        raise NotImplementedError("vacuum gripper has no jaw gap")
    if spec.name == "gripper_g2":
        return gripper_g2_sim_drive_to_gap_m(float(drive_qpos))
    if spec.name == "bio_gripper_g2":
        return bio_g2_sim_drive_to_gap_m(float(drive_qpos))
    if spec.name in ROBOTIQ_ADAPTERS:
        return get_robotiq_spec(spec.name).sim_drive_to_gap_m(float(drive_qpos))
    lo = spec.drive_range_rad[0] if open_ctrl is None else float(open_ctrl)
    hi = spec.drive_range_rad[1] if close_ctrl is None else float(close_ctrl)
    span = hi - lo
    if abs(span) < 1e-12:
        return spec.open_gap_m
    norm_pos = float(np.clip((float(drive_qpos) - lo) / span, 0.0, 1.0))
    return position_to_gap(spec, norm_pos)


def measured_bio_g2_gap_m(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Actual physical jaw gap (m) of Bio Gripper G2 from both prismatic finger joints."""
    right_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, BIO_G2_RIGHT_JOINT)
    left_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, BIO_G2_LEFT_JOINT)
    if right_jnt < 0 or left_jnt < 0:
        raise ValueError(f"Bio Gripper G2 joints ({BIO_G2_RIGHT_JOINT!r}, {BIO_G2_LEFT_JOINT!r}) not found")
    q_right = float(data.qpos[int(model.jnt_qposadr[right_jnt])])
    q_left = float(data.qpos[int(model.jnt_qposadr[left_jnt])])
    return bio_g2_sim_drive_to_gap_m(q_right, q_left)


def _body_id(model: mujoco.MjModel, name: str) -> int:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id < 0:
        raise ValueError(f"body {name!r} not found")
    return body_id


def _jaw_pad_centers(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pad_inner_y_m: float,
    pad_center_z_m: float,
    left_body: str,
    right_body: str,
) -> tuple[np.ndarray, np.ndarray]:
    """World-frame inner pad centers for a symmetric parallel-pad 4-bar jaw gripper."""
    left_id = _body_id(model, left_body)
    right_id = _body_id(model, right_body)
    l_pos = np.asarray(data.body(left_id).xpos, dtype=float)
    l_mat = np.asarray(data.body(left_id).xmat, dtype=float).reshape(3, 3)
    r_pos = np.asarray(data.body(right_id).xpos, dtype=float)
    r_mat = np.asarray(data.body(right_id).xmat, dtype=float).reshape(3, 3)
    l_local = np.array([0.0, pad_inner_y_m, pad_center_z_m], dtype=float)
    r_local = np.array([0.0, -pad_inner_y_m, pad_center_z_m], dtype=float)
    return l_pos + l_mat @ l_local, r_pos + r_mat @ r_local


def _measured_jaw_pad_gap_mm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pad_inner_y_m: float,
    pad_center_z_m: float,
    left_body: str,
    right_body: str,
) -> float:
    left_center, right_center = _jaw_pad_centers(
        model, data, pad_inner_y_m, pad_center_z_m, left_body, right_body
    )
    left_id = _body_id(model, left_body)
    l_mat = np.asarray(data.body(left_id).xmat, dtype=float).reshape(3, 3)
    normal = l_mat @ np.array([0.0, 1.0, 0.0], dtype=float)
    return float(abs(np.dot(right_center - left_center, normal)) * 1000.0)


def g2_pad_centers(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geometry: G2LinkageGeometry = G2_LINKAGE_GEOMETRY,
    *,
    left_body: str = "left_finger",
    right_body: str = "right_finger",
) -> tuple[np.ndarray, np.ndarray]:
    """World-frame inner pad centers of Gripper G2."""
    return _jaw_pad_centers(
        model, data, geometry.pad_inner_y_m, geometry.pad_center_z_m, left_body, right_body
    )


def measured_g2_pad_gap_mm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geometry: G2LinkageGeometry = G2_LINKAGE_GEOMETRY,
    *,
    left_body: str = "left_finger",
    right_body: str = "right_finger",
) -> float:
    """Actual pad separation (mm) along the Gripper G2 closing normal in world frame."""
    return _measured_jaw_pad_gap_mm(
        model, data, geometry.pad_inner_y_m, geometry.pad_center_z_m, left_body, right_body
    )


def robotiq_pad_centers(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    variant: str = "robotiq_2f_85",
) -> tuple[np.ndarray, np.ndarray]:
    """World-frame inner pad centers of Robotiq 2F-85 or 2F-140."""
    spec = get_robotiq_spec(variant)
    g = spec.linkage
    return _jaw_pad_centers(
        model, data, g.pad_inner_y_m, g.pad_center_z_m, f"{spec.prefix}_left_finger", f"{spec.prefix}_right_finger"
    )


def measured_robotiq_pad_gap_mm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    variant: str = "robotiq_2f_85",
) -> float:
    """Actual pad separation (mm) along the Robotiq closing normal in world frame."""
    spec = get_robotiq_spec(variant)
    g = spec.linkage
    return _measured_jaw_pad_gap_mm(
        model, data, g.pad_inner_y_m, g.pad_center_z_m, f"{spec.prefix}_left_finger", f"{spec.prefix}_right_finger"
    )


def gripper_object_contact_forces_n(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: GripperSpec,
    object_body: str,
) -> tuple[float, float]:
    """Return net contact force magnitudes (N) carried by (left_finger, right_finger) on ``object_body``."""
    if spec.kind != "jaw":
        raise NotImplementedError("vacuum gripper has no finger pads")
    left_id = _body_id(model, spec.left_body)
    right_id = _body_id(model, spec.right_body)
    obj_id = _body_id(model, object_body)

    left_net = np.zeros(3, dtype=float)
    right_net = np.zeros(3, dtype=float)
    wrench = np.zeros(6, dtype=float)

    for i in range(data.ncon):
        c = data.contact[i]
        b1 = int(model.geom_bodyid[c.geom[0]])
        b2 = int(model.geom_bodyid[c.geom[1]])
        if obj_id not in (b1, b2):
            continue
        other = b2 if b1 == obj_id else b1
        if other not in (left_id, right_id):
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        frame = np.asarray(c.frame, dtype=float).reshape(3, 3)
        # wrench[:3] is force from geom1 onto geom2 in contact frame (rows of c.frame are x, y, z axes)
        force_world = frame.T @ wrench[:3]
        applied_to_finger = force_world if other == b2 else -force_world
        if other == left_id:
            left_net += applied_to_finger
        else:
            right_net += applied_to_finger

    return float(np.linalg.norm(left_net)), float(np.linalg.norm(right_net))


def bodies_in_contact(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_a: str,
    body_b: str,
    *,
    max_dist: float = _CONTACT_DIST_M,
    min_normal_force_n: float = 0.0,
) -> bool:
    """True when an active contact pair joins ``body_a`` and ``body_b`` with compressive force."""
    if isinstance(max_dist, bool) or not math.isfinite(max_dist):
        raise ValueError(f"max_dist must be finite, got {max_dist!r}")
    if isinstance(min_normal_force_n, bool) or not math.isfinite(min_normal_force_n) or min_normal_force_n < 0.0:
        raise ValueError(f"min_normal_force_n must be finite and >= 0, got {min_normal_force_n!r}")
    id_a = _body_id(model, body_a)
    id_b = _body_id(model, body_b)
    wrench = np.zeros(6, dtype=float)
    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.dist > max_dist:
            continue
        pair = {int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])}
        if pair != {id_a, id_b}:
            continue
        wrench.fill(0.0)
        mujoco.mj_contactForce(model, data, i, wrench)
        if float(wrench[0]) > float(min_normal_force_n):
            return True
    return False


def bilateral_finger_contact(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: GripperSpec,
    object_body: str,
) -> bool:
    """Both finger bodies touch ``object_body``."""
    if spec.kind != "jaw":
        raise NotImplementedError("vacuum gripper has no finger pads")
    return bodies_in_contact(model, data, spec.left_body, object_body) and bodies_in_contact(
        model, data, spec.right_body, object_body
    )


def require_bilateral_contact(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: GripperSpec,
    object_body: str,
) -> None:
    """Raise GraspError unless both finger pads touch ``object_body``."""
    if not bilateral_finger_contact(model, data, spec, object_body):
        raise GraspError(f"no bilateral finger-pad contact with {object_body}; refusing to lift")
