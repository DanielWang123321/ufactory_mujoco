"""Lightweight simulation gripper protocol and MuJoCo backend adapters.

Unifies the four end-effector actuation families behind a single
:class:`SimGripperProtocol` interface used by :class:`~ufactory_mujoco.sim_robot.SimRobot`:

- :class:`FourBarSimGripper` — Gripper G2, Robotiq 2F-85, and Robotiq 2F-140
  (``GripperActuationKind.LINKAGE_SERVO``)
- :class:`BioG2SimGripper` — Bio Gripper G2 (``GripperActuationKind.LEAD_SCREW_PARALLEL``)
- :class:`DirectActuatorSimGripper` — Lite 6 gripper and uncalibrated direct actuators
  (``GripperActuationKind.PNEUMATIC_BINARY``)
- :class:`VacuumSimGripper` — 0-DOF suction cups (``GripperActuationKind.PNEUMATIC_SUCTION``)
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Protocol, runtime_checkable

import mujoco
import numpy as np

from .bio_g2 import (
    LEFT_JOINT as BIO_G2_LEFT_JOINT,
)
from .bio_g2 import (
    MAX_GAP_MM as BIO_G2_MAX_GAP_MM,
)
from .bio_g2 import (
    MIN_GAP_MM as BIO_G2_MIN_GAP_MM,
)
from .bio_g2 import (
    RIGHT_JOINT as BIO_G2_RIGHT_JOINT,
)
from .bio_g2 import (
    BioG2ControlOutput,
    BioGripperG2Controller,
    MuJoCoBioG2Adapter,
)
from .bio_g2 import (
    q_to_gap as bio_g2_q_to_gap,
)
from .g2 import (
    ControlOutput,
    G2Controller,
    G2Model,
    checked,
    gripper_g2_gap_m_to_sim_drive,
    gripper_g2_sim_drive_to_gap_m,
)
from .grippers import (
    GripperActuationKind,
    GripperSpec,
    drive_to_gap,
    gap_to_position,
    identify_gripper,
    measured_bio_g2_gap_m,
    measured_g2_pad_gap_mm,
    measured_robotiq_pad_gap_mm,
    position_to_gap,
)
from .robotiq import (
    ROBOTIQ_ADAPTERS,
    RobotiqController,
    RobotiqModel,
    get_robotiq_spec,
)

SimGripperOutput = ControlOutput | BioG2ControlOutput

_STANDARD_ARM_JOINT_RE = re.compile(r"^joint[1-9][0-9]*$")
_LITE6_FINGER_JOINT = "finger_joint1"
_KNOWN_GRIPPER_JOINTS: dict[str, str] = {
    "left_driver_joint": "gripper_g2",
    BIO_G2_RIGHT_JOINT: "bio_gripper_g2",
    BIO_G2_LEFT_JOINT: "bio_gripper_g2",
    _LITE6_FINGER_JOINT: "lite6_gripper",
    "robotiq_2f_85_drive_joint": "robotiq_2f_85",
    "robotiq_2f_140_drive_joint": "robotiq_2f_140",
}


def _validate_actuator_index(model: mujoco.MjModel, actuator_id: int) -> int:
    if isinstance(actuator_id, (bool, np.bool_)) or not isinstance(actuator_id, (int, np.integer)):
        raise TypeError(f"actuator_id must be an integer, got {actuator_id!r}")
    aid = int(actuator_id)
    if not (0 <= aid < int(model.nu)):
        raise ValueError(f"actuator_id {aid} out of range [0, {model.nu})")
    return aid


def _validate_gripper_actuator(
    model: mujoco.MjModel,
    spec: GripperSpec,
    actuator_id: int,
    *,
    expected_joint_id: int | None = None,
) -> int:
    """Verify ``actuator_id`` bounds, name, and transmission target before mutating ``model`` or ``data``."""
    aid = _validate_actuator_index(model, actuator_id)
    identified = identify_gripper(model)
    if identified is not None and identified.name != spec.name:
        raise ValueError(
            f"model mounts gripper {identified.name!r}, which conflicts with requested spec {spec.name!r}"
        )
    act_name = model.actuator(aid).name or ""
    if spec.actuator_names and act_name not in spec.actuator_names:
        raise ValueError(
            f"actuator {aid} ({act_name!r}) is not a valid {spec.name} actuator "
            f"(expected one of {spec.actuator_names})"
        )
    trntype = int(model.actuator_trntype[aid])
    if expected_joint_id is not None:
        if trntype != int(mujoco.mjtTrn.mjTRN_JOINT) or int(model.actuator_trnid[aid, 0]) != expected_joint_id:
            expected_name = model.joint(expected_joint_id).name or str(expected_joint_id)
            raise ValueError(
                f"actuator {aid} ({act_name!r}) does not drive {spec.name} joint {expected_name!r}"
            )
        return aid

    if trntype == int(mujoco.mjtTrn.mjTRN_JOINT):
        target_jid = int(model.actuator_trnid[aid, 0])
        target_jname = model.joint(target_jid).name or ""
        if _STANDARD_ARM_JOINT_RE.fullmatch(target_jname) is not None:
            raise ValueError(
                f"actuator {aid} ({act_name!r}) targets arm joint {target_jname!r}, not gripper {spec.name}"
            )
        owner = _KNOWN_GRIPPER_JOINTS.get(target_jname)
        if owner is not None and owner != spec.name:
            raise ValueError(
                f"actuator {aid} ({act_name!r}) targets {owner} joint {target_jname!r}, "
                f"not gripper {spec.name}"
            )
        if spec.drive_joint_name:
            drv_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, spec.drive_joint_name)
            if drv_jid >= 0 and target_jid != drv_jid:
                raise ValueError(
                    f"actuator {aid} ({act_name!r}) targets {target_jname!r} instead of "
                    f"{spec.name} drive joint {spec.drive_joint_name!r}"
                )
        elif spec.name == "lite6_gripper":
            lite_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, _LITE6_FINGER_JOINT)
            if lite_jid >= 0 and target_jid != lite_jid:
                raise ValueError(
                    f"actuator {aid} ({act_name!r}) targets {target_jname!r} instead of "
                    f"{_LITE6_FINGER_JOINT!r}"
                )
        elif spec.name == "bio_gripper_g2":
            bio_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, BIO_G2_RIGHT_JOINT)
            if bio_jid >= 0 and target_jid != bio_jid:
                raise ValueError(
                    f"actuator {aid} ({act_name!r}) targets {target_jname!r} instead of "
                    f"{BIO_G2_RIGHT_JOINT!r}"
                )
    elif trntype != int(mujoco.mjtTrn.mjTRN_TENDON):
        raise ValueError(
            f"actuator {aid} ({act_name!r}) has unsupported transmission type {trntype} for {spec.name}"
        )
    return aid


def resolve_gripper_ctrl_endpoints(
    model: mujoco.MjModel,
    actuator_id: int,
    spec: GripperSpec | None,
) -> tuple[float, float]:
    """Derive ``(open_ctrl, close_ctrl)`` for ``actuator_id`` from ``spec``, keyframes, or ``ctrlrange``."""
    aid = _validate_actuator_index(model, actuator_id)
    if (
        spec is not None
        and spec.kind == "jaw"
        and abs(float(spec.drive_range_rad[1]) - float(spec.drive_range_rad[0])) >= 1e-12
    ):
        return float(spec.drive_range_rad[0]), float(spec.drive_range_rad[1])
    open_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "open")
    close_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "close")
    if open_key >= 0 and close_key >= 0:
        open_val = float(model.key(open_key).ctrl[aid])
        close_val = float(model.key(close_key).ctrl[aid])
        if abs(close_val - open_val) >= 1e-12:
            return open_val, close_val
    lo, hi = model.actuator(aid).ctrlrange
    lo_f, hi_f = float(lo), float(hi)
    close_val = hi_f if abs(hi_f) >= abs(lo_f) else lo_f
    open_val = 0.0 if abs(close_val) >= 1e-12 else lo_f
    return open_val, close_val


@runtime_checkable
class SimGripperProtocol(Protocol):
    """Lightweight runtime protocol for simulated MuJoCo end effectors."""

    @property
    def spec(self) -> GripperSpec:
        """Capability specification of the mounted end effector."""
        ...

    @property
    def has_actuator(self) -> bool:
        """Whether this end effector exposes a controllable MuJoCo actuator."""
        ...

    @property
    def last_output(self) -> SimGripperOutput | None:
        """Most recent servo controller telemetry output, or ``None`` if uncalibrated/0-DOF."""
        ...

    def get_position(self) -> float:
        """Current commanded gripper target in ``[0.0 (open), 1.0 (closed)]``."""
        ...

    def set_position(
        self,
        pos: float,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        """Command a normalized target in ``[0.0 (open), 1.0 (closed)]``."""
        ...

    def get_gap(self, *, measured: bool = False) -> float:
        """Commanded or measured physical finger gap in meters."""
        ...

    def set_gap(
        self,
        gap_m: float,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        """Command a physical finger gap in meters."""
        ...

    def step(self, dt: float) -> SimGripperOutput | None:
        """Advance the gripper controller by one physics step ``dt`` (seconds)."""
        ...

    def wait_duration(self) -> float:
        """Recommended settle duration in seconds for the current command."""
        ...

    def pause_for_collision(self) -> None:
        """Freeze remaining gripper travel on C31 while holding current grasp preload."""
        ...


class _MotionGateMixin:
    """Optional safety-gate callback shared by writable simulation gripper backends."""

    _motion_gate: Callable[[str], None] | None

    def _check_motion_gate(self, action: str) -> None:
        gate = self._motion_gate
        if gate is not None:
            gate(action)


class _CalibratedSpeedForceMixin(_MotionGateMixin):
    """Shared calibrated-jaw properties, position/gap dispatch, and pause/resume memory."""

    _spec: GripperSpec
    _last_active_speed_percent: float

    @property
    def spec(self) -> GripperSpec:
        return self._spec

    @property
    def has_actuator(self) -> bool:
        return True

    def get_gap(self, *, measured: bool = False) -> float:
        raise NotImplementedError

    def set_gap(
        self,
        gap_m: float,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        raise NotImplementedError

    def get_position(self) -> float:
        return gap_to_position(self._spec, self.get_gap())

    def set_position(
        self,
        pos: float,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        self._check_motion_gate("sim_gripper.set_position")
        pos_f = checked(pos, -math.inf, math.inf, "pos")
        pos_clamped = float(np.clip(pos_f, 0.0, 1.0))
        gap_m = position_to_gap(self._spec, pos_clamped)
        self.set_gap(gap_m, speed_percent=speed_percent, force_percent=force_percent)

    def _resolve_speed_force(
        self,
        cur_speed: float,
        cur_force: float,
        speed_percent: float | None,
        force_percent: float | None,
    ) -> tuple[float, float]:
        if speed_percent is None:
            spd = self._last_active_speed_percent if cur_speed <= 0.0 else cur_speed
        else:
            spd = checked(speed_percent, 0.0, 100.0, "speed_percent")
        if force_percent is None:
            frc = cur_force
        else:
            frc = checked(force_percent, self._spec.force_percent_min, 100.0, "force_percent")
        return spd, frc

    def _commit_active_speed(self, spd: float) -> None:
        if spd > 0.0:
            self._last_active_speed_percent = spd


class FourBarSimGripper(_CalibratedSpeedForceMixin):
    """Calibrated 4-bar linkage servo backend (Gripper G2 and Robotiq 2F-85 / 2F-140)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        spec: GripperSpec,
        actuator_id: int,
        driver_qpos_adr: int,
        driver_dof_adr: int,
        *,
        drive_to_gap_fn: Callable[[float], float],
        gap_to_drive_fn: Callable[[float], float],
        measured_gap_mm_fn: Callable[[mujoco.MjModel, mujoco.MjData], float],
        servo_model: G2Model | RobotiqModel,
        controller: G2Controller | RobotiqController,
        motion_gate: Callable[[str], None] | None = None,
    ) -> None:
        self._model = model
        self._data = data
        self._spec = spec
        self._actuator_id = int(actuator_id)
        self._driver_qpos_adr = int(driver_qpos_adr)
        self._driver_dof_adr = int(driver_dof_adr)
        self._drive_to_gap_fn = drive_to_gap_fn
        self._gap_to_drive_fn = gap_to_drive_fn
        self._measured_gap_mm_fn = measured_gap_mm_fn
        self.servo_model = servo_model
        self.controller = controller
        self._motion_gate = motion_gate
        self._last_output: ControlOutput | None = None
        self._last_active_speed_percent: float = 100.0

    @classmethod
    def try_create(
        cls,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        spec: GripperSpec,
        actuator_id: int,
        *,
        motion_gate: Callable[[str], None] | None = None,
    ) -> FourBarSimGripper | None:
        """Create a calibrated 4-bar servo adapter, or ``None`` if the drive joint is absent."""
        if not spec.drive_joint_name:
            return None
        drv_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, spec.drive_joint_name)
        if drv_jnt < 0:
            return None
        aid = _validate_gripper_actuator(model, spec, actuator_id, expected_joint_id=drv_jnt)
        qpos_adr = int(model.jnt_qposadr[drv_jnt])
        dof_adr = int(model.jnt_dofadr[drv_jnt])
        if spec.name == "gripper_g2":
            drive_to_gap_fn: Callable[[float], float] = gripper_g2_sim_drive_to_gap_m
            gap_to_drive_fn: Callable[[float], float] = gripper_g2_gap_m_to_sim_drive
            measured_gap_mm_fn: Callable[[mujoco.MjModel, mujoco.MjData], float] = measured_g2_pad_gap_mm
            init_gap_mm = drive_to_gap_fn(float(data.qpos[qpos_adr])) * 1000.0
            g2_model = G2Model.load()
            servo_model: G2Model | RobotiqModel = g2_model
            controller: G2Controller | RobotiqController = G2Controller(
                g2_model, initial_position_mm=init_gap_mm
            )
        elif spec.name in ROBOTIQ_ADAPTERS:
            variant = spec.name
            rq_spec = get_robotiq_spec(variant)
            drive_to_gap_fn = rq_spec.sim_drive_to_gap_m
            gap_to_drive_fn = rq_spec.gap_m_to_sim_drive

            def measured_gap_mm_fn(m: mujoco.MjModel, d: mujoco.MjData, _v: str = variant) -> float:
                return measured_robotiq_pad_gap_mm(m, d, _v)

            init_gap_mm = drive_to_gap_fn(float(data.qpos[qpos_adr])) * 1000.0
            servo_model = RobotiqModel.load(variant)
            controller = RobotiqController(servo_model, initial_position_mm=init_gap_mm)
        else:
            return None

        # Allow controller integral preload + velocity feedforward bias beyond nominal stroke range.
        model.actuator_ctrllimited[aid] = 0
        controller.command(init_gap_mm, speed_percent=100.0, force_percent=100.0)
        limit = float(controller.torque_limit_nm[0])
        model.actuator_forcerange[aid] = (-limit, limit)
        data.ctrl[aid] = gap_to_drive_fn(init_gap_mm / 1000.0)
        return cls(
            model,
            data,
            spec,
            aid,
            qpos_adr,
            dof_adr,
            drive_to_gap_fn=drive_to_gap_fn,
            gap_to_drive_fn=gap_to_drive_fn,
            measured_gap_mm_fn=measured_gap_mm_fn,
            servo_model=servo_model,
            controller=controller,
            motion_gate=motion_gate,
        )

    @property
    def last_output(self) -> ControlOutput | None:
        return self._last_output

    def get_gap(self, *, measured: bool = False) -> float:
        if measured:
            return self._measured_gap_mm_fn(self._model, self._data) / 1000.0
        return float(self.controller.position_mm[0] / 1000.0)

    def set_gap(
        self,
        gap_m: float,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        self._check_motion_gate("sim_gripper.set_gap")
        gap_f = checked(gap_m, -math.inf, math.inf, "gap_m")
        gap_to_position(self._spec, gap_f)
        spd, frc = self._resolve_speed_force(
            float(self.controller.speed_percent[0]),
            float(self.controller.force_percent[0]),
            speed_percent,
            force_percent,
        )
        self.controller.command(gap_f * 1000.0, speed_percent=spd, force_percent=frc)
        self._commit_active_speed(spd)
        limit = float(self.controller.torque_limit_nm[0])
        self._model.actuator_forcerange[self._actuator_id] = (-limit, limit)
        if spd > 0.0:
            self._data.ctrl[self._actuator_id] = self._gap_to_drive_fn(gap_f)

    def pause_for_collision(self) -> None:
        """Pause remaining jaw travel (speed_percent=0) while preserving contact preload."""
        cur_spd = float(self.controller.speed_percent[0])
        if cur_spd > 0.0:
            self._last_active_speed_percent = cur_spd
        cur_target_mm = float(self.controller.position_mm[0])
        cur_force = float(self.controller.force_percent[0])
        self.controller.command(cur_target_mm, speed_percent=0.0, force_percent=cur_force)
        limit = float(self.controller.torque_limit_nm[0])
        self._model.actuator_forcerange[self._actuator_id] = (-limit, limit)

    def step(self, dt: float) -> ControlOutput:
        q_drv = float(self._data.qpos[self._driver_qpos_adr])
        v_drv = float(self._data.qvel[self._driver_dof_adr])
        measured_mm = self._measured_gap_mm_fn(self._model, self._data)
        output = self.controller.update(q_drv, v_drv, float(dt), measured_gap_mm=measured_mm)
        limit = float(output.torque_limit_nm[0])
        self._model.actuator_forcerange[self._actuator_id] = (-limit, limit)
        vel_bias = (self.controller.kv / self.controller.kp) * float(output.velocity_rad_s[0])
        self._data.ctrl[self._actuator_id] = float(output.position_rad[0]) + vel_bias
        self._last_output = output
        return output

    def wait_duration(self) -> float:
        spd_mm_s = float(self.controller.requested_speed_mm_s[0])
        if spd_mm_s <= 0.0:
            return 0.5
        travel_mm = abs(float(self.controller.position_mm[0] - self.controller.reference_gap_mm[0]))
        return max(0.5, travel_mm / spd_mm_s + 0.12)


class BioG2SimGripper(_CalibratedSpeedForceMixin):
    """Calibrated Bio Gripper G2 lead-screw parallel jaw servo backend."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        spec: GripperSpec,
        actuator_id: int,
        *,
        motion_gate: Callable[[str], None] | None = None,
    ) -> None:
        aid = _validate_gripper_actuator(model, spec, actuator_id)
        self._model = model
        self._data = data
        self._spec = spec
        self._actuator_id = aid
        self._motion_gate = motion_gate
        self.adapter = MuJoCoBioG2Adapter(model, data, self._actuator_id)
        qr, _, ql, _ = self.adapter.state()
        init_gap_mm = float(np.clip(bio_g2_q_to_gap(qr, ql), BIO_G2_MIN_GAP_MM, BIO_G2_MAX_GAP_MM))
        self.controller = BioGripperG2Controller(self.adapter)
        self.controller.reset(init_gap_mm)
        self.controller.command(init_gap_mm, speed_percent=100.0, force_percent=100.0)
        self._last_output: BioG2ControlOutput | None = None
        self._last_active_speed_percent: float = 100.0

    @property
    def last_output(self) -> BioG2ControlOutput | None:
        return self._last_output

    def get_gap(self, *, measured: bool = False) -> float:
        if measured:
            return measured_bio_g2_gap_m(self._model, self._data)
        return float(self.controller.position_mm / 1000.0)

    def set_gap(
        self,
        gap_m: float,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        self._check_motion_gate("sim_gripper.set_gap")
        gap_f = checked(gap_m, -math.inf, math.inf, "gap_m")
        gap_to_position(self._spec, gap_f)
        spd, frc = self._resolve_speed_force(
            float(self.controller.speed_percent),
            float(self.controller.force_percent),
            speed_percent,
            force_percent,
        )
        self.controller.command(gap_f * 1000.0, speed_percent=spd, force_percent=frc)
        self._commit_active_speed(spd)

    def pause_for_collision(self) -> None:
        """Pause remaining Bio Gripper G2 travel (speed_percent=0) while holding grasp preload."""
        cur_spd = float(self.controller.speed_percent)
        if cur_spd > 0.0:
            self._last_active_speed_percent = cur_spd
        self.controller.command(
            float(self.controller.position_mm),
            speed_percent=0.0,
            force_percent=float(self.controller.force_percent),
        )

    def step(self, dt: float) -> BioG2ControlOutput:
        self._last_output = self.controller.apply(float(dt))
        return self._last_output

    def wait_duration(self) -> float:
        if self.controller.paused or self.controller.speed_mm_s <= 0.0:
            return 0.5
        gap_spd_mm_s = 2.0 * float(self.controller.speed_mm_s)
        travel_mm = abs(
            float(self.controller.position_mm - bio_g2_q_to_gap(self.controller.reference_q_m))
        )
        return max(0.5, travel_mm / gap_spd_mm_s + 0.12)


class DirectActuatorSimGripper(_MotionGateMixin):
    """Direct actuator position backend (Lite 6 pneumatic jaw and uncalibrated jaw fallback)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        spec: GripperSpec,
        actuator_id: int,
        *,
        open_ctrl: float,
        close_ctrl: float,
        n_arm_qpos: int = 0,
        motion_gate: Callable[[str], None] | None = None,
    ) -> None:
        aid = _validate_gripper_actuator(model, spec, actuator_id)
        open_f = checked(open_ctrl, -math.inf, math.inf, "open_ctrl")
        close_f = checked(close_ctrl, -math.inf, math.inf, "close_ctrl")
        if abs(close_f - open_f) < 1e-12:
            raise ValueError(
                f"open_ctrl ({open_f}) and close_ctrl ({close_f}) must define a non-zero control span"
            )
        self._model = model
        self._data = data
        self._spec = spec
        self._actuator_id = aid
        self._open_ctrl = open_f
        self._close_ctrl = close_f
        self._n_arm_qpos = int(n_arm_qpos)
        self._motion_gate = motion_gate

    @property
    def spec(self) -> GripperSpec:
        return self._spec

    @property
    def has_actuator(self) -> bool:
        return True

    @property
    def last_output(self) -> None:
        return None

    def get_position(self) -> float:
        ctrl = float(self._data.ctrl[self._actuator_id])
        span = self._close_ctrl - self._open_ctrl
        if abs(span) < 1e-12:
            return 0.0
        return float(np.clip((ctrl - self._open_ctrl) / span, 0.0, 1.0))

    def set_position(
        self,
        pos: float,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        self._check_motion_gate("sim_gripper.set_position")
        pos_f = checked(pos, -math.inf, math.inf, "pos")
        pos_clamped = float(np.clip(pos_f, 0.0, 1.0))
        if speed_percent is not None:
            spd_f = checked(speed_percent, 0.0, 100.0, "speed_percent")
            if spd_f == 0.0 and not self._spec.sim_supports_zero_speed_pause:
                raise ValueError(
                    f"{self._spec.name} simulation backend does not support speed_percent=0 pause semantics"
                )
        if force_percent is not None:
            checked(force_percent, 0.0, 100.0, "force_percent")
        target_ctrl = self._open_ctrl + pos_clamped * (self._close_ctrl - self._open_ctrl)
        self._data.ctrl[self._actuator_id] = target_ctrl

    def get_gap(self, *, measured: bool = False) -> float:
        if not measured:
            return position_to_gap(self._spec, self.get_position())
        if self._spec.name == "bio_gripper_g2":
            return measured_bio_g2_gap_m(self._model, self._data)
        if int(self._model.actuator_trntype[self._actuator_id]) == int(mujoco.mjtTrn.mjTRN_JOINT):
            jnt_id = int(self._model.actuator_trnid[self._actuator_id, 0])
            drive_qpos = float(self._data.qpos[int(self._model.jnt_qposadr[jnt_id])])
        elif self._n_arm_qpos < self._model.nq:
            drive_qpos = float(self._data.qpos[self._n_arm_qpos])
        else:
            drive_qpos = 0.0
        return drive_to_gap(
            self._spec,
            drive_qpos,
            open_ctrl=self._open_ctrl,
            close_ctrl=self._close_ctrl,
        )

    def set_gap(
        self,
        gap_m: float,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        self._check_motion_gate("sim_gripper.set_gap")
        gap_f = checked(gap_m, -math.inf, math.inf, "gap_m")
        norm_pos = gap_to_position(self._spec, gap_f)
        self.set_position(norm_pos, speed_percent=speed_percent, force_percent=force_percent)

    def pause_for_collision(self) -> None:
        """Hold the current direct actuator command unchanged to preserve grip."""
        return None

    def step(self, dt: float) -> None:
        del dt
        return None

    def wait_duration(self) -> float:
        return 0.5


class VacuumSimGripper:
    """0-DOF pneumatic suction end-effector backend."""

    def __init__(self, spec: GripperSpec) -> None:
        self._spec = spec

    @property
    def spec(self) -> GripperSpec:
        return self._spec

    @property
    def has_actuator(self) -> bool:
        return False

    @property
    def last_output(self) -> None:
        return None

    def get_position(self) -> float:
        raise NotImplementedError("This robot has no gripper")

    def set_position(
        self,
        pos: float,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        del pos, speed_percent, force_percent
        raise NotImplementedError("This robot has no gripper")

    def get_gap(self, *, measured: bool = False) -> float:
        del measured
        raise NotImplementedError("vacuum gripper has no jaw gap")

    def set_gap(
        self,
        gap_m: float,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        del gap_m, speed_percent, force_percent
        raise NotImplementedError("vacuum gripper has no jaw gap")

    def step(self, dt: float) -> None:
        del dt
        return None

    def wait_duration(self) -> float:
        return 0.5

    def pause_for_collision(self) -> None:
        return None


def create_sim_gripper(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: GripperSpec | None,
    *,
    actuator_id: int | None = None,
    open_ctrl: float | None = None,
    close_ctrl: float | None = None,
    n_arm_qpos: int = 0,
    motion_gate: Callable[[str], None] | None = None,
) -> SimGripperProtocol | None:
    """Construct the matching :class:`SimGripperProtocol` backend for ``spec``."""
    if spec is None:
        return None
    if spec.kind == "vacuum" or spec.actuation_kind is GripperActuationKind.PNEUMATIC_SUCTION:
        identified = identify_gripper(model)
        if identified is not None and identified.name != spec.name:
            raise ValueError(
                f"model mounts gripper {identified.name!r}, which conflicts with requested spec {spec.name!r}"
            )
        return VacuumSimGripper(spec)
    if actuator_id is None:
        return None
    aid = _validate_gripper_actuator(model, spec, actuator_id)
    if (open_ctrl is None) != (close_ctrl is None):
        raise ValueError("open_ctrl and close_ctrl must both be specified or both omitted")
    if open_ctrl is not None and close_ctrl is not None:
        resolved_open = checked(open_ctrl, -math.inf, math.inf, "open_ctrl")
        resolved_close = checked(close_ctrl, -math.inf, math.inf, "close_ctrl")
        if abs(resolved_close - resolved_open) < 1e-12:
            raise ValueError(
                f"open_ctrl ({resolved_open}) and close_ctrl ({resolved_close}) must define a non-zero control span"
            )
    else:
        resolved_open, resolved_close = resolve_gripper_ctrl_endpoints(model, aid, spec)
    if spec.actuation_kind is GripperActuationKind.LINKAGE_SERVO and spec.has_calibrated_sim_servo:
        four_bar = FourBarSimGripper.try_create(model, data, spec, aid, motion_gate=motion_gate)
        if four_bar is not None:
            return four_bar
    if spec.actuation_kind is GripperActuationKind.LEAD_SCREW_PARALLEL and spec.has_calibrated_sim_servo:
        return BioG2SimGripper(model, data, spec, aid, motion_gate=motion_gate)
    return DirectActuatorSimGripper(
        model,
        data,
        spec,
        aid,
        open_ctrl=resolved_open,
        close_ctrl=resolved_close,
        n_arm_qpos=n_arm_qpos,
        motion_gate=motion_gate,
    )


__all__ = [
    "BioG2SimGripper",
    "DirectActuatorSimGripper",
    "FourBarSimGripper",
    "SimGripperOutput",
    "SimGripperProtocol",
    "VacuumSimGripper",
    "create_sim_gripper",
    "resolve_gripper_ctrl_endpoints",
]
