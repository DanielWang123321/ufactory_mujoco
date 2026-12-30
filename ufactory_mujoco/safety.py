"""Fail-closed hardware safety gate, single-cycle enforcement, and SDK-sim validation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import InitVar, dataclass, field
from typing import Any

import mujoco
import numpy as np

from ._rotations import quat_angle, rotation_angle
from ._sdk import (
    REPORT_STATE_STOPPING,
    parse_tcp_load,
    read_controller_state,
    read_err_warn_code as _sdk_read_err_warn_code,
    require_controller_state,
    strict_bool_flag,
    strict_int as _strict_int,
)
from .calibration import (
    CalibrationError,
    KinematicsCalibration,
    apply_calibration_to_model,
    get_robot_sn,
    load_kinematics_calibration,
    normalize_robot_key,
    read_tcp_offset,
    read_tcp_offset_settled,
    rpy_to_matrix,
)
from .kinematics import fk_pose
from .planning import CollisionChecker
from .robots import ARMS, CONTROLLER_DEVICE_TYPES, FT_SENSOR_LIFT, STAND_FLANGE_LIFT, TOOL_TCP_OFFSET_MM_DEG

_ISSUER = object()
_APPROVAL_CONSUME_LOCK = threading.Lock()

# Controller reported states (xArm API)
REPORT_STATE_IN_MOTION = 1
REPORT_STATE_SLEEPING = 2  # stationary ready state after set_state(0)
REPORT_STATE_PAUSED = 3
REPORT_STATE_DECEL_STOP = 5  # smooth deceleration / mode-or-parameter-reset stop
REPORT_READY_STATES = (REPORT_STATE_IN_MOTION, REPORT_STATE_SLEEPING)
# Post-set_state(0) settle time: covers firmware transition and port-30002 report refresh.
READY_SETTLE_S = 0.5
# sdk-sim starts only on a still arm: target angles of an idle controller are constant.
STILLNESS_WINDOW_S = 0.5
STILLNESS_TOL_RAD = 1e-4


class SafetyGateError(RuntimeError):
    """Raised when a hardware safety gate condition fails (fail-closed)."""


class ControllerStoppedError(SafetyGateError):
    """Raised when the controller is confirmed in STOP state (4)."""


@dataclass(frozen=True, kw_only=True)
class MotionApproval:
    """Unforgeable, single-use token authorizing real-robot motion."""

    robot: str
    serial_number: str
    calibration_sha256: str
    config_sha256: str
    program_sha256: str
    cycles: int
    issued_at_unix_s: float
    scope: str = "task"
    sdk_verified: bool = False
    _bound_arm: Any = field(default=None, repr=False, compare=False)
    _bound_connection_ref: Any = field(default=None, repr=False, compare=False)
    _shadow_stream_sha256: str = field(default="", repr=False, compare=False)
    _step_dt_s: float | None = field(default=None, repr=False, compare=False)
    _consumed: bool = field(default=False, init=False, repr=False, compare=False)
    _issuer: InitVar[object] = None

    def __post_init__(self, _issuer: object) -> None:
        if _issuer is not _ISSUER:
            raise SafetyGateError("MotionApproval can only be issued by authorize_real_motion()")
        object.__setattr__(self, "cycles", int(self.cycles))
        object.__setattr__(self, "issued_at_unix_s", float(self.issued_at_unix_s))
        object.__setattr__(self, "scope", str(self.scope))
        object.__setattr__(self, "sdk_verified", bool(self.sdk_verified))
        object.__setattr__(self, "_shadow_stream_sha256", str(self._shadow_stream_sha256))
        if self._step_dt_s is not None:
            dt_val = float(self._step_dt_s)
            object.__setattr__(self, "_step_dt_s", dt_val if (math.isfinite(dt_val) and dt_val > 0.0) else None)


def _make_connection_ref(bound_connection: Any) -> Any:
    if bound_connection is None:
        return None
    try:
        return weakref.ref(bound_connection)
    except TypeError:
        return bound_connection


def is_motion_approval_consumed(approval: MotionApproval) -> bool:
    """Return True once ``approval`` has been consumed to unlock a connection."""
    return bool(getattr(approval, "_consumed", False))


def consume_motion_approval(approval: MotionApproval) -> None:
    """Atomically mark ``approval`` as spent so it cannot unlock any connection again."""
    if not isinstance(approval, MotionApproval):
        raise SafetyGateError("consume_motion_approval requires a valid MotionApproval token")
    with _APPROVAL_CONSUME_LOCK:
        if getattr(approval, "_consumed", False):
            raise SafetyGateError(
                "MotionApproval token has already been used; re-authorize before unlocking motion again"
            )
        object.__setattr__(approval, "_consumed", True)


def verify_motion_approval_binding(
    approval: MotionApproval,
    *,
    arm: Any,
    connection: Any = None,
    config_sha256: str | None = None,
    program_sha256: str | None = None,
    require_digests: bool = False,
) -> None:
    """Verify connection binding, config/program digests, and single-use availability."""
    if is_motion_approval_consumed(approval):
        raise SafetyGateError(
            "MotionApproval token has already been used; re-authorize before unlocking motion again"
        )
    bound_arm = getattr(approval, "_bound_arm", None)
    if bound_arm is not None and bound_arm is not arm:
        raise SafetyGateError(
            "MotionApproval is bound to a different controller connection; "
            "re-authorize on this connection's controller"
        )
    bound_ref = getattr(approval, "_bound_connection_ref", None)
    if bound_ref is not None:
        bound_conn = bound_ref() if isinstance(bound_ref, weakref.ReferenceType) else bound_ref
        if connection is None or bound_conn is None or bound_conn is not connection:
            raise SafetyGateError(
                "MotionApproval is bound to a different robot connection; re-authorize on this connection"
            )
    if require_digests or config_sha256 is not None:
        if not isinstance(config_sha256, str) or not config_sha256.strip():
            raise SafetyGateError(
                "unlock_motion requires non-empty config_sha256 matching MotionApproval"
            )
        if config_sha256 != approval.config_sha256:
            raise SafetyGateError(
                "approval config_sha256 does not match the configuration being unlocked"
            )
    if require_digests or program_sha256 is not None:
        if not isinstance(program_sha256, str) or not program_sha256.strip():
            raise SafetyGateError(
                "unlock_motion requires non-empty program_sha256 matching MotionApproval"
            )
        if program_sha256 != approval.program_sha256:
            raise SafetyGateError(
                "approval program_sha256 does not match the program being unlocked"
            )


@dataclass(frozen=True, kw_only=True)
class ControllerSimApproval:
    """Unforgeable token authorizing controller internal simulation (physical joints stationary)."""

    robot: str
    serial_number: str | None
    issued_at_unix_s: float
    _bound_arm: Any = field(default=None, repr=False, compare=False)
    _issuer: InitVar[object] = None

    def __post_init__(self, _issuer: object) -> None:
        if _issuer is not _ISSUER:
            raise SafetyGateError("ControllerSimApproval can only be issued by authorize_controller_sim()")
        object.__setattr__(self, "issued_at_unix_s", float(self.issued_at_unix_s))


@dataclass(frozen=True)
class SdkSimEvidence:
    """Validation evidence from controller internal simulation (sdk-sim)."""

    passed: bool
    robot: str
    serial_number: str
    calibration_sha256: str
    config_sha256: str
    program_sha256: str
    shadow_stream_sha256: str
    firmware_stream_sha256: str
    samples: int
    max_joint_error_rad: float
    max_ee_error_m: float
    min_distance_m: float
    physical_joint_drift_rad: float
    created_at_unix_s: float
    failures: tuple[str, ...] = ()
    max_ee_rotation_error_rad: float = math.inf
    self_motion_allowed: bool = False
    joint_limit_margin_rad: float = 0.0
    step_dt_s: float | None = None

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready copy of the evidence; a non-finite value is ``None``.

        ``min_distance_m`` is ``None`` when no geometry pair came within the checker's query margin.
        """

        def finite(value: float) -> float | None:
            return float(value) if math.isfinite(value) else None

        return {
            "passed": self.passed,
            "robot": self.robot,
            "serial_number": self.serial_number,
            "calibration_sha256": self.calibration_sha256,
            "config_sha256": self.config_sha256,
            "program_sha256": self.program_sha256,
            "shadow_stream_sha256": self.shadow_stream_sha256,
            "firmware_stream_sha256": self.firmware_stream_sha256,
            "samples": self.samples,
            "max_joint_error_rad": finite(self.max_joint_error_rad),
            "max_ee_error_m": finite(self.max_ee_error_m),
            "max_ee_rotation_error_rad": finite(self.max_ee_rotation_error_rad),
            "self_motion_allowed": self.self_motion_allowed,
            "joint_limit_margin_rad": self.joint_limit_margin_rad,
            "min_distance_m": finite(self.min_distance_m),
            "physical_joint_drift_rad": finite(self.physical_joint_drift_rad),
            "created_at_unix_s": self.created_at_unix_s,
            "failures": list(self.failures),
        }


def resolve_xarm_ip(ip: str | None) -> str | None:
    """Controller address from ``ip`` or ``$XARM_IP``, stripped; ``None`` when neither is set."""
    return (ip or os.environ.get("XARM_IP") or "").strip() or None


def stream_sha256(stream: np.ndarray) -> str:
    """Compute deterministic SHA-256 of a float64 trajectory array."""
    values = np.asarray(stream, dtype="<f8")
    digest = hashlib.sha256()
    digest.update(json.dumps(list(values.shape)).encode("utf-8"))
    digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def hardware_program_sha256(
    dt: float,
    preposition: np.ndarray,
    stream: np.ndarray,
    actions: Sequence[tuple[int, str]],
) -> str:
    """SHA-256 binding deploy waypoints, joint stream, stream dt, and gripper actions."""
    program_data = {
        "dt": float(dt),
        "preposition": stream_sha256(preposition),
        "stream": stream_sha256(stream),
        "actions": [[int(index), str(action)] for index, action in actions],
    }
    encoded = json.dumps(program_data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def enforce_single_cycle(cycles: int, mode: str) -> None:
    """Reject multi-cycle requests in sdk-sim or real modes."""
    if type(cycles) is not int or cycles != 1:
        raise SafetyGateError(
            f"mode={mode!r} enforces a single-cycle cap (cycles must be 1, got {cycles})"
        )


def parse_get_state_response(res: Any, *, label: str = "get_state()") -> tuple[int, int]:
    """Strictly parse ``get_state()`` as ``(int_code, int_state)`` without truncating floats or strings."""
    if not isinstance(res, tuple) or len(res) != 2:
        raise SafetyGateError(f"{label} returned invalid response {res!r}")
    code = _strict_int(res[0])
    state = _strict_int(res[1])
    if code is None or state is None:
        raise SafetyGateError(f"{label} returned invalid response {res!r}")
    return code, state


def read_simulation_robot_flag(arm: Any) -> bool | None:
    """Read ``arm.is_simulation_robot`` strictly (``bool`` or ``0``/``1`` int); ``None`` when unreadable."""
    return strict_bool_flag(getattr(arm, "is_simulation_robot", None))


def _is_controller_in_simulation_mode(arm: Any) -> bool:
    """Return True only when ``arm.is_simulation_robot`` is explicitly readable and True."""
    return read_simulation_robot_flag(arm) is True


def assert_controller_in_simulation_mode(arm: Any, *, action: str = "simulation motion") -> None:
    """Refuse simulation-authorized actions when the controller is not confirmed in simulation mode."""
    if read_simulation_robot_flag(arm) is not True:
        raw = getattr(arm, "is_simulation_robot", None)
        raise SafetyGateError(
            f"{action} refused: controller is not in confirmed simulation mode (is_simulation_robot={raw!r})"
        )


def read_err_warn_code(arm: Any, *, label: str = "get_err_warn_code()") -> tuple[int, int]:
    """Read ``(error_code, warn_code)`` fail-closed from the SDK getter or integer attributes."""
    return _sdk_read_err_warn_code(arm, label=label, error_cls=SafetyGateError)


def assert_controller_healthy(arm: Any, *, reject_stop: bool = False) -> None:
    """Check controller connection and error/warning codes without auto-clearing faults."""
    if not bool(getattr(arm, "connected", False)):
        raise SafetyGateError("controller is not connected")
    err_code, warn_code = read_err_warn_code(arm)
    if err_code != 0:
        raise SafetyGateError(
            f"controller has active error_code={err_code}; inspect and recover manually in xArm Studio"
        )
    if warn_code != 0:
        raise SafetyGateError(
            f"controller has active warn_code={warn_code}; inspect and recover manually in xArm Studio"
        )
    if reject_stop:
        state = require_controller_state(
            arm, label="get_state()", error_cls=SafetyGateError, suffix="; refusing to continue"
        )
        if state == REPORT_STATE_STOPPING:
            raise ControllerStoppedError(
                "controller is in STOP state (4); refusing to resume motion automatically"
            )


def _reported_positive_int(value: Any) -> int | None:
    """A positive integer reported by the SDK, else ``None`` (bools and placeholders do not count)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        return None
    return int(value) if int(value) > 0 else None


def robot_name_for_controller(axis: int | None, device_type: int | None) -> str | None:
    """Arm key of a controller reporting ``(axis, device_type)``, or ``None`` when it matches no arm."""
    matches = [key for key, dtype in CONTROLLER_DEVICE_TYPES.items()
               if dtype == device_type and ARMS[key].dof == axis]
    return matches[0] if len(matches) == 1 else None


def verify_controller_robot(arm: Any, robot: str) -> str:
    """Refuse a controller whose axis count or model (``device_type``) differs from ``robot``.

    Returns the arm key the controller reports. Any controller outside the five models mapped
    in ``CONTROLLER_DEVICE_TYPES`` (or with an unreadable ``axis``/``device_type``) is refused
    with ``SafetyGateError`` before any write.
    """
    robot_key = normalize_robot_key(robot)
    expected_dof = ARMS[robot_key].dof
    axis = _reported_positive_int(getattr(arm, "axis", None))
    if axis is not None and axis != expected_dof:
        raise SafetyGateError(f"connected robot DOF ({axis}) does not match {robot_key} ({expected_dof})")
    device_type = _reported_positive_int(getattr(arm, "device_type", None))
    reported = robot_name_for_controller(axis, device_type)
    if reported is None:
        raise SafetyGateError(
            f"controller model is unknown or unreadable (axis={axis}, device_type={device_type}); "
            f"refusing to treat it as {robot_key}"
        )
    if reported != robot_key:
        raise SafetyGateError(
            f"controller reports {reported} (axis={axis}, device_type={device_type}) "
            f"but {robot_key} was selected; refusing to continue"
        )
    return reported


def verify_controller_identity(arm: Any, robot: str) -> str:
    """Verify controller health, device type, and return its serial number."""
    robot_key = normalize_robot_key(robot)
    assert_controller_healthy(arm)
    try:
        sn = get_robot_sn(arm)
    except CalibrationError as exc:
        raise SafetyGateError(str(exc)) from exc
    verify_controller_robot(arm, robot_key)
    return sn


def verify_hardware_identity_and_calibration(
    arm: Any,
    *,
    robot: str,
    calibration_path: str | Any,
) -> tuple[str, KinematicsCalibration]:
    """Verify controller health, DOF, serial number, and matching calibration file."""
    robot_key = normalize_robot_key(robot)
    if not calibration_path:
        raise SafetyGateError(
            "missing --calibration YAML; hardware connection requires a robot-bound calibration file"
        )
    sn = verify_controller_identity(arm, robot_key)

    try:
        if isinstance(calibration_path, KinematicsCalibration):
            calibration = calibration_path
            if calibration.robot_key != robot_key:
                raise CalibrationError(
                    f"calibration robot_key {calibration.robot_key!r} != {robot_key!r}"
                )
            if calibration.serial_number != sn:
                raise CalibrationError(
                    f"calibration serial_number {calibration.serial_number!r} != {sn!r}"
                )
        else:
            calibration = load_kinematics_calibration(
                calibration_path, robot=robot_key, serial_number=sn
            )
    except CalibrationError as exc:
        raise SafetyGateError(f"calibration check failed: {exc}") from exc

    return sn, calibration


TCP_CHECK_POS_TOL_MM = 10.0
TCP_CHECK_ROT_TOL_DEG = 2.0
TCP_LOAD_WARN_MASS_KG = 0.1
TCP_LOAD_WARN_COM_MM = 20.0


def expected_tool_tcp_offset(tool: str | None, *, ft_sensor: bool = False, camera: bool = False) -> np.ndarray:
    """Studio TCP offset ``[x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg]`` of a flange tool stack.

    ``tool=None`` is the bare flange. The AI1500 F/T sensor and the camera stand lift the stack along
    flange +Z by ``FT_SENSOR_LIFT`` and ``STAND_FLANGE_LIFT``.
    """
    if tool is not None and tool not in TOOL_TCP_OFFSET_MM_DEG:
        raise ValueError(f"no reference TCP offset for tool {tool!r}")
    offset = np.array(TOOL_TCP_OFFSET_MM_DEG[tool] if tool is not None else (0.0,) * 6, dtype=np.float64)
    offset[2] += 1000.0 * ((FT_SENSOR_LIFT if ft_sensor else 0.0) + (STAND_FLANGE_LIFT if camera else 0.0))
    return offset


def tcp_offset_difference(controller_mm_rad: Any, expected_mm_deg: Any) -> tuple[float, float]:
    """Position (mm) and geodesic rotation (deg) between a controller ``[mm, rad]`` and a reference ``[mm, deg]``."""
    ctrl = np.asarray(controller_mm_rad, dtype=np.float64).reshape(6)
    ref = np.asarray(expected_mm_deg, dtype=np.float64).reshape(6)
    pos_mm = float(np.linalg.norm(ctrl[:3] - ref[:3]))
    rot_deg = math.degrees(rotation_angle(rpy_to_matrix(*ctrl[3:]), rpy_to_matrix(*np.radians(ref[3:]))))
    return pos_mm, rot_deg


def tool_load_in_flange(model: mujoco.MjModel, data: mujoco.MjData, flange_body: str) -> tuple[float, np.ndarray]:
    """Mass (kg) and CoM (mm, flange frame) of everything mounted below ``flange_body``."""
    mujoco.mj_forward(model, data)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, flange_body)
    if bid < 0:
        raise ValueError(f"model has no body {flange_body!r}")
    tool_mass = float(model.body_subtreemass[bid] - model.body_mass[bid])
    if tool_mass <= 1e-9:
        return 0.0, np.zeros(3)
    subtree_moment = data.subtree_com[bid] * model.body_subtreemass[bid]
    com_world = (subtree_moment - data.xipos[bid] * model.body_mass[bid]) / tool_mass
    rot = data.xmat[bid].reshape(3, 3)
    return tool_mass, 1000.0 * (rot.T @ (com_world - data.xpos[bid]))


def tool_stack_for_gripper_key(gripper: str | None) -> tuple[str | None, bool]:
    """``(tool, ft_sensor)`` of a model gripper key such as ``ft_sensor_and_gripper``."""
    stacks = {
        "ft_sensor": (None, True),
        "ft_sensor_and_gripper": ("gripper_g2", True),
        "ft_sensor_and_vacuum_gripper": ("vacuum_gripper", True),
    }
    return stacks.get(gripper, (gripper, False)) if gripper is not None else (None, False)


def check_controller_tcp_offset(
    arm: Any,
    *,
    tool: str | None,
    mode: str,
    ft_sensor: bool = False,
    camera: bool = False,
    expected_load: tuple[float, Any] | None = None,
    enforce: bool = True,
    pos_tol_mm: float = TCP_CHECK_POS_TOL_MM,
    rot_tol_deg: float = TCP_CHECK_ROT_TOL_DEG,
    settle_timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Compare the controller TCP offset with the selected tool stack before any motion.

    A mismatch beyond ``pos_tol_mm`` / ``rot_tol_deg`` means the mounted tool or its Studio TCP
    does not match ``tool``: it refuses ``mode="real"`` when ``enforce`` and only warns otherwise.
    ``expected_load`` ``(mass_kg, com_mm)`` adds a warn-only ``tcp_load`` comparison.
    """
    expected = expected_tool_tcp_offset(tool, ft_sensor=ft_sensor, camera=camera)
    controller = read_tcp_offset_settled(arm, timeout_s=settle_timeout_s)
    pos_mm, rot_deg = tcp_offset_difference(controller, expected)
    passed = pos_mm <= pos_tol_mm and rot_deg <= rot_tol_deg
    result: dict[str, Any] = {
        "tool": tool,
        "ft_sensor": bool(ft_sensor),
        "camera": bool(camera),
        "expected_tcp_offset_mm_deg": expected.tolist(),
        "controller_tcp_offset_mm_rad": controller.tolist(),
        "position_difference_mm": pos_mm,
        "rotation_difference_deg": rot_deg,
        "pos_tol_mm": float(pos_tol_mm),
        "rot_tol_deg": float(rot_tol_deg),
        "passed": passed,
    }
    label = tool or "bare flange"
    if not passed:
        detail = (
            f"controller tcp_offset {np.round(controller, 4).tolist()} [mm, rad] differs from the {label} "
            f"reference {expected.tolist()} [mm, deg] by {pos_mm:.1f} mm / {rot_deg:.2f} deg "
            f"(limits {pos_tol_mm:g} mm / {rot_tol_deg:g} deg)"
        )
        if mode == "real" and enforce:
            raise SafetyGateError(
                f"real motion refused: {detail}; check that the mounted end effector and the UFACTORY Studio "
                "TCP offset match --gripper"
            )
        print(f"[WARN] {detail}", file=sys.stderr)
    if expected_load is not None:
        raw_load = getattr(arm, "tcp_load", None)
        parsed_load = parse_tcp_load(raw_load)
        ctrl_mass: float | None = None if parsed_load is None else parsed_load[0]
        ctrl_com_list: list[float] | None = None if parsed_load is None else parsed_load[1]
        load_ok = False
        exp_mass, exp_com = float(expected_load[0]), np.asarray(expected_load[1], dtype=np.float64).reshape(3)
        if ctrl_mass is not None and ctrl_com_list is not None:
            mass_diff = abs(ctrl_mass - exp_mass)
            com_diff = float(np.linalg.norm(np.asarray(ctrl_com_list) - exp_com))
            load_ok = bool(mass_diff <= TCP_LOAD_WARN_MASS_KG and com_diff <= TCP_LOAD_WARN_COM_MM)
        result.update(
            expected_tcp_load_kg=exp_mass,
            expected_tcp_load_com_mm=exp_com.tolist(),
            controller_tcp_load_kg=ctrl_mass,
            controller_tcp_load_com_mm=ctrl_com_list,
            tcp_load_matches=load_ok,
        )
        if not load_ok:
            if ctrl_mass is not None and ctrl_com_list is not None:
                print(
                    f"[WARN] controller tcp_load {ctrl_mass:.3f} kg @ {np.round(ctrl_com_list, 1).tolist()} mm "
                    f"differs from the {label} model {exp_mass:.3f} kg @ {np.round(exp_com, 1).tolist()} mm",
                    file=sys.stderr,
                )
            else:
                print(
                    f"[WARN] controller tcp_load {raw_load!r} is unreadable or non-finite; expected "
                    f"{exp_mass:.3f} kg @ {np.round(exp_com, 1).tolist()} mm",
                    file=sys.stderr,
                )
    return result


_SN_PREFIX_TO_ROBOT = {
    "XF": "xarm5",
    "XI": "xarm6",
    "XS": "xarm7",
    "LI": "lite6",
    "FX": "uf850",
}


def are_motors_enabled(arm: Any, *, dof: int | None = None) -> bool:
    """Return True when all ``dof`` joint motors are enabled and their brakes are released."""
    count = dof if dof is not None else _reported_positive_int(getattr(arm, "axis", None))
    if count is None or count <= 0:
        return False
    enable = getattr(arm, "motor_enable_states", None)
    brake = getattr(arm, "motor_brake_states", None)
    if not isinstance(enable, (list, tuple)) or not isinstance(brake, (list, tuple)):
        return False
    if len(enable) < count or len(brake) < count:
        return False
    return all(
        not isinstance(e, bool)
        and not isinstance(b, bool)
        and isinstance(e, (int, np.integer))
        and isinstance(b, (int, np.integer))
        and int(e) == 1
        and int(b) == 1
        for e, b in zip(enable[:count], brake[:count], strict=True)
    )


def confirm_controller_stopped(
    arm: Any,
    *,
    timeout_s: float = 1.0,
    poll_s: float = 0.05,
    label: str = "set_state(4)",
) -> tuple[bool, list[str]]:
    """Send ``set_state(4)`` and confirm via readback that the controller entered STOP state (4).

    Returns ``(confirmed, errors)``. Callers must NOT leave simulation mode or disable
    self-collision detection when ``confirmed`` is False.
    """
    errors: list[str] = []
    try:
        stop_ret = arm.set_state(REPORT_STATE_STOPPING)
    except Exception as exc:
        errors.append(f"{label} raised {exc}")
        return False, errors
    stop_code = _strict_int(stop_ret)
    if stop_code is None or stop_code != 0:
        errors.append(f"{label} returned {stop_ret!r}")
        return False, errors

    deadline = time.monotonic() + max(0.0, float(timeout_s))
    poll = max(0.001, float(poll_s))
    last_desc = "unreadable"
    while True:
        st_val, reason = read_controller_state(arm, label=f"{label} readback get_state()")
        if st_val == REPORT_STATE_STOPPING:
            return True, []
        last_desc = reason if reason is not None else f"state={st_val}"
        if time.monotonic() >= deadline:
            break
        time.sleep(poll)

    errors.append(f"{label} STOP state (4) not confirmed ({last_desc})")
    return False, errors


@dataclass(frozen=True)
class SimExitResult:
    """Outcome of fail-closed controller simulation-mode exit."""

    stop_confirmed: bool
    sim_left: bool
    errors: tuple[str, ...] = ()
    read_exc: Exception | None = None


def exit_controller_simulation(
    arm: Any,
    *,
    stop_timeout_s: float = 1.0,
    simulation_timeout_s: float = 2.0,
    poll_s: float = 0.05,
    stop_label: str = "set_state(4)",
    unrestored_stop_message: str = (
        "unrestored simulation_robot (left enabled because STOP state (4) was not confirmed)"
    ),
    on_stop_confirmed: Callable[[], None] | None = None,
    wait_false_fn: Callable[[float], None] | None = None,
) -> SimExitResult:
    """Confirm STOP state (4), disable controller simulation mode, and verify False readback.

    Fail-closed: never calls ``set_simulation_robot(False)`` when STOP state (4) is not confirmed.
    """
    stop_ok, stop_errors = confirm_controller_stopped(
        arm, timeout_s=stop_timeout_s, poll_s=poll_s, label=stop_label
    )
    if not stop_ok:
        return SimExitResult(
            stop_confirmed=False,
            sim_left=False,
            errors=(*stop_errors, unrestored_stop_message),
        )
    if on_stop_confirmed is not None:
        on_stop_confirmed()

    errors: list[str] = []
    read_exc: Exception | None = None
    try:
        raw_code = arm.set_simulation_robot(False)
        disable_code = _strict_int(raw_code)
        if disable_code is None or disable_code != 0:
            errors.append(f"set_simulation_robot(False) returned {raw_code!r}")
    except Exception as exc:
        errors.append(f"set_simulation_robot(False) raised {exc}")

    if wait_false_fn is not None:
        if not errors:
            try:
                wait_false_fn(simulation_timeout_s)
            except Exception as exc:
                errors.append(f"leaving simulation mode failed: {exc}")
        try:
            sim_after = read_simulation_robot_flag(arm)
        except Exception as exc:
            sim_after = None
            read_exc = exc
        return SimExitResult(
            stop_confirmed=True,
            sim_left=(sim_after is False),
            errors=tuple(errors),
            read_exc=read_exc,
        )

    deadline = time.monotonic() + max(0.0, float(simulation_timeout_s))
    poll = max(0.001, float(poll_s))
    sim_after = None
    while time.monotonic() < deadline:
        try:
            sim_after = read_simulation_robot_flag(arm)
            read_exc = None
        except Exception as exc:
            sim_after = None
            read_exc = exc
        if sim_after is False:
            break
        time.sleep(poll)
    try:
        sim_after = read_simulation_robot_flag(arm)
        read_exc = None
    except Exception as exc:
        sim_after = None
        read_exc = exc
    if read_exc is not None:
        errors.append(
            f"reading simulation flag after cleanup raised {type(read_exc).__name__}: {read_exc}"
        )
    elif sim_after is not False:
        try:
            raw_sim_after = getattr(arm, "is_simulation_robot", None)
        except Exception as exc:
            raw_sim_after = f"<error: {type(exc).__name__}: {exc}>"
        errors.append(
            "controller simulation mode not confirmed False "
            f"(is_simulation_robot={raw_sim_after!r})"
        )
    return SimExitResult(
        stop_confirmed=True,
        sim_left=(sim_after is False),
        errors=tuple(errors),
        read_exc=read_exc,
    )


def verify_ready_state(
    arm: Any,
    *,
    label: str = "set_state(0)",
    settle_s: float | None = None,
    allowed_states: Sequence[int] = (REPORT_STATE_SLEEPING,),
) -> int:
    """Wait ``settle_s`` (default 0.5 s) and verify ``get_state()`` enters ``allowed_states`` (default ``(2,)``)."""
    allowed = tuple(int(s) for s in allowed_states)
    if not allowed:
        raise ValueError("allowed_states must be non-empty")
    wait_s = READY_SETTLE_S if settle_s is None else float(settle_s)
    try:
        if wait_s > 0.0:
            time.sleep(wait_s)
        assert_controller_healthy(arm)
        state = require_controller_state(
            arm,
            label=f"get_state() after {label}",
            error_cls=SafetyGateError,
            allow_attr_fallback=False,
            suffix="; controller stopped",
        )
        if state not in allowed:
            expected_desc = str(allowed[0]) if len(allowed) == 1 else repr(allowed)
            raise SafetyGateError(
                f"controller did not enter ready state {expected_desc} after {label} "
                f"(state={state}); controller stopped"
            )
        return state
    except BaseException:
        try:
            arm.set_state(REPORT_STATE_STOPPING)
        except Exception:
            pass
        raise


def prepare_arm_for_motion(
    arm: Any,
    *,
    mode: int = 0,
    dof: int | None = None,
    settle_s: float | None = None,
    label: str | None = None,
    allow_initial_stop: bool = True,
    require_simulation: bool = False,
) -> int:
    """Prepare a fault-free controller without clearing faults or rejecting initial stop states.

    1. Confirm connection and ``error_code == 0`` / ``warn_code == 0`` (never calls ``clean_error``).
    2. When ``allow_initial_stop=False``, refuse if the controller is in STOP state (4).
    3. When ``require_simulation=True``, verify simulation mode before and after enabling.
    4. Call ``motion_enable(enable=True)`` only if motors/brakes are not already all enabled.
    5. Execute ``set_mode(mode)`` and ``set_state(0)``.
    6. Wait ``settle_s`` (default 0.5 s) and confirm ``get_state() == (0, 2)``.
    """
    ready_label = label or f"set_mode({mode})/set_state(0)"
    assert_controller_healthy(arm, reject_stop=False)
    if require_simulation:
        assert_controller_in_simulation_mode(arm, action=ready_label)

    def _read_prepare_state(step_label: str) -> int | None:
        state_getter = getattr(arm, "get_state", None)
        if callable(state_getter):
            return require_controller_state(
                arm,
                label=f"get_state() during {step_label}",
                error_cls=SafetyGateError,
                allow_attr_fallback=False,
                suffix="; refusing to continue",
            )
        return _strict_int(getattr(arm, "state", None))

    operations: list[tuple[str, Any]] = []
    if not are_motors_enabled(arm, dof=dof):
        operations.append(("motion_enable", lambda: arm.motion_enable(enable=True)))
    operations.extend(
        (
            (f"set_mode({mode})", lambda: arm.set_mode(mode)),
            ("set_state(0)", lambda: arm.set_state(0)),
        )
    )
    initial_state = _read_prepare_state(ready_label)
    if not allow_initial_stop:
        if initial_state is None:
            raise SafetyGateError("controller state is unreadable; refusing to continue")
        if initial_state == REPORT_STATE_STOPPING:
            raise ControllerStoppedError(
                "controller is in STOP state (4); refusing to resume motion automatically"
            )
        left_initial_stop = True
    else:
        left_initial_stop = initial_state != REPORT_STATE_STOPPING
    stopped = False
    try:
        for idx, (op_label, fn) in enumerate(operations):
            raw_code = fn()
            code = _strict_int(raw_code)
            if code is None or code != 0:
                stopped = True
                arm.set_state(REPORT_STATE_STOPPING)
                raise SafetyGateError(f"{op_label} failed with SDK code {raw_code!r}; controller stopped")
            if idx + 1 < len(operations):
                assert_controller_healthy(arm, reject_stop=False)
                if require_simulation:
                    assert_controller_in_simulation_mode(arm, action=f"{ready_label} after {op_label}")
                post_op_state = _read_prepare_state(op_label)
                if left_initial_stop:
                    if post_op_state is None:
                        raise SafetyGateError(
                            f"controller state is unreadable during {op_label}; controller stopped"
                        )
                    if post_op_state == REPORT_STATE_STOPPING:
                        stopped = True
                        raise ControllerStoppedError(
                            f"controller entered STOP state (4) during {op_label}; "
                            "keeping STOP state and refusing to resume motion automatically"
                        )
                elif post_op_state is not None and post_op_state != REPORT_STATE_STOPPING:
                    left_initial_stop = True
        stopped = True
        state = verify_ready_state(arm, label=ready_label, settle_s=settle_s)
        if require_simulation:
            try:
                assert_controller_in_simulation_mode(arm, action=f"post-ready {ready_label}")
            except BaseException:
                try:
                    arm.set_state(REPORT_STATE_STOPPING)
                except Exception:
                    pass
                raise
        return state
    except BaseException as exc:
        if not stopped:
            try:
                arm.set_state(REPORT_STATE_STOPPING)
            except Exception:
                pass
        try:
            exc._prepare_motion_stopped = True  # type: ignore[attr-defined]
        except Exception:
            pass
        raise


def assert_arm_still(
    arm: Any,
    dof: int,
    *,
    window_s: float = STILLNESS_WINDOW_S,
    tol_rad: float = STILLNESS_TOL_RAD,
    context: str = "sdk-sim",
) -> np.ndarray:
    """Refuse to enter simulation/replay while the controller is in motion; return joint angles."""
    state_now = require_controller_state(
        arm,
        label=f"{context} get_state()",
        error_cls=SafetyGateError,
        allow_attr_fallback=False,
    )
    if state_now == REPORT_STATE_IN_MOTION:
        raise SafetyGateError(
            f"controller reports state 1 (in motion); {context} refused until the arm is still"
        )
    q_probe = read_measured_arm_joint_positions(arm, dof)
    if window_s > 0.0:
        time.sleep(window_s)
    q_after = read_measured_arm_joint_positions(arm, dof)
    moved = float(np.max(np.abs(q_after - q_probe)))
    if moved > tol_rad:
        raise SafetyGateError(
            f"joints moved {moved:.3g} rad within {window_s:g} s; {context} refused until the arm is still"
        )
    return q_after


def authorize_real_motion(
    arm: Any,
    *,
    robot: str,
    calibration: KinematicsCalibration | str | Any,
    trajectory_ok: bool,
    confirm_real: bool,
    cycles: int = 1,
    config_sha256: str = "",
    program_sha256: str = "",
    sdk_evidence: SdkSimEvidence | None = None,
    require_sdk_evidence: bool = False,
    bound_connection: Any = None,
) -> MotionApproval:
    """Issue a task-scoped MotionApproval token only when every safety gate condition passes."""
    enforce_single_cycle(cycles, "real")
    sn, calib = verify_hardware_identity_and_calibration(
        arm, robot=robot, calibration_path=calibration
    )
    if not trajectory_ok:
        raise SafetyGateError("trajectory check failed; real motion is forbidden")
    if require_sdk_evidence and sdk_evidence is None:
        raise SafetyGateError("sdk-sim validation evidence is required before real motion")
    if sdk_evidence is not None:
        if not isinstance(sdk_evidence, SdkSimEvidence):
            raise SafetyGateError("sdk_evidence must be an SdkSimEvidence instance")
        if not sdk_evidence.passed:
            raise SafetyGateError("sdk-sim validation failed; real motion is forbidden")
        if sdk_evidence.robot != calib.robot_key:
            raise SafetyGateError(
                f"sdk-sim evidence robot {sdk_evidence.robot!r} != {calib.robot_key!r}; real motion is forbidden"
            )
        if sdk_evidence.serial_number != sn:
            raise SafetyGateError(
                f"sdk-sim evidence serial_number {sdk_evidence.serial_number!r} != {sn!r}; real motion is forbidden"
            )
        if sdk_evidence.calibration_sha256 != calib.sha256:
            raise SafetyGateError("sdk-sim evidence calibration_sha256 mismatch; real motion is forbidden")
        if not isinstance(config_sha256, str) or not config_sha256.strip():
            raise SafetyGateError(
                "sdk-sim evidence requires non-empty config_sha256; real motion is forbidden"
            )
        if not isinstance(program_sha256, str) or not program_sha256.strip():
            raise SafetyGateError(
                "sdk-sim evidence requires non-empty program_sha256; real motion is forbidden"
            )
        if sdk_evidence.config_sha256 != config_sha256:
            raise SafetyGateError("sdk-sim evidence config_sha256 mismatch; real motion is forbidden")
        if sdk_evidence.program_sha256 != program_sha256:
            raise SafetyGateError("sdk-sim evidence program_sha256 mismatch; real motion is forbidden")
        if not isinstance(sdk_evidence.shadow_stream_sha256, str) or not sdk_evidence.shadow_stream_sha256.strip():
            raise SafetyGateError(
                "sdk-sim evidence is missing shadow_stream_sha256; real motion is forbidden"
            )
        assert_controller_healthy(arm, reject_stop=True)
    if not confirm_real:
        raise SafetyGateError(
            "real motion requires explicit confirmation (--confirm-real); refusing to move"
        )
    if not config_sha256:
        config_sha256 = hashlib.sha256(f"default:{calib.robot_key}".encode("utf-8")).hexdigest()
    if not program_sha256:
        program_sha256 = hashlib.sha256(f"program:{calib.sha256}".encode("utf-8")).hexdigest()
    return MotionApproval(
        robot=calib.robot_key,
        serial_number=sn,
        calibration_sha256=calib.sha256,
        config_sha256=config_sha256,
        program_sha256=program_sha256,
        cycles=cycles,
        issued_at_unix_s=time.time(),
        scope="task",
        sdk_verified=(sdk_evidence is not None),
        _bound_arm=arm,
        _bound_connection_ref=_make_connection_ref(bound_connection),
        _shadow_stream_sha256=("" if sdk_evidence is None else sdk_evidence.shadow_stream_sha256),
        _step_dt_s=(None if sdk_evidence is None else sdk_evidence.step_dt_s),
        _issuer=_ISSUER,
    )


def authorize_dynamics_hardware_check(
    arm: Any,
    *,
    robot: str,
    confirm_real: bool,
    calibration: KinematicsCalibration | str | Any | None = None,
    trajectory_ok: bool = True,
    cycles: int = 1,
    config_sha256: str = "",
    program_sha256: str = "",
    bound_connection: Any = None,
) -> MotionApproval:
    """Issue a ``dynamics-hardware-check`` scoped MotionApproval after read-only prechecks."""
    if type(cycles) is not int or cycles < 1:
        raise SafetyGateError(f"cycles must be a positive integer, got {cycles!r}")
    if calibration is not None:
        sn, calib = verify_hardware_identity_and_calibration(
            arm, robot=robot, calibration_path=calibration
        )
        robot_key = calib.robot_key
        calib_sha = calib.sha256
    else:
        robot_key = normalize_robot_key(robot)
        sn = verify_controller_identity(arm, robot_key)
        calib_sha = "nominal"
    if not trajectory_ok:
        raise SafetyGateError("trajectory check failed; real motion is forbidden")
    if not confirm_real:
        raise SafetyGateError(
            "real motion requires explicit confirmation (--confirm-real); refusing to move"
        )
    if not config_sha256:
        config_sha256 = hashlib.sha256(f"dynamics-hw:{robot_key}:{calib_sha}".encode("utf-8")).hexdigest()
    if not program_sha256:
        program_sha256 = hashlib.sha256(f"dynamics-poses:{calib_sha}".encode("utf-8")).hexdigest()
    return MotionApproval(
        robot=robot_key,
        serial_number=sn,
        calibration_sha256=calib_sha,
        config_sha256=config_sha256,
        program_sha256=program_sha256,
        cycles=cycles,
        issued_at_unix_s=time.time(),
        scope="dynamics-hardware-check",
        _bound_arm=arm,
        _bound_connection_ref=_make_connection_ref(bound_connection),
        _issuer=_ISSUER,
    )


def authorize_controller_sim(
    arm: Any,
    *,
    robot: str,
    confirm_controller_sim: bool,
    stillness_window_s: float = STILLNESS_WINDOW_S,
) -> tuple[ControllerSimApproval, np.ndarray]:
    """Authorize controller internal simulation mode only when healthy, model-matched, and still."""
    if not confirm_controller_sim:
        raise SafetyGateError(
            "controller simulation requires explicit confirmation (--confirm-controller-sim)"
        )
    robot_key = normalize_robot_key(robot)
    assert_controller_healthy(arm)
    verify_controller_robot(arm, robot_key)
    sim_flag = read_simulation_robot_flag(arm)
    if sim_flag is None:
        raise SafetyGateError(
            "controller simulation state (is_simulation_robot) is unreadable; refusing controller-sim authorization"
        )
    if sim_flag is True:
        raise SafetyGateError(
            "controller is already in simulation mode; refusing takeover before any writes"
        )
    sn: str | None = None
    try:
        sn = get_robot_sn(arm)
    except CalibrationError:
        sn = None
    if sn:
        expected_robot = _SN_PREFIX_TO_ROBOT.get(sn[:2].upper())
        if expected_robot is not None and expected_robot != robot_key:
            raise SafetyGateError(
                f"connected SN {sn!r} ({expected_robot}) does not match selected robot {robot_key!r}"
            )
    q_before = assert_arm_still(
        arm,
        ARMS[robot_key].dof,
        window_s=stillness_window_s,
        context="controller-sim",
    )
    return (
        ControllerSimApproval(
            robot=robot_key,
            serial_number=sn,
            issued_at_unix_s=time.time(),
            _bound_arm=arm,
            _issuer=_ISSUER,
        ),
        q_before,
    )


def read_arm_joint_positions(arm: Any, dof: int) -> np.ndarray:
    """Read ``(dof,)`` controller target/simulation joint angles in radians without issuing motion."""
    res = arm.get_servo_angle(is_radian=True)
    if not isinstance(res, tuple) or len(res) != 2:
        raise SafetyGateError(f"get_servo_angle returned invalid response {res!r}")
    raw_code, angles = res
    code = _strict_int(raw_code)
    if code is None or code != 0:
        raise SafetyGateError(f"get_servo_angle failed with SDK code {raw_code!r}")
    q = np.asarray(angles, dtype=np.float64).reshape(-1)[:dof]
    if q.shape != (dof,) or not np.all(np.isfinite(q)):
        raise SafetyGateError(f"invalid joint feedback shape {q.shape} for dof={dof}")
    return q.copy()


def read_measured_arm_joint_positions(arm: Any, dof: int) -> np.ndarray:
    """Read ``(dof,)`` measured encoder joint angles (rad) with ``is_real=True`` (no fallback)."""
    try:
        res = arm.get_servo_angle(is_radian=True, is_real=True)
    except TypeError as exc:
        raise SafetyGateError(
            "SDK get_servo_angle does not support is_real=True measured encoder feedback; "
            "refusing to fall back to target angles"
        ) from exc
    if not isinstance(res, tuple) or len(res) != 2:
        raise SafetyGateError(
            f"get_servo_angle(is_real=True) returned invalid response {res!r}"
        )
    raw_code, angles = res
    code = _strict_int(raw_code)
    if code is None or code != 0:
        raise SafetyGateError(
            f"get_servo_angle(is_real=True) failed with SDK code {raw_code!r}"
        )
    q = np.asarray(angles, dtype=np.float64).reshape(-1)[:dof]
    if q.shape != (dof,) or not np.all(np.isfinite(q)):
        raise SafetyGateError(f"invalid measured joint feedback shape {q.shape} for dof={dof}")
    return q.copy()


def _wait_for_servo_ready(arm: Any, timeout_s: float = 2.0, *, require_simulation: bool = False) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        assert_controller_healthy(arm, reject_stop=True)
        if require_simulation:
            assert_controller_in_simulation_mode(arm, action="wait for servo ready")
        state, _ = read_controller_state(arm, label="servo-ready get_state()", allow_attr_fallback=False)
        mode_raw = getattr(arm, "mode", 1)
        mode_val = 1 if mode_raw is None else _strict_int(mode_raw)
        if state in REPORT_READY_STATES and mode_val == 1:
            return
        time.sleep(0.03)
    raise SafetyGateError(f"controller did not enter servo-ready state within {timeout_s}s")


def run_sdk_simulation(
    arm: Any,
    *,
    robot: str,
    calibration: KinematicsCalibration | str | Any,
    shadow_joint_stream_rad: np.ndarray,
    checker: CollisionChecker,
    trajectory_ok: bool = True,
    cycles: int = 1,
    config_sha256: str = "",
    program_sha256: str = "",
    step_dt_s: float = 0.01,
    max_joint_error_tol_rad: float = 0.05,
    max_ee_error_tol_m: float = 0.005,
    max_ee_rotation_error_tol_rad: float = 0.05,
    joint_limit_margin_rad: float = 0.02,
    physical_drift_tol_rad: float = 1e-3,
) -> SdkSimEvidence:
    """Replay a joint trajectory in controller internal simulation (physical joints stationary).

    The firmware stream must match the shadow end-effector pose (position and rotation) and stay
    ``joint_limit_margin_rad`` inside the joint limits. Joint-by-joint agreement is enforced for
    arms with at most six joints; a redundant arm (xArm 7) may resolve its elbow differently, so
    only its end-effector pose is compared.
    """
    enforce_single_cycle(cycles, "sdk-sim")
    sn, calib = verify_hardware_identity_and_calibration(
        arm, robot=robot, calibration_path=calibration
    )
    if not trajectory_ok:
        raise SafetyGateError("trajectory check failed; sdk-sim replay is forbidden")

    dof = ARMS[calib.robot_key].dof
    shadow = np.asarray(shadow_joint_stream_rad, dtype=np.float64)
    if shadow.ndim != 2 or shadow.shape[1] != dof or len(shadow) == 0:
        raise SafetyGateError(f"shadow_joint_stream_rad must have shape (N, {dof}) with N >= 1")
    if not np.all(np.isfinite(shadow)):
        raise SafetyGateError("shadow_joint_stream_rad contains non-finite values")

    # Apply calibration to checker's model and an FK evaluation model
    apply_calibration_to_model(checker.model, calib, checker.data)
    fk_model = checker.model
    fk_data = mujoco.MjData(fk_model)
    site_name = ARMS[calib.robot_key].tcp_site
    _ = read_tcp_offset(arm)

    sim_before = read_simulation_robot_flag(arm)
    if sim_before is None:
        raise SafetyGateError(
            "sdk-sim refused: controller simulation state (is_simulation_robot) is unreadable"
        )
    if sim_before is True:
        raise SafetyGateError(
            "sdk-sim refused: controller is already in simulation mode; refusing takeover before any writes"
        )

    # Never take over an arm that is moving (another program, UFACTORY Studio, or hand guiding).
    q_physical_before = assert_arm_still(
        arm,
        dof,
        window_s=STILLNESS_WINDOW_S if step_dt_s > 0.0 else 0.0,
        context="sdk-sim",
    )
    start_q = shadow[0].copy()

    def _require_ok(label: str, code: Any) -> None:
        parsed = _strict_int(code)
        if parsed is None or parsed != 0:
            raise SafetyGateError(f"sdk-sim {label} failed with SDK code {code}")

    simulation_entered = False
    completed_normally = False
    primary_exc: BaseException | None = None
    firmware_rows: list[np.ndarray] = []
    try:
        prepare_arm_for_motion(arm, mode=0, dof=dof, label="sdk-sim enable")
        simulation_entered = True
        _require_ok("set_simulation_robot(True)", arm.set_simulation_robot(True))

        deadline = time.monotonic() + 2.0
        while not _is_controller_in_simulation_mode(arm) and time.monotonic() < deadline:
            time.sleep(0.05)
        if not _is_controller_in_simulation_mode(arm):
            raise SafetyGateError("controller did not confirm simulation mode (is_simulation_robot=False)")

        prepare_arm_for_motion(
            arm,
            mode=0,
            dof=dof,
            label="sdk-sim preposition",
            allow_initial_stop=False,
            require_simulation=True,
        )
        assert_controller_in_simulation_mode(arm, action="sdk-sim virtual preposition")
        _require_ok(
            "virtual preposition",
            arm.set_servo_angle(
                angle=start_q.tolist(),
                speed=0.5,
                mvacc=2.0,
                wait=True,
                is_radian=True,
            ),
        )
        virtual_start = read_arm_joint_positions(arm, dof)
        start_err = float(np.max(np.abs(virtual_start - start_q)))
        if start_err > 0.02:
            raise SafetyGateError(
                f"sdk-sim virtual start error {start_err:.4f} rad exceeds 0.0200 rad"
            )

        prepare_arm_for_motion(
            arm,
            mode=1,
            dof=dof,
            label="sdk-sim servo",
            allow_initial_stop=False,
            require_simulation=True,
        )
        _wait_for_servo_ready(arm, require_simulation=True)

        firmware_rows.append(virtual_start)
        for step_idx, q_cmd in enumerate(shadow[1:], start=1):
            assert_controller_in_simulation_mode(
                arm,
                action=f"sdk-sim set_servo_angle_j sample {step_idx}",
            )
            code = arm.set_servo_angle_j(
                angles=q_cmd.tolist(),
                speed=0,
                mvacc=0,
                mvtime=0,
                is_radian=True,
            )
            parsed_code = _strict_int(code)
            if parsed_code is None or parsed_code != 0:
                arm.set_state(REPORT_STATE_STOPPING)
                raise SafetyGateError(f"sdk-sim set_servo_angle_j failed with SDK code {code}")
            if _strict_int(getattr(arm, "state", None)) == REPORT_STATE_STOPPING:
                raise SafetyGateError("controller entered STOP state (4) during sdk-sim replay")
            if step_dt_s > 0.0:
                time.sleep(step_dt_s)
            firmware_rows.append(read_arm_joint_positions(arm, dof))
        completed_normally = True
    except BaseException as exc:
        primary_exc = exc
        raise
    finally:
        if simulation_entered:
            cleanup_errors: list[str] = []
            cleanup_entry_exc: BaseException | None = None
            # Check controller STOP/invalid-state and simulation flag BEFORE sending set_state(4).
            if completed_normally:
                try:
                    sim_on_entry = read_simulation_robot_flag(arm)
                except Exception as exc:
                    cleanup_entry_exc = cleanup_entry_exc or exc
                    cleanup_errors.append(
                        f"reading simulation flag before cleanup raised {type(exc).__name__}: {exc}"
                    )
                else:
                    if sim_on_entry is not True:
                        try:
                            raw_sim = getattr(arm, "is_simulation_robot", None)
                        except Exception as exc:
                            raw_sim = f"<error: {type(exc).__name__}: {exc}>"
                        cleanup_errors.append(
                            "controller lost simulation mode before cleanup "
                            f"(is_simulation_robot={raw_sim!r})"
                        )
                try:
                    st_val, st_reason = read_controller_state(
                        arm, label="sdk-sim cleanup get_state()", catch_exc=False
                    )
                except Exception as exc:
                    cleanup_entry_exc = cleanup_entry_exc or exc
                    cleanup_errors.append(
                        f"get_state() before cleanup raised {type(exc).__name__}: {exc}"
                    )
                else:
                    if st_reason is not None:
                        cleanup_errors.append(f"{st_reason} before cleanup")
                    elif st_val == REPORT_STATE_STOPPING:
                        cleanup_errors.append(
                            "controller entered STOP state (4) before cleanup; "
                            "keeping STOP and skipping ready restore"
                        )
            # Flush any queued virtual motion commands and confirm STOP before leaving simulation mode.
            exit_res = exit_controller_simulation(
                arm,
                stop_timeout_s=1.0,
                simulation_timeout_s=2.0,
                poll_s=0.05,
                stop_label="sdk-sim set_state(4)",
            )
            cleanup_errors.extend(exit_res.errors)
            if exit_res.read_exc is not None:
                cleanup_entry_exc = cleanup_entry_exc or exit_res.read_exc
            if completed_normally and not cleanup_errors:
                try:
                    prepare_arm_for_motion(arm, mode=0, dof=dof, label="sdk-sim exit")
                except Exception as exc:
                    cleanup_errors.append(f"post-sim ready restore failed: {exc}")
            if cleanup_errors:
                msg = "sdk-sim cleanup failed: " + "; ".join(cleanup_errors)
                if primary_exc is not None:
                    raise SafetyGateError(f"{primary_exc} | {msg}") from primary_exc
                if cleanup_entry_exc is not None:
                    raise SafetyGateError(msg) from cleanup_entry_exc
                raise SafetyGateError(msg)

    # Give controller report stream a brief moment to refresh real encoder values
    if step_dt_s > 0.0:
        time.sleep(0.2)
    q_physical_after = read_measured_arm_joint_positions(arm, dof)
    physical_drift = float(np.max(np.abs(q_physical_after - q_physical_before)))

    firmware = np.stack(firmware_rows, axis=0)
    return evaluate_sdk_sim_replay(
        shadow=shadow,
        firmware=firmware,
        checker=checker,
        fk_model=fk_model,
        fk_data=fk_data,
        site_name=site_name,
        dof=dof,
        calib=calib,
        serial_number=sn,
        physical_drift=physical_drift,
        max_joint_error_tol_rad=max_joint_error_tol_rad,
        max_ee_error_tol_m=max_ee_error_tol_m,
        max_ee_rotation_error_tol_rad=max_ee_rotation_error_tol_rad,
        joint_limit_margin_rad=joint_limit_margin_rad,
        physical_drift_tol_rad=physical_drift_tol_rad,
        config_sha256=config_sha256,
        program_sha256=program_sha256,
        step_dt_s=(float(step_dt_s) if step_dt_s > 0.0 else None),
    )


def evaluate_sdk_sim_replay(
    *,
    shadow: np.ndarray,
    firmware: np.ndarray,
    checker: CollisionChecker,
    fk_model: mujoco.MjModel,
    fk_data: mujoco.MjData,
    site_name: str,
    dof: int,
    calib: KinematicsCalibration,
    serial_number: str,
    physical_drift: float,
    max_joint_error_tol_rad: float = 0.05,
    max_ee_error_tol_m: float = 0.005,
    max_ee_rotation_error_tol_rad: float = 0.05,
    joint_limit_margin_rad: float = 0.02,
    physical_drift_tol_rad: float = 1e-3,
    config_sha256: str = "",
    program_sha256: str = "",
    step_dt_s: float | None = None,
) -> SdkSimEvidence:
    """Pure verdict builder evaluating recorded firmware vs shadow stream against replay tolerances."""
    failures: list[str] = []
    if firmware.shape != shadow.shape:
        failures.append(f"firmware shape {firmware.shape} != shadow shape {shadow.shape}")

    self_motion_allowed = dof > 6
    max_joint_err = float(np.max(np.abs(firmware - shadow))) if firmware.shape == shadow.shape else math.inf
    if (not math.isfinite(max_joint_err) or max_joint_err > max_joint_error_tol_rad) and not self_motion_allowed:
        failures.append(
            f"max joint error {max_joint_err:.6g} rad exceeds {max_joint_error_tol_rad:.6g} rad"
        )

    if firmware.ndim == 2 and firmware.shape[1] >= dof and len(firmware) > 0:
        lo = checker.q_lo[:dof] + joint_limit_margin_rad
        hi = checker.q_hi[:dof] - joint_limit_margin_rad
        outside = (firmware[:, :dof] < lo) | (firmware[:, :dof] > hi)
        if np.any(outside):
            sample, joint = (int(v) for v in np.argwhere(outside)[0])
            failures.append(
                f"firmware stream leaves the joint limits less {joint_limit_margin_rad:g} rad margin at "
                f"{int(np.count_nonzero(np.any(outside, axis=1)))} sample(s) (first: sample {sample}, joint{joint + 1})"
            )

    ee_errors: list[float] = []
    rot_errors: list[float] = []
    distances: list[float] = []
    if firmware.shape == shadow.shape:
        for idx, (q_sh, q_fw) in enumerate(zip(shadow, firmware, strict=True)):
            fk_data.qpos[:dof] = q_sh
            pos_sh, quat_sh = fk_pose(fk_model, fk_data, site_name)
            fk_data.qpos[:dof] = q_fw
            pos_fw, quat_fw = fk_pose(fk_model, fk_data, site_name)
            ee_errors.append(float(np.linalg.norm(pos_sh - pos_fw)))
            rot_errors.append(quat_angle(quat_sh, quat_fw))
            colliding, dist = checker.collision_and_distance(q_fw)
            distances.append(dist)
            if colliding:
                failures.append(f"sample {idx}: firmware pose in collision (min_distance={dist:.6g} m)")

    max_ee_err = max(ee_errors, default=math.inf)
    if not math.isfinite(max_ee_err) or max_ee_err > max_ee_error_tol_m:
        failures.append(
            f"max EE error {max_ee_err:.6g} m exceeds {max_ee_error_tol_m:.6g} m"
        )
    max_rot_err = max(rot_errors, default=math.inf)
    if not math.isfinite(max_rot_err) or max_rot_err > max_ee_rotation_error_tol_rad:
        failures.append(
            f"max EE rotation error {max_rot_err:.6g} rad exceeds {max_ee_rotation_error_tol_rad:.6g} rad"
        )
    min_dist = min(distances, default=math.inf)

    if not math.isfinite(physical_drift) or physical_drift > physical_drift_tol_rad:
        failures.append(
            f"physical joint drift {physical_drift:.6g} rad exceeds {physical_drift_tol_rad:.6g} rad"
        )

    sh_hash = stream_sha256(shadow)
    fw_hash = stream_sha256(firmware) if firmware.ndim == 2 and len(firmware) > 0 else hashlib.sha256(b"").hexdigest()
    cfg_hash = config_sha256 or hashlib.sha256(f"default:{calib.robot_key}".encode("utf-8")).hexdigest()
    prog_hash = program_sha256 or sh_hash

    return SdkSimEvidence(
        passed=not failures,
        robot=calib.robot_key,
        serial_number=serial_number,
        calibration_sha256=calib.sha256,
        config_sha256=cfg_hash,
        program_sha256=prog_hash,
        shadow_stream_sha256=sh_hash,
        firmware_stream_sha256=fw_hash,
        samples=int(len(firmware)),
        max_joint_error_rad=max_joint_err,
        max_ee_error_m=max_ee_err,
        min_distance_m=min_dist,
        physical_joint_drift_rad=physical_drift,
        created_at_unix_s=time.time(),
        failures=tuple(failures),
        max_ee_rotation_error_rad=max_rot_err,
        self_motion_allowed=self_motion_allowed,
        joint_limit_margin_rad=float(joint_limit_margin_rad),
        step_dt_s=(
            float(step_dt_s)
            if (step_dt_s is not None and math.isfinite(float(step_dt_s)) and float(step_dt_s) > 0.0)
            else None
        ),
    )


def prepare_verified_real_motion(
    arm: Any,
    *,
    robot: str,
    calibration: KinematicsCalibration | str | Any,
    trajectory_ok: bool,
    confirm_real: bool,
    cycles: int,
    config_sha256: str,
    program_sha256: str,
    sdk_evidence: SdkSimEvidence,
    expected_start_q: np.ndarray,
    live_q: np.ndarray | Callable[[], np.ndarray],
    max_drift_rad: float = 0.02,
    bound_connection: Any = None,
) -> MotionApproval:
    """Verify simulation mode is off and live arm did not drift, then issue ``MotionApproval``."""
    if read_simulation_robot_flag(arm) is not False:
        raise SafetyGateError(
            "controller simulation mode unreadable or still active before real motion "
            f"(is_simulation_robot={getattr(arm, 'is_simulation_robot', None)!r}); "
            "refusing real motion"
        )
    assert_controller_healthy(arm, reject_stop=True)
    try:
        live_positions = np.asarray(live_q() if callable(live_q) else live_q, dtype=np.float64)
        expected_positions = np.asarray(expected_start_q, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SafetyGateError(f"invalid joint position array before real motion: {exc}; refusing real motion") from exc
    if live_positions.shape != expected_positions.shape or live_positions.size == 0:
        raise SafetyGateError(
            f"live joint shape {live_positions.shape} does not match expected {expected_positions.shape}; "
            "refusing real motion"
        )
    live_drift = float(np.max(np.abs(live_positions - expected_positions)))
    if not math.isfinite(live_drift) or live_drift > max_drift_rad:
        raise SafetyGateError(
            f"joint positions drifted by {live_drift:.4f} rad since trajectory check (> {max_drift_rad:.4f} rad); "
            "refusing real motion"
        )
    return authorize_real_motion(
        arm,
        robot=robot,
        calibration=calibration,
        trajectory_ok=trajectory_ok,
        confirm_real=confirm_real,
        cycles=cycles,
        config_sha256=config_sha256,
        program_sha256=program_sha256,
        sdk_evidence=sdk_evidence,
        require_sdk_evidence=True,
        bound_connection=bound_connection,
    )
