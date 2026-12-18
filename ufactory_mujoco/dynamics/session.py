"""Real xArm hardware session helpers for static torque and sim-collision checks.

Unit policy:
  - joint angles q: rad
  - joint speed: rad/s
Aligns with ``XArmAPI(is_radian=True)`` and ``set_servo_angle(..., is_radian=True)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
import numpy.typing as npt

from .profiles import DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S, validate_dynamics_move_speed
from ..calibration import CalibrationError, canonical_robot_key, read_tcp_offset_settled
from ..safety import (
    ControllerSimApproval,
    MotionApproval,
    REPORT_STATE_STOPPING,
    SafetyGateError,
    _strict_int,
    assert_controller_healthy,
    assert_controller_in_simulation_mode,
    parse_get_state_response,
    prepare_arm_for_motion,
    read_err_warn_code,
    read_simulation_robot_flag,
)

MODE_POSITION = 0

DEFAULT_GRAVITY_DIRECTION = [0.0, 0.0, -1.0]
MOVE_STRATEGY_AXIS_SEQUENTIAL = "axis-sequential"
MOVE_STRATEGY_DIRECT = "direct"
MOVE_STRATEGIES = (MOVE_STRATEGY_AXIS_SEQUENTIAL, MOVE_STRATEGY_DIRECT)

VEL_TOL_RAD_S = 0.01
SETTLE_TIMEOUT_S = 5.0
SETTLE_POLL_S = 0.1
SIMULATION_SWITCH_TIMEOUT_S = 10.0
DEFAULT_MAX_START_DRIFT_RAD: float = math.radians(1.0)


def _check_config_code(label: str, code: Any) -> None:
    """Raise when a controller configuration command is rejected or returns non-integer/None."""
    parsed = _strict_int(code)
    if parsed is None or parsed != 0:
        raise RuntimeError(f"{label} failed with code {code}")


def _strict_bool_flag(value: Any) -> bool | None:
    """Return ``bool(value)`` only for explicit bools or integer 0/1 values."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    parsed = _strict_int(value)
    if parsed in (0, 1):
        return bool(parsed)
    return None


def read_self_collision_detection_flag(arm: Any) -> bool | None:
    """Read ``arm.self_collision_params[0]`` strictly (bool or 0/1 int); ``None`` when unreadable."""
    raw_sc = getattr(arm, "self_collision_params", None)
    if isinstance(raw_sc, (list, tuple)) and len(raw_sc) >= 1:
        return _strict_bool_flag(raw_sc[0])
    return None


def _assert_self_collision_enabled(arm: Any, *, action: str) -> None:
    """Refuse motion in a sim-collision session when self-collision detection is not confirmed True."""
    current_sc = read_self_collision_detection_flag(arm)
    if current_sc is not True:
        raw_sc = getattr(arm, "self_collision_params", None)
        raise SafetyGateError(
            f"{action} refused: self_collision_detection is not confirmed True "
            f"(readback={current_sc!r}, self_collision_params={raw_sc!r})"
        )


def _inspect_controller_stop_state(arm: Any) -> tuple[bool, str | None]:
    """Inspect live controller state fail-closed.

    Returns ``(blocked, reason)`` where ``blocked`` is True when the controller reports STOP
    state (4) or its state cannot be validly read (never falls back to cached ``arm.state``
    when ``get_state()`` is callable and returns an invalid/failed response).
    """
    getter = getattr(arm, "get_state", None)
    if callable(getter):
        try:
            res = getter()
        except Exception as exc:
            return True, f"get_state() raised {type(exc).__name__}: {exc}"
        try:
            code, state = parse_get_state_response(res, label="get_state()")
        except SafetyGateError as exc:
            return True, str(exc)
        if code != 0:
            return True, f"get_state() failed with SDK code {code}"
        if state == REPORT_STATE_STOPPING:
            return True, "controller is in STOP state (4)"
        return False, None
    raw_state = getattr(arm, "state", None)
    state = _strict_int(raw_state)
    if state is None:
        return True, f"controller state is unreadable (state={raw_state!r})"
    if state == REPORT_STATE_STOPPING:
        return True, "controller is in STOP state (4)"
    return False, None


def _is_controller_stopped(arm: Any) -> bool:
    """Return True when the controller reports STOP state (4) or state cannot be safely read."""
    return _inspect_controller_stop_state(arm)[0]


def format_arm_status(arm: Any) -> str:
    """Human-readable controller status summary."""
    parts = [
        f"state={getattr(arm, 'state', '?')}",
        f"mode={getattr(arm, 'mode', '?')}",
        f"error_code={getattr(arm, 'error_code', '?')}",
        f"warn_code={getattr(arm, 'warn_code', '?')}",
    ]
    getter = getattr(arm, "get_state", None)
    if callable(getter):
        try:
            res = getter()
            try:
                code, state = parse_get_state_response(res, label="get_state()")
                if code == 0:
                    parts.append(f"get_state()={state}")
                else:
                    parts.append(f"get_state()=err({code})")
            except SafetyGateError:
                parts.append(f"get_state()=invalid({res!r})")
        except Exception as exc:
            parts.append(f"get_state()=err({type(exc).__name__}: {exc})")
    return ", ".join(parts)


def _read_err_warn(arm: Any) -> tuple[int, int]:
    return read_err_warn_code(arm)


@dataclass(frozen=True)
class ControllerSettings:
    """Controller tool, dynamics, collision, and simulation settings snapshot for zero-write checks."""

    tcp_offset: tuple[float, ...] | None
    gravity_direction: tuple[float, ...] | None
    tcp_load: tuple[float, ...] | None
    report_tau_or_i: int | None
    self_collision_detection: bool | None
    simulation_robot: bool | None


def _float_tuple(value: Any) -> tuple[float, ...] | None:
    if value is None or isinstance(value, (str, bytes)):
        return None
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return None
    return tuple(float(v) for v in arr)


def read_controller_settings(arm: Any) -> ControllerSettings:
    """Read controller settings from the SDK report stream and one query without writing anything."""
    raw_load = getattr(arm, "tcp_load", None)
    try:
        flat_load = None if raw_load is None else _float_tuple([raw_load[0], *raw_load[1]])
    except (TypeError, IndexError):
        flat_load = None

    report_value: int | None = None
    getter = getattr(arm, "get_report_tau_or_i", None)
    if callable(getter):
        try:
            report = getter()
            if (
                isinstance(report, tuple)
                and len(report) == 2
                and isinstance(report[0], (int, np.integer))
                and not isinstance(report[0], bool)
                and int(report[0]) == 0
                and isinstance(report[1], (int, np.integer))
                and not isinstance(report[1], bool)
            ):
                report_value = int(report[1])
        except Exception:
            report_value = None

    self_collision = read_self_collision_detection_flag(arm)

    sim_flag = read_simulation_robot_flag(arm)

    return ControllerSettings(
        tcp_offset=_float_tuple(getattr(arm, "tcp_offset", None)),
        gravity_direction=_float_tuple(getattr(arm, "gravity_direction", None)),
        tcp_load=flat_load,
        report_tau_or_i=report_value,
        self_collision_detection=self_collision,
        simulation_robot=sim_flag,
    )


def controller_settings_changes(
    before: ControllerSettings,
    after: ControllerSettings,
    *,
    required: Sequence[str] = ("self_collision_detection", "simulation_robot"),
) -> list[str]:
    """Describe every setting that differs (or became unreadable) between two snapshots."""
    changes: list[str] = []
    required_set = set(required)
    for name in ("tcp_offset", "gravity_direction", "tcp_load"):
        old, new = getattr(before, name), getattr(after, name)
        if old is None:
            if name in required_set:
                changes.append(f"{name}: initial value unreadable (after={None if new is None else list(new)})")
            continue
        if new is None or len(new) != len(old) or not np.allclose(new, old, atol=1e-3):
            changes.append(f"{name}: {list(old)} -> {None if new is None else list(new)}")
    for name in ("report_tau_or_i", "self_collision_detection", "simulation_robot"):
        old, new = getattr(before, name), getattr(after, name)
        if old is None:
            if name in required_set:
                changes.append(f"{name}: initial value unreadable (after={new})")
            continue
        if new != old:
            changes.append(f"{name}: {old} -> {new}")
    return changes


def _validate_joint_vector(
    values: Any,
    *,
    dof: int,
    exact_length: bool,
    label: str,
) -> np.ndarray:
    """Validate and copy a joint-space vector of at least (or exact) ``dof`` finite floats."""
    if values is None or isinstance(values, (str, bytes)):
        raise RuntimeError(f"invalid {label}: {type(values).__name__}")
    try:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"invalid {label}: {exc}") from exc
    if exact_length:
        if arr.shape != (dof,):
            raise RuntimeError(f"invalid {label} shape {arr.shape}, expected ({dof},)")
    elif arr.size < dof:
        raise RuntimeError(f"invalid {label} length {arr.size}, expected >= {dof}")
    q = arr[:dof]
    if not bool(np.all(np.isfinite(q))):
        raise RuntimeError(f"invalid {label}: contains NaN or Inf")
    return q.copy()


def _sdk_fk_z_mm(arm: Any, angles: list[float]) -> tuple[float | None, str | None, int | None]:
    """Query SDK forward kinematics and return finite EE ``z`` (mm) or an error tag."""
    fk_raw = arm.get_forward_kinematics(
        angles=angles,
        input_is_radian=True,
        return_is_radian=True,
    )
    if (
        not isinstance(fk_raw, tuple)
        or len(fk_raw) != 2
        or not isinstance(fk_raw[0], (int, np.integer))
        or isinstance(fk_raw[0], bool)
    ):
        return None, "invalid_response", None
    code, sdk_pose = int(fk_raw[0]), fk_raw[1]
    if code != 0:
        return None, "sdk_code", code
    try:
        z_mm = float(sdk_pose[2])
    except (TypeError, IndexError, ValueError):
        return None, "invalid_response", None
    if not math.isfinite(z_mm):
        return None, "non_finite", None
    return z_mm, None, None


def sdk_path_z_reasons(
    session_or_arm: Any,
    start_q: Sequence[float] | npt.NDArray[Any],
    target_q: Sequence[float] | npt.NDArray[Any],
    *,
    z_min_mm: float,
    steps: int = 10,
) -> list[str]:
    """Check interpolated joint path against controller SDK forward-kinematics EE height."""
    arm = getattr(session_or_arm, "arm", session_or_arm)
    start = np.asarray(start_q, dtype=np.float64).reshape(-1)
    target = np.asarray(target_q, dtype=np.float64).reshape(-1)
    if (
        start.shape != target.shape
        or start.size == 0
        or not bool(np.all(np.isfinite(start)))
        or not bool(np.all(np.isfinite(target)))
    ):
        return ["path endpoint invalid or contains NaN or infinity"]
    reasons: list[str] = []
    for i in range(steps + 1):
        alpha = i / steps
        q = (1.0 - alpha) * start + alpha * target
        z_mm, err_kind, code = _sdk_fk_z_mm(arm, q.tolist())
        if err_kind == "invalid_response":
            return [f"SDK FK returned invalid response at path step {i}"]
        if err_kind == "sdk_code":
            reasons.append(f"SDK FK failed at path step {i}: code={code}")
            break
        if err_kind == "non_finite" or z_mm is None:
            reasons.append(f"SDK FK returned non-finite EE z at path step {i}")
            break
        if not (z_mm >= z_min_mm):
            reasons.append(f"SDK path step {i}: EE z {z_mm:.2f} mm < z_min {z_min_mm:.2f} mm")
            break
    return reasons


def read_session_q_for_path(
    session: Any,
    dof: int | None = None,
    *,
    label: str = "joint feedback",
) -> tuple[np.ndarray | None, str | None]:
    """Read joint angles for path preflight, failing closed with a reason on malformed or non-finite values."""
    expected_dof = int(dof if dof is not None else session.dof)
    try:
        raw = session.get_joint_states()
    except Exception as exc:
        return None, f"get_joint_states failed ({label}): {type(exc).__name__}: {exc}"
    if not isinstance(raw, tuple) or len(raw) != 3:
        return None, f"invalid get_joint_states response ({label}): {type(raw).__name__}"
    try:
        q = _validate_joint_vector(raw[0], dof=expected_dof, exact_length=True, label=label)
    except RuntimeError as exc:
        return None, str(exc)
    return q, None


def controller_tool_z_issues(
    arm: Any,
    targets: Sequence[tuple[str, Sequence[float] | npt.NDArray[Any]]],
    *,
    timeout_s: float = 2.0,
    poll_s: float = 0.05,
    sdk_version: str | None = None,
) -> list[str]:
    """Return targets whose controller-FK TCP is at or below ``z <= 0`` when ``tcp_offset`` is non-zero."""
    try:
        tcp_offset = read_tcp_offset_settled(arm, timeout_s=timeout_s, poll_s=poll_s, sdk_version=sdk_version)
    except (CalibrationError, RuntimeError) as exc:
        return [str(exc)]
    if not any(abs(float(v)) > 1e-6 for v in tcp_offset):
        return []
    reasons: list[str] = []
    seen: set[str] = set()
    for name, q in targets:
        if q is None or isinstance(q, (str, bytes)):
            reasons.append(f"{name}: invalid target q ({type(q).__name__})")
            continue
        try:
            q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            reasons.append(f"{name}: invalid target q ({exc})")
            continue
        if q_arr.size == 0 or not bool(np.all(np.isfinite(q_arr))):
            reasons.append(f"{name}: target q contains NaN or infinity")
            continue
        key = ",".join(f"{float(v):.6f}" for v in q_arr)
        if key in seen:
            continue
        seen.add(key)
        z_mm, err_kind, code = _sdk_fk_z_mm(arm, q_arr.tolist())
        if err_kind == "invalid_response":
            reasons.append(f"{name}: SDK FK returned invalid response")
        elif err_kind == "sdk_code":
            reasons.append(f"{name}: SDK FK failed (code={code})")
        elif err_kind == "non_finite" or z_mm is None:
            reasons.append(f"{name}: SDK FK returned non-finite EE z")
        elif not (z_mm > 0.0):
            reasons.append(f"{name}: EE z {z_mm:.2f} mm <= 0.00 mm")
    return reasons


class PreMotionCheckError(RuntimeError):
    """Raised when pre-motion start-state validation fails before any hardware command is sent."""

    def __init__(self, message: str, *, step_index: int | None = None) -> None:
        super().__init__(message)
        self.step_index = step_index



@dataclass
class RealRobotSample:
    """Aggregated hardware hold statistics at one pose."""

    q: np.ndarray
    qvel: np.ndarray
    tau: np.ndarray
    settled: bool
    tau_median: np.ndarray | None = None
    tau_std: np.ndarray | None = None
    tau_min: np.ndarray | None = None
    tau_max: np.ndarray | None = None
    tau_direct: np.ndarray | None = None
    tau_direct_std: np.ndarray | None = None
    n_samples: int = 1
    duration_s: float = 0.0
    current: np.ndarray | None = None
    current_std: np.ndarray | None = None


class RobotMotionError(RuntimeError):
    """Raised when a real robot motion command fails."""

    def __init__(
        self,
        message: str,
        *,
        code: int,
        waypoint_index: int,
        waypoint_count: int,
        target_q: Sequence[float],
        waypoint_q: Sequence[float],
        actual_q: Sequence[float] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.waypoint_index = waypoint_index
        self.waypoint_count = waypoint_count
        self.target_q = np.asarray(target_q, dtype=np.float64)
        self.waypoint_q = np.asarray(waypoint_q, dtype=np.float64)
        self.actual_q = None if actual_q is None else np.asarray(actual_q, dtype=np.float64)


def build_axis_sequential_waypoints(
    start_q: Sequence[float],
    target_q: Sequence[float],
    *,
    atol: float = 1e-9,
) -> list[np.ndarray]:
    """Build waypoints that move J1..Jn one axis at a time."""
    start = np.asarray(start_q, dtype=np.float64).reshape(-1)
    target = np.asarray(target_q, dtype=np.float64).reshape(-1)
    if start.shape != target.shape:
        raise ValueError(f"start_q shape {start.shape} does not match target_q shape {target.shape}")

    current = start.copy()
    waypoints: list[np.ndarray] = []
    for idx in range(target.size):
        if abs(float(current[idx] - target[idx])) <= atol:
            continue
        current = current.copy()
        current[idx] = target[idx]
        waypoints.append(current.copy())
    return waypoints


def build_motion_waypoints(
    start_q: Sequence[float],
    target_q: Sequence[float],
    *,
    strategy: str = MOVE_STRATEGY_DIRECT,
) -> list[np.ndarray]:
    """Build real-robot motion waypoints for ``direct`` or ``axis-sequential`` strategy."""
    target = np.asarray(target_q, dtype=np.float64).reshape(-1)
    if strategy == MOVE_STRATEGY_AXIS_SEQUENTIAL:
        return build_axis_sequential_waypoints(start_q, target)
    if strategy == MOVE_STRATEGY_DIRECT:
        return [target.copy()]
    raise ValueError(f"Unknown move strategy: {strategy}")


@dataclass(frozen=True)
class ControllerConfigSnapshot:
    """Original controller settings captured before dynamics/sim configuration."""

    tcp_load: tuple[float, list[float]] | None = None
    tcp_offset: list[float] | None = None
    gravity_direction: list[float] | None = None
    report_tau_or_i: int | None = None
    self_collision_detection: bool | None = None


def _capture_controller_snapshot(arm: Any) -> ControllerConfigSnapshot:
    tcp_load: tuple[float, list[float]] | None = None
    raw_load = getattr(arm, "tcp_load", None)
    if (
        isinstance(raw_load, (list, tuple))
        and len(raw_load) >= 2
        and isinstance(raw_load[1], (list, tuple))
        and len(raw_load[1]) >= 3
    ):
        try:
            weight = float(raw_load[0])
            com = [float(x) for x in raw_load[1][:3]]
            if math.isfinite(weight) and all(math.isfinite(v) for v in com):
                tcp_load = (weight, com)
        except (TypeError, ValueError):
            tcp_load = None

    tcp_offset: list[float] | None = None
    raw_offset = getattr(arm, "tcp_offset", None)
    if isinstance(raw_offset, (list, tuple)) and len(raw_offset) >= 6:
        try:
            vals = [float(x) for x in raw_offset[:6]]
            if all(math.isfinite(v) for v in vals):
                tcp_offset = vals
        except (TypeError, ValueError):
            tcp_offset = None

    gravity_direction: list[float] | None = None
    raw_grav = getattr(arm, "gravity_direction", None)
    if isinstance(raw_grav, (list, tuple)) and len(raw_grav) >= 3:
        try:
            vals = [float(x) for x in raw_grav[:3]]
            if all(math.isfinite(v) for v in vals):
                gravity_direction = vals
        except (TypeError, ValueError):
            gravity_direction = None

    report_tau_or_i: int | None = None
    tau_getter = getattr(arm, "get_report_tau_or_i", None)
    if callable(tau_getter):
        try:
            res = tau_getter()
            if isinstance(res, tuple) and len(res) == 2 and _strict_int(res[0]) == 0:
                report_tau_or_i = _strict_int(res[1])
        except Exception:
            report_tau_or_i = None

    self_collision = read_self_collision_detection_flag(arm)

    return ControllerConfigSnapshot(
        tcp_load=tcp_load,
        tcp_offset=tcp_offset,
        gravity_direction=gravity_direction,
        report_tau_or_i=report_tau_or_i,
        self_collision_detection=self_collision,
    )


def _describe_unrestored_config(
    snap: ControllerConfigSnapshot,
    *,
    mod_dyn: bool,
    mod_off: bool,
    mod_sc: bool,
) -> list[str]:
    """Enumerate every controller setting modified by the session with its pre-session value."""
    items: list[str] = []
    if mod_sc:
        val = "unreadable" if snap.self_collision_detection is None else repr(snap.self_collision_detection)
        items.append(f"unrestored self_collision_detection (original={val})")
    if mod_off:
        val = "unreadable" if snap.tcp_offset is None else repr(list(snap.tcp_offset))
        items.append(f"unrestored tcp_offset (original={val})")
    if mod_dyn:
        grav = "unreadable" if snap.gravity_direction is None else repr(list(snap.gravity_direction))
        load = "unreadable" if snap.tcp_load is None else repr(snap.tcp_load)
        tau_i = "unreadable" if snap.report_tau_or_i is None else repr(snap.report_tau_or_i)
        items.append(f"unrestored gravity_direction (original={grav})")
        items.append(f"unrestored tcp_load (original={load})")
        items.append(f"unrestored report_tau_or_i (original={tau_i})")
    return items


class RealRobotSession:
    """Controlled xArm SDK session for slow position holds and torque sampling."""

    _stopped: bool = False
    _stop_requested_by_session: bool = False
    _ready_established: bool = False
    _modified_dynamics: bool = False
    _modified_tcp_offset: bool = False
    _modified_self_collision: bool = False
    _sim_collision_active: bool = False
    _sim_collision_sim_requested: bool = False
    _sim_collision_sc_requested: bool = False
    _sim_collision_c22_stopped: bool = False

    def __init__(
        self,
        ip: str,
        *,
        dof: int = 6,
        home_qpos: Sequence[float] | None = None,
        is_radian: bool = True,
        motion_mode: int = MODE_POSITION,
        robot_key: str | None = None,
    ) -> None:
        """Connect to ``ip``; with ``robot_key`` the controller model (axis + device_type) must match it."""
        try:
            from xarm.wrapper import XArmAPI
        except ImportError as exc:
            raise RuntimeError("xarm-python-sdk ('xarm') is required to connect to an xArm controller") from exc

        self.ip = ip
        self.dof = int(dof)
        self.home_qpos = np.asarray(
            home_qpos if home_qpos is not None else np.zeros(self.dof, dtype=np.float64),
            dtype=np.float64,
        )
        self._motion_mode = motion_mode
        self._robot_key = canonical_robot_key(robot_key) if robot_key is not None else None
        self.read_only = True
        self._motion_approval: MotionApproval | None = None
        self._sim_approval: ControllerSimApproval | None = None
        self._config_snapshot: ControllerConfigSnapshot | None = None
        self._stopped = False
        self._stop_requested_by_session = False
        self._ready_established = False
        self._modified_dynamics = False
        self._modified_tcp_offset = False
        self._modified_self_collision = False
        self._sim_collision_active = False
        self._sim_collision_sim_requested = False
        self._sim_collision_sc_requested = False
        self._sim_collision_c22_stopped = False
        self.arm = XArmAPI(ip, is_radian=is_radian)
        time.sleep(0.5)
        if not self.arm.connected:
            try:
                self.arm.disconnect()
            except Exception:
                pass
            raise ConnectionError(f"Failed to connect to xArm at {ip}")
        if robot_key is not None:
            from ..safety import verify_controller_robot

            try:
                verify_controller_robot(self.arm, robot_key)
            except Exception:
                try:
                    self.arm.disconnect()
                except Exception:
                    pass
                raise

    @property
    def motion_unlocked(self) -> bool:
        """True only when hardware motion is unlocked with a ``dynamics-hardware-check`` MotionApproval."""
        return (not getattr(self, "read_only", True)) and (getattr(self, "_motion_approval", None) is not None)

    @property
    def simulation_unlocked(self) -> bool:
        """True when controller internal simulation is authorized with a ``ControllerSimApproval``."""
        return getattr(self, "_sim_approval", None) is not None

    def unlock_motion(self, approval: MotionApproval) -> None:
        """Unlock physical configuration and motion with an unforgeable ``dynamics-hardware-check`` token."""
        if not isinstance(approval, MotionApproval):
            raise SafetyGateError("unlock_motion requires a valid MotionApproval token")
        if approval.scope != "dynamics-hardware-check":
            raise SafetyGateError(
                f"approval scope {approval.scope!r} cannot unlock RealRobotSession "
                "(expected 'dynamics-hardware-check')"
            )
        robot_key = getattr(self, "_robot_key", None)
        if robot_key is not None and canonical_robot_key(robot_key) != approval.robot:
            raise SafetyGateError(f"approval robot {approval.robot!r} does not match session {robot_key!r}")
        assert_controller_healthy(self.arm)
        self._motion_approval = approval
        self.read_only = False

    def unlock_controller_sim(self, approval: ControllerSimApproval) -> None:
        """Authorize controller simulation mode without unlocking physical motion."""
        if not isinstance(approval, ControllerSimApproval):
            raise SafetyGateError("unlock_controller_sim requires a valid ControllerSimApproval token")
        robot_key = getattr(self, "_robot_key", None)
        if robot_key is not None and canonical_robot_key(robot_key) != approval.robot:
            raise SafetyGateError(f"approval robot {approval.robot!r} does not match session {robot_key!r}")
        assert_controller_healthy(self.arm)
        self._sim_approval = approval

    def _require_config_write(self, action: str, *, allow_sim: bool = False) -> None:
        if self.motion_unlocked:
            return
        if allow_sim and self.simulation_unlocked:
            return
        flag = "--confirm-controller-sim or --confirm-real" if allow_sim else "--confirm-real"
        raise SafetyGateError(f"{action} refused: session is read-only ({flag} approval required)")

    def _require_motion_authorized(self, action: str) -> None:
        sim_collision_active = bool(getattr(self, "_sim_collision_active", False))
        if self.motion_unlocked:
            if sim_collision_active:
                assert_controller_in_simulation_mode(self.arm, action=action)
                _assert_self_collision_enabled(self.arm, action=action)
            return
        if self.simulation_unlocked:
            assert_controller_in_simulation_mode(self.arm, action=action)
            if sim_collision_active:
                _assert_self_collision_enabled(self.arm, action=action)
            return
        raise SafetyGateError(
            f"{action} refused: session is read-only; "
            "unlock_motion() or unlock_controller_sim() required"
        )

    def _ensure_ready(
        self,
        mode: int | None = None,
        *,
        allow_stop: bool | None = None,
        require_simulation: bool = False,
        allow_sim_transition: bool = False,
    ) -> None:
        if self.motion_unlocked:
            effective_require_sim = bool(
                require_simulation
                or ((not allow_sim_transition) and getattr(self, "_sim_collision_active", False))
            )
        elif self.simulation_unlocked:
            effective_require_sim = bool(require_simulation or (not allow_sim_transition))
        else:
            raise SafetyGateError(
                "ensure_ready refused: session is read-only; "
                "unlock_motion() or unlock_controller_sim() required"
            )
        arm = self.arm
        if allow_stop is None:
            allow_stop = not (
                bool(getattr(self, "_ready_established", False))
                or bool(getattr(self, "_stopped", False))
            )
        if not allow_stop and bool(getattr(self, "_stopped", False)):
            raise SafetyGateError("session is in STOP state; refusing to re-enable automatically")
        try:
            assert_controller_healthy(arm, reject_stop=not allow_stop)
        except SafetyGateError as exc:
            if not allow_stop and "STOP state (4)" in str(exc):
                self._stopped = True
            raise SafetyGateError(f"controller is not healthy ({exc}; {format_arm_status(arm)})") from exc
        selected_mode = mode if mode is not None else self._motion_mode
        prepare_arm_for_motion(
            arm,
            mode=selected_mode,
            dof=getattr(self, "dof", None),
            label=f"set_mode({selected_mode})/set_state(0)",
            allow_initial_stop=allow_stop,
            require_simulation=effective_require_sim,
        )
        self._ready_established = True

    def ensure_ready(
        self,
        mode: int | None = None,
        *,
        allow_stop: bool | None = None,
        require_simulation: bool = False,
    ) -> None:
        """Enable an already healthy controller without clearing faults or rejecting initial stop states."""
        self._ensure_ready(
            mode,
            allow_stop=allow_stop,
            require_simulation=require_simulation,
            allow_sim_transition=False,
        )

    def _apply_dynamics_config(self, *, clear_tcp_offset: bool = False) -> None:
        if getattr(self, "_config_snapshot", None) is None:
            self._config_snapshot = _capture_controller_snapshot(self.arm)
        self._motion_mode = MODE_POSITION
        self.ensure_ready(MODE_POSITION)
        arm = self.arm
        if clear_tcp_offset:
            _check_config_code("set_tcp_offset(0)", arm.set_tcp_offset([0, 0, 0, 0, 0, 0]))
            self._modified_tcp_offset = True
            self.ensure_ready(MODE_POSITION)
        _check_config_code("set_gravity_direction", arm.set_gravity_direction(DEFAULT_GRAVITY_DIRECTION))
        self._modified_dynamics = True
        # Controller leaves ready state after gravity-direction / load updates on xArm firmware.
        self.ensure_ready(MODE_POSITION)
        _check_config_code("set_tcp_load(0)", arm.set_tcp_load(0, [0, 0, 0]))
        self.ensure_ready(MODE_POSITION)
        _check_config_code("set_report_tau_or_i(0)", arm.set_report_tau_or_i(0))

    def configure_for_dynamics(self, *, clear_tcp_offset: bool = False) -> None:
        """Position mode, bare flange (tcp_load=0), and torque reporting in Nm."""
        self._require_config_write("configure_for_dynamics", allow_sim=False)
        self._apply_dynamics_config(clear_tcp_offset=clear_tcp_offset)

    def configure_for_simulation_collision_check(
        self,
        *,
        simulation_timeout_s: float = SIMULATION_SWITCH_TIMEOUT_S,
        self_collision_timeout_s: float = 2.0,
    ) -> None:
        """Enable controller simulation mode and self-collision detection without modifying tool/dynamics config."""
        self._require_config_write("configure_for_simulation_collision_check", allow_sim=True)
        if not self.simulation_unlocked:
            raise SafetyGateError(
                "configure_for_simulation_collision_check refused: ControllerSimApproval required"
            )
        self._motion_mode = MODE_POSITION
        self._sim_collision_active = False
        self._sim_collision_sim_requested = False
        self._sim_collision_sc_requested = False
        self._sim_collision_c22_stopped = False

        before = read_controller_settings(self.arm)
        if before.simulation_robot is None:
            raise SafetyGateError(
                "cannot read initial is_simulation_robot state; refusing to configure simulation collision check"
            )
        if before.self_collision_detection is None:
            raise SafetyGateError(
                "cannot read initial self_collision_detection state (self_collision_params missing or invalid); "
                "refusing to modify self-collision switch"
            )

        arm = self.arm
        if before.simulation_robot is True:
            self.ensure_ready(MODE_POSITION, require_simulation=True)
            self._sim_collision_active = True
        else:
            self._ensure_ready(MODE_POSITION, allow_sim_transition=True)
            self._sim_collision_active = True
            self._sim_collision_sim_requested = True
            _check_config_code("set_simulation_robot(True)", arm.set_simulation_robot(on_off=True))
            self.wait_for_simulation_robot(True, timeout_s=simulation_timeout_s)

        current_sc = read_self_collision_detection_flag(arm)
        if current_sc is False:
            self._sim_collision_sc_requested = True
            _check_config_code(
                "set_self_collision_detection(True)",
                arm.set_self_collision_detection(True),
            )
        self.wait_for_self_collision_detection(True, timeout_s=self_collision_timeout_s)

    def _check_sim_cleanup_entry_state(
        self,
        arm: Any,
        *,
        require_sim: bool,
    ) -> tuple[bool, bool, list[str]]:
        """Inspect controller STOP/invalid-state and simulation flag before cleanup writes.

        Returns ``(was_stopped_or_invalid, sim_lost, problems)``. Normal cleanup's own
        ``set_state(4)`` happens after this check and never triggers false positives; a
        deliberate ``session.stop()`` (e.g. Ctrl-C) still blocks ready restore without
        misreporting an external STOP, whereas invalid ``get_state()`` responses, external
        STOP (state 4), or lost simulation mode are always recorded in ``problems``.
        """
        entry_problems: list[str] = []
        session_stopped = bool(getattr(self, "_stopped", False))
        stop_by_session = bool(getattr(self, "_stop_requested_by_session", False))
        c22_stopped = bool(getattr(self, "_sim_collision_c22_stopped", False))
        live_err = _strict_int(getattr(arm, "error_code", 0))
        expected_c22_stop = bool(
            getattr(self, "_sim_collision_active", False)
            and (c22_stopped or live_err == 22)
        )
        live_blocked, state_reason = _inspect_controller_stop_state(arm)
        was_stopped_before_cleanup = session_stopped or live_blocked
        if live_blocked:
            if state_reason == "controller is in STOP state (4)":
                self._stopped = True
                if not stop_by_session and not expected_c22_stop:
                    entry_problems.append(
                        "controller entered STOP state (4) before cleanup; keeping STOP and skipping ready restore"
                    )
            else:
                entry_problems.append(
                    f"controller state invalid before cleanup ({state_reason}); keeping STOP and skipping ready restore"
                )
        elif session_stopped and not stop_by_session and not expected_c22_stop:
            entry_problems.append(
                "controller entered STOP state (4) earlier in session; keeping STOP and skipping ready restore"
            )

        sim_on_entry = read_simulation_robot_flag(arm)
        sim_lost_before_cleanup = bool(require_sim) and (sim_on_entry is not True)
        if sim_lost_before_cleanup:
            raw_sim = getattr(arm, "is_simulation_robot", None)
            entry_problems.append(
                f"controller lost simulation mode before cleanup (is_simulation_robot={raw_sim!r}); "
                "keeping STOP and skipping ready restore"
            )
        return was_stopped_before_cleanup, sim_lost_before_cleanup, entry_problems

    def finish_simulation_collision_check(
        self,
        before: ControllerSettings,
        *,
        simulation_timeout_s: float = SIMULATION_SWITCH_TIMEOUT_S,
        settle_timeout_s: float = 2.0,
        leave_simulation: bool = True,
        restore_self_collision: bool = True,
        restore_ready: bool = True,
    ) -> list[str]:
        """Leave simulation mode (if entered by this session), restore self-collision, and verify readback."""
        self._require_config_write("finish_simulation_collision_check", allow_sim=True)
        if not self.simulation_unlocked:
            raise SafetyGateError(
                "finish_simulation_collision_check refused: ControllerSimApproval required"
            )
        arm = self.arm
        started = bool(
            getattr(self, "_sim_collision_active", False)
            or getattr(self, "_sim_collision_sim_requested", False)
            or getattr(self, "_sim_collision_sc_requested", False)
        )
        problems: list[str] = []
        if before.simulation_robot is None:
            problems.append("simulation_robot initial value is unreadable; skipping simulation mode change")
        if before.self_collision_detection is None:
            problems.append("self_collision_detection initial value is unreadable; skipping self-collision restore")

        do_leave_sim = False
        did_ready_wait = False
        if started:
            require_sim = bool(
                getattr(self, "_sim_collision_sim_requested", False)
                or getattr(self, "_sim_collision_active", False)
            )
            was_stopped_before_cleanup, sim_lost_before_cleanup, entry_problems = (
                self._check_sim_cleanup_entry_state(arm, require_sim=require_sim)
            )
            problems.extend(entry_problems)
            do_leave_sim = (
                bool(leave_simulation)
                and bool(getattr(self, "_sim_collision_sim_requested", False))
                and (before.simulation_robot is False)
            )
            did_write_sc = False
            if do_leave_sim:
                try:
                    stop_code = _strict_int(arm.set_state(REPORT_STATE_STOPPING))
                    if stop_code is None or stop_code != 0:
                        problems.append(f"set_state(4) returned {stop_code!r}")
                except Exception as exc:
                    problems.append(f"set_state(4) raised {exc}")
                try:
                    _check_config_code("set_simulation_robot(False)", arm.set_simulation_robot(on_off=False))
                    self.wait_for_simulation_robot(False, timeout_s=simulation_timeout_s)
                except Exception as exc:
                    problems.append(f"leaving simulation mode failed: {exc}")
            if (
                restore_self_collision
                and before.self_collision_detection is not None
                and (bool(getattr(self, "_sim_collision_sc_requested", False)) or do_leave_sim)
            ):
                current_sc = read_self_collision_detection_flag(arm)
                if current_sc != before.self_collision_detection or (
                    bool(getattr(self, "_sim_collision_sc_requested", False))
                    and before.self_collision_detection is False
                ):
                    try:
                        _check_config_code(
                            f"set_self_collision_detection({before.self_collision_detection})",
                            arm.set_self_collision_detection(before.self_collision_detection),
                        )
                        did_write_sc = True
                    except Exception as exc:
                        problems.append(f"restoring self-collision detection failed: {exc}")
            if (
                restore_ready
                and (do_leave_sim or did_write_sc)
                and not problems
                and not was_stopped_before_cleanup
                and not sim_lost_before_cleanup
            ):
                try:
                    self._ensure_ready(MODE_POSITION, allow_stop=True, allow_sim_transition=True)
                    did_ready_wait = True
                except Exception as exc:
                    problems.append(f"post-sim ready restore failed: {exc}")
            self._sim_collision_active = False
            self._sim_collision_sim_requested = False
            self._sim_collision_sc_requested = False
            self._sim_collision_c22_stopped = False

        deadline = time.monotonic() + (max(0.0, settle_timeout_s) if started else 0.0)
        changes = controller_settings_changes(before, read_controller_settings(arm))
        if started and do_leave_sim and settle_timeout_s > 0.0 and not did_ready_wait and not changes:
            time.sleep(min(0.2, float(settle_timeout_s)))
            changes = controller_settings_changes(before, read_controller_settings(arm))
        while changes and time.monotonic() < deadline:
            time.sleep(SETTLE_POLL_S)
            changes = controller_settings_changes(before, read_controller_settings(arm))
        return problems + changes

    def restore_controller_config(self, *, preserve_stop: bool = False) -> list[str]:
        """Restore controller load/offset/gravity/collision settings captured before configuration."""
        snap: ControllerConfigSnapshot | None = getattr(self, "_config_snapshot", None)
        if snap is None:
            return []
        mod_dyn = bool(getattr(self, "_modified_dynamics", False))
        mod_off = bool(getattr(self, "_modified_tcp_offset", False))
        mod_sc = bool(getattr(self, "_modified_self_collision", False))
        if not (mod_dyn or mod_off or mod_sc):
            return []
        errors: list[str] = []
        arm = self.arm
        unrestored = _describe_unrestored_config(snap, mod_dyn=mod_dyn, mod_off=mod_off, mod_sc=mod_sc)
        if preserve_stop or bool(getattr(self, "_stopped", False)):
            errors.append(
                f"skipped controller config restore to preserve STOP state ({format_arm_status(arm)})"
            )
            errors.extend(unrestored)
            return errors
        try:
            err_code, warn_code = _read_err_warn(arm)
        except Exception as exc:
            errors.append(
                f"skipped controller config restore because reading error/warning failed ({exc})"
            )
            errors.extend(unrestored)
            return errors
        if err_code != 0 or warn_code != 0:
            errors.append(
                f"skipped controller config restore because controller has error/warning ({format_arm_status(arm)})"
            )
            errors.extend(unrestored)
            return errors
        stopped_or_invalid, state_reason = _inspect_controller_stop_state(arm)
        if stopped_or_invalid:
            if state_reason == "controller is in STOP state (4)":
                errors.append(
                    f"skipped controller config restore to preserve STOP state ({format_arm_status(arm)})"
                )
            else:
                errors.append(
                    "skipped controller config restore because controller state is unreadable/invalid "
                    f"({state_reason}; {format_arm_status(arm)})"
                )
            errors.extend(unrestored)
            return errors

        def _try_restore(label: str, fn) -> None:
            try:
                code = fn()
                parsed = _strict_int(code)
                if parsed is None or parsed != 0:
                    errors.append(f"{label} returned {code}")
            except Exception as exc:
                errors.append(f"{label} raised {exc}")

        if mod_sc:
            if snap.self_collision_detection is None:
                errors.append("unrestored self_collision_detection (original=unreadable)")
            else:
                _try_restore(
                    f"set_self_collision_detection({snap.self_collision_detection})",
                    lambda: arm.set_self_collision_detection(snap.self_collision_detection),
                )
        if mod_off:
            if snap.tcp_offset is None:
                errors.append("unrestored tcp_offset (original=unreadable)")
            else:
                _try_restore("restore set_tcp_offset", lambda: arm.set_tcp_offset(list(snap.tcp_offset)))
                try:
                    self.ensure_ready(MODE_POSITION)
                except Exception as exc:
                    errors.append(f"ensure_ready after set_tcp_offset failed: {exc}")
        if mod_dyn:
            if snap.gravity_direction is None:
                errors.append("unrestored gravity_direction (original=unreadable)")
            else:
                _try_restore(
                    "restore set_gravity_direction",
                    lambda: arm.set_gravity_direction(list(snap.gravity_direction)),
                )
                try:
                    self.ensure_ready(MODE_POSITION)
                except Exception as exc:
                    errors.append(f"ensure_ready after set_gravity_direction failed: {exc}")
            if snap.tcp_load is None:
                errors.append("unrestored tcp_load (original=unreadable)")
            else:
                weight, com = snap.tcp_load
                _try_restore("restore set_tcp_load", lambda: arm.set_tcp_load(weight, list(com)))
                try:
                    self.ensure_ready(MODE_POSITION)
                except Exception as exc:
                    errors.append(f"ensure_ready after set_tcp_load failed: {exc}")
            if snap.report_tau_or_i is None:
                errors.append("unrestored report_tau_or_i (original=unreadable)")
            else:
                _try_restore(
                    f"restore set_report_tau_or_i({snap.report_tau_or_i})",
                    lambda: arm.set_report_tau_or_i(snap.report_tau_or_i),
                )
        self._modified_dynamics = False
        self._modified_tcp_offset = False
        self._modified_self_collision = False
        return errors

    def disable_simulation_robot(
        self,
        *,
        simulation_timeout_s: float = SIMULATION_SWITCH_TIMEOUT_S,
        restore_ready: bool = True,
    ) -> list[str]:
        """Flush queued virtual motion, leave simulation mode, and optionally restore ready state."""
        self._require_config_write("disable_simulation_robot", allow_sim=True)
        if not self.simulation_unlocked:
            raise SafetyGateError("disable_simulation_robot refused: ControllerSimApproval required")
        if not bool(getattr(self, "_sim_collision_sim_requested", False)):
            return []
        errors: list[str] = []
        arm = self.arm
        was_stopped_before_cleanup, sim_lost_before_cleanup, entry_errors = (
            self._check_sim_cleanup_entry_state(arm, require_sim=True)
        )
        errors.extend(entry_errors)
        try:
            stop_code = _strict_int(arm.set_state(REPORT_STATE_STOPPING))
            if stop_code is None or stop_code != 0:
                errors.append(f"set_state(4) returned {stop_code!r}")
        except Exception as exc:
            errors.append(f"set_state(4) raised {exc}")
        try:
            disable_code = _strict_int(arm.set_simulation_robot(on_off=False))
            if disable_code is None or disable_code != 0:
                errors.append(f"set_simulation_robot(False) returned {disable_code!r}")
            self.wait_for_simulation_robot(False, timeout_s=simulation_timeout_s)
        except Exception as exc:
            errors.append(str(exc))
        if read_simulation_robot_flag(arm) is False:
            self._sim_collision_sim_requested = False
        if (
            restore_ready
            and not errors
            and not was_stopped_before_cleanup
            and not sim_lost_before_cleanup
        ):
            try:
                self._ensure_ready(MODE_POSITION, allow_stop=True, allow_sim_transition=True)
            except Exception as exc:
                errors.append(f"post-sim ready restore failed: {exc}")
        time.sleep(0.2)
        return errors

    def wait_for_self_collision_detection(
        self,
        enabled: bool,
        *,
        timeout_s: float = 2.0,
        poll_s: float = SETTLE_POLL_S,
    ) -> None:
        """Wait until the controller report stream confirms ``self_collision_detection``."""
        expected = bool(enabled)
        deadline = time.monotonic() + max(0.0, timeout_s)
        current = read_self_collision_detection_flag(self.arm)
        while current is not expected:
            if time.monotonic() >= deadline:
                raise SafetyGateError(
                    f"self_collision_detection did not confirm {expected} within {timeout_s:.1f} s "
                    f"(readback={current!r}); refusing motion"
                )
            time.sleep(poll_s)
            current = read_self_collision_detection_flag(self.arm)

    def wait_for_simulation_robot(
        self,
        enabled: bool,
        *,
        timeout_s: float = SIMULATION_SWITCH_TIMEOUT_S,
        poll_s: float = SETTLE_POLL_S,
    ) -> None:
        """Wait until the controller report stream confirms ``is_simulation_robot``."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        while read_simulation_robot_flag(self.arm) != bool(enabled):
            if time.monotonic() >= deadline:
                self.arm.set_state(REPORT_STATE_STOPPING)
                raise RuntimeError(
                    f"simulation robot did not switch to {bool(enabled)} within {timeout_s:.1f} s; controller stopped"
                )
            time.sleep(poll_s)

    def print_config(self) -> None:
        arm = self.arm
        print(f"SDK firmware   : {arm.version}")
        code, reported_state = arm.get_state()
        gs = f"{reported_state}" if code == 0 else f"err({code})"
        print(f"robot state    : {arm.state} (report; 4=stop)  get_state()={gs}")
        print(f"robot mode     : {arm.mode} (report; 0=position)")
        print(f"error/warn     : {arm.error_code} / {arm.warn_code}")
        print(f"tcp_offset     : {list(arm.tcp_offset)}")
        print(f"tcp_load       : {arm.tcp_load}")
        print(f"gravity_dir    : {list(arm.gravity_direction)}")
        code, tau_or_i = arm.get_report_tau_or_i()
        if code == 0:
            print(f"report_tau_or_i: {tau_or_i} (0=torque Nm)")

    def get_joint_states(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raw = self.arm.get_joint_states(is_radian=True, num=3)
        if not isinstance(raw, tuple) or len(raw) != 2:
            raise RuntimeError(f"invalid get_joint_states response: {type(raw).__name__}")
        code, states = raw
        if not isinstance(code, (int, np.integer)) or isinstance(code, bool):
            raise RuntimeError(f"invalid get_joint_states code: {code!r}")
        if int(code) != 0:
            raise RuntimeError(f"get_joint_states failed with code {code}")
        if not isinstance(states, (tuple, list)) or len(states) != 3:
            raise RuntimeError(f"invalid get_joint_states payload: {type(states).__name__}")
        pos = _validate_joint_vector(states[0], dof=self.dof, exact_length=False, label="joint positions")
        vel = _validate_joint_vector(states[1], dof=self.dof, exact_length=False, label="joint velocities")
        effort = _validate_joint_vector(states[2], dof=self.dof, exact_length=False, label="joint efforts")
        return pos, vel, effort

    def get_joints_torque(self) -> np.ndarray | None:
        """Read direct joint torque API when available."""
        getter = getattr(self.arm, "get_joints_torque", None)
        if getter is None:
            return None
        code, tau = getter()
        if code != 0:
            return None
        return np.asarray(tau[: self.dof], dtype=np.float64)

    def get_joint_currents(self) -> np.ndarray:
        """Read per-joint servo current from the SDK report stream."""
        return np.asarray(self.arm.currents[: self.dof], dtype=np.float64)

    def read_joint_currents(self) -> np.ndarray | None:
        """``get_joint_currents``, or None when the SDK has no finite current telemetry."""
        try:
            current = self.get_joint_currents()
        except (AttributeError, TypeError, ValueError):
            return None
        if current.shape != (self.dof,) or not np.all(np.isfinite(current)):
            return None
        return current

    def wait_until_settled(
        self,
        *,
        vel_tol: float = VEL_TOL_RAD_S,
        timeout_s: float = SETTLE_TIMEOUT_S,
        poll_s: float = SETTLE_POLL_S,
    ) -> RealRobotSample:
        deadline = time.monotonic() + timeout_s
        last_sample: RealRobotSample | None = None
        while time.monotonic() < deadline:
            q, qvel, tau = self.get_joint_states()
            last_sample = RealRobotSample(q=q, qvel=qvel, tau=tau, settled=False)
            if float(np.abs(qvel).max()) <= vel_tol:
                last_sample.settled = True
                return last_sample
            time.sleep(poll_s)
        if last_sample is None:
            raise RuntimeError("No joint state samples received")
        return last_sample

    def collect_hold_samples(
        self,
        *,
        duration_s: float = 3.0,
        poll_s: float = SETTLE_POLL_S,
        vel_tol: float = VEL_TOL_RAD_S,
    ) -> RealRobotSample:
        """Collect steady-state samples over ``duration_s`` and return mean/median/std/min/max."""
        deadline = time.monotonic() + max(0.0, duration_s)
        qs: list[np.ndarray] = []
        qvels: list[np.ndarray] = []
        efforts: list[np.ndarray] = []
        direct_torques: list[np.ndarray] = []
        currents: list[np.ndarray] = []

        while True:
            q, qvel, tau = self.get_joint_states()
            qs.append(q)
            qvels.append(qvel)
            efforts.append(tau)
            tau_direct = self.get_joints_torque()
            if tau_direct is not None:
                direct_torques.append(tau_direct)
            current = self.read_joint_currents()
            if current is not None:
                currents.append(current)

            if time.monotonic() >= deadline:
                break
            time.sleep(poll_s)

        q_arr = np.vstack(qs)
        qvel_arr = np.vstack(qvels)
        tau_arr = np.vstack(efforts)
        settled = bool(float(np.abs(qvel_arr).max()) <= vel_tol)
        tau_direct_mean = tau_direct_std = None
        if direct_torques:
            direct_arr = np.vstack(direct_torques)
            tau_direct_mean = direct_arr.mean(axis=0)
            tau_direct_std = direct_arr.std(axis=0)
        current_mean = current_std = None
        if currents:
            current_arr = np.vstack(currents)
            current_mean = current_arr.mean(axis=0)
            current_std = current_arr.std(axis=0)

        return RealRobotSample(
            q=q_arr.mean(axis=0),
            qvel=qvel_arr.mean(axis=0),
            tau=tau_arr.mean(axis=0),
            settled=settled,
            tau_median=np.median(tau_arr, axis=0),
            tau_std=tau_arr.std(axis=0),
            tau_min=tau_arr.min(axis=0),
            tau_max=tau_arr.max(axis=0),
            tau_direct=tau_direct_mean,
            tau_direct_std=tau_direct_std,
            n_samples=len(efforts),
            duration_s=duration_s,
            current=current_mean,
            current_std=current_std,
        )

    def move_to(
        self,
        q: Sequence[float] | npt.NDArray[Any],
        *,
        speed_rad_s: float = DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S,
        wait: bool = True,
        move_strategy: str = MOVE_STRATEGY_DIRECT,
        expected_start_q: Sequence[float] | npt.NDArray[Any] | None = None,
        max_start_drift_rad: float = DEFAULT_MAX_START_DRIFT_RAD,
    ) -> int:
        checked_speed = validate_dynamics_move_speed(speed_rad_s)
        self._require_motion_authorized("move_to")
        limit = float(max_start_drift_rad)
        if not (math.isfinite(limit) and limit >= 0.0):
            raise ValueError("max_start_drift_rad must be finite and >= 0")
        if not wait and move_strategy == MOVE_STRATEGY_AXIS_SEQUENTIAL:
            raise ValueError(
                "move_to(..., wait=False) is not supported with move_strategy='axis-sequential': "
                "subsequent segment start poses cannot be verified asynchronously; use wait=True"
            )
        try:
            target = _validate_joint_vector(q, dof=self.dof, exact_length=True, label="target joint command")
        except RuntimeError as exc:
            raise PreMotionCheckError(str(exc)) from exc
        try:
            q_start_raw, _, _ = self.get_joint_states()
            q_start = _validate_joint_vector(
                q_start_raw,
                dof=self.dof,
                exact_length=True,
                label="secondary joint feedback",
            )
        except Exception as exc:
            raise PreMotionCheckError(f"secondary joint feedback invalid before motion: {exc}") from exc
        expected: np.ndarray | None = None
        if expected_start_q is not None:
            try:
                expected = _validate_joint_vector(
                    expected_start_q,
                    dof=self.dof,
                    exact_length=True,
                    label="expected start joint pose",
                )
            except RuntimeError as exc:
                raise PreMotionCheckError(str(exc)) from exc
            drift = float(np.max(np.abs(q_start - expected)))
            if not (drift <= limit):
                raise PreMotionCheckError(
                    f"arm drifted before motion start: max joint drift {math.degrees(drift):.2f} deg "
                    f"({drift:.4f} rad) exceeds limit {math.degrees(limit):.2f} deg ({limit:.4f} rad)"
                )
        waypoints = build_motion_waypoints(q_start, target, strategy=move_strategy)
        if not waypoints:
            self._require_motion_authorized("move_to no-op")
            return 0
        if not wait and len(waypoints) > 1:
            raise ValueError(
                f"move_to(..., wait=False) is not supported for multi-waypoint motion "
                f"({len(waypoints)} waypoints); use wait=True"
            )

        sim_only = (not self.motion_unlocked) and self.simulation_unlocked
        for i, waypoint in enumerate(waypoints, start=1):
            self._require_motion_authorized(f"move_to waypoint {i}/{len(waypoints)}")
            self.ensure_ready(MODE_POSITION, require_simulation=sim_only)
            self._require_motion_authorized(f"move_to waypoint {i}/{len(waypoints)} post-ready")
            try:
                q_live_raw, _, _ = self.get_joint_states()
                q_live = _validate_joint_vector(
                    q_live_raw,
                    dof=self.dof,
                    exact_length=True,
                    label=f"post-ready joint feedback (waypoint {i}/{len(waypoints)})",
                )
            except Exception as exc:
                raise PreMotionCheckError(
                    f"post-ready joint feedback invalid before waypoint {i}/{len(waypoints)}: {exc}",
                    step_index=i,
                ) from exc
            refs: list[tuple[str, np.ndarray]] = []
            if i == 1:
                refs.append(("initial read", q_start))
                if expected is not None:
                    refs.append(("expected start", expected))
            else:
                refs.append((f"previous waypoint {i - 1}", waypoints[i - 2]))
            for ref_label, ref_q in refs:
                drift = float(np.max(np.abs(q_live - ref_q)))
                if not (math.isfinite(drift) and drift <= limit):
                    raise PreMotionCheckError(
                        f"arm drifted during ready wait before waypoint {i}/{len(waypoints)} "
                        f"(vs {ref_label}): max joint drift {math.degrees(drift):.2f} deg "
                        f"({drift:.4f} rad) exceeds limit {math.degrees(limit):.2f} deg ({limit:.4f} rad)",
                        step_index=i,
                    )
            self._require_motion_authorized(f"move_to waypoint {i}/{len(waypoints)} pre-send")
            print(
                f"    waypoint {i}/{len(waypoints)} [{move_strategy}] "
                f"speed={checked_speed:.4f} rad/s "
                f"q=[{', '.join(f'{v:.4f}' for v in waypoint)}]"
            )
            code = self.arm.set_servo_angle(
                angle=waypoint.tolist(),
                speed=checked_speed,
                mvtime=0,
                wait=wait,
                is_radian=True,
                radius=None,
            )
            if code != 0:
                try:
                    q_now, _, _ = self.get_joint_states()
                except Exception:
                    q_now = None
                actual = "unknown" if q_now is None else list(np.asarray(q_now, dtype=np.float64))
                raise RobotMotionError(
                    f"set_servo_angle failed code={code} waypoint {i}/{len(waypoints)} "
                    f"move_strategy={move_strategy} target_q={target.tolist()} "
                    f"waypoint_q={waypoint.tolist()} actual_q={actual} {format_arm_status(self.arm)}",
                    code=code,
                    waypoint_index=i,
                    waypoint_count=len(waypoints),
                    target_q=target,
                    waypoint_q=waypoint,
                    actual_q=q_now,
                )
            self._require_motion_authorized(f"move_to waypoint {i}/{len(waypoints)} post-move")
            if wait:
                stopped_or_invalid, state_reason = _inspect_controller_stop_state(self.arm)
                if stopped_or_invalid:
                    if state_reason == "controller is in STOP state (4)":
                        self._stopped = True
                    # Preserve normal self-collision error_code=22 reporting in sim-collision check
                    # so run_sim_collision_chain() records error_code=22 and writes the CSV report
                    # instead of crashing on an unexpected STOP exception.
                    raw_err = _strict_int(getattr(self.arm, "error_code", 0))
                    if (
                        bool(getattr(self, "_sim_collision_active", False))
                        and raw_err == 22
                        and state_reason == "controller is in STOP state (4)"
                    ):
                        self._sim_collision_c22_stopped = True
                        if i == len(waypoints):
                            continue
                        raise RobotMotionError(
                            f"self-collision (error_code=22) at waypoint {i}/{len(waypoints)} "
                            f"({format_arm_status(self.arm)})",
                            code=22,
                            waypoint_index=i,
                            waypoint_count=len(waypoints),
                            target_q=target,
                            waypoint_q=waypoint,
                        )
                    raise SafetyGateError(
                        f"move_to waypoint {i}/{len(waypoints)} post-move check failed: "
                        f"{state_reason} ({format_arm_status(self.arm)})"
                    )
        return 0

    def sample_at_hold(
        self,
        q: Sequence[float] | npt.NDArray[Any],
        *,
        speed_rad_s: float = DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S,
        move_strategy: str = MOVE_STRATEGY_DIRECT,
        post_move_wait_s: float = 1.5,
        sample_duration_s: float = 3.0,
        sample_poll_s: float = SETTLE_POLL_S,
        expected_start_q: Sequence[float] | npt.NDArray[Any] | None = None,
        max_start_drift_rad: float = DEFAULT_MAX_START_DRIFT_RAD,
    ) -> RealRobotSample:
        move_kwargs: dict[str, Any] = {
            "speed_rad_s": speed_rad_s,
            "wait": True,
            "move_strategy": move_strategy,
        }
        if expected_start_q is not None:
            move_kwargs["expected_start_q"] = expected_start_q
            move_kwargs["max_start_drift_rad"] = max_start_drift_rad
        self.move_to(q, **move_kwargs)
        time.sleep(post_move_wait_s)
        settled_sample = self.wait_until_settled()
        stats = self.collect_hold_samples(duration_s=sample_duration_s, poll_s=sample_poll_s)
        stats.settled = bool(settled_sample.settled and stats.settled)
        return stats

    def stop(self) -> None:
        """Send software STOP (state=4) to immediately halt motion and flush queued commands."""
        self._stopped = True
        self._stop_requested_by_session = True
        try:
            self.arm.set_state(REPORT_STATE_STOPPING)
        except Exception:
            pass

    def return_home(
        self,
        *,
        speed_rad_s: float = DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S,
        move_strategy: str = MOVE_STRATEGY_DIRECT,
        expected_start_q: Sequence[float] | npt.NDArray[Any] | None = None,
        max_start_drift_rad: float = DEFAULT_MAX_START_DRIFT_RAD,
    ) -> None:
        move_kwargs: dict[str, Any] = {
            "speed_rad_s": speed_rad_s,
            "wait": True,
            "move_strategy": move_strategy,
        }
        if expected_start_q is not None:
            move_kwargs["expected_start_q"] = expected_start_q
            move_kwargs["max_start_drift_rad"] = max_start_drift_rad
        self.move_to(self.home_qpos, **move_kwargs)
        time.sleep(1.0)

    def disconnect(self) -> None:
        self.arm.disconnect()
