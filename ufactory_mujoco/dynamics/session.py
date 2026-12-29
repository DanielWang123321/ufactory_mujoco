"""Real xArm hardware session helpers for static torque and sim-collision checks.

Unit policy:
  - joint angles q: rad
  - joint speed: rad/s
Aligns with ``XArmAPI(is_radian=True)`` and ``set_servo_angle(..., is_radian=True)``.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from .. import safety as _safety
from .._sdk import MIN_XARM_SDK_VERSION_STR, connect_xarm_sdk, disconnect_xarm_sdk, read_controller_state
from ..calibration import (
    CalibrationError,
    canonical_robot_key,
    get_robot_sn,
    read_tcp_offset_settled,
    wait_for_report_ready,
)
from ..ft_sensor import is_hardware_ft_sensor_enabled
from ..safety import (
    REPORT_STATE_DECEL_STOP,
    REPORT_STATE_IN_MOTION,
    REPORT_STATE_PAUSED,
    REPORT_STATE_SLEEPING,
    REPORT_STATE_STOPPING,
    ControllerSimApproval,
    ControllerStoppedError,
    MotionApproval,
    SafetyGateError,
    _strict_int,
    assert_controller_healthy,
    assert_controller_in_simulation_mode,
    confirm_controller_stopped,
    exit_controller_simulation,
    parse_get_state_response,
    prepare_arm_for_motion,
    read_arm_joint_positions,
    read_err_warn_code,
    read_simulation_robot_flag,
    verify_controller_robot,
)
from ._session_helpers import (
    DEFAULT_GRAVITY_DIRECTION,
    MOVE_STRATEGY_AXIS_SEQUENTIAL,
    MOVE_STRATEGY_DIRECT,
    ControllerConfigSnapshot,
    ControllerSettings,
    PreMotionCheckError,
    RealRobotSample,
    RobotMotionError,
    _capture_controller_snapshot,
    _check_config_code,
    _describe_unrestored_config,
    _float_tuple,
    _parse_tcp_load_flat,
    _parse_tcp_load_nested,
    _read_report_tau_or_i,
    _validate_joint_vector,
    build_motion_waypoints,
    controller_settings_changes,
    read_controller_settings,
    read_self_collision_detection_flag,
)
from .profiles import DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S, validate_dynamics_move_speed

MODE_POSITION = 0

VEL_TOL_RAD_S = 0.01
SETTLE_TIMEOUT_S = 5.0
SETTLE_POLL_S = 0.1
SIMULATION_SWITCH_TIMEOUT_S = 10.0
DEFAULT_MAX_START_DRIFT_RAD: float = math.radians(1.0)


def _tcp_load_matches(
    expected: tuple[float, list[float]] | None,
    actual: tuple[float, list[float]] | None,
) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    return bool(
        np.allclose(
            (expected[0], *expected[1]),
            (actual[0], *actual[1]),
            atol=1e-3,
        )
    )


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
    state, err = read_controller_state(arm, label="get_state()")
    if err is not None or state is None:
        return True, err or "controller state is unreadable"
    if state == REPORT_STATE_STOPPING:
        return True, "controller is in STOP state (4)"
    return False, None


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


def _read_live_error_code(arm: Any) -> int | None:
    """Query live controller error code without relying on stale async report attributes."""
    try:
        err_code, _ = read_err_warn_code(arm)
    except Exception:
        return None
    return err_code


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
) -> list[str]:
    """Return targets whose controller-FK TCP is at or below ``z <= 0`` when ``tcp_offset`` is non-zero."""
    try:
        tcp_offset = read_tcp_offset_settled(arm, timeout_s=timeout_s, poll_s=poll_s)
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


class RealRobotSession:
    """Controlled xArm SDK session for slow position holds and torque sampling."""

    _stopped: bool = False
    _stop_requested_by_session: bool = False
    _motion_outcome_uncertain: bool = False
    _ready_established: bool = False
    _modified_dynamics: bool = False
    _modified_tcp_offset: bool = False
    _modified_dyn_fields: set[str] | None = None
    _uncertain_config_fields: set[str] | None = None
    _sim_collision_active: bool = False
    _sim_collision_sim_requested: bool = False
    _sim_collision_sc_requested: bool = False
    _sim_collision_c22_stopped: bool = False
    _preflight_checked: bool = False
    _preflight_allow_nonzero_load: bool = False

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
        self._motion_outcome_uncertain = False
        self._ready_established = False
        self._modified_dynamics = False
        self._modified_tcp_offset = False
        self._modified_dyn_fields = set()
        self._uncertain_config_fields = set()
        self._sim_collision_active = False
        self._sim_collision_sim_requested = False
        self._sim_collision_sc_requested = False
        self._sim_collision_c22_stopped = False
        self.arm = connect_xarm_sdk(
            ip,
            is_radian=is_radian,
            retry_connect=False,
            pre_check_sleep_s=0.5,
            sleep_fn=time.sleep,
            import_error_cls=RuntimeError,
            connect_error_cls=ConnectionError,
            import_error_msg=(
                f"xarm-python-sdk>={MIN_XARM_SDK_VERSION_STR} ('xarm') is required to connect to an xArm controller"
            ),
            connect_error_msg=f"Failed to connect to xArm at {ip}",
        )
        if robot_key is not None:
            try:
                _safety.verify_controller_robot(self.arm, robot_key)
            except BaseException:
                disconnect_xarm_sdk(self.arm)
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
        verify_controller_robot(self.arm, approval.robot)
        expected_sn = (approval.serial_number or "").strip()
        if not expected_sn:
            raise SafetyGateError("MotionApproval is missing serial_number; refusing to unlock motion")
        try:
            actual_sn = get_robot_sn(self.arm)
        except CalibrationError as exc:
            raise SafetyGateError(f"cannot verify controller serial number for unlock_motion: {exc}") from exc
        if actual_sn != expected_sn:
            raise SafetyGateError(
                f"approval serial_number {expected_sn!r} != connected controller {actual_sn!r}; "
                "refusing to unlock motion"
            )
        if robot_key is None:
            self._robot_key = canonical_robot_key(approval.robot)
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
        verify_controller_robot(self.arm, approval.robot)
        bound_arm = getattr(approval, "_bound_arm", None)
        if bound_arm is not None and bound_arm is not self.arm:
            raise SafetyGateError(
                "ControllerSimApproval is bound to a different controller connection/session; "
                "issue approval on this session's arm"
            )
        try:
            actual_sn: str | None = get_robot_sn(self.arm)
        except CalibrationError:
            actual_sn = None
        if approval.serial_number is not None:
            if actual_sn is None:
                raise SafetyGateError(
                    f"approval requires serial_number {approval.serial_number!r}, "
                    "but connected controller serial number is unreadable"
                )
            if actual_sn != approval.serial_number:
                raise SafetyGateError(
                    f"approval serial_number {approval.serial_number!r} != connected controller {actual_sn!r}; "
                    "refusing controller-sim unlock"
                )
        elif actual_sn is not None:
            raise SafetyGateError(
                f"approval was issued without a serial number, "
                f"but connected controller reports {actual_sn!r}; refusing controller-sim unlock"
            )
        if robot_key is None:
            self._robot_key = canonical_robot_key(approval.robot)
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
            if not allow_stop and isinstance(exc, ControllerStoppedError):
                self._stopped = True
            raise SafetyGateError(f"controller is not healthy ({exc}; {format_arm_status(arm)})") from exc
        selected_mode = mode if mode is not None else self._motion_mode
        try:
            prepare_arm_for_motion(
                arm,
                mode=selected_mode,
                dof=getattr(self, "dof", None),
                label=f"set_mode({selected_mode})/set_state(0)",
                allow_initial_stop=allow_stop,
                require_simulation=effective_require_sim,
            )
        except BaseException as exc:
            if (
                isinstance(exc, ControllerStoppedError)
                or getattr(exc, "_prepare_motion_stopped", False)
                or "controller stopped" in str(exc)
            ):
                self._stopped = True
            raise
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

    def _write_config_field(self, field_name: str, label: str, fn) -> None:
        """Record intent before writing and flag ``field_name`` uncertain on timeout/exception/non-zero code."""
        if field_name == "tcp_offset":
            self._modified_tcp_offset = True
        else:
            self._modified_dynamics = True
            mod_fields = getattr(self, "_modified_dyn_fields", None)
            if mod_fields is None:
                mod_fields = set()
                self._modified_dyn_fields = mod_fields
            mod_fields.add(field_name)
        uncertain = getattr(self, "_uncertain_config_fields", None)
        if uncertain is None:
            uncertain = set()
            self._uncertain_config_fields = uncertain
        try:
            code = fn()
            _check_config_code(label, code)
        except BaseException:
            uncertain.add(field_name)
            raise
        uncertain.discard(field_name)

    def _has_unrestored_dynamics_config(self) -> bool:
        return bool(
            getattr(self, "_modified_dynamics", False)
            or getattr(self, "_modified_tcp_offset", False)
            or (getattr(self, "_modified_dyn_fields", None) or ())
            or (getattr(self, "_uncertain_config_fields", None) or ())
        )

    def _merge_baseline_snapshot(self, live_snap: ControllerConfigSnapshot) -> None:
        existing: ControllerConfigSnapshot | None = getattr(self, "_config_snapshot", None)
        if existing is None or not self._has_unrestored_dynamics_config():
            self._config_snapshot = live_snap
            return
        mod_off = bool(getattr(self, "_modified_tcp_offset", False))
        mod_dyn = bool(getattr(self, "_modified_dynamics", False))
        mod_dyn_fields: set[str] = set(getattr(self, "_modified_dyn_fields", None) or ())
        if mod_dyn and not mod_dyn_fields:
            mod_dyn_fields = {"gravity_direction", "tcp_load", "report_tau_or_i"}
        uncertain: set[str] = set(getattr(self, "_uncertain_config_fields", None) or ())
        touched_off = mod_off or ("tcp_offset" in uncertain)
        touched_dyn = mod_dyn_fields | (uncertain & {"gravity_direction", "tcp_load", "report_tau_or_i"})
        self._config_snapshot = ControllerConfigSnapshot(
            tcp_load=existing.tcp_load if "tcp_load" in touched_dyn else live_snap.tcp_load,
            tcp_offset=existing.tcp_offset if touched_off else live_snap.tcp_offset,
            gravity_direction=(
                existing.gravity_direction if "gravity_direction" in touched_dyn else live_snap.gravity_direction
            ),
            report_tau_or_i=(
                existing.report_tau_or_i if "report_tau_or_i" in touched_dyn else live_snap.report_tau_or_i
            ),
            self_collision_detection=(
                existing.self_collision_detection
                if existing.self_collision_detection is not None
                else live_snap.self_collision_detection
            ),
        )

    def _verify_live_ft_and_load_before_write(
        self,
        *,
        expected_load: tuple[float, list[float]] | None = None,
        check_unchanged: bool = False,
    ) -> tuple[float, list[float]] | None:
        preflight_checked = bool(getattr(self, "_preflight_checked", False))
        if preflight_checked and is_hardware_ft_sensor_enabled(self.arm):
            raise SafetyGateError(
                "configure_for_dynamics refused: controller reported an enabled F/T sensor after precheck"
            )
        raw_load = getattr(self.arm, "tcp_load", None)
        live_load = _parse_tcp_load_nested(raw_load)
        if preflight_checked:
            if live_load is None or not math.isfinite(live_load[0]) or live_load[0] < 0.0:
                raise SafetyGateError(
                    f"configure_for_dynamics refused: controller tcp_load ({raw_load!r}) "
                    "is unreadable, non-finite, or negative"
                )
            if live_load[0] > 0.05 and not bool(getattr(self, "_preflight_allow_nonzero_load", False)):
                raise SafetyGateError(
                    f"configure_for_dynamics refused: controller reported non-zero tcp_load "
                    f"({live_load[0]:.3f} kg > 0.050 kg) without --clear-tcp-load"
                )
        if check_unchanged and not _tcp_load_matches(expected_load, live_load):
            raise SafetyGateError(
                f"configure_for_dynamics refused: controller tcp_load changed during configuration "
                f"({expected_load!r} -> {live_load!r}); re-verify before clearing payload"
            )
        return live_load

    def _apply_dynamics_config(self, *, clear_tcp_offset: bool = False) -> None:
        try:
            wait_for_report_ready(self.arm)
        except CalibrationError as exc:
            raise SafetyGateError(str(exc)) from exc
        live_snap = _capture_controller_snapshot(self.arm)
        entry_load = self._verify_live_ft_and_load_before_write(
            expected_load=live_snap.tcp_load,
            check_unchanged=True,
        )
        self._merge_baseline_snapshot(live_snap)
        self._motion_mode = MODE_POSITION
        self.ensure_ready(MODE_POSITION)
        arm = self.arm
        if clear_tcp_offset:
            self._write_config_field(
                "tcp_offset",
                "set_tcp_offset(0)",
                lambda: arm.set_tcp_offset([0, 0, 0, 0, 0, 0]),
            )
            self.ensure_ready(MODE_POSITION)
        self._write_config_field(
            "gravity_direction",
            "set_gravity_direction",
            lambda: arm.set_gravity_direction(DEFAULT_GRAVITY_DIRECTION),
        )
        # Controller leaves ready state after gravity-direction / load updates on xArm firmware.
        self.ensure_ready(MODE_POSITION)
        self._verify_live_ft_and_load_before_write(
            expected_load=entry_load,
            check_unchanged=True,
        )
        self._write_config_field(
            "tcp_load",
            "set_tcp_load(0)",
            lambda: arm.set_tcp_load(0, [0, 0, 0]),
        )
        self.ensure_ready(MODE_POSITION)
        self._write_config_field(
            "report_tau_or_i",
            "set_report_tau_or_i(0)",
            lambda: arm.set_report_tau_or_i(0),
        )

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
        sim_collision_active = bool(getattr(self, "_sim_collision_active", False))
        live_err = _read_live_error_code(arm) if (sim_collision_active and not c22_stopped) else None
        if live_err is None:
            try:
                live_err = _strict_int(getattr(arm, "error_code", 0))
            except Exception as exc:
                entry_problems.append(
                    f"reading error_code before cleanup raised {type(exc).__name__}: {exc}"
                )
                live_err = None
        expected_c22_stop = bool(
            sim_collision_active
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

        try:
            sim_on_entry = read_simulation_robot_flag(arm)
        except Exception as exc:
            sim_on_entry = None
            sim_lost_before_cleanup = bool(require_sim)
            entry_problems.append(
                f"reading simulation flag before cleanup raised {type(exc).__name__}: {exc}"
            )
        else:
            sim_lost_before_cleanup = bool(require_sim) and (sim_on_entry is not True)
            if sim_lost_before_cleanup:
                try:
                    raw_sim = getattr(arm, "is_simulation_robot", None)
                except Exception as exc:
                    raw_sim = f"<error: {type(exc).__name__}: {exc}>"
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
        stop_confirmed = False
        allow_sc_restore = False
        will_restore_ready = False
        primary_exc: BaseException | None = None
        if started:
            sim_requested = bool(getattr(self, "_sim_collision_sim_requested", False))
            sc_requested = bool(getattr(self, "_sim_collision_sc_requested", False))
            require_sim = bool(sim_requested or getattr(self, "_sim_collision_active", False))
            do_leave_sim = bool(leave_simulation) and sim_requested and (before.simulation_robot is False)
            need_sc_restore = bool(
                restore_self_collision
                and before.self_collision_detection is not None
                and (sc_requested or do_leave_sim)
            )
            did_write_sc = False
            sc_restore_failed = False
            was_stopped_before_cleanup = False
            sim_lost_before_cleanup = False
            try:
                was_stopped_before_cleanup, sim_lost_before_cleanup, entry_problems = (
                    self._check_sim_cleanup_entry_state(arm, require_sim=require_sim)
                )
                problems.extend(entry_problems)
                if do_leave_sim:
                    def _mark_stop_confirmed() -> None:
                        nonlocal stop_confirmed, allow_sc_restore
                        stop_confirmed = True
                        allow_sc_restore = True

                    exit_res = exit_controller_simulation(
                        arm,
                        stop_timeout_s=min(1.0, max(0.0, float(simulation_timeout_s))),
                        simulation_timeout_s=simulation_timeout_s,
                        poll_s=SETTLE_POLL_S,
                        unrestored_stop_message="unrestored simulation_robot (original=False)",
                        on_stop_confirmed=_mark_stop_confirmed,
                        wait_false_fn=lambda timeout_s: self.wait_for_simulation_robot(
                            False, timeout_s=timeout_s
                        ),
                    )
                    problems.extend(exit_res.errors)
                    if not exit_res.stop_confirmed:
                        self._stopped = True
                        if need_sc_restore:
                            problems.append(
                                f"unrestored self_collision_detection (original={before.self_collision_detection})"
                            )
                elif sim_lost_before_cleanup:
                    # Simulation mode was lost unexpectedly (controller may now be in real mode):
                    # request STOP fail-closed and refuse to disable self-collision detection.
                    self._stopped = True
                    stop_confirmed, stop_errors = confirm_controller_stopped(
                        arm, timeout_s=min(1.0, max(0.0, float(simulation_timeout_s))), poll_s=SETTLE_POLL_S
                    )
                    if not stop_confirmed:
                        problems.extend(stop_errors)
                    if need_sc_restore:
                        problems.append(
                            f"unrestored self_collision_detection (original={before.self_collision_detection})"
                        )
                else:
                    # Remaining in simulation mode (or no sim change requested): only restore
                    # self-collision when entry state is confirmed valid (no invalid get_state/errors).
                    invalid_entry_state = any(
                        "controller state invalid before cleanup" in p
                        or "reading error_code before cleanup raised" in p
                        or "reading simulation flag before cleanup raised" in p
                        for p in entry_problems
                    )
                    if invalid_entry_state:
                        self._stopped = True
                        if need_sc_restore:
                            problems.append(
                                f"unrestored self_collision_detection (original={before.self_collision_detection})"
                            )
                    else:
                        stop_confirmed = True
                        allow_sc_restore = True
            except BaseException as exc:
                primary_exc = exc
                if not stop_confirmed:
                    self._stopped = True
                raise
            finally:
                sim_left = False
                sc_done = False
                changes: list[str] = []
                settle_deadline = time.monotonic() + (
                    max(0.0, settle_timeout_s) if primary_exc is None else 0.0
                )
                if allow_sc_restore and need_sc_restore:
                    try:
                        current_sc = read_self_collision_detection_flag(arm)
                    except Exception as exc:
                        problems.append(f"reading self_collision_detection before restore raised {exc}")
                        current_sc = None
                    if current_sc != before.self_collision_detection or (
                        sc_requested and before.self_collision_detection is False
                    ):
                        try:
                            _check_config_code(
                                f"set_self_collision_detection({before.self_collision_detection})",
                                arm.set_self_collision_detection(before.self_collision_detection),
                            )
                            did_write_sc = True
                        except Exception as exc:
                            problems.append(f"restoring self-collision detection failed: {exc}")
                            sc_restore_failed = True
                if stop_confirmed:
                    sim_left = True
                    if do_leave_sim:
                        try:
                            sim_left = read_simulation_robot_flag(arm) is False
                        except Exception:
                            sim_left = False
                    sc_confirmed = not need_sc_restore
                    if need_sc_restore and allow_sc_restore and not sc_restore_failed:
                        while True:
                            try:
                                readback_sc = read_self_collision_detection_flag(arm)
                            except Exception as exc:
                                problems.append(
                                    f"reading self_collision_detection after restore raised {exc}"
                                )
                                readback_sc = None
                                break
                            if readback_sc is before.self_collision_detection:
                                sc_confirmed = True
                                break
                            if time.monotonic() >= settle_deadline:
                                break
                            time.sleep(SETTLE_POLL_S)
                    if primary_exc is None:
                        try:
                            changes = controller_settings_changes(before, read_controller_settings(arm))
                            if do_leave_sim and settle_timeout_s > 0.0 and not changes:
                                time.sleep(min(0.2, float(settle_timeout_s)))
                                changes = controller_settings_changes(before, read_controller_settings(arm))
                            while changes and time.monotonic() < settle_deadline:
                                time.sleep(SETTLE_POLL_S)
                                changes = controller_settings_changes(before, read_controller_settings(arm))
                            if need_sc_restore and allow_sc_restore and not sc_restore_failed:
                                sc_confirmed = (
                                    read_self_collision_detection_flag(arm)
                                    is before.self_collision_detection
                                )
                        except Exception as exc:
                            problems.append(f"reading controller settings after cleanup failed: {exc}")
                    sc_done = (not need_sc_restore) or sc_confirmed
                    if do_leave_sim and not sim_left:
                        self._stopped = True
                        if not any("unrestored simulation_robot" in p for p in problems):
                            problems.append("unrestored simulation_robot (original=False)")
                    if not sc_done:
                        self._stopped = True
                        if need_sc_restore:
                            self._sim_collision_sc_requested = True
                            if not any("unrestored self_collision_detection" in p for p in problems):
                                problems.append(
                                    f"unrestored self_collision_detection (original={before.self_collision_detection})"
                                )
                    will_restore_ready = bool(
                        primary_exc is None
                        and stop_confirmed
                        and sim_left
                        and sc_done
                        and allow_sc_restore
                        and restore_ready
                        and (do_leave_sim or did_write_sc)
                        and not problems
                        and not changes
                        and not was_stopped_before_cleanup
                        and not sim_lost_before_cleanup
                    )
                    if not will_restore_ready:
                        if do_leave_sim and sim_left:
                            self._sim_collision_sim_requested = False
                        if sc_done:
                            self._sim_collision_sc_requested = False
                        if sim_left and sc_done and not changes:
                            self._sim_collision_active = False
                            self._sim_collision_c22_stopped = False
                if primary_exc is not None and problems and hasattr(primary_exc, "add_note"):
                    primary_exc.add_note(
                        "cleanup problems during finish_simulation_collision_check: " + "; ".join(problems)
                    )
            if will_restore_ready:
                ready_restore_failed = False
                try:
                    self._ensure_ready(MODE_POSITION, allow_stop=True, allow_sim_transition=True)
                except Exception as exc:
                    ready_restore_failed = True
                    problems.append(f"post-sim ready restore failed: {exc}")
                post_settings: ControllerSettings | None = None
                post_read_failed = False
                try:
                    post_settings = read_controller_settings(arm)
                    changes = controller_settings_changes(before, post_settings)
                except Exception as exc:
                    post_read_failed = True
                    problems.append(f"reading controller settings after ready restore failed: {exc}")
                if ready_restore_failed or changes or post_read_failed:
                    self._stopped = True
                    stop_ok, stop_errs = confirm_controller_stopped(
                        arm,
                        timeout_s=min(1.0, max(0.0, float(simulation_timeout_s))),
                        poll_s=SETTLE_POLL_S,
                        label="post-ready verification set_state(4)",
                    )
                    if not stop_ok:
                        problems.extend(stop_errs)
                    sim_still_ok = (
                        not post_read_failed
                        and post_settings is not None
                        and post_settings.simulation_robot is before.simulation_robot
                    )
                    sc_still_ok = (
                        not post_read_failed
                        and post_settings is not None
                        and post_settings.self_collision_detection is before.self_collision_detection
                    )
                    if do_leave_sim:
                        self._sim_collision_sim_requested = not sim_still_ok
                    if need_sc_restore:
                        self._sim_collision_sc_requested = not sc_still_ok
                    self._sim_collision_active = bool(
                        changes
                        or post_read_failed
                        or (do_leave_sim and not sim_still_ok)
                        or (need_sc_restore and not sc_still_ok)
                    )
                    if not self._sim_collision_active:
                        self._sim_collision_c22_stopped = False
                else:
                    if do_leave_sim:
                        self._sim_collision_sim_requested = False
                    self._sim_collision_sc_requested = False
                    self._sim_collision_active = False
                    self._sim_collision_c22_stopped = False
            return problems + changes

        changes = []
        try:
            changes = controller_settings_changes(before, read_controller_settings(arm))
        except Exception as exc:
            problems.append(f"reading controller settings after cleanup failed: {exc}")
        return problems + changes

    def _read_restore_state(self, arm: Any) -> tuple[int | None, str | None]:
        """Single strict controller-state read for ``restore_controller_config``."""
        return read_controller_state(arm, label="restore get_state()")

    def _check_restore_state_gate(self, arm: Any) -> str | None:
        """Allow automatic config restore only in stationary ready (2) or expected post-config stop (5)."""
        state, err = self._read_restore_state(arm)
        if err is not None or state is None:
            return (
                f"skipped controller config restore because controller state is unreadable/invalid "
                f"({err or 'unknown'}; {format_arm_status(arm)})"
            )
        if state == REPORT_STATE_STOPPING:
            self._stopped = True
            return f"skipped controller config restore to preserve STOP state ({format_arm_status(arm)})"
        if state == REPORT_STATE_IN_MOTION:
            return (
                f"skipped controller config restore because controller is still in motion (state=1) "
                f"({format_arm_status(arm)})"
            )
        if state == REPORT_STATE_PAUSED:
            return (
                f"skipped controller config restore because controller is paused (state=3) "
                f"({format_arm_status(arm)})"
            )
        if state not in (REPORT_STATE_SLEEPING, REPORT_STATE_DECEL_STOP):
            return (
                f"skipped controller config restore because controller state is unsupported/unknown "
                f"(state={state}; {format_arm_status(arm)})"
            )
        return None

    def restore_controller_config(self, *, preserve_stop: bool = False) -> list[str]:
        """Restore controller load/offset/gravity/collision settings captured before configuration."""
        snap: ControllerConfigSnapshot | None = getattr(self, "_config_snapshot", None)
        if snap is None:
            return []
        mod_dyn = bool(getattr(self, "_modified_dynamics", False))
        mod_off = bool(getattr(self, "_modified_tcp_offset", False))
        uncertain: set[str] = set(getattr(self, "_uncertain_config_fields", None) or ())
        mod_dyn_fields: set[str] = set(getattr(self, "_modified_dyn_fields", None) or ())
        if mod_dyn and not mod_dyn_fields:
            mod_dyn_fields = {"gravity_direction", "tcp_load", "report_tau_or_i"}
        if "tcp_offset" in uncertain:
            mod_off = True
        if uncertain & {"gravity_direction", "tcp_load", "report_tau_or_i"}:
            mod_dyn = True
            mod_dyn_fields |= uncertain & {"gravity_direction", "tcp_load", "report_tau_or_i"}
        if not (mod_dyn or mod_off):
            return []
        errors: list[str] = []
        arm = self.arm
        unrestored = _describe_unrestored_config(
            snap, mod_dyn=mod_dyn, mod_off=mod_off, mod_dyn_fields=mod_dyn_fields
        )
        if preserve_stop or bool(getattr(self, "_stopped", False)) or (
            getattr(self, "_motion_outcome_uncertain", False) is True
        ):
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
        gate_reason = self._check_restore_state_gate(arm)
        if gate_reason is not None:
            errors.append(gate_reason)
            errors.extend(unrestored)
            return errors

        def _try_restore(label: str, fn) -> bool:
            try:
                code = fn()
                parsed = _strict_int(code)
                if parsed is None or parsed != 0:
                    errors.append(f"{label} returned {code}")
                    return False
                return True
            except Exception as exc:
                errors.append(f"{label} raised {exc}")
                return False

        def _report_timestamp() -> float | None:
            inner = getattr(arm, "_arm", None)
            for obj in (arm, inner):
                if obj is None:
                    continue
                ts = getattr(obj, "_last_report_time", None)
                if not isinstance(ts, bool) and isinstance(ts, (int, float)) and math.isfinite(float(ts)):
                    return float(ts)
            return None

        def _read_single_restore_field(field_name: str) -> Any:
            try:
                if field_name == "report_tau_or_i":
                    return _read_report_tau_or_i(arm)
                if field_name == "tcp_offset":
                    return _float_tuple(getattr(arm, "tcp_offset", None))
                if field_name == "gravity_direction":
                    return _float_tuple(getattr(arm, "gravity_direction", None))
                if field_name == "tcp_load":
                    return _parse_tcp_load_flat(getattr(arm, "tcp_load", None))
            except Exception:
                return None
            return None

        def _field_value_matches(field_name: str, expected: Any, actual: Any) -> bool:
            if field_name == "report_tau_or_i":
                return actual == expected
            if actual is None or len(actual) != len(expected):
                return False
            return bool(np.allclose(actual, expected, atol=1e-3))

        def _inspect_sync_report_callback_support(field_name: str) -> tuple[list[Any], str | None]:
            inner = getattr(arm, "_arm", None)
            hosts: list[Any] = []
            for obj in (arm, inner):
                if obj is None:
                    continue
                if getattr(obj, "enable_report", None) is False or getattr(obj, "_enable_report", None) is False:
                    return [], "controller report stream is disabled"
                report_type = getattr(obj, "_report_type", getattr(obj, "report_type", None))
                if isinstance(report_type, str) and report_type.strip().lower() == "real":
                    return [], "controller report stream type 'real' does not support completed-frame confirmation"
                if getattr(obj, "_pool", None) is not None or bool(getattr(obj, "_asyncio_loop_alive", False)):
                    return [], "async report callback pool cannot confirm completed report frames synchronously"
                if field_name in ("tcp_load", "gravity_direction") and getattr(obj, "_is_old_protocol", False) is True:
                    return [], f"old report protocol does not include {field_name}"
                if callable(getattr(obj, "register_report_callback", None)) and callable(
                    getattr(obj, "release_report_callback", None)
                ):
                    hosts.append(obj)
            return hosts, None

        def _verify_uncertain_restore(
            field_name: str,
            expected: Any,
            *,
            write_ts: float,
            prev_report_ts: float | None,
            completed_frames: list[tuple[float, Any]] | None = None,
            frame_lock: threading.Lock | None = None,
            callback_active: bool = False,
            unsupported_reason: str | None = None,
            timeout_s: float = 0.5,
        ) -> bool:
            """Confirm an uncertain write was restored using a completed post-write report frame or sync RPC."""
            if field_name == "report_tau_or_i":
                readback_val = _read_single_restore_field(field_name)
                if _field_value_matches(field_name, expected, readback_val):
                    return True
                errors.append(
                    f"unconfirmed {field_name} restore (readback={readback_val!r}, "
                    f"expected={expected!r}; verify manually)"
                )
                return False

            if not callback_active or completed_frames is None or frame_lock is None:
                if unsupported_reason is not None:
                    reason = unsupported_reason
                elif prev_report_ts is None and _report_timestamp() is None:
                    reason = "no report timestamp available to confirm fresh readback"
                else:
                    reason = "only frame-start report timestamp available without completed-frame confirmation"
                errors.append(
                    f"unconfirmed {field_name} restore ({reason}, expected={list(expected)!r}; verify manually)"
                )
                return False

            deadline = time.monotonic() + max(0.0, timeout_s)
            max_polls = 40
            polls = 0
            poll_s = min(0.02, max(0.001, float(SETTLE_POLL_S)))
            saw_fresh_frame = False
            last_val: Any = None
            while True:
                with frame_lock:
                    snapshot = list(completed_frames)
                fresh_frames = [
                    (frame_ts, frame_val)
                    for frame_ts, frame_val in snapshot
                    if frame_ts > write_ts and (prev_report_ts is None or frame_ts > prev_report_ts)
                ]
                if fresh_frames:
                    saw_fresh_frame = True
                    _, (_, latest_val) = max(
                        enumerate(fresh_frames),
                        key=lambda pair: (pair[1][0], pair[0]),
                    )
                    last_val = latest_val
                    if _field_value_matches(field_name, expected, latest_val):
                        return True
                polls += 1
                if time.monotonic() >= deadline or polls >= max_polls:
                    break
                time.sleep(poll_s)
            if not saw_fresh_frame:
                reason = "no fresh report after write (no completed post-write frame)"
            else:
                reason = f"readback={last_val!r}"
            errors.append(
                f"unconfirmed {field_name} restore ({reason}, expected={list(expected)!r}; verify manually)"
            )
            return False

        grav_desc = "unreadable" if snap.gravity_direction is None else repr(list(snap.gravity_direction))
        load_desc = "unreadable" if snap.tcp_load is None else repr(snap.tcp_load)
        tau_desc = "unreadable" if snap.report_tau_or_i is None else repr(snap.report_tau_or_i)
        tracked_uncertain = getattr(self, "_uncertain_config_fields", None)
        if tracked_uncertain is None:
            tracked_uncertain = set()
            self._uncertain_config_fields = tracked_uncertain

        def _abort_after_ready_failure(step_label: str, exc: Exception, remaining_items: list[str]) -> list[str]:
            self._stopped = True
            errors.append(f"ensure_ready after {step_label} failed: {exc}")
            errors.append(
                f"aborted remaining controller config restore to preserve STOP state ({format_arm_status(arm)})"
            )
            errors.extend(remaining_items)
            return errors

        def _abort_if_stopped_before_write(remaining_items: list[str]) -> list[str] | None:
            reason = self._check_restore_state_gate(arm)
            if reason is None:
                return None
            errors.append(reason)
            errors.extend(remaining_items)
            return errors

        dyn_descs = (
            ("gravity_direction", grav_desc),
            ("tcp_load", load_desc),
            ("report_tau_or_i", tau_desc),
        )
        tracked_mod_dyn_fields = getattr(self, "_modified_dyn_fields", None)
        if mod_dyn and not tracked_mod_dyn_fields:
            tracked_mod_dyn_fields = set(mod_dyn_fields)
            self._modified_dyn_fields = tracked_mod_dyn_fields
        restore_plan: list[tuple[str, bool, Any, str, str, bool, bool, list[str], list[str], Any, Any]] = []
        if mod_off:
            restore_plan.append(
                (
                    "tcp_offset",
                    False,
                    snap.tcp_offset,
                    "restore set_tcp_offset",
                    "set_tcp_offset",
                    True,
                    True,
                    (
                        [
                            f"unrestored tcp_offset (original={list(snap.tcp_offset)!r})",
                            *(
                                _describe_unrestored_config(
                                    snap, mod_dyn=mod_dyn, mod_off=False, mod_dyn_fields=mod_dyn_fields
                                )
                            ),
                        ]
                        if snap.tcp_offset is not None
                        else []
                    ),
                    [f"unrestored {k} (original={d})" for k, d in dyn_descs if k in mod_dyn_fields]
                    if mod_dyn
                    else [],
                    (lambda v=snap.tcp_offset: arm.set_tcp_offset(list(v))) if snap.tcp_offset is not None else None,
                    tuple(snap.tcp_offset) if snap.tcp_offset is not None else None,
                )
            )
        if mod_dyn:
            dyn_specs = (
                (
                    "gravity_direction",
                    0,
                    snap.gravity_direction,
                    "restore set_gravity_direction",
                    "set_gravity_direction",
                    True,
                    True,
                    (lambda v=snap.gravity_direction: arm.set_gravity_direction(list(v)))
                    if snap.gravity_direction is not None
                    else None,
                    tuple(snap.gravity_direction) if snap.gravity_direction is not None else None,
                ),
                (
                    "tcp_load",
                    1,
                    snap.tcp_load,
                    "restore set_tcp_load",
                    "set_tcp_load",
                    True,
                    True,
                    (lambda v=snap.tcp_load: arm.set_tcp_load(v[0], list(v[1])))
                    if snap.tcp_load is not None
                    else None,
                    (snap.tcp_load[0], *snap.tcp_load[1]) if snap.tcp_load is not None else None,
                ),
                (
                    "report_tau_or_i",
                    2,
                    snap.report_tau_or_i,
                    f"restore set_report_tau_or_i({snap.report_tau_or_i})",
                    "set_report_tau_or_i",
                    False,
                    False,
                    (lambda v=snap.report_tau_or_i: arm.set_report_tau_or_i(v))
                    if snap.report_tau_or_i is not None
                    else None,
                    snap.report_tau_or_i,
                ),
            )
            for fname, dyn_idx, raw_val, call_lbl, step_lbl, needs_ready, uses_ts, call_fn, expected in dyn_specs:
                if fname not in mod_dyn_fields:
                    continue
                restore_plan.append(
                    (
                        fname,
                        True,
                        raw_val,
                        call_lbl,
                        step_lbl,
                        needs_ready,
                        uses_ts,
                        [f"unrestored {k} (original={d})" for k, d in dyn_descs[dyn_idx:] if k in mod_dyn_fields],
                        [f"unrestored {k} (original={d})" for k, d in dyn_descs[dyn_idx + 1 :] if k in mod_dyn_fields],
                        call_fn,
                        expected,
                    )
                )

        dyn_ok = True
        for (
            field_name,
            is_dyn,
            raw_val,
            call_label,
            step_label,
            needs_ready,
            uses_report_ts,
            rem_before,
            rem_after,
            call_fn,
            expected_val,
        ) in restore_plan:
            if raw_val is None or call_fn is None:
                errors.append(f"unrestored {field_name} (original=unreadable; verify manually)")
                if is_dyn:
                    dyn_ok = False
                continue
            aborted = _abort_if_stopped_before_write(rem_before)
            if aborted is not None:
                return aborted
            prev_ts = _report_timestamp() if uses_report_ts else None
            need_frame_listener = bool(field_name in uncertain and uses_report_ts)
            frame_lock = threading.Lock()
            completed_frames: list[tuple[float, Any]] = []
            registered_host: Any = None
            unsupported_reason: str | None = None

            def _on_report(
                _data: Any = None,
                _fname: str = field_name,
                _lock: threading.Lock = frame_lock,
                _frames: list[tuple[float, Any]] = completed_frames,
            ) -> None:
                ts = _report_timestamp()
                if ts is None:
                    return
                val = _read_single_restore_field(_fname)
                with _lock:
                    _frames.append((ts, val))

            if need_frame_listener:
                hosts, unsupported_reason = _inspect_sync_report_callback_support(field_name)
                if unsupported_reason is None:
                    for host in hosts:
                        try:
                            if host.register_report_callback(_on_report) is True:
                                registered_host = host
                                break
                        except Exception:
                            continue
            try:
                field_ok = _try_restore(call_label, call_fn)
                write_ts = time.monotonic()
                if needs_ready:
                    try:
                        self.ensure_ready(MODE_POSITION)
                    except Exception as exc:
                        return _abort_after_ready_failure(step_label, exc, rem_after)
                if field_ok and field_name in uncertain:
                    field_ok = _verify_uncertain_restore(
                        field_name,
                        expected_val,
                        write_ts=write_ts,
                        prev_report_ts=prev_ts,
                        completed_frames=completed_frames,
                        frame_lock=frame_lock,
                        callback_active=(registered_host is not None),
                        unsupported_reason=unsupported_reason,
                    )
            finally:
                if registered_host is not None:
                    try:
                        registered_host.release_report_callback(_on_report)
                    except Exception:
                        pass
            if field_ok:
                if not is_dyn:
                    self._modified_tcp_offset = False
                elif tracked_mod_dyn_fields is not None:
                    tracked_mod_dyn_fields.discard(field_name)
                tracked_uncertain.discard(field_name)
            elif is_dyn:
                dyn_ok = False

        if mod_dyn and dyn_ok:
            self._modified_dynamics = False
            if tracked_mod_dyn_fields is not None:
                tracked_mod_dyn_fields.clear()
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

        def _fmt_seq(value: Any) -> Any:
            return list(value) if isinstance(value, (list, tuple, np.ndarray)) else value

        print(f"SDK firmware   : {getattr(arm, 'version', None)}")
        state_getter = getattr(arm, "get_state", None)
        gs = "unavailable"
        if callable(state_getter):
            try:
                code, reported_state = parse_get_state_response(state_getter(), label="print_config get_state()")
                gs = f"{reported_state}" if code == 0 else f"err({code})"
            except Exception as exc:
                gs = f"err({type(exc).__name__})"
        print(f"robot state    : {getattr(arm, 'state', None)} (report; 4=stop)  get_state()={gs}")
        print(f"robot mode     : {getattr(arm, 'mode', None)} (report; 0=position)")
        print(f"error/warn     : {getattr(arm, 'error_code', None)} / {getattr(arm, 'warn_code', None)}")
        print(f"tcp_offset     : {_fmt_seq(getattr(arm, 'tcp_offset', None))}")
        print(f"tcp_load       : {getattr(arm, 'tcp_load', None)}")
        print(f"gravity_dir    : {_fmt_seq(getattr(arm, 'gravity_direction', None))}")
        tau_getter = getattr(arm, "get_report_tau_or_i", None)
        if callable(tau_getter):
            try:
                res = tau_getter()
                if isinstance(res, tuple) and len(res) == 2 and _strict_int(res[0]) == 0:
                    print(f"report_tau_or_i: {res[1]} (0=torque Nm)")
            except Exception:
                pass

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

    def _is_virtual_motion(self) -> bool:
        return bool(
            ((not self.motion_unlocked) and self.simulation_unlocked)
            or getattr(self, "_sim_collision_active", False)
        )

    def _read_motion_q(self, *, use_virtual: bool, label: str) -> np.ndarray:
        if use_virtual:
            q_raw = read_arm_joint_positions(self.arm, self.dof)
        else:
            q_raw, _, _ = self.get_joint_states()
        return _validate_joint_vector(q_raw, dof=self.dof, exact_length=True, label=label)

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
        use_virtual = self._is_virtual_motion()
        try:
            q_start = self._read_motion_q(use_virtual=use_virtual, label="secondary joint feedback")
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
                q_live = self._read_motion_q(
                    use_virtual=use_virtual,
                    label=f"post-ready joint feedback (waypoint {i}/{len(waypoints)})",
                )
            except Exception as exc:
                self.stop()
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
                    self.stop()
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
            self._motion_outcome_uncertain = True
            try:
                code = self.arm.set_servo_angle(
                    angle=waypoint.tolist(),
                    speed=checked_speed,
                    mvtime=0,
                    wait=wait,
                    is_radian=True,
                    radius=None,
                )
            except BaseException:
                self.stop()
                raise
            parsed_code = _strict_int(code)
            if parsed_code is None or parsed_code != 0:
                self.stop()
                try:
                    q_now = self._read_motion_q(
                        use_virtual=use_virtual,
                        label=f"post-failure joint feedback (waypoint {i}/{len(waypoints)})",
                    )
                except Exception:
                    q_now = None
                actual = "unknown" if q_now is None else list(np.asarray(q_now, dtype=np.float64))
                sim_collision_active = bool(getattr(self, "_sim_collision_active", False))
                live_err = _read_live_error_code(self.arm) if sim_collision_active else None
                if sim_collision_active and live_err == 22:
                    self._sim_collision_c22_stopped = True
                    raise RobotMotionError(
                        f"self-collision (error_code=22, sdk_code={code}) at waypoint {i}/{len(waypoints)} "
                        f"move_strategy={move_strategy} target_q={target.tolist()} "
                        f"waypoint_q={waypoint.tolist()} actual_q={actual} {format_arm_status(self.arm)}",
                        code=22,
                        waypoint_index=i,
                        waypoint_count=len(waypoints),
                        target_q=target,
                        waypoint_q=waypoint,
                        actual_q=q_now,
                    )
                raise RobotMotionError(
                    f"set_servo_angle failed code={code} waypoint {i}/{len(waypoints)} "
                    f"move_strategy={move_strategy} target_q={target.tolist()} "
                    f"waypoint_q={waypoint.tolist()} actual_q={actual} {format_arm_status(self.arm)}",
                    code=parsed_code if parsed_code is not None else -1,
                    waypoint_index=i,
                    waypoint_count=len(waypoints),
                    target_q=target,
                    waypoint_q=waypoint,
                    actual_q=q_now,
                )
            try:
                self._require_motion_authorized(f"move_to waypoint {i}/{len(waypoints)} post-move")
            except BaseException:
                self.stop()
                raise
            if wait:
                stopped_or_invalid, state_reason = _inspect_controller_stop_state(self.arm)
                if stopped_or_invalid:
                    if state_reason == "controller is in STOP state (4)":
                        self._stopped = True
                    # Preserve normal self-collision error_code=22 reporting in sim-collision check
                    # so run_sim_collision_chain() records error_code=22 and writes the CSV report
                    # instead of crashing on an unexpected STOP exception.
                    sim_collision_active = bool(getattr(self, "_sim_collision_active", False))
                    live_err = _read_live_error_code(self.arm) if sim_collision_active else None
                    if live_err is None:
                        live_err = _strict_int(getattr(self.arm, "error_code", 0))
                    if (
                        sim_collision_active
                        and live_err == 22
                        and state_reason == "controller is in STOP state (4)"
                    ):
                        self._sim_collision_c22_stopped = True
                        raise RobotMotionError(
                            f"self-collision (error_code=22) at waypoint {i}/{len(waypoints)} "
                            f"({format_arm_status(self.arm)})",
                            code=22,
                            waypoint_index=i,
                            waypoint_count=len(waypoints),
                            target_q=target,
                            waypoint_q=waypoint,
                        )
                    if state_reason != "controller is in STOP state (4)":
                        self.stop()
                    raise SafetyGateError(
                        f"move_to waypoint {i}/{len(waypoints)} post-move check failed: "
                        f"{state_reason} ({format_arm_status(self.arm)})"
                    )
        if wait:
            self._motion_outcome_uncertain = False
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
