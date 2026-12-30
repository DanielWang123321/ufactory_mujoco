"""Real xArm hardware session helpers for static torque and sim-collision checks.

Unit policy:
  - joint angles q: rad
  - joint speed: rad/s
Aligns with ``XArmAPI(is_radian=True)`` and ``set_servo_angle(..., is_radian=True)``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from .. import safety as _safety
from .._sdk import (
    MIN_XARM_SDK_VERSION_STR,
    connect_xarm_sdk,
    disconnect_xarm_sdk,
    read_controller_state,
)
from ..calibration import (
    CalibrationError,
    canonical_robot_key,
    get_robot_sn,
)
from ..safety import (
    REPORT_STATE_STOPPING,
    ControllerSimApproval,
    ControllerStoppedError,
    MotionApproval,
    SafetyGateError,
    _strict_int,
    assert_controller_healthy,
    assert_controller_in_simulation_mode,
    confirm_controller_stopped,
    consume_motion_approval,
    exit_controller_simulation,
    parse_get_state_response,
    prepare_arm_for_motion,
    read_arm_joint_positions,
    read_err_warn_code,
    read_simulation_robot_flag,
    verify_controller_robot,
    verify_motion_approval_binding,
)
from ._session_helpers import (
    MOVE_STRATEGY_DIRECT,
    ControllerSettings,
    PreMotionCheckError,
    RealRobotSample,
    RobotMotionError,
    _check_config_code,
    _validate_joint_vector,
    build_motion_waypoints,
    controller_settings_changes,
    read_arm_joint_currents,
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


class RealRobotSession:
    """Controlled xArm SDK session for slow position holds and torque sampling."""

    def __init__(
        self,
        ip: str,
        *,
        dof: int = 6,
        home_qpos: Sequence[float] | None = None,
        robot_key: str | None = None,
        arm: Any | None = None,
    ) -> None:
        """Connect to ``ip`` (or wrap pre-constructed ``arm``); verifies controller model when connecting."""
        self.ip = ip
        self.dof = int(dof)
        self.home_qpos = np.asarray(
            home_qpos if home_qpos is not None else np.zeros(self.dof, dtype=np.float64),
            dtype=np.float64,
        )
        self._motion_mode = MODE_POSITION
        self._robot_key = canonical_robot_key(robot_key) if robot_key is not None else None
        self.read_only = True
        self._motion_approval: MotionApproval | None = None
        self._sim_approval: ControllerSimApproval | None = None
        self._stopped = False
        self._stop_requested_by_session = False
        self._motion_outcome_uncertain = False
        self._ready_established = False
        self._sim_collision_active = False
        self._sim_collision_sim_requested = False
        self._sim_collision_sc_requested = False
        self._sim_collision_c22_stopped = False
        if arm is not None:
            self.arm = arm
            return
        self.arm = connect_xarm_sdk(
            ip,
            is_radian=True,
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

    def mark_sim_collision_c22(self) -> None:
        """Latch self-collision (error_code=22) stop state for cleanup reporting."""
        self._sim_collision_c22_stopped = True

    @property
    def motion_unlocked(self) -> bool:
        """True only when hardware motion is unlocked with a ``dynamics-hardware-check`` MotionApproval."""
        return (not self.read_only) and (self._motion_approval is not None)

    @property
    def simulation_unlocked(self) -> bool:
        """True when controller internal simulation is authorized with a ``ControllerSimApproval``."""
        return self._sim_approval is not None

    def unlock_motion(
        self,
        approval: MotionApproval,
        *,
        config_sha256: str | None = None,
        program_sha256: str | None = None,
    ) -> None:
        """Unlock physical motion with an unforgeable, single-use ``dynamics-hardware-check`` token."""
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
        verify_motion_approval_binding(
            approval,
            arm=self.arm,
            session=self,
            config_sha256=config_sha256,
            program_sha256=program_sha256,
            require_digests=False,
        )
        consume_motion_approval(approval)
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
        if self.motion_unlocked:
            if self._sim_collision_active:
                assert_controller_in_simulation_mode(self.arm, action=action)
                _assert_self_collision_enabled(self.arm, action=action)
            return
        if self.simulation_unlocked:
            assert_controller_in_simulation_mode(self.arm, action=action)
            if self._sim_collision_active:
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
                require_simulation or ((not allow_sim_transition) and self._sim_collision_active)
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
            allow_stop = not (self._ready_established or self._stopped)
        if not allow_stop and self._stopped:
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
        session_stopped = self._stopped
        stop_by_session = self._stop_requested_by_session
        c22_stopped = self._sim_collision_c22_stopped
        sim_collision_active = self._sim_collision_active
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
            self._sim_collision_active
            or self._sim_collision_sim_requested
            or self._sim_collision_sc_requested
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
            sim_requested = self._sim_collision_sim_requested
            sc_requested = self._sim_collision_sc_requested
            require_sim = bool(sim_requested or self._sim_collision_active)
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
        print(f"sim_robot      : {getattr(arm, 'is_simulation_robot', None)}")
        print(f"tcp_offset     : {_fmt_seq(getattr(arm, 'tcp_offset', None))}")
        print(f"world_offset   : {_fmt_seq(getattr(arm, 'world_offset', None))}")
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

    def read_joint_currents(self) -> np.ndarray | None:
        """Read per-joint servo current from the SDK report stream, or None if unavailable/non-finite."""
        return read_arm_joint_currents(self.arm, self.dof)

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
        return bool(((not self.motion_unlocked) and self.simulation_unlocked) or self._sim_collision_active)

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
        move_strategy: str = MOVE_STRATEGY_DIRECT,
        expected_start_q: Sequence[float] | npt.NDArray[Any] | None = None,
        max_start_drift_rad: float = DEFAULT_MAX_START_DRIFT_RAD,
    ) -> int:
        checked_speed = validate_dynamics_move_speed(speed_rad_s)
        self._require_motion_authorized("move_to")
        limit = float(max_start_drift_rad)
        if not (math.isfinite(limit) and limit >= 0.0):
            raise ValueError("max_start_drift_rad must be finite and >= 0")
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
                    wait=True,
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
                sim_collision_active = self._sim_collision_active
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
            stopped_or_invalid, state_reason = _inspect_controller_stop_state(self.arm)
            if stopped_or_invalid:
                if state_reason == "controller is in STOP state (4)":
                    self._stopped = True
                # Preserve normal self-collision error_code=22 reporting in sim-collision check
                # so run_sim_collision_chain() records error_code=22 and writes the CSV report
                # instead of crashing on an unexpected STOP exception.
                sim_collision_active = self._sim_collision_active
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
            "move_strategy": move_strategy,
        }
        if expected_start_q is not None:
            move_kwargs["expected_start_q"] = expected_start_q
            move_kwargs["max_start_drift_rad"] = max_start_drift_rad
        self.move_to(self.home_qpos, **move_kwargs)
        time.sleep(1.0)

    def disconnect(self) -> None:
        self._motion_approval = None
        self.read_only = True
        self.arm.disconnect()
