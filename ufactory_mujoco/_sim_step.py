"""Shared physics step, arm bias-force (gravity + Coriolis) feedforward, and F/T sensor reset helpers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np

from .torque_monitor import TorqueOverloadError, TorqueOverloadWarning

if TYPE_CHECKING:
    from .collision_monitor import ArmCollisionMonitor
    from .torque_monitor import ArmTorqueMonitor, TorqueOverloadSummary


@dataclass(frozen=True)
class ArmStepSnapshot:
    """Pre/post-step state and drive torques captured for C31 collision monitoring."""

    q_pre: np.ndarray
    qd_pre: np.ndarray
    qacc: np.ndarray
    qd_post: np.ndarray
    tau_ff: np.ndarray
    tau_fb: np.ndarray
    sim_time: float
    dt_s: float
    qvel_post: np.ndarray | None = None
    rk4_stage0: bool = False


def ft_sensor_needs_reset(ft_sensor: Any, sim_time: float, timestep: float) -> bool:
    """Return True when simulation time jumped discontinuously since ``ft_sensor._last_time``."""
    last_time = getattr(ft_sensor, "_last_time", None)
    return (
        last_time is not None
        and abs(sim_time - last_time - timestep) > 1e-9
        and abs(sim_time - last_time) > 1e-9
    )


def step_with_arm_feedforward(
    model: Any,
    data: Any,
    arm_dofs: Any,
    *,
    before_step2: Callable[[], None] | None = None,
    torque_monitor: Any = None,
    capture_snapshot: bool = False,
    defer_torque_emit: bool = False,
) -> ArmStepSnapshot | None:
    """Advance MuJoCo by one step with current-step gravity-compensation feedforward on ``arm_dofs``.

    Calls ``mj_step1`` -> apply ``qfrc_bias[arm_dofs]`` -> optional ``before_step2`` -> ``mj_step2`` ->
    optional ``torque_monitor.check_step(data, tau_ff=..., tau_ff_order="dof")``, falling back to
    ``mj_forward`` + ``mj_step`` when the integrator is ``mjINT_RK4`` (``mj_step1``/``mj_step2`` do
    not support RK4).

    When ``capture_snapshot`` is True, captures pre-step ``(q_pre, qd_pre, tau_ff)`` and post-step
    ``(qacc, qd_post, tau_fb, sim_time, dt_s)`` for exact C31 inverse-dynamics comparison; under RK4,
    snapshots capture consistent stage-0 ``(q_pre, qd_pre, qacc, tau_fb, tau_ff)`` before ``mj_step``.
    When ``defer_torque_emit`` is True, torque overload events are recorded without raising/warning
    immediately so callers can run C31 collision detection before calling ``torque_monitor.flush_pending()``.
    """
    rk4 = int(model.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_RK4)
    has_dofs = isinstance(arm_dofs, slice) or len(arm_dofs) > 0
    if rk4:
        mujoco.mj_forward(model, data)
    else:
        mujoco.mj_step1(model, data)
    snapshot: ArmStepSnapshot | None = None
    prev_applied: np.ndarray | None = None
    tau_ff: np.ndarray | None = None
    injected: np.ndarray | None = None
    rk4_qacc: np.ndarray | None = None
    rk4_tau_fb: np.ndarray | None = None
    try:
        if has_dofs:
            prev_applied = np.array(data.qfrc_applied[arm_dofs], dtype=np.float64, copy=True)
            tau_ff = np.array(data.qfrc_bias[arm_dofs], dtype=np.float64, copy=True)
            injected = prev_applied + tau_ff
            data.qfrc_applied[arm_dofs] = injected
        if before_step2 is not None:
            before_step2()
        if rk4 and capture_snapshot:
            # Re-evaluate stage 0 after tau_ff and before_step2() so (q, qd, qacc, tau_fb, tau_ff) match.
            mujoco.mj_forward(model, data)
            rk4_qacc = np.array(data.qacc, dtype=np.float64, copy=True)
            rk4_tau_fb = (
                np.array(data.qfrc_actuator[arm_dofs], dtype=np.float64, copy=True)
                if has_dofs
                else np.empty(0, dtype=np.float64)
            )
        if capture_snapshot:
            q_pre = np.array(data.qpos, dtype=np.float64, copy=True)
            qd_pre = np.array(data.qvel, dtype=np.float64, copy=True)
            snap_tau_ff = (
                tau_ff.copy() if tau_ff is not None else np.empty(0, dtype=np.float64)
            )
        if rk4:
            mujoco.mj_step(model, data)
        else:
            mujoco.mj_step2(model, data)
        if capture_snapshot:
            if rk4 and rk4_qacc is not None and rk4_tau_fb is not None:
                snap_qacc = rk4_qacc
                tau_fb = rk4_tau_fb
            else:
                snap_qacc = np.array(data.qacc, dtype=np.float64, copy=True)
                tau_fb = (
                    np.array(data.qfrc_actuator[arm_dofs], dtype=np.float64, copy=True)
                    if has_dofs
                    else np.empty(0, dtype=np.float64)
                )
            qd_post = (
                np.array(data.qvel[arm_dofs], dtype=np.float64, copy=True)
                if has_dofs
                else np.empty(0, dtype=np.float64)
            )
            snapshot = ArmStepSnapshot(
                q_pre=q_pre,
                qd_pre=qd_pre,
                qacc=snap_qacc,
                qd_post=qd_post,
                tau_ff=snap_tau_ff,
                tau_fb=tau_fb,
                sim_time=float(data.time),
                dt_s=float(model.opt.timestep),
                qvel_post=np.array(data.qvel, dtype=np.float64, copy=True),
                rk4_stage0=rk4,
            )
        if torque_monitor is not None:
            mon_dofs = torque_monitor._dof_ids
            if has_dofs and tau_ff is not None:
                if not isinstance(arm_dofs, slice) and np.array_equal(arm_dofs, mon_dofs):
                    ff_arm = tau_ff
                else:
                    tau_ff_full = np.zeros(int(model.nv), dtype=np.float64)
                    tau_ff_full[arm_dofs] = tau_ff
                    ff_arm = tau_ff_full[mon_dofs]
            else:
                ff_arm = np.zeros(len(mon_dofs), dtype=np.float64)
            torque_monitor.check_step(
                data,
                tau_ff=ff_arm,
                emit=not defer_torque_emit,
            )
    finally:
        if has_dofs and prev_applied is not None and tau_ff is not None and injected is not None:
            if np.array_equal(data.qfrc_applied[arm_dofs], injected):
                data.qfrc_applied[arm_dofs] = prev_applied
            else:
                data.qfrc_applied[arm_dofs] -= tau_ff
    return snapshot


def update_ft_sensor_with_gravity_compensation(
    model: Any,
    data: Any,
    ft_sensor: Any,
    arm_dofs: Any,
    *,
    reset: bool = False,
    zero: bool = False,
    auto_reset: bool = False,
) -> Any:
    """Update, reset, or tare an AI1500 F/T reader under arm bias-force (qfrc_bias) feedforward.

    Preserves ``data.qfrc_applied[arm_dofs]`` and ``data.actuator_force`` across the reader's
    internal ``mj_forward`` evaluation so the arm is evaluated in its compensated pose without
    overwriting the step's actuator force.
    """
    if auto_reset and ft_sensor_needs_reset(ft_sensor, float(data.time), float(model.opt.timestep)):
        reset = True
    has_dofs = isinstance(arm_dofs, slice) or len(arm_dofs) > 0
    saved_actuator_force = data.actuator_force.copy()
    prev_applied: np.ndarray | None = None
    if has_dofs:
        prev_applied = np.array(data.qfrc_applied[arm_dofs], dtype=np.float64, copy=True)
        mujoco.mj_forward(model, data)
        data.qfrc_applied[arm_dofs] = prev_applied + data.qfrc_bias[arm_dofs]
    try:
        if zero:
            ft_sensor.zero()
        if reset:
            ft_sensor.reset()
        return ft_sensor.update()
    finally:
        if has_dofs and prev_applied is not None:
            data.qfrc_applied[arm_dofs] = prev_applied
        data.actuator_force[:] = saved_actuator_force


def run_post_step_monitors(
    snapshot: ArmStepSnapshot | None,
    data: Any,
    *,
    collision_monitor: Any,
    torque_monitor: Any,
    step_rebound: Callable[[], None],
    phase: str,
    collision_exc_types: type[Exception] | tuple[type[Exception], ...] = Exception,
    on_collision_error: Callable[[Exception], None] | None = None,
    require_finite_state: bool = False,
) -> None:
    """Run C31 collision handling and flush deferred torque-overload notifications."""
    collision_exc: Exception | None = None
    if snapshot is not None and (
        not require_finite_state
        or (bool(np.all(np.isfinite(data.qpos))) and bool(np.all(np.isfinite(data.qvel))))
    ):
        try:
            collision_monitor.observe_and_handle(
                snapshot,
                data,
                step_fn=step_rebound,
                phase=phase,
            )
        except collision_exc_types as exc:
            if on_collision_error is not None:
                on_collision_error(exc)
            collision_exc = exc
    if collision_exc is not None:
        try:
            torque_monitor.flush_pending()
        except (TorqueOverloadError, TorqueOverloadWarning) as torque_exc:
            collision_exc.add_note(f"concurrent torque overload: {torque_exc}")
        raise collision_exc
    torque_monitor.flush_pending()


class _ArmMonitorsMixin:
    """Shared torque-overload and C31 collision-monitor accessors for MuJoCo simulators."""

    _torque_monitor: ArmTorqueMonitor
    _collision_monitor: ArmCollisionMonitor

    @property
    def torque_monitor(self) -> ArmTorqueMonitor:
        """Arm joint torque overload monitor tracking combined feedforward + feedback torques."""
        return self._torque_monitor

    def torque_overload_summary(self) -> TorqueOverloadSummary:
        """Return aggregated arm torque overload and utilization statistics."""
        return self._torque_monitor.summary()

    def reset_torque_monitor(self) -> None:
        """Reset accumulated torque overload statistics and episode state."""
        self._torque_monitor.reset()

    @property
    def collision_monitor(self) -> ArmCollisionMonitor:
        """C31 current-dynamics collision monitor for the simulated arm."""
        return self._collision_monitor

    @property
    def collision_sensitivity(self) -> int:
        """Active C31 collision sensitivity (0=disabled, 1..5=enabled)."""
        return self._collision_monitor.sensitivity

    def set_collision_sensitivity(self, value: int) -> None:
        """Set C31 collision sensitivity (0=off, 1..5=on) and clear accumulated credits."""
        self._collision_monitor.set_sensitivity(value)

    def set_collision_rebound(self, enabled: bool) -> None:
        """Enable or disable post-collision joint rebound on C31 trigger."""
        self._collision_monitor.set_rebound(enabled)

    def clean_collision_error(self) -> None:
        """Clear any latched C31 collision error, rebound lock, and credit integrators."""
        self._collision_monitor.clean_error()

    @property
    def last_collision_event(self) -> dict[str, Any] | None:
        """JSON-serializable event dict for the latched or last triggered C31 collision."""
        return self._collision_monitor.last_event_dict
