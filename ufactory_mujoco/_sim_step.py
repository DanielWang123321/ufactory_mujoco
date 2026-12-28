"""Shared physics step, arm gravity-feedforward, and F/T sensor reset helpers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np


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
    out_torque_error: list[BaseException] | None = None,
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
    When ``out_torque_error`` is provided, a ``TorqueOverloadError`` (or ``RuntimeError`` subclass)
    raised by ``torque_monitor.check_step`` is appended instead of raised immediately so callers can
    finish C31 collision monitoring before surfacing the error.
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
            tau_ff_full = np.zeros(int(model.nv), dtype=np.float64)
            if has_dofs and tau_ff is not None:
                tau_ff_full[arm_dofs] = tau_ff
            if defer_torque_emit:
                torque_monitor.check_step(data, tau_ff=tau_ff_full, tau_ff_order="dof", emit=False)
            elif out_torque_error is None:
                torque_monitor.check_step(data, tau_ff=tau_ff_full, tau_ff_order="dof")
            else:
                from .torque_monitor import TorqueOverloadError, TorqueOverloadWarning

                try:
                    torque_monitor.check_step(data, tau_ff=tau_ff_full, tau_ff_order="dof")
                except (TorqueOverloadError, TorqueOverloadWarning) as exc:
                    out_torque_error.append(exc)
    finally:
        if has_dofs and prev_applied is not None and tau_ff is not None and injected is not None:
            if np.array_equal(data.qfrc_applied[arm_dofs], injected):
                data.qfrc_applied[arm_dofs] = prev_applied
            else:
                data.qfrc_applied[arm_dofs] -= tau_ff
    return snapshot
