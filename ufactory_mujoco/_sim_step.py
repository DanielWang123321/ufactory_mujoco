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
) -> ArmStepSnapshot | None:
    """Advance MuJoCo by one step with current-step gravity-compensation feedforward on ``arm_dofs``.

    Calls ``mj_step1`` -> apply ``qfrc_bias[arm_dofs]`` -> optional ``before_step2`` -> ``mj_step2`` ->
    optional ``torque_monitor.check_step(data)``, falling back to ``mj_forward`` + ``mj_step`` when the
    integrator is ``mjINT_RK4`` (``mj_step1``/``mj_step2`` do not support RK4).

    When ``capture_snapshot`` is True, captures pre-step ``(q_pre, qd_pre, tau_ff)`` and post-step
    ``(qacc, qd_post, tau_fb, sim_time, dt_s)`` for exact C31 inverse-dynamics comparison. Default
    False performs zero extra copies and returns ``None``.
    """
    rk4 = int(model.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_RK4)
    has_dofs = isinstance(arm_dofs, slice) or len(arm_dofs) > 0
    if rk4:
        mujoco.mj_forward(model, data)
    else:
        mujoco.mj_step1(model, data)
    snapshot: ArmStepSnapshot | None = None
    try:
        if has_dofs:
            data.qfrc_applied[arm_dofs] = data.qfrc_bias[arm_dofs]
        if before_step2 is not None:
            before_step2()
        if capture_snapshot:
            q_pre = np.array(data.qpos, dtype=np.float64, copy=True)
            qd_pre = np.array(data.qvel, dtype=np.float64, copy=True)
            tau_ff = (
                np.array(data.qfrc_bias[arm_dofs], dtype=np.float64, copy=True)
                if has_dofs
                else np.empty(0, dtype=np.float64)
            )
        if rk4:
            mujoco.mj_step(model, data)
        else:
            mujoco.mj_step2(model, data)
        if capture_snapshot:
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
                qacc=np.array(data.qacc, dtype=np.float64, copy=True),
                qd_post=qd_post,
                tau_ff=tau_ff,
                tau_fb=tau_fb,
                sim_time=float(data.time),
                dt_s=float(model.opt.timestep),
            )
        if torque_monitor is not None:
            torque_monitor.check_step(data)
    finally:
        if has_dofs:
            data.qfrc_applied[arm_dofs] = 0.0
    return snapshot
