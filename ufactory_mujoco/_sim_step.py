"""Shared physics step, arm gravity-feedforward, and F/T sensor reset helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mujoco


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
) -> None:
    """Advance MuJoCo by one step with current-step gravity-compensation feedforward on ``arm_dofs``.

    Calls ``mj_step1`` -> apply ``qfrc_bias[arm_dofs]`` -> optional ``before_step2`` -> ``mj_step2`` ->
    optional ``torque_monitor.check_step(data)``, falling back to ``mj_forward`` + ``mj_step`` when the
    integrator is ``mjINT_RK4`` (``mj_step1``/``mj_step2`` do not support RK4).
    """
    rk4 = int(model.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_RK4)
    has_dofs = isinstance(arm_dofs, slice) or len(arm_dofs) > 0
    if rk4:
        mujoco.mj_forward(model, data)
    else:
        mujoco.mj_step1(model, data)
    try:
        if has_dofs:
            data.qfrc_applied[arm_dofs] = data.qfrc_bias[arm_dofs]
        if before_step2 is not None:
            before_step2()
        if rk4:
            mujoco.mj_step(model, data)
        else:
            mujoco.mj_step2(model, data)
        if torque_monitor is not None:
            torque_monitor.check_step(data)
    finally:
        if has_dofs:
            data.qfrc_applied[arm_dofs] = 0.0
