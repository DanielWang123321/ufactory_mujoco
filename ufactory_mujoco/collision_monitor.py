"""MuJoCo closed-loop C31 current-and-dynamics collision monitor and joint rebound.

Monitors simulated arm steps using exact pre-step inverse dynamics on an isolated,
contact/limit/equality-free ``MjModel`` clone via ``mujoco.mj_inverse`` (using
``(q_pre, qd_pre)`` paired with post-step ``data.qacc``). The combined motor drive
torque ``tau_drive = tau_ff + tau_fb`` (bias feedforward + actuator feedback) is
passed directly to :class:`CurrentCollisionDetector` as ``tau_measured_nm``.

Friction handling:
- When ``include_friction`` is ``False`` (``compensated`` joint friction),
  ``mjDSBL_FRICTIONLOSS`` is enabled and arm ``dof_frictionloss`` is cleared on
  the dynamics clone.
- When ``include_friction`` is ``True`` (``coulomb`` joint friction),
  ``mjDSBL_FRICTIONLOSS`` stays cleared so ``mujoco.mj_inverse`` incorporates
  MuJoCo's Coulomb friction constraint directly; do NOT add ``frictionloss * sign(qd)``
  manually.
"""

from __future__ import annotations

import copy
import logging
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np

from ._arm_mapping import (
    joint_limits_for_ids,
    resolve_actuator_physical_order,
    resolve_joint_actuators,
)
from ._sim_step import ArmStepSnapshot
from .collision_detection import (
    C31_MIN_JOINT_SPEED_RAD_S,
    ERROR_COLLISION,
    MAX_COLLISION_SENSITIVITY,
    MIN_COLLISION_SENSITIVITY,
    CollisionCheckResult,
    CollisionJointCoefficients,
    CurrentCollisionDetector,
    _validate_finite_float,
    _validate_int_in_range,
    resolve_joint_coefficients,
)
from .compose import load_model
from .joint_dynamics import FRICTION_COULOMB, arm_for_model_name, joint_dynamics_values, model_name

logger = logging.getLogger(__name__)

CollisionMode = Literal["raise", "warn", "record"]

_VALID_MODES: tuple[CollisionMode, ...] = ("raise", "warn", "record")


class CollisionWarning(RuntimeWarning):
    """Issued once when C31 collision detection triggers in ``warn`` mode."""


class CollisionMonitorError(RuntimeError):
    """Raised when closed-loop MuJoCo simulation triggers or holds a C31 collision latch."""

    def __init__(
        self,
        result: CollisionCheckResult,
        *,
        step: int = 0,
        sim_time: float = 0.0,
        phase: str = "",
        rebound_enabled: bool = False,
        on_trigger_error: Exception | None = None,
        rebound_error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error_code = int(result.error_code) if result.error_code else ERROR_COLLISION
        self.step = int(step)
        self.sim_time = float(sim_time)
        self.phase = str(phase)
        self.rebound_enabled = bool(rebound_enabled)
        self.on_trigger_error = on_trigger_error
        self.rebound_error = rebound_error
        prefix = f"[{self.phase} step={self.step}] " if self.phase else ""
        suffix = (
            f" (rebound failed: {type(rebound_error).__name__}: {rebound_error})"
            if rebound_error is not None
            else ""
        )
        super().__init__(f"{prefix}{result.message}{suffix}")

    def event_dict(self) -> dict[str, Any]:
        """Return a strict JSON-serializable event dictionary for this collision."""
        return collision_result_to_event_dict(
            self.result,
            rebound_enabled=self.rebound_enabled,
            phase=self.phase,
            step=self.step,
            time_s=self.sim_time,
        )


def collision_result_to_event_dict(
    result: CollisionCheckResult,
    *,
    rebound_enabled: bool = False,
    phase: str = "",
    step: int | None = None,
    time_s: float | None = None,
) -> dict[str, Any]:
    """Convert a :class:`CollisionCheckResult` into a strict JSON-serializable dict."""
    event_dict: dict[str, Any] = {
        "triggered": bool(result.triggered),
        "error_code": int(result.error_code) if result.triggered else 0,
        "sensitivity": int(result.sensitivity),
        "rebound_enabled": bool(rebound_enabled),
        "phase": str(phase),
        "trigger_joint": None if result.trigger_joint is None else int(result.trigger_joint),
        "rebound_joint": None if result.rebound_joint is None else int(result.rebound_joint),
        "rebound_direction": float(result.rebound_direction),
        "max_tau_diff_joint": int(result.max_tau_diff_joint),
        "max_credit_joint": int(result.max_credit_joint),
        "tau_theory_nm": [float(v) for v in result.tau_theory_nm],
        "tau_measured_nm": [float(v) for v in result.tau_measured_nm],
        "tau_diff_nm": [float(v) for v in result.tau_diff_nm],
        "credits": [float(v) for v in result.credits],
        "active_levels": [int(v) for v in result.active_levels],
        "message": str(result.message),
    }
    if step is not None:
        event_dict["step"] = int(step)
    if time_s is not None:
        event_dict["time_s"] = float(time_s)
    return event_dict


@dataclass(frozen=True)
class ArmCollisionMonitorConfig:
    """Configuration for closed-loop MuJoCo C31 current-dynamics collision monitoring."""

    sensitivity: int = 0
    rebound_enabled: bool = False
    rebound_angle_rad: float = 0.05
    rebound_duration_s: float = 0.1
    mode: CollisionMode = "raise"
    include_friction: bool | None = None
    min_speed_rad_s: float = C31_MIN_JOINT_SPEED_RAD_S

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "sensitivity",
            _validate_int_in_range(
                self.sensitivity, "sensitivity", MIN_COLLISION_SENSITIVITY, MAX_COLLISION_SENSITIVITY
            ),
        )
        if not isinstance(self.rebound_enabled, bool):
            raise TypeError("rebound_enabled must be a bool")
        object.__setattr__(
            self,
            "rebound_angle_rad",
            _validate_finite_float(self.rebound_angle_rad, "rebound_angle_rad", allow_zero=False),
        )
        object.__setattr__(
            self,
            "rebound_duration_s",
            _validate_finite_float(self.rebound_duration_s, "rebound_duration_s", allow_zero=False),
        )
        if self.mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {self.mode!r}")
        if self.include_friction is not None and not isinstance(self.include_friction, bool):
            raise TypeError("include_friction must be bool or None")
        object.__setattr__(
            self,
            "min_speed_rad_s",
            _validate_finite_float(self.min_speed_rad_s, "min_speed_rad_s", allow_zero=True),
        )


def resolve_collision_monitor_config(
    *,
    sensitivity: int = 0,
    rebound: bool = False,
    config: ArmCollisionMonitorConfig | None = None,
) -> ArmCollisionMonitorConfig:
    """Resolve explicit shortcut flags and optional ``ArmCollisionMonitorConfig`` without ambiguity."""
    sens = _validate_int_in_range(sensitivity, "sensitivity", MIN_COLLISION_SENSITIVITY, MAX_COLLISION_SENSITIVITY)
    if not isinstance(rebound, bool):
        raise TypeError("collision_rebound must be a bool")
    if config is None:
        return ArmCollisionMonitorConfig(sensitivity=sens, rebound_enabled=rebound)
    if not isinstance(config, ArmCollisionMonitorConfig):
        raise TypeError(
            f"collision_monitor_config must be ArmCollisionMonitorConfig or None, got {type(config).__name__}"
        )
    if sens != 0 and sens != config.sensitivity:
        raise ValueError(
            f"Conflicting collision_sensitivity={sens} and "
            f"collision_monitor_config.sensitivity={config.sensitivity}"
        )
    if rebound and not config.rebound_enabled:
        raise ValueError(
            "Conflicting collision_rebound=True and collision_monitor_config.rebound_enabled=False"
        )
    return config


def _clone_dynamics_source(source: Any) -> mujoco.MjModel:
    if isinstance(source, mujoco.MjModel):
        return copy.deepcopy(source)
    # Accept ArmDynamics without importing dynamics package at module load time.
    dyn_model = getattr(source, "model", None)
    if isinstance(dyn_model, mujoco.MjModel):
        return copy.deepcopy(dyn_model)
    if isinstance(source, (str, Path, mujoco.MjSpec)):
        return load_model(source)
    raise TypeError(
        "dynamics_model must be MjModel, ArmDynamics, MjSpec, path, model name, or None; "
        f"got {type(source).__name__}"
    )


class ArmCollisionMonitor:
    """Closed-loop MuJoCo C31 collision monitor delegating math to :class:`CurrentCollisionDetector`.

    When ``sensitivity == 0`` (the default), the isolated inverse-dynamics model clone is
    never created and ``active`` is ``False``, so callers pay zero step overhead.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        actuator_ids: Sequence[int],
        *,
        robot_key: str | None = None,
        config: ArmCollisionMonitorConfig | None = None,
        dynamics_model: Any | None = None,
        on_trigger: Callable[[CollisionCheckResult], None] | None = None,
        on_hold: Callable[[mujoco.MjData], None] | None = None,
    ) -> None:
        self._model = model
        self._config = config or ArmCollisionMonitorConfig()
        self._dynamics_source = dynamics_model
        self._on_trigger = on_trigger
        self._on_hold = on_hold

        inferred_robot = robot_key if robot_key is not None else arm_for_model_name(model_name(model))
        self._robot_key = str(inferred_robot) if inferred_robot is not None else (model_name(model) or "arm")
        self._standard_arm: str | None = (
            str(inferred_robot) if inferred_robot is not None else None
        )

        resolved = resolve_joint_actuators(model, actuator_ids)
        self._act_ids = resolved.act_ids
        self._jnt_ids = resolved.jnt_ids
        self._qpos_ids = resolved.qpos_ids
        self._dof_ids = resolved.dof_ids
        self._joint_names = resolved.joint_names
        self._q_lo, self._q_hi = joint_limits_for_ids(model, self._jnt_ids)
        self._dof = int(self._act_ids.size)

        phys_order = resolve_actuator_physical_order(
            model,
            self._act_ids.tolist(),
            robot_key=self._standard_arm,
        )

        joint_coeffs: CollisionJointCoefficients | None = None
        if (self._standard_arm is not None or phys_order is not None) and self._dof > 0:
            coeff_key = self._standard_arm if self._standard_arm is not None else self._robot_key
            base_coeffs = resolve_joint_coefficients(coeff_key, self._dof)
            if phys_order is not None:
                order_idx = list(phys_order)
                joint_coeffs = CollisionJointCoefficients(
                    torque_scale=base_coeffs.torque_scale[order_idx].copy(),
                    time_scale=base_coeffs.time_scale[order_idx].copy(),
                    is_small_joint=base_coeffs.is_small_joint[order_idx].copy(),
                )
            else:
                joint_coeffs = base_coeffs

        self._detector = CurrentCollisionDetector(
            self._robot_key,
            max(1, self._dof),
            sensitivity=self._config.sensitivity if self._dof > 0 else 0,
            min_speed_rad_s=self._config.min_speed_rad_s,
            joint_coefficients=joint_coeffs if (joint_coeffs is not None and self._dof > 0) else None,
        )
        self._rebound_enabled = bool(self._config.rebound_enabled)

        if self._config.include_friction is None:
            self._include_friction = (
                bool(np.any(np.abs(model.dof_frictionloss[self._dof_ids]) > 1e-6))
                if self._dof > 0
                else False
            )
        else:
            self._include_friction = bool(self._config.include_friction)

        self._dyn_model: mujoco.MjModel | None = None
        self._dyn_data: mujoco.MjData | None = None
        self._dyn_qpos_ids: np.ndarray = np.empty(0, dtype=np.intp)
        self._dyn_dof_ids: np.ndarray = np.empty(0, dtype=np.intp)
        self._dyn_same_layout = False

        self._step_count = 0
        self._in_rebound = False
        self._error_code = 0
        self._latched_collision: CollisionCheckResult | None = None
        self._rebounded_collision: CollisionCheckResult | None = None
        self._pending_rebound_collision: CollisionCheckResult | None = None
        self._latched_rebound_enabled = False
        self._latched_step = 0
        self._latched_time = 0.0
        self._latched_phase = ""
        self._warned_for_latch = False
        self._last_result: CollisionCheckResult | None = None

        if self._config.sensitivity > 0 and self._dof > 0:
            self._ensure_dynamics_model()

    # -- properties ---------------------------------------------------------
    @property
    def config(self) -> ArmCollisionMonitorConfig:
        return self._config

    @property
    def detector(self) -> CurrentCollisionDetector:
        return self._detector

    @property
    def active(self) -> bool:
        """Whether C31 monitoring should capture and evaluate the next physics step."""
        return self._dof > 0 and self._detector.sensitivity > 0 and not self._in_rebound

    @property
    def sensitivity(self) -> int:
        return self._detector.sensitivity

    @property
    def rebound_enabled(self) -> bool:
        return self._rebound_enabled

    @property
    def include_friction(self) -> bool:
        return self._include_friction

    @property
    def error_code(self) -> int:
        return self._error_code

    @property
    def is_latched(self) -> bool:
        return (
            self._error_code == ERROR_COLLISION
            and self._latched_collision is not None
            and self._latched_collision.triggered
        )

    @property
    def latched_collision(self) -> CollisionCheckResult | None:
        return self._latched_collision

    @property
    def latched_rebounded(self) -> bool:
        return (
            self.is_latched
            and self._latched_collision is not None
            and self._rebounded_collision is self._latched_collision
        )

    @property
    def last_result(self) -> CollisionCheckResult | None:
        return self._last_result

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def last_event_dict(self) -> dict[str, Any] | None:
        """JSON-serializable dict for the latched or most recently triggered C31 event."""
        res = self._latched_collision if self.is_latched else self._last_result
        if res is None or not res.triggered:
            return None
        return collision_result_to_event_dict(
            res,
            rebound_enabled=self._latched_rebound_enabled if self.is_latched else self._rebound_enabled,
            phase=self._latched_phase if self.is_latched else "",
            step=self._latched_step if self.is_latched else self._step_count,
            time_s=self._latched_time if self.is_latched else None,
        )

    # -- configuration ------------------------------------------------------
    def set_sensitivity(self, value: int) -> None:
        """Set C31 sensitivity (0=off, 1..5=on), clearing accumulated credits."""
        sens = _validate_int_in_range(value, "sensitivity", MIN_COLLISION_SENSITIVITY, MAX_COLLISION_SENSITIVITY)
        if self._dof == 0:
            self._detector.set_sensitivity(0)
            return
        self._detector.set_sensitivity(sens)
        if sens > 0:
            self._ensure_dynamics_model()

    def set_rebound(self, enabled: bool) -> None:
        """Enable or disable post-collision joint rebound."""
        if not isinstance(enabled, bool):
            raise TypeError("rebound enabled flag must be a bool")
        self._rebound_enabled = enabled

    def _ensure_dynamics_model(self) -> None:
        if self._dyn_model is not None:
            return
        if self._dynamics_source is None:
            dyn_model = copy.deepcopy(self._model)
        else:
            dyn_model = _clone_dynamics_source(self._dynamics_source)

        dyn_qpos_ids: list[int] = []
        dyn_dof_ids: list[int] = []
        for jname in self._joint_names:
            jid = mujoco.mj_name2id(dyn_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise ValueError(f"Collision dynamics model is missing arm joint {jname!r}")
            dyn_qpos_ids.append(int(dyn_model.jnt_qposadr[jid]))
            dyn_dof_ids.append(int(dyn_model.jnt_dofadr[jid]))
        self._dyn_qpos_ids = np.asarray(dyn_qpos_ids, dtype=np.intp)
        self._dyn_dof_ids = np.asarray(dyn_dof_ids, dtype=np.intp)
        self._dyn_same_layout = (
            int(dyn_model.nq) == int(self._model.nq)
            and int(dyn_model.nv) == int(self._model.nv)
            and np.array_equal(self._dyn_qpos_ids, self._qpos_ids)
            and np.array_equal(self._dyn_dof_ids, self._dof_ids)
        )

        dyn_model.opt.disableflags |= (
            int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
            | int(mujoco.mjtDisableBit.mjDSBL_LIMIT)
            | int(mujoco.mjtDisableBit.mjDSBL_EQUALITY)
        )
        if self._include_friction:
            dyn_model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS)
            if (
                self._standard_arm is not None
                and not np.any(np.abs(dyn_model.dof_frictionloss[self._dyn_dof_ids]) > 1e-6)
            ):
                coulomb_fl = joint_dynamics_values(self._standard_arm, FRICTION_COULOMB).frictionloss
                if len(coulomb_fl) == self._dof:
                    dyn_model.dof_frictionloss[self._dyn_dof_ids] = np.asarray(coulomb_fl, dtype=np.float64)
        else:
            dyn_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS)
            dyn_model.dof_frictionloss[self._dyn_dof_ids] = 0.0

        self._dyn_model = dyn_model
        self._dyn_data = mujoco.MjData(dyn_model)
        self._sync_dyn_model_options()

    def _sync_dyn_model_options(self, dt_s: float | None = None) -> None:
        """Sync clone timestep and integrator with the live simulation model."""
        assert self._dyn_model is not None
        self._dyn_model.opt.timestep = float(self._model.opt.timestep if dt_s is None else dt_s)
        self._dyn_model.opt.integrator = int(self._model.opt.integrator)
        self._dyn_model.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_INVDISCRETE)

    # -- lifecycle ----------------------------------------------------------
    def reset(self) -> None:
        """Clear credit integrators and pending rebound WITHOUT releasing an active latch."""
        self._detector.reset()
        self._pending_rebound_collision = None

    def clean_error(self) -> None:
        """Clear any latched C31 collision error, rebound lock, and credit integrators."""
        self._error_code = 0
        self._latched_collision = None
        self._rebounded_collision = None
        self._pending_rebound_collision = None
        self._latched_rebound_enabled = False
        self._latched_step = 0
        self._latched_time = 0.0
        self._latched_phase = ""
        self._warned_for_latch = False
        self._last_result = None
        self.reset()

    # -- evaluation ---------------------------------------------------------
    def _compute_tau_theory(self, snapshot: ArmStepSnapshot) -> np.ndarray:
        self._ensure_dynamics_model()
        assert self._dyn_model is not None and self._dyn_data is not None
        self._sync_dyn_model_options(dt_s=snapshot.dt_s)

        d = self._dyn_data
        if self._dyn_same_layout:
            d.qpos[:] = snapshot.q_pre
            d.qvel[:] = snapshot.qd_pre
            d.qacc[:] = snapshot.qacc
        else:
            d.qpos[:] = self._dyn_model.qpos0
            d.qpos[self._dyn_qpos_ids] = snapshot.q_pre[self._qpos_ids]
            d.qvel[:] = 0.0
            d.qvel[self._dyn_dof_ids] = snapshot.qd_pre[self._dof_ids]
            d.qacc[:] = 0.0
            d.qacc[self._dyn_dof_ids] = snapshot.qacc[self._dof_ids]
        d.qfrc_applied[:] = 0.0
        d.ctrl[:] = 0.0
        mujoco.mj_inverse(self._dyn_model, d)
        return np.array(d.qfrc_inverse[self._dyn_dof_ids], dtype=np.float64, copy=True)

    def observe_snapshot(self, snapshot: ArmStepSnapshot, *, phase: str = "") -> CollisionCheckResult:
        """Evaluate one captured physics step against inverse dynamics (does not raise)."""
        if self._dof == 0:
            raise RuntimeError("ArmCollisionMonitor has no monitored arm joint actuators")
        if self.is_latched:
            assert self._latched_collision is not None
            return self._latched_collision

        tau_theory = self._compute_tau_theory(snapshot)
        tau_drive = snapshot.tau_ff + snapshot.tau_fb
        result = self._detector.update(
            tau_theory,
            qd_rad_s=snapshot.qd_post,
            dt_s=snapshot.dt_s,
            tau_measured_nm=tau_drive,
        )

        self._step_count += 1
        self._last_result = result
        if result.triggered:
            self._error_code = ERROR_COLLISION
            self._latched_collision = result
            self._rebounded_collision = None
            self._latched_rebound_enabled = bool(self._rebound_enabled)
            self._pending_rebound_collision = result if self._rebound_enabled else None
            self._latched_step = self._step_count
            self._latched_time = snapshot.sim_time
            self._latched_phase = str(phase)
            self._warned_for_latch = False
        return result

    def hold_stopped(self, data: mujoco.MjData, q_hold: Sequence[float] | np.ndarray | None = None) -> np.ndarray:
        """Command the arm actuators to hold ``q_hold`` (or current ``data.qpos``)."""
        if self._dof == 0:
            return np.empty(0, dtype=np.float64)
        if q_hold is None:
            q_target = np.array(data.qpos[self._qpos_ids], dtype=np.float64, copy=True)
        else:
            q_target = np.asarray(q_hold, dtype=np.float64).reshape(-1).copy()
            if q_target.shape != (self._dof,):
                raise ValueError(f"q_hold must have shape ({self._dof},), got {q_target.shape}")
        if not np.all(np.isfinite(q_target)):
            return q_target
        data.ctrl[self._act_ids] = q_target
        if self._on_hold is not None:
            self._on_hold(data)
        return q_target

    def execute_rebound(
        self,
        data: mujoco.MjData,
        *,
        step_fn: Callable[[], None],
        dt_s: float,
        result: CollisionCheckResult | None = None,
    ) -> np.ndarray:
        """Retreat ``rebound_joint`` along ``rebound_direction`` once per latched collision event."""
        dt = _validate_finite_float(dt_s, "dt_s", allow_zero=False)
        q_now = np.array(data.qpos[self._qpos_ids], dtype=np.float64, copy=True)
        if not self._rebound_enabled or not self.is_latched:
            return self.hold_stopped(data, q_now)
        active = self._latched_collision
        if (
            active is None
            or self._pending_rebound_collision is not active
            or (result is not None and result is not active)
            or self._rebounded_collision is active
            or not active.triggered
            or active.rebound_joint is None
            or active.rebound_direction == 0.0
        ):
            return self.hold_stopped(data, q_now)

        # Atomically bind rebound consumption to this exact latched event before stepping.
        self._pending_rebound_collision = None
        self._rebounded_collision = active
        if self._on_hold is not None:
            self._on_hold(data)
        j = int(active.rebound_joint)
        direction = float(active.rebound_direction)
        q_target = q_now.copy()
        q_target[j] = float(
            np.clip(q_now[j] + direction * self._config.rebound_angle_rad, self._q_lo[j], self._q_hi[j])
        )
        n_steps = max(1, int(round(self._config.rebound_duration_s / dt)))

        self._in_rebound = True
        try:
            for step_idx in range(1, n_steps + 1):
                alpha = float(step_idx) / float(n_steps)
                data.ctrl[self._act_ids] = q_now + alpha * (q_target - q_now)
                step_fn()
        except Exception:
            if np.all(np.isfinite(data.qpos[self._qpos_ids])):
                self.hold_stopped(data)
            raise
        finally:
            self._in_rebound = False
        return self.hold_stopped(data, q_target)

    def assert_not_latched(self, data: mujoco.MjData, *, phase: str = "") -> None:
        """Refuse further motion when a C31 collision is latched in ``raise`` mode."""
        if not self.is_latched or self._config.mode != "raise":
            return
        self.hold_stopped(data)
        assert self._latched_collision is not None
        raise CollisionMonitorError(
            self._latched_collision,
            step=self._latched_step,
            sim_time=self._latched_time,
            phase=phase or self._latched_phase,
            rebound_enabled=self._latched_rebound_enabled,
        )

    def observe_and_handle(
        self,
        snapshot: ArmStepSnapshot,
        data: mujoco.MjData,
        *,
        step_fn: Callable[[], None] | None = None,
        phase: str = "",
        on_trigger: Callable[[CollisionCheckResult], None] | None = None,
    ) -> CollisionCheckResult:
        """Evaluate ``snapshot`` and apply ``mode`` (``raise`` / ``warn`` / ``record``)."""
        if self.is_latched:
            assert self._latched_collision is not None
            if self._config.mode == "raise":
                self.hold_stopped(data)
                raise CollisionMonitorError(
                    self._latched_collision,
                    step=self._latched_step,
                    sim_time=self._latched_time,
                    phase=phase or self._latched_phase,
                    rebound_enabled=self._latched_rebound_enabled,
                )
            return self._latched_collision

        result = self.observe_snapshot(snapshot, phase=phase)
        if not result.triggered:
            return result

        callback = on_trigger if on_trigger is not None else self._on_trigger
        trigger_callback_error: Exception | None = None
        if callback is not None:
            try:
                callback(result)
            except Exception as exc:
                trigger_callback_error = exc
                logger.warning(
                    "ArmCollisionMonitor on_trigger callback failed; continuing safety handling for C31: %s",
                    exc,
                    exc_info=True,
                )

        if self._config.mode == "record":
            return result

        if self._config.mode == "warn":
            if not self._warned_for_latch:
                self._warned_for_latch = True
                warnings.warn(result.message, CollisionWarning, stacklevel=2)
            return result

        # mode == "raise"
        rebound_error: Exception | None = None
        if self._rebound_enabled and step_fn is not None:
            try:
                self.execute_rebound(data, step_fn=step_fn, dt_s=snapshot.dt_s, result=result)
            except Exception as exc:
                rebound_error = exc
                logger.warning(
                    "ArmCollisionMonitor rebound failed; preserving C31 latch: %s",
                    exc,
                    exc_info=True,
                )
        else:
            self.hold_stopped(data)
        err = CollisionMonitorError(
            result,
            step=self._latched_step,
            sim_time=self._latched_time,
            phase=self._latched_phase,
            rebound_enabled=self._latched_rebound_enabled,
            on_trigger_error=trigger_callback_error,
            rebound_error=rebound_error,
        )
        if rebound_error is not None:
            raise err from rebound_error
        raise err


__all__ = [
    "ArmCollisionMonitor",
    "ArmCollisionMonitorConfig",
    "CollisionMode",
    "CollisionMonitorError",
    "CollisionWarning",
    "collision_result_to_event_dict",
    "resolve_collision_monitor_config",
]
