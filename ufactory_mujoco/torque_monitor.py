"""Runtime arm joint torque overload detection for MuJoCo simulations.

Both ``SimRobot`` and ``RailSimulation`` apply model-based bias-force feedforward
(``data.qfrc_applied = data.qfrc_bias``) on arm DOFs alongside position-servo feedback
(``data.actuator_force``). MuJoCo clamps ``actuator_force`` to ``actuator_forcerange``
alone, so the combined joint torque ``tau_total = tau_ff + tau_fb`` can exceed the
hardware joint torque limit under heavy payloads or external disturbances without
clamping. ``ArmTorqueMonitor`` detects and summarizes those exceedances.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

OverloadMode = Literal["warn", "raise", "ignore"]
_VALID_MODES: tuple[OverloadMode, ...] = ("warn", "raise", "ignore")
_PACKAGE_DIR = str(Path(__file__).resolve().parent)


class TorqueOverloadWarning(RuntimeWarning):
    """Issued once per contiguous arm joint torque overload episode in ``warn`` mode."""


class TorqueOverloadError(RuntimeError):
    """Raised when arm joint torque exceeds hardware actuator limits in ``raise`` mode."""

    def __init__(self, message: str, *, event: TorqueOverloadEvent) -> None:
        super().__init__(message)
        self.event = event


@dataclass(frozen=True)
class TorqueOverloadEvent:
    """Snapshot of the worst arm joint torque exceedance on a simulation step."""

    step: int
    sim_time: float
    joint_name: str
    joint_index: int
    tau_ff: float
    tau_fb: float
    tau_total: float
    limit_low: float
    limit_high: float
    utilization: float
    excess: float


@dataclass(frozen=True)
class TorqueOverloadSummary:
    """Aggregated torque utilization and overload statistics across simulation steps."""

    steps: int
    overload_steps: int
    overload_episodes: int
    max_contiguous_overload_steps: int
    max_utilization: float
    max_feedforward_utilization: float
    per_joint_overload_steps: dict[str, int]
    peak_event: TorqueOverloadEvent | None


def _signed_utilization(value: float, low: float, high: float) -> float:
    """Return limit utilization ratio (<= 1 inside [low, high], > 1 when exceeded)."""
    if not (math.isfinite(value) and math.isfinite(low) and math.isfinite(high)):
        raise ValueError(
            f"Non-finite torque utilization inputs: value={value!r}, low={low!r}, high={high!r}"
        )
    if low > high:
        raise ValueError(f"Invalid torque limits: low={low!r} > high={high!r}")
    if low == high:
        return 0.0 if value == low else math.inf
    if low < 0.0 < high:
        if value > 0.0:
            return value / high
        if value < 0.0:
            return value / low
        return 0.0
    if low == 0.0:
        return value / high if value >= 0.0 else 1.0 + abs(value) / high
    if high == 0.0:
        return abs(value) / abs(low) if value <= 0.0 else 1.0 + value / abs(low)
    mid = 0.5 * (low + high)
    half = 0.5 * (high - low)
    return abs(value - mid) / half


class ArmTorqueMonitor:
    """Monitor combined feedforward + feedback arm joint torques against ``forcerange``."""

    def __init__(
        self,
        model: mujoco.MjModel,
        actuator_ids: Sequence[int],
        *,
        mode: OverloadMode = "warn",
        min_steps: int = 1,
        tol: float = 1e-6,
    ) -> None:
        if mode not in _VALID_MODES:
            raise ValueError(f"overload mode must be one of {_VALID_MODES}, got {mode!r}")
        if isinstance(min_steps, bool) or int(min_steps) < 1:
            raise ValueError(f"overload min_steps must be an integer >= 1, got {min_steps!r}")
        if not math.isfinite(tol) or tol < 0.0:
            raise ValueError(f"overload tol must be finite and >= 0, got {tol!r}")

        self._model = model
        self.mode: OverloadMode = mode
        self.min_steps = int(min_steps)
        self.tol = float(tol)

        act_ids: list[int] = []
        dof_ids: list[int] = []
        names: list[str] = []
        seen_aids: set[int] = set()
        seen_jids: set[int] = set()

        for raw_aid in actuator_ids:
            aid = int(raw_aid)
            if not (0 <= aid < int(model.nu)):
                raise IndexError(f"Actuator id {aid} out of range [0, {model.nu})")
            if aid in seen_aids:
                raise ValueError(f"Duplicate actuator id {aid} in ArmTorqueMonitor")
            seen_aids.add(aid)
            if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
                continue
            jid = int(model.actuator_trnid[aid, 0])
            jname = model.joint(jid).name or f"joint_{jid}"
            jtype = int(model.jnt_type[jid])
            if jtype not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                raise ValueError(
                    f"Actuator {aid} targets non-1-DOF joint {jname!r} (type={jtype})"
                )
            if jid in seen_jids:
                raise ValueError(f"Multiple actuators target joint {jname!r} (joint id {jid})")
            seen_jids.add(jid)
            act_ids.append(aid)
            dof_ids.append(int(model.jnt_dofadr[jid]))
            names.append(jname)

        self._act_ids = np.asarray(act_ids, dtype=np.intp)
        self._dof_ids = np.asarray(dof_ids, dtype=np.intp)
        self._joint_names: tuple[str, ...] = tuple(names)
        self.reset()

    def reset(self) -> None:
        """Clear accumulated step counters, episode state, and peak overload event."""
        self._steps = 0
        self._overload_steps = 0
        self._overload_episodes = 0
        self._contiguous = 0
        self._max_contiguous = 0
        self._max_utilization = 0.0
        self._max_ff_utilization = 0.0
        self._per_joint_overload_steps: dict[str, int] = {name: 0 for name in self._joint_names}
        self._peak_event: TorqueOverloadEvent | None = None
        self._pending_notification: tuple[Literal["warn", "raise"], str, TorqueOverloadEvent] | None = None

    def flush_pending(self) -> None:
        """Emit any deferred overload warning or error recorded by ``check_step(..., emit=False)``."""
        pending = self._pending_notification
        self._pending_notification = None
        if pending is None:
            return
        kind, msg, event = pending
        if kind == "warn":
            warnings.warn(msg, TorqueOverloadWarning, skip_file_prefixes=(_PACKAGE_DIR,))
        else:
            raise TorqueOverloadError(msg, event=event)

    def check_step(
        self,
        data: mujoco.MjData,
        *,
        tau_ff: np.ndarray | None = None,
        tau_ff_order: Literal["actuator", "dof"] | None = None,
        emit: bool = True,
    ) -> TorqueOverloadEvent | None:
        """Inspect one completed physics step and enforce ``self.mode``.

        Must be called after ``mj_step`` while feedforward remains in ``data.qfrc_applied``
        (or passed explicitly via ``tau_ff`` with optional ``tau_ff_order`` in
        ``{"actuator", "dof"}``). Reads live ``actuator_forcerange`` and ``actuator_gear``
        from ``model`` and rejects non-finite torques before updating state.
        """
        if len(self._act_ids) == 0:
            self._steps += 1
            return None

        if tau_ff_order not in (None, "actuator", "dof"):
            raise ValueError(f"tau_ff_order must be 'actuator', 'dof', or None; got {tau_ff_order!r}")

        if tau_ff is None:
            ff = np.asarray(data.qfrc_applied[self._dof_ids], dtype=np.float64)
        else:
            ff_arr = np.asarray(tau_ff, dtype=np.float64)
            if ff_arr.ndim != 1:
                raise ValueError(f"tau_ff must be 1-D, got shape {ff_arr.shape}")
            if tau_ff_order == "dof":
                if ff_arr.shape != (int(self._model.nv),):
                    raise ValueError(
                        f"tau_ff length mismatch for tau_ff_order='dof': "
                        f"expected {int(self._model.nv)} (model.nv), got {ff_arr.shape[0]}"
                    )
                ff = ff_arr[self._dof_ids]
            elif tau_ff_order == "actuator":
                if ff_arr.shape != (len(self._act_ids),):
                    raise ValueError(
                        f"tau_ff length mismatch for tau_ff_order='actuator': "
                        f"expected {len(self._act_ids)} (arm actuators), got {ff_arr.shape[0]}"
                    )
                ff = ff_arr
            else:
                if (
                    ff_arr.shape == (len(self._act_ids),)
                    and len(self._act_ids) == int(self._model.nv)
                    and not np.array_equal(self._dof_ids, np.arange(len(self._act_ids), dtype=np.intp))
                ):
                    raise ValueError(
                        "ambiguous tau_ff order when actuators are reordered relative to DOFs; "
                        "pass tau_ff_order='dof' or tau_ff_order='actuator'"
                    )
                if ff_arr.shape == (len(self._act_ids),):
                    ff = ff_arr
                elif ff_arr.shape == (int(self._model.nv),):
                    ff = ff_arr[self._dof_ids]
                else:
                    raise ValueError(
                        f"tau_ff length mismatch: expected {len(self._act_ids)} (arm actuators) "
                        f"or {int(self._model.nv)} (model.nv), got {ff_arr.shape[0]}"
                    )

        forcelimited = self._model.actuator_forcelimited
        forcerange = self._model.actuator_forcerange
        gear_arr = self._model.actuator_gear
        act_force = data.actuator_force
        act_ids = self._act_ids

        # Pass 1: validate finiteness for every monitored joint before mutating any state.
        validated: list[tuple[int, str, float, float, float, float, float]] = []
        for idx, jname in enumerate(self._joint_names):
            aid = int(act_ids[idx])
            lo_act = float(forcerange[aid, 0])
            hi_act = float(forcerange[aid, 1])
            gear = float(gear_arr[aid, 0])
            if not (math.isfinite(lo_act) and math.isfinite(hi_act) and math.isfinite(gear)):
                raise ValueError(
                    f"Non-finite actuator limit/gear for joint {jname}: "
                    f"forcerange=({lo_act!r}, {hi_act!r}), gear={gear!r}"
                )
            val_ff = float(ff[idx])
            if not math.isfinite(val_ff):
                raise ValueError(f"Non-finite feedforward torque {val_ff!r} for joint {jname}")
            raw_fb = float(act_force[aid])
            val_fb = gear * raw_fb
            if not (math.isfinite(raw_fb) and math.isfinite(val_fb)):
                raise ValueError(
                    f"Non-finite feedback torque (force={raw_fb!r}, gear={gear!r}) for joint {jname}"
                )
            val_total = val_ff + val_fb
            if not math.isfinite(val_total):
                raise ValueError(
                    f"Non-finite total torque {val_total!r} (ff={val_ff!r}, fb={val_fb!r}) for joint {jname}"
                )
            if int(forcelimited[aid]) == 0 or gear == 0.0:
                continue
            if lo_act > hi_act:
                raise ValueError(
                    f"Invalid actuator forcerange ({lo_act!r}, {hi_act!r}) for joint {jname}"
                )
            lim_a, lim_b = lo_act * gear, hi_act * gear
            lo, hi = (lim_a, lim_b) if lim_a <= lim_b else (lim_b, lim_a)
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueError(f"Non-finite scaled torque limits ({lo!r}, {hi!r}) for joint {jname}")
            validated.append((idx, jname, lo, hi, val_ff, val_fb, val_total))

        # Pass 2: all inputs finite; record step, utilization, and overload state.
        step_idx = self._steps
        self._steps += 1
        step_peak_event: TorqueOverloadEvent | None = None
        any_overloaded = False
        sim_time = float(data.time)

        for idx, jname, lo, hi, val_ff, val_fb, val_total in validated:
            if lo == hi:
                u_total = 0.0 if abs(val_total - lo) <= self.tol else _signed_utilization(val_total, lo, hi)
                u_ff = 0.0 if abs(val_ff - lo) <= self.tol else _signed_utilization(val_ff, lo, hi)
            else:
                u_total = _signed_utilization(val_total, lo, hi)
                u_ff = _signed_utilization(val_ff, lo, hi)
            if u_total > self._max_utilization:
                self._max_utilization = u_total
            if u_ff > self._max_ff_utilization:
                self._max_ff_utilization = u_ff

            excess = max(0.0, val_total - hi, lo - val_total)
            if excess > self.tol:
                any_overloaded = True
                self._per_joint_overload_steps[jname] += 1
                event = TorqueOverloadEvent(
                    step=step_idx,
                    sim_time=sim_time,
                    joint_name=jname,
                    joint_index=idx,
                    tau_ff=val_ff,
                    tau_fb=val_fb,
                    tau_total=val_total,
                    limit_low=lo,
                    limit_high=hi,
                    utilization=u_total,
                    excess=excess,
                )
                if step_peak_event is None or (event.utilization, event.excess) > (
                    step_peak_event.utilization,
                    step_peak_event.excess,
                ):
                    step_peak_event = event

        if not any_overloaded or step_peak_event is None:
            self._contiguous = 0
            return None

        self._overload_steps += 1
        self._contiguous += 1
        if self._contiguous > self._max_contiguous:
            self._max_contiguous = self._contiguous
        if self._peak_event is None or (step_peak_event.utilization, step_peak_event.excess) > (
            self._peak_event.utilization,
            self._peak_event.excess,
        ):
            self._peak_event = step_peak_event

        if self._contiguous == self.min_steps:
            self._overload_episodes += 1

        should_warn = self.mode == "warn" and self._contiguous == self.min_steps
        should_raise = self.mode == "raise" and self._contiguous >= self.min_steps
        if should_warn or should_raise:
            msg = (
                f"Arm joint {step_peak_event.joint_name} torque overload at step {step_peak_event.step} "
                f"(t={step_peak_event.sim_time:.4f}s): total={step_peak_event.tau_total:.3f} Nm "
                f"(ff={step_peak_event.tau_ff:.3f} + fb={step_peak_event.tau_fb:.3f}) exceeds "
                f"[{step_peak_event.limit_low:.3f}, {step_peak_event.limit_high:.3f}] Nm "
                f"({step_peak_event.utilization * 100.0:.1f}% limit, excess={step_peak_event.excess:.4g} Nm)."
            )
            if not emit:
                self._pending_notification = (
                    "warn" if should_warn else "raise",
                    msg,
                    step_peak_event,
                )
            elif should_warn:
                warnings.warn(msg, TorqueOverloadWarning, skip_file_prefixes=(_PACKAGE_DIR,))
            else:
                raise TorqueOverloadError(msg, event=step_peak_event)

        return step_peak_event

    def summary(self) -> TorqueOverloadSummary:
        """Return an immutable snapshot of accumulated torque statistics."""
        return TorqueOverloadSummary(
            steps=self._steps,
            overload_steps=self._overload_steps,
            overload_episodes=self._overload_episodes,
            max_contiguous_overload_steps=self._max_contiguous,
            max_utilization=self._max_utilization,
            max_feedforward_utilization=self._max_ff_utilization,
            per_joint_overload_steps=dict(self._per_joint_overload_steps),
            peak_event=self._peak_event,
        )
