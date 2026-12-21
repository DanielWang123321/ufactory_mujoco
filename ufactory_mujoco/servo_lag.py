"""Opt-in servo lag layer for UFACTORY arms (pure NumPy, zero Torch dependency).

Models the command-to-encoder dynamic lag identified on real UFACTORY arms in
``mode 1`` streaming (~76-86 ms total lag at 250 Hz):
1. Per-joint command transport delay (ring buffer with linear interpolation,
   or native MuJoCo ``actuator.delay`` / ``nsample`` / ``interp`` compiled via
   :func:`apply_mujoco_actuator_delay`);
2. Per-joint first-order low-pass filter (LPF);
3. Optional PD velocity-lead compensation (``q_ctrl = q_eff + (kv / kp) * qd_eff``)
   so stacking the lag model onto a MuJoCo position PD servo does not
   double-count the servo's intrinsic first-order lag.

Disabled by default (``mode="off"``) with zero runtime overhead.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from ._gripper_math import normalize_envs_idx
from .robots import resolve_robot_alias

FloatArray = NDArray[np.float64]
ServoLagMode = Literal["off", "delay_lpf", "mujoco_delay"]
ServoLagInterp = Literal["zoh", "linear", "cubic"]

SERVO_LAG_MODES: tuple[ServoLagMode, ...] = ("off", "delay_lpf", "mujoco_delay")
SERVO_LAG_INTERP_MAP: Mapping[str, int] = {
    "zoh": 0,
    "linear": 1,
    "cubic": 2,
}


@dataclass(frozen=True)
class ServoLagPreset:
    """Per-joint identified servo lag parameters ``(pure_delay_ms, lpf_tau_ms)``."""

    delay_ms: tuple[float, ...]
    lpf_tau_ms: tuple[float, ...]
    source: str = ""


# Identified on ufactory_dynamics_dataset 0 kg D2/high runs (cmd_q -> actual_q, dt ~ 4 ms),
# aligned with ufactory_genesis ufactory/simulation/joint_servo.py JOINT_SERVO_LAG_PRESETS.
SERVO_LAG_PRESETS: Mapping[str, ServoLagPreset] = {
    "lite6": ServoLagPreset(
        delay_ms=(32.0, 36.0, 36.0, 20.0, 36.0, 20.0),
        lpf_tau_ms=(46.0, 40.0, 40.0, 78.0, 36.0, 64.0),
        source="ufactory_dynamics_dataset LI100609241B56 0kg D2/high",
    ),
    "xarm5": ServoLagPreset(
        delay_ms=(28.0, 28.0, 28.0, 28.0, 28.0),
        lpf_tau_ms=(56.0, 56.0, 56.0, 64.0, 64.0),
        source="ufactory_dynamics_dataset XF130505D43A02 0kg D2/high",
    ),
    "xarm6": ServoLagPreset(
        delay_ms=(28.0, 28.0, 28.0, 28.0, 28.0, 28.0),
        lpf_tau_ms=(54.0, 56.0, 56.0, 62.0, 62.0, 62.0),
        source="ufactory_dynamics_dataset XI130505L56A01 0kg D2/high",
    ),
    "xarm7": ServoLagPreset(
        delay_ms=(32.0, 28.0, 28.0, 28.0, 28.0, 28.0, 28.0),
        lpf_tau_ms=(60.0, 64.0, 64.0, 64.0, 64.0, 64.0, 62.0),
        source="ufactory_dynamics_dataset XS130510D43A04 0kg D2/high",
    ),
    "uf850": ServoLagPreset(
        delay_ms=(20.0, 20.0, 20.0, 28.0, 28.0, 28.0),
        lpf_tau_ms=(58.0, 58.0, 58.0, 62.0, 54.0, 62.0),
        source="ufactory_dynamics_dataset FX851005F54B07 0kg D2/high",
    ),
}


def _validate_float_tuple(values: Sequence[float], name: str, *, allow_zero: bool = True) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of numbers, got {values!r}")
    out: list[float] = []
    for item in values:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} entries must be finite real numbers, got {item!r}")
        val = float(item)
        if not math.isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
            bound = "non-negative" if allow_zero else "positive"
            raise ValueError(f"{name} entries must be finite and {bound}, got {val!r}")
        out.append(val)
    if not out:
        raise ValueError(f"{name} must not be empty")
    return tuple(out)


def _validate_mode(mode: object) -> ServoLagMode:
    if not isinstance(mode, str):
        raise ValueError(f"servo lag mode must be a string in {SERVO_LAG_MODES}, got {mode!r}")
    norm = mode.strip().lower()
    if norm == "off":
        return "off"
    if norm == "delay_lpf":
        return "delay_lpf"
    if norm == "mujoco_delay":
        return "mujoco_delay"
    raise ValueError(f"unsupported servo lag mode {mode!r}; expected one of {SERVO_LAG_MODES}")


def _validate_interp(interp: object) -> ServoLagInterp:
    if not isinstance(interp, str):
        raise ValueError(f"interp must be one of {tuple(SERVO_LAG_INTERP_MAP)}, got {interp!r}")
    norm = interp.strip().lower()
    if norm == "zoh":
        return "zoh"
    if norm == "linear":
        return "linear"
    if norm == "cubic":
        return "cubic"
    raise ValueError(f"unsupported interp {interp!r}; expected one of {tuple(SERVO_LAG_INTERP_MAP)}")


def resolve_servo_lag_preset(robot_key: str) -> ServoLagPreset:
    """Resolve the identified :class:`ServoLagPreset` for a robot name or alias."""
    key = resolve_robot_alias(str(robot_key))
    if key is None or key not in SERVO_LAG_PRESETS:
        raise ValueError(f"no servo lag preset for robot {robot_key!r}; expected one of {sorted(SERVO_LAG_PRESETS)}")
    return SERVO_LAG_PRESETS[key]


@dataclass(frozen=True)
class ServoLagConfig:
    """Configuration for the optional servo lag layer."""

    mode: ServoLagMode = "off"
    delay_ms: tuple[float, ...] | None = None
    lpf_tau_ms: tuple[float, ...] | None = None
    compensate_pd_lag: bool = True
    pd_tau_s: tuple[float, ...] | None = None
    interp: ServoLagInterp = "linear"
    nsample_margin: int = 2

    def __post_init__(self) -> None:
        mode = _validate_mode(self.mode)
        interp = _validate_interp(self.interp)
        if not isinstance(self.compensate_pd_lag, bool):
            raise ValueError(f"compensate_pd_lag must be a bool, got {self.compensate_pd_lag!r}")
        if isinstance(self.nsample_margin, (bool, np.bool_)) or not isinstance(
            self.nsample_margin, (int, np.integer)
        ):
            raise ValueError(f"nsample_margin must be a non-negative integer, got {self.nsample_margin!r}")
        margin = int(self.nsample_margin)
        if margin < 0:
            raise ValueError(f"nsample_margin must be >= 0, got {margin}")

        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "interp", interp)
        object.__setattr__(self, "nsample_margin", margin)

        if self.delay_ms is not None:
            object.__setattr__(self, "delay_ms", _validate_float_tuple(self.delay_ms, "delay_ms"))
        if self.lpf_tau_ms is not None:
            object.__setattr__(self, "lpf_tau_ms", _validate_float_tuple(self.lpf_tau_ms, "lpf_tau_ms"))
        if self.pd_tau_s is not None:
            object.__setattr__(self, "pd_tau_s", _validate_float_tuple(self.pd_tau_s, "pd_tau_s"))
        if self.delay_ms is not None and self.lpf_tau_ms is not None and len(self.delay_ms) != len(self.lpf_tau_ms):
            raise ValueError("delay_ms and lpf_tau_ms must have matching DOF length")
        if self.pd_tau_s is not None and self.delay_ms is not None and len(self.pd_tau_s) != len(self.delay_ms):
            raise ValueError("pd_tau_s and delay_ms must have matching DOF length")
        if self.pd_tau_s is not None and self.lpf_tau_ms is not None and len(self.pd_tau_s) != len(self.lpf_tau_ms):
            raise ValueError("pd_tau_s and lpf_tau_ms must have matching DOF length")

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "delay_ms": None if self.delay_ms is None else list(self.delay_ms),
            "lpf_tau_ms": None if self.lpf_tau_ms is None else list(self.lpf_tau_ms),
            "compensate_pd_lag": self.compensate_pd_lag,
            "pd_tau_s": None if self.pd_tau_s is None else list(self.pd_tau_s),
            "interp": self.interp,
            "nsample_margin": self.nsample_margin,
        }


def resolve_servo_lag_config(
    servo_lag: ServoLagConfig | ServoLagMode | None,
    *,
    robot_key: str | None = None,
    dof: int | None = None,
    pd_tau_s: Sequence[float] | None = None,
) -> ServoLagConfig:
    """Normalize ``servo_lag`` and fill missing lag parameters from the robot preset."""
    if servo_lag is None:
        return ServoLagConfig(mode="off")
    if isinstance(servo_lag, str):
        cfg = ServoLagConfig(mode=_validate_mode(servo_lag))
    elif isinstance(servo_lag, ServoLagConfig):
        cfg = servo_lag
    else:
        raise TypeError(f"servo_lag must be None, mode string, or ServoLagConfig; got {type(servo_lag).__name__}")

    if not cfg.enabled:
        return cfg

    delay_ms = cfg.delay_ms
    lpf_tau_ms = cfg.lpf_tau_ms
    if delay_ms is None or lpf_tau_ms is None:
        if robot_key is not None:
            preset = resolve_servo_lag_preset(robot_key)
            if delay_ms is None:
                delay_ms = preset.delay_ms
            if lpf_tau_ms is None:
                lpf_tau_ms = preset.lpf_tau_ms
        else:
            raise ValueError(
                "cannot infer servo lag preset for unrecognized robot model; "
                "pass explicit delay_ms and lpf_tau_ms in ServoLagConfig"
            )

    resolved_dof = len(delay_ms)
    if len(lpf_tau_ms) != resolved_dof:
        raise ValueError(f"delay_ms length ({resolved_dof}) != lpf_tau_ms length ({len(lpf_tau_ms)})")
    if dof is not None and resolved_dof != dof:
        raise ValueError(f"servo_lag DOF ({resolved_dof}) does not match arm DOF ({dof})")

    eff_pd_tau = cfg.pd_tau_s
    if eff_pd_tau is None and cfg.compensate_pd_lag and pd_tau_s is not None:
        eff_pd_tau = _validate_float_tuple(pd_tau_s, "pd_tau_s")
    if eff_pd_tau is not None and len(eff_pd_tau) != resolved_dof:
        raise ValueError(f"pd_tau_s length ({len(eff_pd_tau)}) does not match servo_lag DOF ({resolved_dof})")

    return ServoLagConfig(
        mode=cfg.mode,
        delay_ms=delay_ms,
        lpf_tau_ms=lpf_tau_ms,
        compensate_pd_lag=cfg.compensate_pd_lag,
        pd_tau_s=eff_pd_tau,
        interp=cfg.interp,
        nsample_margin=cfg.nsample_margin,
    )


def extract_pd_tau_s(model: Any, actuator_ids: Sequence[int]) -> tuple[float, ...]:
    """Read per-actuator first-order PD lag ``kv / kp`` (seconds) from a MuJoCo ``MjModel``."""
    taus: list[float] = []
    for act_id in actuator_ids:
        kp = float(model.actuator_gainprm[int(act_id), 0])
        kv = float(-model.actuator_biasprm[int(act_id), 2])
        if not math.isfinite(kp) or kp <= 0.0 or not math.isfinite(kv) or kv < 0.0:
            raise ValueError(f"actuator {act_id} does not expose valid PD gains (kp={kp}, kv={kv})")
        taus.append(kv / kp)
    return tuple(taus)


def apply_mujoco_actuator_delay(
    spec: Any,
    actuator_names: Sequence[str],
    config: ServoLagConfig,
    *,
    dt_s: float,
) -> None:
    """Configure MuJoCo native ``delay``, ``nsample``, and ``interp`` on an ``MjSpec``.

    Must be called before ``spec.compile()`` because ``nsample`` sizes ``MjModel.nhistory``.
    """
    if config.mode != "mujoco_delay":
        return
    if isinstance(dt_s, (bool, np.bool_)) or not math.isfinite(float(dt_s)) or float(dt_s) <= 0.0:
        raise ValueError(f"dt_s must be finite and positive, got {dt_s!r}")
    if config.delay_ms is None:
        raise ValueError("apply_mujoco_actuator_delay requires resolved config.delay_ms")
    if len(actuator_names) != len(config.delay_ms):
        raise ValueError(
            f"actuator_names length ({len(actuator_names)}) does not match delay_ms length ({len(config.delay_ms)})"
        )
    by_name = {act.name: act for act in spec.actuators}
    interp_code = SERVO_LAG_INTERP_MAP[config.interp]
    for name, delay_ms in zip(actuator_names, config.delay_ms, strict=True):
        if name not in by_name:
            raise KeyError(f"actuator {name!r} not found in MjSpec")
        act = by_name[name]
        delay_s = float(delay_ms) * 1e-3
        if delay_s <= 0.0:
            act.delay = 0.0
            act.nsample = 0
            continue
        nsample = max(2, int(math.ceil(delay_s / float(dt_s))) + int(config.nsample_margin))
        act.delay = delay_s
        act.nsample = nsample
        act.interp = interp_code


def seed_mujoco_actuator_history(
    model: Any,
    data: Any,
    actuator_ids: Sequence[int],
    initial_q: Sequence[float] | FloatArray,
) -> None:
    """Fill MuJoCo native actuator history buffers with ``initial_q`` to avoid a step from zero."""
    q0 = np.asarray(initial_q, dtype=np.float64)
    if q0.ndim != 1 or q0.shape[0] != len(actuator_ids):
        raise ValueError(f"initial_q must have shape ({len(actuator_ids)},), got {q0.shape}")
    if not np.all(np.isfinite(q0)):
        raise ValueError("initial_q must contain only finite values")
    if not hasattr(model, "actuator_history") or int(getattr(model, "nhistory", 0)) == 0:
        return
    import mujoco  # type: ignore[import-untyped]

    t_now = float(data.time)
    dt = float(model.opt.timestep)
    for act_id, q_val in zip(actuator_ids, q0, strict=True):
        nsample = int(model.actuator_history[int(act_id), 0])
        if nsample <= 0:
            continue
        # Strictly ascending timestamps ending at t_now - dt so the first step at t_now does not duplicate.
        times = t_now - np.arange(nsample, 0, -1, dtype=np.float64) * dt
        vals = np.full((nsample, 1), float(q_val), dtype=np.float64)
        mujoco.mj_initCtrlHistory(model, data, int(act_id), times.reshape(-1, 1), vals)


@dataclass(frozen=True)
class ServoLagOutput:
    """Outputs of :meth:`ServoLagFilter.step`."""

    ctrl_q: FloatArray
    filtered_q: FloatArray
    filtered_qd: FloatArray


class ServoLagFilter:
    """Batched pure-NumPy servo lag filter supporting ``(B, dof)`` and ``(dof,)`` inputs.

    - ``mode="off"``: pass-through (no internal state updates).
    - ``mode="delay_lpf"``: per-joint ring-buffer pure delay (linear interp) + first-order LPF
      + optional PD velocity-lead compensation.
    - ``mode="mujoco_delay"``: skips the Python ring buffer (delegated to native MuJoCo
      ``actuator.delay`` / ``nsample``) and applies only the optional LPF + velocity lead.
    """

    def __init__(
        self,
        config: ServoLagConfig,
        *,
        dof: int,
        num_envs: int = 1,
        dt_s: float | None = None,
    ) -> None:
        if isinstance(dof, (bool, np.bool_)) or int(dof) < 1:
            raise ValueError(f"dof must be a positive integer, got {dof!r}")
        if isinstance(num_envs, (bool, np.bool_)) or int(num_envs) < 1:
            raise ValueError(f"num_envs must be a positive integer, got {num_envs!r}")
        self.config = config
        self.dof = int(dof)
        self.num_envs = int(num_envs)

        delay_ms = (0.0,) * self.dof if config.delay_ms is None else config.delay_ms
        lpf_tau_ms = (0.0,) * self.dof if config.lpf_tau_ms is None else config.lpf_tau_ms
        if len(delay_ms) != self.dof or len(lpf_tau_ms) != self.dof:
            raise ValueError(f"delay_ms and lpf_tau_ms must have length {self.dof}")
        self.delay_s = np.asarray(delay_ms, dtype=np.float64) * 1e-3
        self.lpf_tau_s = np.asarray(lpf_tau_ms, dtype=np.float64) * 1e-3
        self.pd_tau_s: FloatArray | None = (
            None
            if not config.compensate_pd_lag or config.pd_tau_s is None
            else np.asarray(config.pd_tau_s, dtype=np.float64)
        )
        if self.pd_tau_s is not None and self.pd_tau_s.shape != (self.dof,):
            raise ValueError(f"pd_tau_s must have length {self.dof}")

        self._use_python_delay = config.mode == "delay_lpf" and bool(np.any(self.delay_s > 0.0))
        self._use_lpf = config.enabled and bool(np.any(self.lpf_tau_s > 0.0))
        self._use_lead = config.enabled and self.pd_tau_s is not None and bool(np.any(self.pd_tau_s > 0.0))

        self._lpf_q = np.zeros((self.num_envs, self.dof), dtype=np.float64)
        self._prev_eff_q = np.zeros((self.num_envs, self.dof), dtype=np.float64)
        self._initialized = np.zeros(self.num_envs, dtype=bool)
        self._needs_buf_seed = np.ones(self.num_envs, dtype=bool)

        self._buf_dt_s: float | None = None
        self._buf_len: int = 0
        self._head: int = 0
        self._d_lo: NDArray[np.intp] | None = None
        self._d_hi: NDArray[np.intp] | None = None
        self._d_frac: FloatArray | None = None
        self._j_idx = np.arange(self.dof, dtype=np.intp)
        self._delay_buf: FloatArray | None = None
        if dt_s is not None and self._use_python_delay:
            self._ensure_buffer(float(dt_s))

    def _ensure_buffer(self, dt_s: float) -> None:
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError(f"dt_s must be finite and positive, got {dt_s!r}")
        if self._delay_buf is not None and self._buf_dt_s is not None and abs(self._buf_dt_s - dt_s) <= 1e-12:
            return
        steps = self.delay_s / dt_s
        d_lo = np.floor(steps).astype(np.intp)
        d_hi = np.ceil(steps).astype(np.intp)
        d_frac = (steps - d_lo).astype(np.float64)
        buf_len = int(np.max(d_hi)) + 1
        self._buf_dt_s = dt_s
        self._buf_len = buf_len
        self._head = 0
        self._d_lo = d_lo
        self._d_hi = d_hi
        self._d_frac = d_frac
        self._delay_buf = np.zeros((buf_len, self.num_envs, self.dof), dtype=np.float64)
        self._needs_buf_seed[:] = True

    def reset(
        self,
        envs_idx: Any = None,
        *,
        initial_q: Sequence[float] | FloatArray | None = None,
    ) -> None:
        """Reset state for all environments or a subset ``envs_idx``."""
        idx: slice | NDArray[np.intp]
        if envs_idx is None:
            idx = slice(None)
            count = self.num_envs
        else:
            if isinstance(envs_idx, (bool, np.bool_)):
                raise ValueError("envs_idx must be a 1-D integer index array or boolean mask, not a scalar bool")
            raw_idx = np.asarray(normalize_envs_idx(envs_idx))
            if raw_idx.dtype == np.bool_:
                if raw_idx.shape != (self.num_envs,):
                    raise ValueError(
                        f"boolean envs_idx mask must have shape ({self.num_envs},), got {raw_idx.shape}"
                    )
                idx_arr = np.flatnonzero(raw_idx).astype(np.intp, copy=False)
            else:
                if raw_idx.ndim != 1 or not np.issubdtype(raw_idx.dtype, np.integer):
                    raise ValueError("envs_idx must be a 1-D integer index array or boolean mask")
                idx_arr = raw_idx.astype(np.intp, copy=False)
            count = len(idx_arr)
            if count == 0:
                return
            if np.any(idx_arr < 0) or np.any(idx_arr >= self.num_envs):
                raise IndexError(f"envs_idx out of bounds for num_envs={self.num_envs}")
            idx = idx_arr

        if initial_q is None:
            self._lpf_q[idx] = 0.0
            self._prev_eff_q[idx] = 0.0
            self._initialized[idx] = False
            self._needs_buf_seed[idx] = True
            return

        q0 = np.asarray(initial_q, dtype=np.float64)
        if q0.ndim == 1:
            if q0.shape != (self.dof,):
                raise ValueError(f"initial_q must have shape ({self.dof},) or ({count}, {self.dof}), got {q0.shape}")
            q_mat = np.broadcast_to(q0[None, :], (count, self.dof)).copy()
        elif q0.ndim == 2:
            if q0.shape != (count, self.dof):
                raise ValueError(f"initial_q must have shape ({count}, {self.dof}), got {q0.shape}")
            q_mat = q0.copy()
        else:
            raise ValueError(f"initial_q must be 1D or 2D, got shape {q0.shape}")
        if not np.all(np.isfinite(q_mat)):
            raise ValueError("initial_q must contain only finite values")

        self._lpf_q[idx] = q_mat
        self._prev_eff_q[idx] = q_mat
        self._initialized[idx] = True
        if self._delay_buf is not None:
            if isinstance(idx, slice):
                self._delay_buf[:] = q_mat[None, :, :]
            else:
                self._delay_buf[:, idx, :] = q_mat[None, :, :]
            self._needs_buf_seed[idx] = False
        else:
            self._needs_buf_seed[idx] = True

    def step(self, q_cmd: Sequence[float] | FloatArray, *, dt_s: float) -> ServoLagOutput:
        """Advance the lag filter by ``dt_s`` seconds and return ``ServoLagOutput``."""
        if isinstance(dt_s, (bool, np.bool_)) or not math.isfinite(float(dt_s)) or float(dt_s) <= 0.0:
            raise ValueError(f"dt_s must be finite and positive, got {dt_s!r}")
        dt = float(dt_s)
        arr = np.asarray(q_cmd, dtype=np.float64)
        squeeze = arr.ndim == 1
        if squeeze:
            if self.num_envs != 1 or arr.shape != (self.dof,):
                raise ValueError(f"1D q_cmd requires num_envs=1 and shape ({self.dof},), got {arr.shape}")
            q = arr[None, :]
        elif arr.ndim == 2:
            if arr.shape != (self.num_envs, self.dof):
                raise ValueError(f"q_cmd must have shape ({self.num_envs}, {self.dof}), got {arr.shape}")
            q = arr
        else:
            raise ValueError(f"q_cmd must be 1D or 2D, got shape {arr.shape}")
        if not np.all(np.isfinite(q)):
            raise ValueError("q_cmd must contain only finite values")

        if not self.config.enabled:
            zeros = np.zeros_like(q)
            out_q = q.copy()
            if squeeze:
                return ServoLagOutput(out_q[0], out_q[0], zeros[0])
            return ServoLagOutput(out_q, out_q, zeros)

        # 1. Optional Python pure delay (skipped in mujoco_delay mode).
        if self._use_python_delay:
            self._ensure_buffer(dt)
            assert self._delay_buf is not None and self._d_lo is not None and self._d_hi is not None
            assert self._d_frac is not None
            if np.any(self._needs_buf_seed):
                seed_mask = self._needs_buf_seed
                seed_vals = np.where(self._initialized[seed_mask, None], self._lpf_q[seed_mask], q[seed_mask])
                self._delay_buf[:, seed_mask, :] = seed_vals[None, :, :]
                self._needs_buf_seed[seed_mask] = False
            self._delay_buf[self._head] = q
            idx_lo = (self._head - self._d_lo) % self._buf_len
            idx_hi = (self._head - self._d_hi) % self._buf_len
            v_lo = self._delay_buf[idx_lo, :, self._j_idx].T  # (B, dof)
            v_hi = self._delay_buf[idx_hi, :, self._j_idx].T  # (B, dof)
            q_del = v_lo + self._d_frac[None, :] * (v_hi - v_lo)
            self._head = (self._head + 1) % self._buf_len
        else:
            q_del = q

        # 2. First-order low-pass filter (consistent with servo_probe.py: alpha = dt / (tau + dt)).
        uninit = ~self._initialized
        if np.any(uninit):
            self._lpf_q[uninit] = q_del[uninit]
            self._prev_eff_q[uninit] = q_del[uninit]
            self._initialized[uninit] = True

        if self._use_lpf:
            alpha = np.where(self.lpf_tau_s > 0.0, dt / (self.lpf_tau_s + dt), 1.0)
            self._lpf_q += alpha[None, :] * (q_del - self._lpf_q)
            q_eff = self._lpf_q.copy()
        else:
            self._lpf_q[:] = q_del
            q_eff = q_del.copy()

        # 3. Filtered velocity estimate + optional PD velocity-lead compensation.
        qd_eff = (q_eff - self._prev_eff_q) / dt
        self._prev_eff_q[:] = q_eff
        if self._use_lead and self.pd_tau_s is not None:
            ctrl_q = q_eff + self.pd_tau_s[None, :] * qd_eff
        else:
            ctrl_q = q_eff.copy()

        if squeeze:
            return ServoLagOutput(ctrl_q[0], q_eff[0], qd_eff[0])
        return ServoLagOutput(ctrl_q, q_eff, qd_eff)

    def state_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.as_dict(),
            "buf_dt_s": self._buf_dt_s,
            "buf_len": self._buf_len,
            "head": self._head,
            "lpf_q": self._lpf_q.copy(),
            "prev_eff_q": self._prev_eff_q.copy(),
            "initialized": self._initialized.copy(),
            "needs_buf_seed": self._needs_buf_seed.copy(),
            "delay_buf": None if self._delay_buf is None else self._delay_buf.copy(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        lpf_q = np.asarray(state["lpf_q"], dtype=np.float64)
        prev_eff_q = np.asarray(state["prev_eff_q"], dtype=np.float64)
        initialized = np.asarray(state["initialized"], dtype=bool)
        needs_seed = np.asarray(state["needs_buf_seed"], dtype=bool)
        if lpf_q.shape != (self.num_envs, self.dof) or prev_eff_q.shape != (self.num_envs, self.dof):
            raise ValueError("ServoLagFilter state_dict shape mismatch")
        if initialized.shape != (self.num_envs,) or needs_seed.shape != (self.num_envs,):
            raise ValueError("ServoLagFilter state_dict mask shape mismatch")
        if not np.all(np.isfinite(lpf_q)) or not np.all(np.isfinite(prev_eff_q)):
            raise ValueError("ServoLagFilter state_dict arrays must contain only finite values")
        raw_head = state.get("head", 0)
        if isinstance(raw_head, (bool, np.bool_)) or not isinstance(raw_head, (int, np.integer)):
            raise ValueError(f"ServoLagFilter state_dict head must be an integer, got {raw_head!r}")
        raw_buf = state.get("delay_buf")
        if raw_buf is not None:
            buf_dt_s = float(state["buf_dt_s"])
            buf = np.asarray(raw_buf, dtype=np.float64)
            if not np.all(np.isfinite(buf)):
                raise ValueError("ServoLagFilter delay_buf must contain only finite values")
            self._ensure_buffer(buf_dt_s)
            assert self._delay_buf is not None
            if buf.shape != self._delay_buf.shape:
                raise ValueError(f"ServoLagFilter delay_buf shape mismatch: {buf.shape} != {self._delay_buf.shape}")
            self._delay_buf[:] = buf
            self._head = int(raw_head) % self._buf_len
        self._lpf_q[:] = lpf_q
        self._prev_eff_q[:] = prev_eff_q
        self._initialized[:] = initialized
        self._needs_buf_seed[:] = needs_seed


__all__ = [
    "SERVO_LAG_INTERP_MAP",
    "SERVO_LAG_MODES",
    "SERVO_LAG_PRESETS",
    "ServoLagConfig",
    "ServoLagFilter",
    "ServoLagInterp",
    "ServoLagMode",
    "ServoLagOutput",
    "ServoLagPreset",
    "apply_mujoco_actuator_delay",
    "extract_pd_tau_s",
    "resolve_servo_lag_config",
    "resolve_servo_lag_preset",
    "seed_mujoco_actuator_history",
]
