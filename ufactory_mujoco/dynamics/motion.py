"""Motion-segment motor-current torque analysis from port-30000 250 Hz telemetry."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..compose import load_model
from ..joint_dynamics import (
    DEFAULT_JOINT_DYNAMICS,
    TORQUE_SOURCE_ESTIMATED,
    JointDynamicsSelection,
    JointDynamicsValues,
    apply_joint_dynamics,
    canonical_arm_key,
    kt_output,
)
from .arm import ArmDynamics
from .rt30000 import RT30000Recording

DEFAULT_MOVE_VEL_TOL_RAD_S = 0.05
DEFAULT_QDD_LOWPASS_HZ = 20.0
DEFAULT_QDD_LOWPASS_ORDER = 4
DEFAULT_MAX_LAG_MS = 60.0
DEFAULT_LAG_STEP_MS = 2.0

_MIN_SAMPLE_PERIOD_S = 0.0005  # 2000 Hz
_MAX_SAMPLE_PERIOD_S = 0.05  # 20 Hz
_GAP_WARN_S = 0.05


@dataclass(frozen=True)
class MotionJointMetrics:
    """Per-joint motion-segment torque residuals and Coulomb/damping breakdown."""

    joint: str
    joint_index: int
    moving_frames: int
    pos_frames: int
    neg_frames: int
    max_abs_qd_rad_s: float
    rms_rigid_nm: float | None
    rms_rigid_damping_nm: float | None
    rms_full_nm: float | None
    rms_rigid_lag0_nm: float | None
    rms_rigid_damping_lag0_nm: float | None
    rms_full_lag0_nm: float | None
    coulomb_pos_mean_nm: float | None
    coulomb_neg_mean_nm: float | None
    coulomb_amp_nm: float | None
    frictionloss_model_nm: float
    damping_model_nm_s_rad: float
    coulomb_to_frictionloss_ratio: float | None
    model_bias_nm: float | None


@dataclass(frozen=True)
class MotionCurrentAnalysis:
    """Informational summary of motor-current torque during motion between holds."""

    status: str  # ok | insufficient_data | unavailable
    informational: bool = True
    robot: str = ""
    frames_total: int = 0
    frames_moving: int = 0
    sample_rate_hz: float | None = None
    move_vel_tol_rad_s: float = DEFAULT_MOVE_VEL_TOL_RAD_S
    qdd_lowpass_hz: float | None = DEFAULT_QDD_LOWPASS_HZ
    qdd_filtered: bool = False
    lag_alignment_mode: str = "none"  # timestamp | frame | none
    best_lag_ms: float = 0.0
    best_lag_frames: float = 0.0
    joints: tuple[MotionJointMetrics, ...] = ()
    notes: tuple[str, ...] = ()


def _butter_lowpass_sos(order: int, wn: float) -> list[tuple[float, float, float, float, float]]:
    """Digital low-pass Butterworth second-order sections ``(b0, b1, b2, a1, a2)`` with unit DC gain."""
    warped = 4.0 * math.tan(math.pi * wn / 2.0)
    sections: list[tuple[float, float, float, float, float]] = []
    for k in range(order // 2):
        theta = math.pi * (2 * k + 1) / (2.0 * order)
        pa = warped * complex(-math.sin(theta), math.cos(theta))
        pd = (4.0 + pa) / (4.0 - pa)
        a1 = -2.0 * pd.real
        a2 = pd.real * pd.real + pd.imag * pd.imag
        gain = (1.0 + a1 + a2) / 4.0
        sections.append((gain, 2.0 * gain, gain, a1, a2))
    if order % 2 == 1:
        pd_real = (4.0 - warped) / (4.0 + warped)
        a1 = -pd_real
        gain = (1.0 + a1) / 2.0
        sections.append((gain, gain, 0.0, a1, 0.0))
    return sections


def _sosfilt_2d(sections: list[tuple[float, float, float, float, float]], x: np.ndarray) -> np.ndarray:
    """Direct Form II Transposed SOS cascade along axis 0 with unit-DC steady-state initialization."""
    n_samples, n_cols = x.shape
    out = np.empty((n_samples, n_cols), dtype=np.float64)
    for col in range(n_cols):
        sig: list[float] = x[:, col].tolist()
        for b0, b1, b2, a1, a2 in sections:
            x0 = sig[0]
            z0 = (1.0 - b0) * x0
            z1 = (b2 - a2) * x0
            buf = [0.0] * n_samples
            for i in range(n_samples):
                xi = sig[i]
                yi = b0 * xi + z0
                buf[i] = yi
                z0 = b1 * xi + z1 - a1 * yi
                z1 = b2 * xi - a2 * yi
            sig = buf
        out[:, col] = sig
    return out


def _sosfiltfilt_2d(
    sections: list[tuple[float, float, float, float, float]],
    x: np.ndarray,
    *,
    padlen: int,
) -> np.ndarray:
    """Zero-phase forward-backward SOS filtering along axis 0 with odd-reflection edge padding."""
    left = 2.0 * x[0:1] - x[1 : padlen + 1][::-1]
    right = 2.0 * x[-1:] - x[-padlen - 1 : -1][::-1]
    ext = np.concatenate([left, x, right], axis=0)
    fwd = _sosfilt_2d(sections, ext)
    bwd = _sosfilt_2d(sections, fwd[::-1])
    return np.ascontiguousarray(bwd[::-1][padlen:-padlen], dtype=np.float64)


def filter_joint_acceleration(
    qdd: np.ndarray,
    sample_rate_hz: float | None,
    *,
    cutoff_hz: float | None = DEFAULT_QDD_LOWPASS_HZ,
    order: int = DEFAULT_QDD_LOWPASS_ORDER,
) -> tuple[np.ndarray, bool]:
    """Zero-phase Butterworth low-pass filter on ``actual_qdd``; returns ``(qdd, filtered)``."""
    arr = np.asarray(qdd, dtype=np.float64)
    if (
        cutoff_hz is None
        or not math.isfinite(float(cutoff_hz))
        or float(cutoff_hz) <= 0.0
        or sample_rate_hz is None
        or not math.isfinite(float(sample_rate_hz))
        or float(sample_rate_hz) <= 2.0 * float(cutoff_hz)
        or not isinstance(order, (int, np.integer))
        or isinstance(order, bool)
        or int(order) < 1
    ):
        return arr, False
    order_int = int(order)
    padlen = 3 * (order_int + 1)
    min_len = max(32, padlen + 1)
    if arr.ndim != 2 or arr.shape[0] < min_len or arr.shape[1] == 0 or not np.all(np.isfinite(arr)):
        return arr, False
    wn = float(cutoff_hz) / (0.5 * float(sample_rate_hz))
    if not (0.0 < wn < 1.0):
        return arr, False
    sections = _butter_lowpass_sos(order_int, wn)
    return _sosfiltfilt_2d(sections, arr, padlen=padlen), True


def unavailable_motion_analysis(robot: str, reason: str, *, frames_total: int = 0) -> MotionCurrentAnalysis:
    """Build an informational ``unavailable`` result when port-30000 telemetry could not be captured."""
    return MotionCurrentAnalysis(
        status="unavailable",
        informational=True,
        robot=canonical_arm_key(robot),
        frames_total=int(frames_total),
        notes=(str(reason),),
    )


def _rms_1d(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values * values)))


def _per_joint_rms(pred: np.ndarray, meas: np.ndarray, joint_moving: np.ndarray) -> np.ndarray:
    n = pred.shape[1]
    out = np.full(n, np.nan, dtype=np.float64)
    diff = meas - pred
    for j in range(n):
        mask = joint_moving[:, j]
        if mask.any():
            out[j] = _rms_1d(diff[mask, j])
    return out


def _estimate_rate_from_host(host_mono_s: np.ndarray) -> float | None:
    if host_mono_s.size < 2:
        return None
    dt = np.diff(np.asarray(host_mono_s, dtype=np.float64))
    pos = dt[np.isfinite(dt) & (dt > 0.0)]
    if pos.size == 0:
        return None
    med = float(np.median(pos))
    if _MIN_SAMPLE_PERIOD_S <= med <= _MAX_SAMPLE_PERIOD_S:
        return 1.0 / med
    return None


def _shift_current_by_time(
    t_s: np.ndarray,
    idx: np.ndarray,
    cur: np.ndarray,
    kt: np.ndarray,
    lag_s: float,
) -> np.ndarray:
    if lag_s == 0.0:
        return cur[idx] * kt[None, :]
    tq = t_s[idx] + lag_s
    out = np.empty((idx.size, cur.shape[1]), dtype=np.float64)
    for j in range(cur.shape[1]):
        out[:, j] = np.interp(tq, t_s, cur[:, j]) * kt[j]
    return out


def analyze_motion_current(
    recording: RT30000Recording,
    robot: str,
    *,
    dynamics: ArmDynamics | None = None,
    joint_dynamics: JointDynamicsSelection | None = None,
    physical_values: JointDynamicsValues | None = None,
    move_vel_tol_rad_s: float = DEFAULT_MOVE_VEL_TOL_RAD_S,
    qdd_lowpass_hz: float | None = DEFAULT_QDD_LOWPASS_HZ,
    max_lag_ms: float = DEFAULT_MAX_LAG_MS,
    lag_step_ms: float = DEFAULT_LAG_STEP_MS,
) -> MotionCurrentAnalysis:
    """Compare measured ``kt_output * current`` against rigid, +damping, and full current models."""
    robot_key = canonical_arm_key(robot)
    selection = joint_dynamics or DEFAULT_JOINT_DYNAMICS
    if dynamics is not None:
        dyn = dynamics
    elif physical_values is not None:
        clean_model = load_model(robot_key, joint_dynamics=None)
        apply_joint_dynamics(clean_model, robot_key, physical_values)
        dyn = ArmDynamics(clean_model, joint_dynamics=None)
    else:
        dyn = ArmDynamics(robot_key, joint_dynamics=selection)
    dof = dyn.n_arm
    phys = physical_values if physical_values is not None else selection.physical_values(robot_key)
    kt = np.asarray(kt_output(robot_key), dtype=np.float64)[:dof]
    damp = np.asarray(phys.damping[:dof], dtype=np.float64)
    fric = np.asarray(phys.frictionloss[:dof], dtype=np.float64)
    delta_armature: np.ndarray | None = None
    if dynamics is not None and physical_values is not None:
        phys_arm = np.asarray(physical_values.armature[:dof], dtype=np.float64)
        model_arm = np.asarray(dyn.model.dof_armature[dyn._arm_dof_idx], dtype=np.float64)
        diff = phys_arm - model_arm
        if np.any(diff != 0.0):
            delta_armature = diff

    n_total = len(recording)
    if n_total == 0:
        return MotionCurrentAnalysis(
            status="insufficient_data",
            informational=True,
            robot=robot_key,
            frames_total=0,
            move_vel_tol_rad_s=float(move_vel_tol_rad_s),
            qdd_lowpass_hz=qdd_lowpass_hz,
            notes=("port-30000 recording is empty",),
        )

    def _slice_cols(arr: np.ndarray, name: str) -> np.ndarray:
        out = np.asarray(arr, dtype=np.float64)
        if out.ndim != 2 or out.shape[0] != n_total or out.shape[1] < dof:
            raise ValueError(f"{name} must have shape ({n_total}, >= {dof}), got {out.shape}")
        return out[:, :dof]

    q = _slice_cols(recording.actual_q, "actual_q")
    qd = _slice_cols(recording.actual_qd, "actual_qd")
    qdd_raw = _slice_cols(recording.actual_qdd, "actual_qdd")
    cur = _slice_cols(recording.actual_current, "actual_current")

    notes: list[str] = []
    ts_us = np.asarray(recording.timestamp_us, dtype=np.int64)
    t_s: np.ndarray = np.zeros(n_total, dtype=np.float64)
    sample_rate_hz: float | None = None
    lag_mode = "frame"
    if n_total >= 2:
        t_s = (ts_us - int(ts_us[0])) * 1e-6
        dt = np.diff(t_s)
        med_dt = float(np.median(dt))
        if bool(np.all(dt > 0.0)) and _MIN_SAMPLE_PERIOD_S <= med_dt <= _MAX_SAMPLE_PERIOD_S:
            lag_mode = "timestamp"
            sample_rate_hz = 1.0 / med_dt
            max_dt = float(np.max(dt))
            if max_dt > _GAP_WARN_S:
                notes.append(f"port-30000 stream had max gap {max_dt * 1e3:.1f} ms")
        else:
            sample_rate_hz = _estimate_rate_from_host(recording.host_mono_s)
            notes.append("controller timestamps were non-monotonic or out of range; using frame-index lag alignment")

    qdd, qdd_filtered = filter_joint_acceleration(qdd_raw, sample_rate_hz, cutoff_hz=qdd_lowpass_hz)
    finite = (
        np.all(np.isfinite(q), axis=1)
        & np.all(np.isfinite(qd), axis=1)
        & np.all(np.isfinite(qdd), axis=1)
        & np.all(np.isfinite(cur), axis=1)
    )
    moving_any = finite & np.any(np.abs(qd) > move_vel_tol_rad_s, axis=1)

    if lag_mode == "timestamp":
        max_lag_s = float(max_lag_ms) * 1e-3
        in_margin = (t_s >= t_s[0] + max_lag_s) & (t_s <= t_s[-1] - max_lag_s)
    else:
        rate_est = sample_rate_hz if sample_rate_hz is not None else 250.0
        max_frames = max(1, int(round(float(max_lag_ms) * 1e-3 * rate_est)))
        indices = np.arange(n_total)
        in_margin = (indices >= max_frames) & (indices < n_total - max_frames)

    idx = np.flatnonzero(moving_any & in_margin)
    if idx.size == 0:
        notes.append(f"no moving frames with |qd| > {move_vel_tol_rad_s:g} rad/s inside lag margin")
        return MotionCurrentAnalysis(
            status="insufficient_data",
            informational=True,
            robot=robot_key,
            frames_total=n_total,
            frames_moving=0,
            sample_rate_hz=sample_rate_hz,
            move_vel_tol_rad_s=float(move_vel_tol_rad_s),
            qdd_lowpass_hz=qdd_lowpass_hz,
            qdd_filtered=qdd_filtered,
            lag_alignment_mode=lag_mode,
            notes=tuple(notes),
        )

    rigid = np.empty((idx.size, dof), dtype=np.float64)
    for k, i in enumerate(idx):
        rigid[k], _ = dyn.expected_torque(q[i], qd[i], qdd[i], source=TORQUE_SOURCE_ESTIMATED)
    if delta_armature is not None:
        rigid = rigid + qdd[idx] * delta_armature[None, :]
    vel = qd[idx]
    damped = rigid + vel * damp[None, :]
    full = damped + np.sign(vel) * fric[None, :]
    joint_moving = np.abs(vel) > move_vel_tol_rad_s

    meas0 = cur[idx] * kt[None, :]
    if lag_mode == "timestamp":
        step = max(float(lag_step_ms), 0.1)
        lags_ms = np.arange(-float(max_lag_ms), float(max_lag_ms) + 0.5 * step, step, dtype=np.float64)
        best_lag_ms = 0.0
        best_score = (float("inf"), float("inf"))
        meas_best = meas0
        for lag_ms in lags_ms:
            meas_cand = _shift_current_by_time(t_s, idx, cur, kt, float(lag_ms) * 1e-3)
            rms_cand = _per_joint_rms(full, meas_cand, joint_moving)
            mean_rms = float(np.nanmean(rms_cand)) if np.isfinite(rms_cand).any() else float("inf")
            key = (mean_rms, abs(float(lag_ms)))
            if key < best_score:
                best_score = key
                best_lag_ms = float(lag_ms)
                meas_best = meas_cand
        assert sample_rate_hz is not None and max_lag_ms is not None
        best_lag_frames = best_lag_ms * 1e-3 * float(sample_rate_hz)
        if abs(abs(best_lag_ms) - float(max_lag_ms)) <= 0.5 * step:
            notes.append(f"best lag ({best_lag_ms:+.1f} ms) hit the +-{max_lag_ms:g} ms scan boundary")
    else:
        best_lag_i = 0
        best_score = (float("inf"), float("inf"))
        meas_best = meas0
        for lag_i in range(-max_frames, max_frames + 1):
            meas_cand = cur[idx + lag_i] * kt[None, :]
            rms_cand = _per_joint_rms(full, meas_cand, joint_moving)
            mean_rms = float(np.nanmean(rms_cand)) if np.isfinite(rms_cand).any() else float("inf")
            key = (mean_rms, abs(float(lag_i)))
            if key < best_score:
                best_score = key
                best_lag_i = lag_i
                meas_best = meas_cand
        best_lag_frames = float(best_lag_i)
        best_lag_ms = (best_lag_frames * 1e3 / sample_rate_hz) if sample_rate_hz is not None else 0.0
        if abs(best_lag_i) == max_frames:
            notes.append(f"best lag ({best_lag_i:+d} frames) hit the +-{max_frames} frame scan boundary")

    rms_rigid_b = _per_joint_rms(rigid, meas_best, joint_moving)
    rms_damped_b = _per_joint_rms(damped, meas_best, joint_moving)
    rms_full_b = _per_joint_rms(full, meas_best, joint_moving)
    rms_rigid_0 = _per_joint_rms(rigid, meas0, joint_moving)
    rms_damped_0 = _per_joint_rms(damped, meas0, joint_moving)
    rms_full_0 = _per_joint_rms(full, meas0, joint_moving)
    max_qd = np.max(np.abs(qd[finite]), axis=0) if finite.any() else np.zeros(dof, dtype=np.float64)

    def _or_none(value: float) -> float | None:
        return float(value) if math.isfinite(float(value)) else None

    joints: list[MotionJointMetrics] = []
    for j in range(dof):
        mask = joint_moving[:, j]
        pos = mask & (vel[:, j] > 0.0)
        neg = mask & (vel[:, j] < 0.0)
        residual = (meas_best - damped)[:, j]
        pos_mean = float(residual[pos].mean()) if pos.any() else None
        neg_mean = float(residual[neg].mean()) if neg.any() else None
        coulomb_amp = 0.5 * (pos_mean - neg_mean) if pos_mean is not None and neg_mean is not None else None
        ratio = coulomb_amp / float(fric[j]) if coulomb_amp is not None and fric[j] > 0.0 else None
        bias = 0.5 * (pos_mean + neg_mean) if pos_mean is not None and neg_mean is not None else None
        joints.append(
            MotionJointMetrics(
                joint=f"J{j + 1}",
                joint_index=j + 1,
                moving_frames=int(mask.sum()),
                pos_frames=int(pos.sum()),
                neg_frames=int(neg.sum()),
                max_abs_qd_rad_s=float(max_qd[j]),
                rms_rigid_nm=_or_none(rms_rigid_b[j]),
                rms_rigid_damping_nm=_or_none(rms_damped_b[j]),
                rms_full_nm=_or_none(rms_full_b[j]),
                rms_rigid_lag0_nm=_or_none(rms_rigid_0[j]),
                rms_rigid_damping_lag0_nm=_or_none(rms_damped_0[j]),
                rms_full_lag0_nm=_or_none(rms_full_0[j]),
                coulomb_pos_mean_nm=pos_mean,
                coulomb_neg_mean_nm=neg_mean,
                coulomb_amp_nm=coulomb_amp,
                frictionloss_model_nm=float(fric[j]),
                damping_model_nm_s_rad=float(damp[j]),
                coulomb_to_frictionloss_ratio=ratio,
                model_bias_nm=bias,
            )
        )

    return MotionCurrentAnalysis(
        status="ok",
        informational=True,
        robot=robot_key,
        frames_total=n_total,
        frames_moving=int(idx.size),
        sample_rate_hz=sample_rate_hz,
        move_vel_tol_rad_s=float(move_vel_tol_rad_s),
        qdd_lowpass_hz=qdd_lowpass_hz,
        qdd_filtered=qdd_filtered,
        lag_alignment_mode=lag_mode,
        best_lag_ms=best_lag_ms,
        best_lag_frames=best_lag_frames,
        joints=tuple(joints),
        notes=tuple(notes),
    )
