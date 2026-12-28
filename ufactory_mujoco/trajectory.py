"""Lightweight numerical trajectory planning and time parameterization.

Provides:
- JointTrajectory: Container for time-parameterized joint trajectories (t, q, qd, qdd).
- plan_ptp_quintic: Smooth point-to-point quintic polynomial planning with analytical limits.
- plan_ptp_lspb: Trapezoidal velocity profile (LSPB) with parabolic blends.
- plan_joint_waypoints: Smooth multi-waypoint via-point planning (C2 clamped cubic spline).
- plan_cartesian_line: Cartesian straight-line planning with SLERP/rotation integration and IK.

Zero heavy dependencies (uses NumPy and MuJoCo).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from ._arm_mapping import detect_arm_joint_indices
from .joint_dynamics import arm_for_model_name, model_name
from .kinematics import solve_ik_trajectory

_EPS = 1e-12

# Standard defaults for UFACTORY arms (rad/s, rad/s^2, m/s, m/s^2)
DEFAULT_MAX_JOINT_VEL = 1.57     # ~90 deg/s
DEFAULT_MAX_JOINT_ACC = 4.0      # ~230 deg/s^2
DEFAULT_MAX_LIN_VEL = 0.20       # 200 mm/s
DEFAULT_MAX_LIN_ACC = 1.0        # 1000 mm/s^2
DEFAULT_MAX_ROT_VEL = 1.57       # ~90 deg/s
DEFAULT_MAX_ROT_ACC = 4.0        # ~230 deg/s^2


@dataclass
class JointTrajectory:
    """Time-parameterized joint trajectory with analytical kinematics.

    times: (N,) timestamps starting at 0.0, in seconds.
    q:     (N, n_joints) joint positions, in radians.
    qd:    (N, n_joints) joint velocities, in rad/s.
    qdd:   (N, n_joints) joint accelerations, in rad/s^2.
    """

    times: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray

    def __post_init__(self) -> None:
        self.times = np.asarray(self.times, dtype=np.float64)
        self.q = np.asarray(self.q, dtype=np.float64)
        self.qd = np.asarray(self.qd, dtype=np.float64)
        self.qdd = np.asarray(self.qdd, dtype=np.float64)
        self.validate()

    def validate(self) -> None:
        """Validate non-empty shapes, finiteness, and monotonic timestamps."""
        times = np.asarray(self.times, dtype=np.float64)
        q = np.asarray(self.q, dtype=np.float64)
        qd = np.asarray(self.qd, dtype=np.float64)
        qdd = np.asarray(self.qdd, dtype=np.float64)

        if not (times.ndim == 1 and q.ndim == 2 and qd.ndim == 2 and qdd.ndim == 2):
            raise ValueError(f"Shape mismatch: times {times.shape}, q {q.shape}")
        n = len(times)
        if n == 0:
            raise ValueError("JointTrajectory times must not be empty")
        if q.shape[0] != n or qd.shape != q.shape or qdd.shape != q.shape:
            raise ValueError(
                f"Shape mismatch: times({n}), q{q.shape}, qd{qd.shape}, qdd{qdd.shape}"
            )
        if not (
            np.all(np.isfinite(times))
            and np.all(np.isfinite(q))
            and np.all(np.isfinite(qd))
            and np.all(np.isfinite(qdd))
        ):
            raise ValueError("JointTrajectory arrays must contain only finite values")
        if n > 1 and np.any(np.diff(times) < -_EPS):
            raise ValueError("JointTrajectory times must be monotonically non-decreasing")

    @property
    def duration(self) -> float:
        """Total duration in seconds."""
        return float(self.times[-1] - self.times[0]) if len(self.times) > 0 else 0.0

    @property
    def dt(self) -> float:
        """Nominal timestep in seconds."""
        return float(self.times[1] - self.times[0]) if len(self.times) > 1 else 0.0

    @property
    def n_steps(self) -> int:
        """Number of samples."""
        return len(self.times)

    @property
    def n_joints(self) -> int:
        """Number of joints per sample."""
        return self.q.shape[1]

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample (q, qd, qdd) at continuous time t."""
        times = self.times
        t_clamped = float(np.clip(t, times[0], times[-1]))
        if times.size == 1 or t_clamped <= times[0]:
            return self.q[0].copy(), self.qd[0].copy(), self.qdd[0].copy()
        if t_clamped >= times[-1]:
            return self.q[-1].copy(), self.qd[-1].copy(), self.qdd[-1].copy()
        hi = int(np.searchsorted(times, t_clamped, side="right"))
        if hi >= times.size:
            return self.q[-1].copy(), self.qd[-1].copy(), self.qdd[-1].copy()
        lo = hi - 1
        dt_seg = float(times[hi] - times[lo])
        alpha = 0.0 if dt_seg <= 0.0 else (t_clamped - float(times[lo])) / dt_seg
        return (
            self.q[lo] + alpha * (self.q[hi] - self.q[lo]),
            self.qd[lo] + alpha * (self.qd[hi] - self.qd[lo]),
            self.qdd[lo] + alpha * (self.qdd[hi] - self.qdd[lo]),
        )

    def concat(self, other: JointTrajectory, *, gap: float | None = None) -> JointTrajectory:
        """Concatenate another trajectory sequentially."""
        if self.n_joints != other.n_joints:
            raise ValueError(f"Joint count mismatch: {self.n_joints} vs {other.n_joints}")
        if gap is not None:
            if isinstance(gap, (bool, np.bool_)):
                raise ValueError(f"gap must be finite and positive, got {gap!r}")
            step_gap = _validate_dt(gap)
        else:
            step_gap = 0.0
            for tr in (self, other):
                if tr.n_steps > 1:
                    diffs = np.diff(tr.times)
                    pos_diffs = diffs[diffs > _EPS]
                    if pos_diffs.size > 0:
                        step_gap = float(tr.dt if tr.dt > _EPS else pos_diffs[0])
                        break
            if step_gap <= _EPS:
                raise ValueError("Cannot concatenate two single-point trajectories without positive gap")
        t_offset = self.times[-1] + step_gap
        other_times = other.times - other.times[0] + t_offset
        return JointTrajectory(
            times=np.concatenate([self.times, other_times]),
            q=np.vstack([self.q, other.q]),
            qd=np.vstack([self.qd, other.qd]),
            qdd=np.vstack([self.qdd, other.qdd]),
        )


def _validate_dt(dt: float) -> float:
    val = float(dt)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"dt must be finite and positive, got {dt!r}")
    return val


def _validate_positive_limits(value: float | np.ndarray, n_joints: int, name: str) -> np.ndarray:
    arr = np.broadcast_to(np.asarray(value, dtype=np.float64), (n_joints,)).copy()
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive, got {value!r}")
    return arr


def _validate_positive_scalar(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive, got {value!r}")
    return val


def _normalize_quat_copy(quat: np.ndarray, name: str) -> np.ndarray:
    arr = np.array(quat, dtype=np.float64, copy=True).reshape(4)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values, got {quat!r}")
    norm = float(np.linalg.norm(arr))
    if norm < _EPS:
        raise ValueError(f"{name} must have non-zero norm")
    arr /= norm
    return arr


_QUINTIC_ACC_COEFF = 10.0 / math.sqrt(3.0)


def _compute_quintic_duration(
    delta_q: np.ndarray,
    max_vel: np.ndarray,
    max_acc: np.ndarray,
) -> float:
    """Compute minimal time T for unit quintic s(t) = 10u^3 - 15u^4 + 6u^5.

    Peak velocity:     s'(u)_max = 1.875 / T
    Peak acceleration: s''(u)_max = 10 / (sqrt(3) * T^2) ~= 5.7735 / T^2
    """
    abs_d = np.abs(delta_q)
    if np.max(abs_d) < _EPS:
        return 0.0

    t_v = np.max(1.875 * abs_d / max_vel)
    t_a = np.max(np.sqrt(_QUINTIC_ACC_COEFF * abs_d / max_acc))
    return float(max(t_v, t_a))


def plan_ptp_quintic(
    q0: np.ndarray,
    q1: np.ndarray,
    max_vel: float | np.ndarray = DEFAULT_MAX_JOINT_VEL,
    max_acc: float | np.ndarray = DEFAULT_MAX_JOINT_ACC,
    duration: float | None = None,
    dt: float = 0.002,
) -> JointTrajectory:
    """Plan a point-to-point quintic polynomial joint trajectory.

    Continuous position, velocity, and acceleration; zero vel and acc at endpoints.
    """
    dt = _validate_dt(dt)
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    if q0.shape != q1.shape:
        raise ValueError(f"q0 shape {q0.shape} != q1 shape {q1.shape}")
    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(q1))):
        raise ValueError("q0 and q1 must be finite")

    n_joints = q0.size
    v_lim = _validate_positive_limits(max_vel, n_joints, "max_vel")
    a_lim = _validate_positive_limits(max_acc, n_joints, "max_acc")

    dq = q1 - q0
    t_min = _compute_quintic_duration(dq, v_lim, a_lim)
    if duration is None:
        dur = max(t_min, dt)
    else:
        dur_req = _validate_positive_scalar(duration, "duration")
        if t_min > _EPS and dur_req < t_min - 1e-9:
            raise ValueError(
                f"duration ({dur_req:.4f} s) is shorter than minimum feasible quintic time "
                f"({t_min:.4f} s) for given max_vel/max_acc"
            )
        dur = max(dur_req, dt)

    n_steps = max(1, int(math.ceil(dur / dt)))
    actual_duration = n_steps * dt
    t = np.linspace(0.0, actual_duration, n_steps + 1)
    u = t / actual_duration

    # Analytical quintic polynomial and derivatives
    s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
    sd = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / actual_duration
    sdd = (60.0 * u - 180.0 * u**2 + 120.0 * u**3) / (actual_duration**2)

    q = q0 + s[:, None] * dq
    qd = sd[:, None] * dq
    qdd = sdd[:, None] * dq

    return JointTrajectory(times=t, q=q, qd=qd, qdd=qdd)


def _lspb_duration_scalar(dist: float, v_max: float, a_max: float) -> float:
    """Time-optimal LSPB duration for scalar displacement."""
    d = abs(float(dist))
    v = float(v_max)
    a = float(a_max)
    if d < _EPS:
        return 0.0
    d_a = v * v / (2.0 * a)
    if d >= 2.0 * d_a:
        t_a = v / a
        t_c = (d - 2.0 * d_a) / v
        return 2.0 * t_a + t_c
    return 2.0 * math.sqrt(d / a)


def plan_ptp_lspb(
    q0: np.ndarray,
    q1: np.ndarray,
    max_vel: float | np.ndarray = DEFAULT_MAX_JOINT_VEL,
    max_acc: float | np.ndarray = DEFAULT_MAX_JOINT_ACC,
    duration: float | None = None,
    dt: float = 0.002,
) -> JointTrajectory:
    """Plan a trapezoidal velocity (LSPB) point-to-point joint trajectory.

    All joints are synchronized to reach the destination simultaneously.
    """
    dt = _validate_dt(dt)
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    if q0.shape != q1.shape:
        raise ValueError(f"q0 shape {q0.shape} != q1 shape {q1.shape}")
    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(q1))):
        raise ValueError("q0 and q1 must be finite")

    n_joints = q0.size
    v_lim = _validate_positive_limits(max_vel, n_joints, "max_vel")
    a_lim = _validate_positive_limits(max_acc, n_joints, "max_acc")
    dq = q1 - q0

    durations = [_lspb_duration_scalar(dq[i], v_lim[i], a_lim[i]) for i in range(n_joints)]
    t_opt = max(durations) if durations else 0.0
    if duration is None:
        dur = max(t_opt, dt)
    else:
        dur_req = _validate_positive_scalar(duration, "duration")
        if t_opt > _EPS and dur_req < t_opt - 1e-9:
            raise ValueError(
                f"duration ({dur_req:.4f} s) is shorter than minimum feasible LSPB time "
                f"({t_opt:.4f} s) for given max_vel/max_acc"
            )
        dur = max(dur_req, dt)

    n_steps = max(1, int(math.ceil(dur / dt)))
    actual_duration = n_steps * dt
    t = np.linspace(0.0, actual_duration, n_steps + 1)

    q = np.empty((n_steps + 1, n_joints), dtype=np.float64)
    qd = np.empty((n_steps + 1, n_joints), dtype=np.float64)
    qdd = np.empty((n_steps + 1, n_joints), dtype=np.float64)

    for i in range(n_joints):
        d_i = abs(dq[i])
        if d_i < _EPS:
            q[:, i] = q0[i]
            qd[:, i] = 0.0
            qdd[:, i] = 0.0
            continue

        sgn = 1.0 if dq[i] >= 0.0 else -1.0
        a = a_lim[i]
        # Since actual_duration >= t_opt >= 2 * sqrt(d_i / a), disc >= 0 up to FP roundoff.
        disc = max(0.0, actual_duration**2 - 4.0 * d_i / a)
        t_a = 0.5 * (actual_duration - math.sqrt(disc))
        t_a = max(_EPS, min(0.5 * actual_duration, t_a))

        # Cruise velocity
        v_cruise = d_i / (actual_duration - t_a)
        t_dec = actual_duration - t_a

        in_acc = t <= t_a
        in_cruise = (~in_acc) & (t <= t_dec)
        tau = actual_duration - t
        pos = np.where(
            in_acc,
            0.5 * a * (t**2),
            np.where(in_cruise, 0.5 * a * (t_a**2) + v_cruise * (t - t_a), d_i - 0.5 * a * (tau**2)),
        )
        vel = np.where(in_acc, a * t, np.where(in_cruise, v_cruise, a * tau))
        acc = np.where(in_acc, a, np.where(in_cruise, 0.0, -a))
        q[:, i] = q0[i] + sgn * pos
        qd[:, i] = sgn * vel
        qdd[:, i] = sgn * acc

    return JointTrajectory(times=t, q=q, qd=qd, qdd=qdd)


class _ClampedCubicSpline:
    """C2 cubic spline with zero endpoint first derivatives (clamped)."""

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        knots = np.asarray(x, dtype=np.float64)
        vals = np.asarray(y, dtype=np.float64)
        h = np.diff(knots)
        if knots.ndim != 1 or knots.size < 2 or not np.all(h > 0.0):
            raise ValueError("knot times must be 1D, strictly increasing, with len >= 2")
        if vals.ndim != 2 or vals.shape[0] != knots.size:
            raise ValueError(f"values must have shape ({knots.size}, n_joints), got {vals.shape}")
        n = h.size
        delta = np.diff(vals, axis=0) / h[:, None]
        slopes = np.zeros_like(vals)
        if n > 1:
            # Solve strictly diagonally dominant tridiagonal system for interior slopes s[1..n-1].
            lower = h[1:]
            diag = 2.0 * (h[:-1] + h[1:])
            upper = h[:-1]
            rhs = 3.0 * (h[1:, None] * delta[:-1] + h[:-1, None] * delta[1:])
            c_prime = np.empty(n - 1, dtype=np.float64)
            d_prime = np.empty((n - 1, vals.shape[1]), dtype=np.float64)
            c_prime[0] = upper[0] / diag[0]
            d_prime[0] = rhs[0] / diag[0]
            for i in range(1, n - 1):
                denom = diag[i] - lower[i] * c_prime[i - 1]
                c_prime[i] = upper[i] / denom
                d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / denom
            slopes[n - 1] = d_prime[n - 2]
            for i in range(n - 3, -1, -1):
                slopes[i + 1] = d_prime[i] - c_prime[i] * slopes[i + 2]
        c3 = vals[:-1]
        c2 = slopes[:-1]
        c1 = (3.0 * delta - 2.0 * slopes[:-1] - slopes[1:]) / h[:, None]
        c0 = (slopes[:-1] + slopes[1:] - 2.0 * delta) / (h[:, None] ** 2)
        self.x: np.ndarray = knots
        self.c: np.ndarray = np.stack([c0, c1, c2, c3], axis=0)

    def __call__(self, t: np.ndarray, nu: int = 0) -> np.ndarray:
        tq = np.asarray(t, dtype=np.float64)
        idx = np.clip(np.searchsorted(self.x, tq, side="right") - 1, 0, self.x.size - 2)
        u = (tq - self.x[idx])[:, None]
        c0, c1, c2, c3 = self.c[0, idx], self.c[1, idx], self.c[2, idx], self.c[3, idx]
        if nu == 0:
            return ((c0 * u + c1) * u + c2) * u + c3
        if nu == 1:
            return (3.0 * c0 * u + 2.0 * c1) * u + c2
        if nu == 2:
            return 6.0 * c0 * u + 2.0 * c1
        raise ValueError(f"Unsupported derivative order: {nu}")


def _spline_peak_ratios(
    cs: _ClampedCubicSpline,
    knot_times: np.ndarray,
    v_lim: np.ndarray,
    a_lim: np.ndarray,
) -> tuple[float, float]:
    """Exact global peak |qd|/v_lim and |qdd|/a_lim across all spline knots and interior extrema."""
    c0, c1, c2 = cs.c[0], cs.c[1], cs.c[2]
    h = np.diff(knot_times)[:, None]

    # Cubic spline acceleration is piecewise linear, so extrema must occur at interval endpoints.
    acc_left = np.abs(2.0 * c1)
    acc_right = np.abs(6.0 * c0 * h + 2.0 * c1)
    a_max = np.maximum(np.max(acc_left, axis=0), np.max(acc_right, axis=0))
    a_ratio = float(np.max(a_max / a_lim))

    # Velocity is piecewise quadratic: check knots plus interior roots where qdd(s) = 0.
    v_max = np.max(np.abs(cs(knot_times, 1)), axis=0)
    nonzero = np.abs(c0) > 1e-15
    safe_c0 = np.where(nonzero, c0, 1.0)
    s_star = np.where(nonzero, -c1 / (3.0 * safe_c0), -1.0)
    interior = nonzero & (s_star > 0.0) & (s_star < h)
    if np.any(interior):
        qd_star = np.abs(3.0 * c0 * (s_star ** 2) + 2.0 * c1 * s_star + c2)
        v_interior = np.max(np.where(interior, qd_star, 0.0), axis=0)
        v_max = np.maximum(v_max, v_interior)
    v_ratio = float(np.max(v_max / v_lim))
    return v_ratio, a_ratio


def _arm_qpos_columns(model: mujoco.MjModel) -> np.ndarray:
    """Return arm joint qpos column indices for arbitrary MuJoCo models."""
    qpos_ids, _ = detect_arm_joint_indices(model, robot_key=arm_for_model_name(model_name(model)))
    return qpos_ids


def plan_joint_waypoints(
    waypoints: np.ndarray,
    max_vel: float | np.ndarray = DEFAULT_MAX_JOINT_VEL,
    max_acc: float | np.ndarray = DEFAULT_MAX_JOINT_ACC,
    dt: float = 0.002,
    method: str = "spline",
) -> JointTrajectory:
    """Plan a smooth joint trajectory through a sequence of waypoints.

    waypoints: (M, n_joints) waypoints with M >= 2.
    method:
      - 'spline': C2 continuous clamped cubic spline (zero endpoint velocities).
                  Times are automatically scaled to respect velocity and acceleration limits.
      - 'stop': Stop-and-go sequence connecting waypoints via quintic PTP segments.
    """
    dt = _validate_dt(dt)
    w = np.asarray(waypoints, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] < 2:
        raise ValueError(f"Waypoints must have shape (M, n_joints) with M >= 2, got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("waypoints must contain only finite values")

    m_points, n_joints = w.shape
    v_lim = _validate_positive_limits(max_vel, n_joints, "max_vel")
    a_lim = _validate_positive_limits(max_acc, n_joints, "max_acc")

    if method == "stop":
        segments = []
        for i in range(m_points - 1):
            seg = plan_ptp_quintic(w[i], w[i + 1], max_vel=v_lim, max_acc=a_lim, dt=dt)
            segments.append(seg)
        result = segments[0]
        for seg in segments[1:]:
            result = result.concat(seg)
        return result

    if method != "spline":
        raise ValueError(f"Unknown planning method: {method}")

    # Drop consecutive duplicate waypoints so C2 spline never injects artificial overshoot loops.
    dedup: list[np.ndarray] = [w[0]]
    for i in range(1, m_points):
        if float(np.max(np.abs(w[i] - dedup[-1]))) > _EPS:
            dedup.append(w[i])
    if len(dedup) == 1:
        t = np.array([0.0, dt], dtype=np.float64)
        q = np.vstack([dedup[0], dedup[0]])
        zeros = np.zeros_like(q)
        return JointTrajectory(times=t, q=q, qd=zeros, qdd=zeros)

    w_sp = np.asarray(dedup, dtype=np.float64)
    m_sp = w_sp.shape[0]

    # Estimate chord durations between distinct adjacent waypoints
    delta_w = np.abs(np.diff(w_sp, axis=0))
    seg_durations = np.empty(m_sp - 1, dtype=np.float64)
    for k in range(m_sp - 1):
        t_v = np.max(delta_w[k] / v_lim)
        t_a = np.max(np.sqrt(delta_w[k] / a_lim))
        seg_durations[k] = max(t_v, t_a, 0.1)

    knot_times = np.concatenate([[0.0], np.cumsum(seg_durations)])

    # Clamped cubic spline with zero velocity at start and end
    cs = _ClampedCubicSpline(knot_times, w_sp)

    # Check exact analytical peak velocity and acceleration across knots & interior extrema
    v_ratio, a_ratio = _spline_peak_ratios(cs, knot_times, v_lim, a_lim)
    scale = max(1.0, v_ratio, math.sqrt(a_ratio))

    # Scale knot times to satisfy all limits and align with discrete dt
    knot_times *= scale
    total_dur = float(knot_times[-1])
    n_steps = max(1, int(math.ceil(total_dur / dt)))
    final_time = n_steps * dt
    if total_dur > _EPS:
        knot_times = knot_times * (final_time / total_dur)

    cs_scaled = _ClampedCubicSpline(knot_times, w_sp)

    t = np.linspace(0.0, final_time, n_steps + 1)
    q = cs_scaled(t, 0)
    qd = cs_scaled(t, 1)
    qdd = cs_scaled(t, 2)

    # Enforce boundary zero velocities
    qd[0] = 0.0
    qd[-1] = 0.0

    return JointTrajectory(times=t, q=q, qd=qd, qdd=qdd)


def plan_cartesian_line(
    p0: np.ndarray,
    quat0: np.ndarray,
    p1: np.ndarray,
    quat1: np.ndarray | None,
    model: mujoco.MjModel,
    site_name: str = "attachment_site",
    max_lin_vel: float = DEFAULT_MAX_LIN_VEL,
    max_lin_acc: float = DEFAULT_MAX_LIN_ACC,
    max_rot_vel: float = DEFAULT_MAX_ROT_VEL,
    q_init: np.ndarray | None = None,
    dt: float = 0.002,
    eval_data: mujoco.MjData | None = None,
    *,
    ik_pos_tol: float = 2e-4,
    ik_rot_tol: float = 1e-3,
    max_rot_acc: float = DEFAULT_MAX_ROT_ACC,
    arm_only: bool = False,
) -> tuple[JointTrajectory, bool]:
    """Plan a Cartesian straight-line trajectory with SLERP orientation and IK.

    By default returns full ``model.nq`` joint columns suitable for ``fk_pose``; pass
    ``arm_only=True`` to slice to the arm joint columns for direct robot execution.
    ``ik_pos_tol`` (m) and ``ik_rot_tol`` (rad) bound the per-sample IK residual; a hardware
    joint stream uses tighter values than the defaults so the residual does not show up as jitter.
    Returns (JointTrajectory, ik_converged_and_continuous).
    """
    dt = _validate_dt(dt)
    max_lin_vel = _validate_positive_scalar(max_lin_vel, "max_lin_vel")
    max_lin_acc = _validate_positive_scalar(max_lin_acc, "max_lin_acc")
    max_rot_vel = _validate_positive_scalar(max_rot_vel, "max_rot_vel")
    max_rot_acc = _validate_positive_scalar(max_rot_acc, "max_rot_acc")

    p0 = np.asarray(p0, dtype=np.float64).reshape(3)
    p1 = np.asarray(p1, dtype=np.float64).reshape(3)
    if not (np.all(np.isfinite(p0)) and np.all(np.isfinite(p1))):
        raise ValueError("p0 and p1 must contain finite values")
    quat0_n = _normalize_quat_copy(quat0, "quat0")

    lin_dist = float(np.linalg.norm(p1 - p0))

    # Rotation distance in the body/local frame matching mju_quatIntegrate right-multiplication
    rot_dist = 0.0
    vel_local = np.zeros(3, dtype=np.float64)
    if quat1 is not None:
        quat1_n = _normalize_quat_copy(quat1, "quat1")
        mujoco.mju_subQuat(vel_local, quat1_n, quat0_n)  # log(conj(quat0) * quat1)
        rot_dist = float(np.linalg.norm(vel_local))

    # Time parameterization for Cartesian motion
    t_lin_v = 1.875 * lin_dist / max_lin_vel
    t_lin_a = math.sqrt(_QUINTIC_ACC_COEFF * lin_dist / max_lin_acc)
    t_rot_v = 1.875 * rot_dist / max_rot_vel
    t_rot_a = math.sqrt(_QUINTIC_ACC_COEFF * rot_dist / max_rot_acc)
    dur = max(t_lin_v, t_lin_a, t_rot_v, t_rot_a, dt)

    n_steps = max(1, int(math.ceil(dur / dt)))
    actual_dur = n_steps * dt
    t = np.linspace(0.0, actual_dur, n_steps + 1)
    u = t / actual_dur

    # Quintic scalar progress
    s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5

    waypoints_pos = p0[None, :] + s[:, None] * (p1 - p0)[None, :]
    waypoints_quat = None
    if quat1 is not None:
        waypoints_quat = np.empty((n_steps + 1, 4), dtype=np.float64)
        for i in range(n_steps + 1):
            waypoints_quat[i] = quat0_n.copy()
            mujoco.mju_quatIntegrate(waypoints_quat[i], vel_local, float(s[i]))

    data = eval_data if eval_data is not None else mujoco.MjData(model)
    if q_init is None:
        q_start = data.qpos.copy()
    else:
        q_start = np.asarray(q_init, dtype=np.float64).copy()
        if q_start.shape != (model.nq,) or not np.all(np.isfinite(q_start)):
            raise ValueError(f"q_init must be a finite array of shape ({model.nq},), got {q_start.shape}")

    q_traj, ok = solve_ik_trajectory(
        model, data, site_name, waypoints_pos, waypoints_quat, q_start,
        pos_tol=float(ik_pos_tol), rot_tol=float(ik_rot_tol),
    )

    if ok and len(q_traj) > 1:
        jnt_types = model.jnt_type
        hinge_slide = (jnt_types == int(mujoco.mjtJoint.mjJNT_HINGE)) | (
            jnt_types == int(mujoco.mjtJoint.mjJNT_SLIDE)
        )
        adrs = model.jnt_qposadr[hinge_slide]
        if adrs.size > 0 and float(np.max(np.abs(np.diff(q_traj[:, adrs], axis=0)))) > 0.5:
            ok = False

    if arm_only:
        arm_cols = _arm_qpos_columns(model)
        q_traj = q_traj[:, arm_cols]

    # Differentiate joint path to compute qd and qdd
    qd = np.gradient(q_traj, dt, axis=0)
    qdd = np.gradient(qd, dt, axis=0)

    # Force zero boundary velocities/accelerations
    qd[0] = 0.0
    qd[-1] = 0.0
    qdd[0] = 0.0
    qdd[-1] = 0.0

    traj = JointTrajectory(times=t, q=q_traj, qd=qd, qdd=qdd)
    return traj, ok
