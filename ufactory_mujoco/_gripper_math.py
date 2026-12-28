"""Shared 4-bar linkage geometry, servo controller base, and validated scalar/vector helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np


def checked_scalar(value: float, low: float, high: float, name: str) -> float:
    """Return ``value`` as float, raising ValueError unless it is a finite number within ``[low, high]``."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite and within {low:g}–{high:g}")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and within {low:g}–{high:g}") from exc
    if not math.isfinite(numeric) or not low <= numeric <= high:
        raise ValueError(f"{name} must be finite and within {low:g}–{high:g}, got {numeric}")
    return numeric


def four_bar_pad_gap_m(linkage: Any, drive_rad: float) -> float:
    """Full two-pad separation (m) for a drive joint angle (rad)."""
    q = checked_scalar(drive_rad, -math.inf, math.inf, "drive_rad")
    return 2.0 * (
        linkage.base_joint_y_m
        + linkage.finger_joint_y_m * math.cos(q)
        - linkage.finger_joint_z_m * math.sin(q)
        + linkage.pad_inner_y_m
    )


def four_bar_gap_jacobian_m_per_rad(linkage: Any, drive_rad: float) -> float:
    """Absolute derivative ``|d gap / d q|`` (m/rad)."""
    q = checked_scalar(drive_rad, -math.inf, math.inf, "drive_rad")
    return abs(2.0 * (linkage.finger_joint_y_m * math.sin(q) + linkage.finger_joint_z_m * math.cos(q)))


def four_bar_drive_for_gap_m(linkage: Any, gap_m: float, *, range_tol_m: float = 0.0) -> float:
    """Inverse 4-bar linkage: pad gap (m) -> drive joint angle (rad)."""
    gap = checked_scalar(gap_m, -math.inf, math.inf, "gap_m")
    lo = four_bar_pad_gap_m(linkage, linkage.drive_upper_rad) - range_tol_m
    hi = four_bar_pad_gap_m(linkage, linkage.drive_lower_rad) + range_tol_m
    if not lo <= gap <= hi:
        raise ValueError("calibration gap is outside the collision pads' physical range")
    cosine = (gap / 2.0 - linkage.base_joint_y_m - linkage.pad_inner_y_m) / linkage.radius_m
    q = math.acos(max(-1.0, min(1.0, cosine))) - linkage.phase_rad
    return max(linkage.drive_lower_rad, min(linkage.drive_upper_rad, q))


def four_bar_pad_gap_mm_scalar(linkage: Any, q: float) -> float:
    """Scalar forward 4-bar linkage (unvalidated hot loop): drive angle (rad) -> pad gap (mm)."""
    return 2000.0 * (
        linkage.base_joint_y_m
        + linkage.finger_joint_y_m * math.cos(q)
        - linkage.finger_joint_z_m * math.sin(q)
        + linkage.pad_inner_y_m
    )


def four_bar_drive_for_gap_mm_scalar(
    linkage: Any,
    gap_mm: float,
    *,
    max_gap_m: float,
    radius_m: float,
    phase_rad: float,
) -> float:
    """Scalar inverse 4-bar linkage (unvalidated hot loop): pad gap (mm) -> drive angle (rad)."""
    clamped_gap = min(max_gap_m, max(0.0, gap_mm / 1000.0))
    cosine = (clamped_gap / 2.0 - linkage.base_joint_y_m - linkage.pad_inner_y_m) / radius_m
    angle = math.acos(min(1.0, max(-1.0, cosine))) - phase_rad
    return min(linkage.drive_upper_rad, max(linkage.drive_lower_rad, angle))


def four_bar_pad_gap_m_vec(drive_rad: np.ndarray, linkage: Any) -> np.ndarray:
    """Vectorized forward 4-bar linkage: drive angle (rad) -> pad gap (m)."""
    gap = 2.0 * (
        linkage.base_joint_y_m
        + linkage.finger_joint_y_m * np.cos(drive_rad)
        - linkage.finger_joint_z_m * np.sin(drive_rad)
        + linkage.pad_inner_y_m
    )
    return np.asarray(gap, dtype=drive_rad.dtype)


def four_bar_drive_for_gap_m_vec(gap_m: np.ndarray, linkage: Any, max_gap_m: float) -> np.ndarray:
    """Vectorized inverse 4-bar linkage: pad gap (m) -> drive joint angle (rad)."""
    clamped_gap = np.clip(gap_m, 0.0, max_gap_m)
    cosine = (clamped_gap / 2.0 - linkage.base_joint_y_m - linkage.pad_inner_y_m) / linkage.radius_m
    angles = np.arccos(np.clip(cosine, -1.0, 1.0)) - linkage.phase_rad
    return np.clip(angles, linkage.drive_lower_rad, linkage.drive_upper_rad).astype(gap_m.dtype, copy=False)


@dataclass(frozen=True)
class FourBarLinkageGeometry:
    """Four-bar parallel-pad linkage dimensions and kinematics."""

    base_joint_y_m: float
    finger_joint_y_m: float
    finger_joint_z_m: float
    pad_inner_y_m: float
    pad_center_z_m: float
    drive_lower_rad: float
    drive_upper_rad: float
    _range_tol_m: ClassVar[float] = 0.0

    @property
    def radius_m(self) -> float:
        """Distance from the base joint to the finger joint (m)."""
        return math.hypot(self.finger_joint_y_m, self.finger_joint_z_m)

    @property
    def phase_rad(self) -> float:
        """Angle of the finger joint offset in the linkage plane (rad)."""
        return math.atan2(self.finger_joint_z_m, self.finger_joint_y_m)

    def pad_gap_m(self, drive_rad: float) -> float:
        """Full two-pad separation (m) for a drive joint angle (rad)."""
        return four_bar_pad_gap_m(self, drive_rad)

    def gap_jacobian_m_per_rad(self, drive_rad: float) -> float:
        """Absolute derivative ``|d gap / d q|`` (m/rad)."""
        return four_bar_gap_jacobian_m_per_rad(self, drive_rad)

    def drive_for_gap_m(self, gap_m: float) -> float:
        """Drive angle (rad) for a pad gap (m); raises if outside the physical range."""
        return four_bar_drive_for_gap_m(self, gap_m, range_tol_m=self._range_tol_m)


@dataclass(frozen=True)
class ControlOutput:
    """One controller step per environment.

    Position and velocity targets, reference gap, integral torque and torque limit.
    """

    position_rad: np.ndarray
    velocity_rad_s: np.ndarray
    reference_gap_mm: np.ndarray
    integral_torque_nm: np.ndarray
    torque_limit_nm: np.ndarray


def validate_env_vector(
    value: Any,
    name: str,
    *,
    size: int,
    dtype: np.dtype,
    bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Validate scalar/1D per-environment input array as finite with optional bounds."""
    raw = np.asarray(value)
    if raw.dtype == np.bool_:
        raise ValueError(f"{name} must be finite with shape ({size},) or scalar")
    arr = raw.astype(dtype, copy=False)
    if arr.ndim == 0:
        arr = np.broadcast_to(arr, (size,)).copy()
    else:
        arr = arr.copy()
    if arr.shape != (size,) or not bool(np.isfinite(arr).all()):
        raise ValueError(f"{name} must be finite with shape ({size},) or scalar")
    if bounds is not None and not bool(((arr >= bounds[0]) & (arr <= bounds[1])).all()):
        raise ValueError(f"{name} must be within {bounds}")
    return arr


def validate_scalar_input(value: Any, name: str, *, dtype: np.dtype) -> float:
    """Validate scalar or length-(1,) finite numeric input (rejecting booleans)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite with shape (1,) or scalar")
    if isinstance(value, (int, float, np.floating, np.integer)):
        val = float(value)
    else:
        raw = np.asarray(value)
        if raw.dtype == np.bool_:
            raise ValueError(f"{name} must be finite with shape (1,) or scalar")
        arr = raw.astype(dtype, copy=False)
        if arr.ndim == 0:
            val = float(arr)
        elif arr.shape == (1,):
            val = float(arr[0])
        else:
            raise ValueError(f"{name} must be finite with shape (1,) or scalar")
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite with shape (1,) or scalar")
    return val


def normalize_envs_idx(envs_idx: Any) -> Any:
    """Normalize environment index so scalar integer indices stay 1-D under NumPy 2.x."""
    if envs_idx is None:
        return slice(None)
    if isinstance(envs_idx, (bool, np.bool_)):
        return envs_idx
    if isinstance(envs_idx, (int, np.integer)):
        return [int(envs_idx)]
    if isinstance(envs_idx, np.ndarray) and envs_idx.ndim == 0 and np.issubdtype(envs_idx.dtype, np.integer):
        return [int(envs_idx.item())]
    return envs_idx


class _FourBarServoController:
    """Shared PI+PD calibrated 4-bar parallel-jaw servo controller base.

    Retains a dedicated scalar ``_update_single_env`` fast path (~26x faster than NumPy vector
    indexing for ``num_envs=1, float64``) shared by both ``G2Controller`` and ``RobotiqController``.
    """

    _force_percent_min: ClassVar[float] = 0.0

    def _init_servo_state(
        self,
        *,
        linkage: FourBarLinkageGeometry,
        reference_jacobian_m_rad: float,
        open_gap_mm: float,
        open_gap_m: float,
        num_envs: int,
        dtype: Any,
        initial_position_mm: float,
        kp: float,
        kv: float,
        ki: float,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.num_envs = int(num_envs)
        self.dtype = np.dtype(dtype)
        self.kp = checked_scalar(kp, 1e-9, 1e6, "kp")
        self.kv = checked_scalar(kv, 0.0, 1e6, "kv")
        self.ki = checked_scalar(ki, 0.0, 1e6, "ki")
        self._linkage = linkage
        self._ref_jacobian_m_rad = float(reference_jacobian_m_rad)
        self.open_gap_mm = float(open_gap_mm)
        self.open_gap_m = float(open_gap_m)
        initial = checked_scalar(initial_position_mm, 0.0, self.open_gap_mm, "initial_position_mm")
        self.reference_gap_mm = self._full(initial)
        self.position_mm = self._full(initial)
        self.speed_percent = self._full(50.0)
        self.force_percent = self._full(50.0)
        self.last_nonzero_speed_percent = self._full(50.0)
        self.integral_torque_nm = self._full(0.0)
        self._pause_pending = np.zeros(self.num_envs, dtype=bool)
        self._reverse_pending = np.zeros(self.num_envs, dtype=bool)
        self._pause_start_limit_nm = self._full(0.0)
        self._pause_start_integral_nm = self._full(0.0)
        self._paused_hold_sign = self._full(0.0)
        self._radius_m = float(linkage.radius_m)
        self._phase_rad = float(linkage.phase_rad)

    def _full(self, value: float) -> np.ndarray:
        return np.full((self.num_envs,), float(value), dtype=self.dtype)

    def _vector(
        self,
        value: Any,
        name: str,
        *,
        size: int | None = None,
        bounds: tuple[float, float] | None = None,
    ) -> np.ndarray:
        return validate_env_vector(
            value,
            name,
            size=self.num_envs if size is None else size,
            dtype=self.dtype,
            bounds=bounds,
        )

    def speed_mm_s(self, percent: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _speed_mm_s_scalar(self, sp: float) -> float:
        raise NotImplementedError

    def force_n(self) -> np.ndarray:
        raise NotImplementedError

    def _scalar_torque_limit_nm(self) -> float:
        raise NotImplementedError

    @property
    def requested_speed_mm_s(self) -> np.ndarray:
        """Jaw speed in mm/s for the current speed command."""
        return self.speed_mm_s(self.speed_percent)

    @property
    def torque_limit_nm(self) -> np.ndarray:
        """Drive torque limit (N*m): calibrated force times the reference linkage Jacobian."""
        ref_jac = self.dtype.type(self._ref_jacobian_m_rad)
        return (self.force_n() * ref_jac).astype(self.dtype, copy=False)

    def drive_for_gap_mm(self, gap: Any) -> np.ndarray:
        """Drive angle (rad) for a pad gap given in mm."""
        arr = np.asarray(gap, dtype=self.dtype)
        return four_bar_drive_for_gap_m_vec(arr / self.dtype.type(1000.0), self._linkage, self.open_gap_m)

    def gap_mm(self, q: Any) -> np.ndarray:
        """Pad gap (mm) for a drive angle in rad."""
        arr = np.asarray(q, dtype=self.dtype)
        return (self.dtype.type(1000.0) * four_bar_pad_gap_m_vec(arr, self._linkage)).astype(self.dtype, copy=False)

    def command(
        self,
        position_mm: Any,
        speed_percent: Any = 50.0,
        force_percent: Any = 50.0,
        *,
        envs_idx: Any = None,
    ) -> None:
        """Set target gap (mm), speed (%) and force (%) for all or selected environments.

        Reversing direction or pausing (speed 0) resets/preserves the integral term accordingly.
        """
        idx = normalize_envs_idx(envs_idx)
        size = int(self.position_mm[idx].size)
        position = self._vector(position_mm, "position_mm", size=size, bounds=(0.0, self.open_gap_mm))
        speed = self._vector(speed_percent, "speed_percent", size=size, bounds=(0.0, 100.0))
        force = self._vector(force_percent, "force_percent", size=size, bounds=(self._force_percent_min, 100.0))
        old_limit = self.torque_limit_nm[idx]
        old_direction = self.position_mm[idx] - self.reference_gap_mm[idx]
        new_direction = position - self.reference_gap_mm[idx]
        reverse = (speed > 0.0) & (
            (old_direction * new_direction < 0.0) | (new_direction * self.integral_torque_nm[idx] > 0.0)
        )
        pause = (speed == 0.0) & (self.speed_percent[idx] > 0.0)
        self._reverse_pending[idx] = self._reverse_pending[idx] | reverse
        self.integral_torque_nm[idx] = np.where(reverse, 0.0, self.integral_torque_nm[idx])
        self._pause_pending[idx] = np.where(speed > 0.0, False, self._pause_pending[idx] | pause)
        self._pause_start_limit_nm[idx] = np.where(pause, old_limit, self._pause_start_limit_nm[idx])
        self._pause_start_integral_nm[idx] = np.where(
            pause, self.integral_torque_nm[idx], self._pause_start_integral_nm[idx]
        )
        self.last_nonzero_speed_percent[idx] = np.where(speed > 0.0, speed, self.last_nonzero_speed_percent[idx])
        self._paused_hold_sign[idx] = np.where(speed > 0.0, 0.0, self._paused_hold_sign[idx])
        self.position_mm[idx], self.speed_percent[idx], self.force_percent[idx] = position, speed, force
        limit = self.torque_limit_nm[idx]
        self.integral_torque_nm[idx] = np.clip(self.integral_torque_nm[idx], -limit, limit)

    def reset(
        self,
        envs_idx: Any = None,
        *,
        position_mm: Any = None,
        target_mm: Any = None,
        prime: bool = False,
    ) -> None:
        """Reset the reference; optionally seed a saturated pre-held grasp."""
        idx = normalize_envs_idx(envs_idx)
        size = int(self.position_mm[idx].size)
        pos_val = self.open_gap_mm if position_mm is None else position_mm
        position = self._vector(pos_val, "position_mm", size=size, bounds=(0.0, self.open_gap_mm))
        target = (
            position
            if target_mm is None
            else self._vector(target_mm, "target_mm", size=size, bounds=(0.0, self.open_gap_mm))
        )
        self.reference_gap_mm[idx], self.position_mm[idx] = position, target
        self.integral_torque_nm[idx] = -np.sign(target - position) * self.torque_limit_nm[idx] if prime else 0.0
        self._pause_pending[idx] = False
        self._reverse_pending[idx] = False
        self._pause_start_limit_nm[idx] = 0.0
        self._pause_start_integral_nm[idx] = 0.0
        self._paused_hold_sign[idx] = 0.0
        fallback = np.where(
            self.last_nonzero_speed_percent[idx] > 0.0,
            self.last_nonzero_speed_percent[idx],
            self.dtype.type(50.0),
        )
        self.speed_percent[idx] = np.where(
            self.speed_percent[idx] > 0.0,
            self.speed_percent[idx],
            fallback,
        ).astype(self.dtype, copy=False)

    def _scalar_input(self, value: Any, name: str) -> float:
        return validate_scalar_input(value, name, dtype=self.dtype)

    def _pad_gap_mm_scalar(self, q: float) -> float:
        return four_bar_pad_gap_mm_scalar(self._linkage, q)

    def _drive_for_gap_mm_scalar(self, gap_mm: float) -> float:
        return four_bar_drive_for_gap_mm_scalar(
            self._linkage,
            gap_mm,
            max_gap_m=self.open_gap_m,
            radius_m=self._radius_m,
            phase_rad=self._phase_rad,
        )

    def _update_single_env(
        self,
        position_rad: Any,
        velocity_rad_s: Any,
        dt: float,
        measured_gap_mm: Any,
    ) -> ControlOutput:
        q = self._scalar_input(position_rad, "position_rad")
        velocity = self._scalar_input(velocity_rad_s, "velocity_rad_s")
        dt_val = checked_scalar(dt, 1e-12, 1e6, "dt")
        open_mm = self.open_gap_mm
        measured = (
            self._pad_gap_mm_scalar(q)
            if measured_gap_mm is None
            else self._scalar_input(measured_gap_mm, "measured_gap_mm")
        )
        measured = min(open_mm, max(0.0, measured))
        limit = self._scalar_torque_limit_nm()
        ref_gap = float(self.reference_gap_mm[0])

        if bool(self._reverse_pending[0]):
            ref_gap = measured
            integral = 0.0
            self._reverse_pending[0] = False
        else:
            integral = float(self.integral_torque_nm[0])
        old_q_ref = self._drive_for_gap_mm_scalar(ref_gap)

        if bool(self._pause_pending[0]):
            preload = float(self._pause_start_integral_nm[0]) + self.kp * (old_q_ref - q)
            integral = preload
            if abs(velocity) <= 0.02 and abs(preload) >= 0.95 * float(self._pause_start_limit_nm[0]):
                self._paused_hold_sign[0] = 1.0 if preload > 0.0 else (-1.0 if preload < 0.0 else 0.0)
            else:
                self._paused_hold_sign[0] = 0.0
            ref_gap = measured if abs(velocity) > 0.02 else min(open_mm, max(0.0, self._pad_gap_mm_scalar(q)))
            self._pause_pending[0] = False

        previous_q_ref = self._drive_for_gap_mm_scalar(ref_gap)
        sp = float(self.speed_percent[0])
        travel = self._speed_mm_s_scalar(sp) * dt_val
        delta = float(self.position_mm[0]) - ref_gap
        ref_gap += min(travel, max(-travel, delta))
        self.reference_gap_mm[0] = ref_gap

        q_ref = self._drive_for_gap_mm_scalar(ref_gap)
        v_ref = (q_ref - previous_q_ref) / dt_val
        error = q_ref - q
        integral = min(limit, max(-limit, integral))
        candidate = min(limit, max(-limit, integral + self.ki * error * dt_val))
        candidate_total = self.kp * error + self.kv * (v_ref - velocity) + candidate
        if abs(candidate_total) <= limit or error * candidate_total <= 0.0:
            integral = candidate

        hold_sign = float(self._paused_hold_sign[0])
        holding = (sp == 0.0) and (hold_sign != 0.0)
        if holding:
            integral = hold_sign * limit
        self.integral_torque_nm[0] = integral
        target = (q if holding else q_ref) + integral / self.kp
        vel_out = 0.0 if holding else v_ref
        return ControlOutput(
            np.array((target,), dtype=np.float64),
            np.array((vel_out,), dtype=np.float64),
            np.array((ref_gap,), dtype=np.float64),
            np.array((integral,), dtype=np.float64),
            np.array((limit,), dtype=np.float64),
        )

    def update(
        self,
        position_rad: Any,
        velocity_rad_s: Any,
        dt: float = 0.02,
        *,
        measured_gap_mm: Any = None,
    ) -> ControlOutput:
        """Advance the rate-limited reference by ``dt`` and return PI+PD position targets for the drive joint."""
        if self.num_envs == 1 and self.dtype == np.float64:
            return self._update_single_env(position_rad, velocity_rad_s, dt, measured_gap_mm)
        q = self._vector(position_rad, "position_rad")
        velocity = self._vector(velocity_rad_s, "velocity_rad_s")
        dt_val = self.dtype.type(checked_scalar(dt, 1e-12, 1e6, "dt"))
        measured = self.gap_mm(q) if measured_gap_mm is None else self._vector(measured_gap_mm, "measured_gap_mm")
        measured = np.clip(measured, 0.0, self.open_gap_mm).astype(self.dtype, copy=False)
        limit = self.torque_limit_nm
        self.reference_gap_mm = np.where(self._reverse_pending, measured, self.reference_gap_mm).astype(
            self.dtype, copy=False
        )
        self.integral_torque_nm = np.where(self._reverse_pending, 0.0, self.integral_torque_nm).astype(
            self.dtype, copy=False
        )
        self._reverse_pending.fill(False)
        old_q_ref = self.drive_for_gap_mm(self.reference_gap_mm)
        preload = self._pause_start_integral_nm + self.dtype.type(self.kp) * (old_q_ref - q)
        self.integral_torque_nm = np.where(self._pause_pending, preload, self.integral_torque_nm).astype(
            self.dtype, copy=False
        )
        hold_sign = np.where(
            (np.abs(velocity) <= 0.02) & (np.abs(preload) >= 0.95 * self._pause_start_limit_nm),
            np.sign(preload),
            0.0,
        )
        self._paused_hold_sign = np.where(self._pause_pending, hold_sign, self._paused_hold_sign).astype(
            self.dtype, copy=False
        )
        paused_gap = np.where(np.abs(velocity) > 0.02, measured, np.clip(self.gap_mm(q), 0.0, self.open_gap_mm))
        self.reference_gap_mm = np.where(self._pause_pending, paused_gap, self.reference_gap_mm).astype(
            self.dtype, copy=False
        )
        self._pause_pending.fill(False)
        previous_q_ref = self.drive_for_gap_mm(self.reference_gap_mm)
        travel = self.speed_mm_s(self.speed_percent) * dt_val
        self.reference_gap_mm = (
            self.reference_gap_mm + np.clip(self.position_mm - self.reference_gap_mm, -travel, travel)
        ).astype(self.dtype, copy=False)
        q_ref = self.drive_for_gap_mm(self.reference_gap_mm)
        v_ref = (q_ref - previous_q_ref) / dt_val
        error = q_ref - q
        integral = np.clip(self.integral_torque_nm, -limit, limit)
        candidate = np.clip(integral + self.dtype.type(self.ki) * error * dt_val, -limit, limit)
        candidate_total = (
            self.dtype.type(self.kp) * error + self.dtype.type(self.kv) * (v_ref - velocity) + candidate
        )
        integral = np.where(
            (np.abs(candidate_total) <= limit) | (error * candidate_total <= 0.0),
            candidate,
            integral,
        )
        holding = (self.speed_percent == 0.0) & (self._paused_hold_sign != 0.0)
        self.integral_torque_nm = np.where(holding, self._paused_hold_sign * limit, integral).astype(
            self.dtype, copy=False
        )
        target = (np.where(holding, q, q_ref) + self.integral_torque_nm / self.dtype.type(self.kp)).astype(
            self.dtype, copy=False
        )
        vel_out = np.where(holding, 0.0, v_ref).astype(self.dtype, copy=False)
        return ControlOutput(
            target,
            vel_out,
            self.reference_gap_mm.copy(),
            self.integral_torque_nm.copy(),
            limit.copy(),
        )
