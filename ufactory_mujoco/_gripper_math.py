"""Shared 4-bar linkage geometry math and validated scalar/vector helpers for jaw grippers."""

from __future__ import annotations

import math
from typing import Any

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
