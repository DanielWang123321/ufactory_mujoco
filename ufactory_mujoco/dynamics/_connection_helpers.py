"""Pure configuration snapshot, validation, and waypoint helpers for dynamics connections."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._sdk import parse_tcp_load, strict_bool_flag, strict_int
from ..controller_fk import _WORLD_OFFSET_UNREPORTED_ERROR_CODES, _world_offset_field_status
from ..safety import read_simulation_robot_flag

_strict_int = strict_int
_strict_bool_flag = strict_bool_flag

DEFAULT_GRAVITY_DIRECTION: tuple[float, float, float] = (0.0, 0.0, -1.0)
BARE_ARM_CONFIG_ATOL: float = 1e-3
MOVE_STRATEGY_AXIS_SEQUENTIAL = "axis-sequential"
MOVE_STRATEGY_DIRECT = "direct"
MOVE_STRATEGIES = (MOVE_STRATEGY_AXIS_SEQUENTIAL, MOVE_STRATEGY_DIRECT)


def _check_config_code(label: str, code: Any) -> None:
    """Raise when a controller configuration command is rejected or returns non-integer/None."""
    parsed = _strict_int(code)
    if parsed is None or parsed != 0:
        raise RuntimeError(f"{label} failed with code {code}")


def read_self_collision_detection_flag(arm: Any) -> bool | None:
    """Read ``arm.self_collision_params[0]`` strictly (bool or 0/1 int); ``None`` when unreadable."""
    raw_sc = getattr(arm, "self_collision_params", None)
    if isinstance(raw_sc, (list, tuple)) and len(raw_sc) >= 1:
        return _strict_bool_flag(raw_sc[0])
    return None


def _float_tuple(value: Any) -> tuple[float, ...] | None:
    if value is None or isinstance(value, (str, bytes)):
        return None
    if isinstance(value, (list, tuple)) and any(isinstance(v, (bool, np.bool_)) for v in value):
        return None
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return None
    return tuple(float(v) for v in arr)


def _float_vector_exact(value: Any, length: int) -> tuple[float, ...] | None:
    parsed = _float_tuple(value)
    if parsed is None or len(parsed) != length:
        return None
    return parsed


def _is_legacy_report_protocol(arm: Any) -> bool:
    """Return True when ``arm`` (or its wrapped ``_arm``) uses the pre-2019 legacy report format."""
    inner = getattr(arm, "_arm", None)
    return any(
        obj is not None and getattr(obj, "_is_old_protocol", False) is True
        for obj in (arm, inner)
    )


def read_arm_joint_currents(arm: Any, dof: int) -> np.ndarray | None:
    """Read ``(dof,)`` finite per-joint servo currents from ``arm.currents``, or ``None`` if unavailable."""
    raw = getattr(arm, "currents", None)
    if raw is None or isinstance(raw, (str, bytes)):
        return None
    try:
        sliced = raw[:dof]
    except Exception:
        return None
    if isinstance(sliced, (list, tuple)) and any(isinstance(v, (bool, np.bool_)) for v in sliced):
        return None
    try:
        current = np.asarray(sliced, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if current.shape != (dof,) or not np.all(np.isfinite(current)):
        return None
    return current


def _read_world_offset_snapshot(arm: Any) -> tuple[float, ...] | None:
    """Non-blocking snapshot read of ``arm.world_offset``; returns ``None`` if unpopulated or invalid."""
    raw_err = getattr(arm, "error_code", 0)
    err_code = 0 if raw_err is None else _strict_int(raw_err)
    if err_code is None or err_code in _WORLD_OFFSET_UNREPORTED_ERROR_CODES:
        return None
    populated, fatal_reason = _world_offset_field_status(arm)
    if fatal_reason is not None or not populated:
        return None
    return _float_vector_exact(getattr(arm, "world_offset", None), 6)


def _read_report_tau_or_i(arm: Any) -> int | None:
    getter = getattr(arm, "get_report_tau_or_i", None)
    if not callable(getter):
        return None
    try:
        report = getter()
    except Exception:
        return None
    if not isinstance(report, tuple) or len(report) != 2:
        return None
    if _strict_int(report[0]) != 0:
        return None
    return _strict_int(report[1])


def _read_controller_attrs(
    arm: Any, *, include_simulation_robot: bool = True
) -> tuple[Any, Any, Any, int | None, bool | None, bool | None]:
    """Read raw controller tool/dynamics/status attributes in one place without mutating state."""
    return (
        getattr(arm, "tcp_load", None),
        getattr(arm, "tcp_offset", None),
        getattr(arm, "gravity_direction", None),
        _read_report_tau_or_i(arm),
        read_self_collision_detection_flag(arm),
        read_simulation_robot_flag(arm) if include_simulation_robot else None,
    )


def _parse_tcp_load_flat(raw_load: Any) -> tuple[float, ...] | None:
    parsed = parse_tcp_load(raw_load)
    if parsed is None:
        return None
    weight, com = parsed
    return (weight, com[0], com[1], com[2])


@dataclass(frozen=True)
class ControllerSettings:
    """Controller tool, dynamics, collision, and simulation settings snapshot for zero-write checks."""

    tcp_offset: tuple[float, ...] | None
    gravity_direction: tuple[float, ...] | None
    tcp_load: tuple[float, ...] | None
    report_tau_or_i: int | None
    self_collision_detection: bool | None
    simulation_robot: bool | None
    world_offset: tuple[float, ...] | None = None


def read_controller_settings(arm: Any) -> ControllerSettings:
    """Read controller settings from the SDK report stream and one query without writing anything."""
    raw_load, raw_offset, raw_grav, report_tau_or_i, sc, sim = _read_controller_attrs(
        arm, include_simulation_robot=True
    )
    return ControllerSettings(
        tcp_offset=_float_tuple(raw_offset),
        gravity_direction=_float_tuple(raw_grav),
        tcp_load=_parse_tcp_load_flat(raw_load),
        report_tau_or_i=report_tau_or_i,
        self_collision_detection=sc,
        simulation_robot=sim,
        world_offset=_read_world_offset_snapshot(arm),
    )


def controller_settings_changes(
    before: ControllerSettings,
    after: ControllerSettings,
    *,
    required: Sequence[str] = ("self_collision_detection", "simulation_robot"),
) -> list[str]:
    """Describe every setting that differs (or became unreadable) between two snapshots."""
    changes: list[str] = []
    required_set = set(required)
    for name in ("tcp_offset", "world_offset", "gravity_direction", "tcp_load"):
        old, new = getattr(before, name), getattr(after, name)
        if old is None:
            if name in required_set:
                changes.append(f"{name}: initial value unreadable (after={None if new is None else list(new)})")
            continue
        if new is None or len(new) != len(old) or not np.allclose(new, old, atol=1e-3):
            changes.append(f"{name}: {list(old)} -> {None if new is None else list(new)}")
    for name in ("report_tau_or_i", "self_collision_detection", "simulation_robot"):
        old, new = getattr(before, name), getattr(after, name)
        if old is None:
            if name in required_set:
                changes.append(f"{name}: initial value unreadable (after={new})")
            continue
        if new != old:
            changes.append(f"{name}: {old} -> {new}")
    return changes


def _validate_joint_vector(
    values: Any,
    *,
    dof: int,
    exact_length: bool,
    label: str,
) -> np.ndarray:
    """Validate and copy a joint-space vector of at least (or exact) ``dof`` finite floats."""
    if values is None or isinstance(values, (str, bytes)):
        raise RuntimeError(f"invalid {label}: {type(values).__name__}")
    try:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"invalid {label}: {exc}") from exc
    if exact_length:
        if arr.shape != (dof,):
            raise RuntimeError(f"invalid {label} shape {arr.shape}, expected ({dof},)")
    elif arr.size < dof:
        raise RuntimeError(f"invalid {label} length {arr.size}, expected >= {dof}")
    q = arr[:dof]
    if not bool(np.all(np.isfinite(q))):
        raise RuntimeError(f"invalid {label}: contains NaN or Inf")
    return q.copy()


class PreMotionCheckError(RuntimeError):
    """Raised when pre-motion start-state validation fails before any hardware command is sent."""

    def __init__(self, message: str, *, step_index: int | None = None) -> None:
        super().__init__(message)
        self.step_index = step_index


@dataclass
class RealRobotSample:
    """Aggregated hardware hold statistics at one pose."""

    q: np.ndarray
    qvel: np.ndarray
    tau: np.ndarray
    settled: bool
    tau_median: np.ndarray | None = None
    tau_std: np.ndarray | None = None
    tau_min: np.ndarray | None = None
    tau_max: np.ndarray | None = None
    tau_direct: np.ndarray | None = None
    tau_direct_std: np.ndarray | None = None
    n_samples: int = 1
    duration_s: float = 0.0
    current: np.ndarray | None = None
    current_std: np.ndarray | None = None


class RobotMotionError(RuntimeError):
    """Raised when a real robot motion command fails."""

    def __init__(
        self,
        message: str,
        *,
        code: int,
        waypoint_index: int,
        waypoint_count: int,
        target_q: Sequence[float],
        waypoint_q: Sequence[float],
        actual_q: Sequence[float] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.waypoint_index = waypoint_index
        self.waypoint_count = waypoint_count
        self.target_q = np.asarray(target_q, dtype=np.float64)
        self.waypoint_q = np.asarray(waypoint_q, dtype=np.float64)
        self.actual_q = None if actual_q is None else np.asarray(actual_q, dtype=np.float64)


def build_axis_sequential_waypoints(
    start_q: Sequence[float],
    target_q: Sequence[float],
    *,
    atol: float = 1e-9,
) -> list[np.ndarray]:
    """Build waypoints that move J1..Jn one axis at a time."""
    start = np.asarray(start_q, dtype=np.float64).reshape(-1)
    target = np.asarray(target_q, dtype=np.float64).reshape(-1)
    if start.shape != target.shape:
        raise ValueError(f"start_q shape {start.shape} does not match target_q shape {target.shape}")

    current = start.copy()
    waypoints: list[np.ndarray] = []
    for idx in range(target.size):
        if abs(float(current[idx] - target[idx])) <= atol:
            continue
        current = current.copy()
        current[idx] = target[idx]
        waypoints.append(current.copy())
    return waypoints


def build_motion_waypoints(
    start_q: Sequence[float],
    target_q: Sequence[float],
    *,
    strategy: str = MOVE_STRATEGY_DIRECT,
) -> list[np.ndarray]:
    """Build real-robot motion waypoints for ``direct`` or ``axis-sequential`` strategy."""
    target = np.asarray(target_q, dtype=np.float64).reshape(-1)
    if strategy == MOVE_STRATEGY_AXIS_SEQUENTIAL:
        return build_axis_sequential_waypoints(start_q, target)
    if strategy == MOVE_STRATEGY_DIRECT:
        return [target.copy()]
    raise ValueError(f"Unknown move strategy: {strategy}")
