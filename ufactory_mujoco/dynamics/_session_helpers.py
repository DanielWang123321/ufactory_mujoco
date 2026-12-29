"""Pure configuration snapshot, validation, and waypoint helpers for dynamics sessions."""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._sdk import parse_tcp_load, strict_bool_flag, strict_int
from ..safety import read_simulation_robot_flag

_strict_int = strict_int
_strict_bool_flag = strict_bool_flag

DEFAULT_GRAVITY_DIRECTION = [0.0, 0.0, -1.0]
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
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return None
    return tuple(float(v) for v in arr)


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


def _parse_fixed_float_list(raw: Any, length: int) -> list[float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) >= length:
        try:
            vals = [float(x) for x in raw[:length]]
            if all(math.isfinite(v) for v in vals):
                return vals
        except (TypeError, ValueError):
            return None
    return None


@dataclass(frozen=True)
class ControllerSettings:
    """Controller tool, dynamics, collision, and simulation settings snapshot for zero-write checks."""

    tcp_offset: tuple[float, ...] | None
    gravity_direction: tuple[float, ...] | None
    tcp_load: tuple[float, ...] | None
    report_tau_or_i: int | None
    self_collision_detection: bool | None
    simulation_robot: bool | None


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
    for name in ("tcp_offset", "gravity_direction", "tcp_load"):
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


@dataclass(frozen=True)
class ControllerConfigSnapshot:
    """Original controller settings captured before dynamics/sim configuration."""

    tcp_load: tuple[float, list[float]] | None = None
    tcp_offset: list[float] | None = None
    gravity_direction: list[float] | None = None
    report_tau_or_i: int | None = None
    self_collision_detection: bool | None = None


def _capture_controller_snapshot(arm: Any) -> ControllerConfigSnapshot:
    raw_load, raw_offset, raw_grav, report_tau_or_i, sc, _sim = _read_controller_attrs(
        arm, include_simulation_robot=False
    )
    return ControllerConfigSnapshot(
        tcp_load=parse_tcp_load(raw_load),
        tcp_offset=_parse_fixed_float_list(raw_offset, 6),
        gravity_direction=_parse_fixed_float_list(raw_grav, 3),
        report_tau_or_i=report_tau_or_i,
        self_collision_detection=sc,
    )


def _describe_unrestored_config(
    snap: ControllerConfigSnapshot,
    *,
    mod_dyn: bool,
    mod_off: bool,
    mod_dyn_fields: Collection[str] | None = None,
) -> list[str]:
    """Enumerate every controller setting modified by the session with its pre-session value."""
    items: list[str] = []
    if mod_off:
        val = "unreadable" if snap.tcp_offset is None else repr(list(snap.tcp_offset))
        items.append(f"unrestored tcp_offset (original={val})")
    if mod_dyn:
        grav = "unreadable" if snap.gravity_direction is None else repr(list(snap.gravity_direction))
        load = "unreadable" if snap.tcp_load is None else repr(snap.tcp_load)
        tau_i = "unreadable" if snap.report_tau_or_i is None else repr(snap.report_tau_or_i)
        for key, desc in (
            ("gravity_direction", grav),
            ("tcp_load", load),
            ("report_tau_or_i", tau_i),
        ):
            if mod_dyn_fields is None or key in mod_dyn_fields:
                items.append(f"unrestored {key} (original={desc})")
    return items
