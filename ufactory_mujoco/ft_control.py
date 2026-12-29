"""AI1500 six-axis F/T sensor control on a real xArm / UF850 controller, with fail-closed gates.

Covers enabling, zeroing, load identification, admittance and force control, and F/T collision
detection through the xArm Python SDK (bounds of SDK 1.18.20). Every call that can move the arm
needs ``confirm_real=True`` and a healthy controller; sessions always return the sensor to mode 0.
Nothing here clears controller errors or warnings.

Read-only queries never call ``get_ft_sensor_error``: on firmware v2.8.0 it drops the controller
state from 2 to 5. Active paths check it before preparing the arm (``_session`` checks it on entry
and again inside ``set_mode`` before arming the mode).

Ported from ufactory_genesis 0.3.11 (``ufactory/hardware/ft_sensor.py``, ``scripts/ft_sensor_check.py``, MIT).
CLI: ``ufactory-mujoco ft-sensor {status,enable,disable,zero,identify-load,admittance-test,force-test}``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ._sdk import (
    MIN_XARM_SDK_VERSION_STR,
    connect_xarm_sdk,
    disconnect_xarm_sdk,
    ensure_xarm_sdk_version,
    is_xarm_sdk_instance,
)
from ._sdk import extract_sdk_code as _extract_sdk_code
from ._sdk import safe_stop_controller as _safe_stop
from .ft_sensor import read_hardware_ft_sensor, read_hardware_ft_sensor_config
from .safety import (
    REPORT_READY_STATES,
    SafetyGateError,
    _reported_positive_int,
    assert_controller_healthy,
    resolve_xarm_ip,
    robot_name_for_controller,
    verify_controller_robot,
    verify_ready_state,
)
from .safety import (
    prepare_arm_for_motion as _prepare_arm_for_motion,
)

FT_MODE_OFF, FT_MODE_ADMITTANCE, FT_MODE_FORCE = 0, 1, 2
FT_MODES = (FT_MODE_OFF, FT_MODE_ADMITTANCE, FT_MODE_FORCE)
FT_COORD_BASE, FT_COORD_TOOL = 0, 1
FT_SENSOR_ARMS = ("xarm5", "xarm6", "xarm7", "uf850")
# xArm Python SDK 1.18.20 UxbusState codes that prove the controller explicitly rejected
# a command without starting motion: 9=STATE_NOT_READY, 10=INVALID, 12=ERR_PARAM.
# All other non-zero codes (e.g. 1=ERR_CODE, 2=WAR_CODE, 3=ERR_TOUT, 4=ERR_LENG,
# 5=ERR_NUM, 6=ERR_PROT, 7=ERR_FUN, 8=ERR_NOTTCP, 11=ERR_OTHER, negative, or None)
# leave the command outcome uncertain and trigger fail-closed STOP / mode-0 fallback.
_IDENTIFY_LOAD_EXPLICIT_REJECT_CODES = frozenset({9, 10, 12})
_SET_MODE_EXPLICIT_REJECT_CODES = frozenset({9, 10, 12})

# xArm Python SDK 1.18.20 parameter bounds.
ADMITTANCE_M_LINEAR_BOUNDS = (0.02, 1.0)
ADMITTANCE_M_ANGULAR_BOUNDS = (0.0001, 0.01)
ADMITTANCE_K_LINEAR_BOUNDS = (0.0, 2000.0)
ADMITTANCE_K_ANGULAR_BOUNDS = (0.0, 20.0)
ADMITTANCE_THRESHOLD_FORCE_BOUNDS = (0.1, 50.0)
ADMITTANCE_THRESHOLD_TORQUE_BOUNDS = (0.01, 2.0)
FORCE_REF_LIMITS = (150.0, 150.0, 200.0, 4.0, 4.0, 4.0)
FORCE_KP_BOUNDS = (0.0, 0.05)
FORCE_KI_BOUNDS = (0.0, 0.0005)
FORCE_KD_BOUNDS = (0.0, 0.05)
FORCE_XE_LIMIT_BOUNDS = (0.0, 200.0)
COLLISION_FORCE_THRESHOLD_BOUNDS = (5.0, 200.0)
COLLISION_TORQUE_THRESHOLD_BOUNDS = (0.1, 4.0)
COLLISION_REBOUND_POS_MM_BOUNDS = (2.0, 500.0)
COLLISION_REBOUND_ROT_DEG_BOUNDS = (0.2, 50.0)

FT_SENSOR_ERROR_DESCRIPTIONS = {
    0: "Normal",
    64: "Six-axis Force Torque Sensor Communication Failure",
    65: "The Data Collected by the Six-axis Force Torque Sensor is Abnormal",
    66: "Six-axis Force Torque Sensor Fx Exceeds Limit",
    67: "Six-axis Force Torque Sensor Fy Exceeds Limit",
    68: "Six-axis Force Torque Sensor Fz Exceeds Limit",
    69: "Six-axis Force Torque Sensor Tx Exceeds Limit",
    70: "Six-axis Force Torque Sensor Ty Exceeds Limit",
    71: "Six-axis Force Torque Sensor Tz Exceeds Limit",
    73: "Six-axis Force Torque Sensor Failed to Initialize",
}


# ---------------------------------------------------------------- validation


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, not a boolean")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _vector(values: Sequence[Any], size: int, name: str) -> tuple[float, ...]:
    items = list(values)
    if len(items) != size:
        raise ValueError(f"{name} must have {size} values, got {len(items)}")
    return tuple(_finite(v, f"{name}[{i}]") for i, v in enumerate(items))


def _bounded(values: Sequence[Any], bounds: Sequence[tuple[float, float]], name: str) -> tuple[float, ...]:
    vec = _vector(values, len(bounds), name)
    for i, (value, (lo, hi)) in enumerate(zip(vec, bounds, strict=True)):
        if not lo <= value <= hi:
            raise ValueError(f"{name}[{i}]={value} outside [{lo}, {hi}]")
    return vec


def _axis_mask(values: Sequence[Any], name: str) -> tuple[int, ...]:
    items = list(values)
    if len(items) != 6 or any(isinstance(v, bool) or v not in (0, 1) for v in items):
        raise ValueError(f"{name} must be six 0/1 integers, got {values!r}")
    return tuple(int(v) for v in items)


def _choice(value: Any, choices: Sequence[int], name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in choices:
        raise ValueError(f"{name} must be one of {tuple(choices)}, got {value!r}")
    return int(value)


def _is_explicit_reject_sdk_code(code: int | None, *, allowed_reject_codes: frozenset[int]) -> bool:
    """Return True only when ``code`` proves the controller rejected the command."""
    return code is not None and code in allowed_reject_codes


def _sdk_code(label: str, result: Any, *, allow_warning: bool = False) -> Any:
    """Raise unless the SDK ``code`` is 0 (or 2 when ``allow_warning``); return the value part."""
    if isinstance(result, (tuple, list)) and not result:
        raise SafetyGateError(f"{label} returned empty SDK response {result!r}")
    code, payload = _extract_sdk_code(result)
    if code is None:
        raw_code = result[0] if isinstance(result, (tuple, list)) else result
        raise SafetyGateError(f"{label} returned invalid SDK code {raw_code!r}")
    allowed = (0, 2) if allow_warning else (0,)
    if code not in allowed:
        raise SafetyGateError(f"{label} failed with SDK code {code}")
    return payload


@dataclass(frozen=True)
class FTLoadOffset:
    """Identified tool load and sensor zero offset (SDK order ``[mass, cx, cy, cz, fx..tz]``, kg / mm / N / Nm)."""

    mass_kg: float
    centroid_mm: tuple[float, float, float]
    wrench_offset: tuple[float, float, float, float, float, float]

    def __post_init__(self) -> None:
        mass = _finite(self.mass_kg, "mass_kg")
        if mass < 0.0:
            raise ValueError(f"mass_kg must be non-negative, got {mass}")
        object.__setattr__(self, "mass_kg", mass)
        object.__setattr__(self, "centroid_mm", _vector(self.centroid_mm, 3, "centroid_mm"))
        object.__setattr__(self, "wrench_offset", _vector(self.wrench_offset, 6, "wrench_offset"))

    @classmethod
    def from_sdk_list(cls, values: Sequence[Any]) -> FTLoadOffset:
        vec = _vector(list(values)[:10], 10, "load_offset")
        return cls(vec[0], vec[1:4], vec[4:10])

    def to_sdk_list(self) -> list[float]:
        return [self.mass_kg, *self.centroid_mm, *self.wrench_offset]


@dataclass(frozen=True)
class FTAdmittanceParams:
    """``set_ft_sensor_admittance_parameters`` (mode 1): frame, compliant axes, M, K, B."""

    coord: int
    c_axis: tuple[int, ...]
    M: tuple[float, ...]
    K: tuple[float, ...]
    B: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "coord", _choice(self.coord, (FT_COORD_BASE, FT_COORD_TOOL), "coord"))
        object.__setattr__(self, "c_axis", _axis_mask(self.c_axis, "c_axis"))
        object.__setattr__(self, "M", _bounded(
            self.M, (ADMITTANCE_M_LINEAR_BOUNDS,) * 3 + (ADMITTANCE_M_ANGULAR_BOUNDS,) * 3, "M"))
        object.__setattr__(self, "K", _bounded(
            self.K, (ADMITTANCE_K_LINEAR_BOUNDS,) * 3 + (ADMITTANCE_K_ANGULAR_BOUNDS,) * 3, "K"))
        object.__setattr__(self, "B", _bounded(self.B, ((0.0, math.inf),) * 6, "B"))


@dataclass(frozen=True)
class FTForceControlParams:
    """``set_ft_sensor_force_parameters`` (mode 2): frame, axes, reference wrench, PID and limits.

    ``f_ref`` is the wrench the arm applies to its surroundings: in the tool frame, Fz -2 N moves the
    tool along -Z (toward the flange) until something pushes back.
    """

    coord: int
    c_axis: tuple[int, ...]
    f_ref: tuple[float, ...]
    limits: tuple[float, ...]
    kp: tuple[float, ...]
    ki: tuple[float, ...]
    kd: tuple[float, ...]
    xe_limit: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "coord", _choice(self.coord, (FT_COORD_BASE, FT_COORD_TOOL), "coord"))
        object.__setattr__(self, "c_axis", _axis_mask(self.c_axis, "c_axis"))
        object.__setattr__(self, "f_ref", _bounded(self.f_ref, tuple((-v, v) for v in FORCE_REF_LIMITS), "f_ref"))
        object.__setattr__(self, "limits", _bounded(self.limits, ((0.0, math.inf),) * 6, "limits"))
        object.__setattr__(self, "kp", _bounded(self.kp, (FORCE_KP_BOUNDS,) * 6, "kp"))
        object.__setattr__(self, "ki", _bounded(self.ki, (FORCE_KI_BOUNDS,) * 6, "ki"))
        object.__setattr__(self, "kd", _bounded(self.kd, (FORCE_KD_BOUNDS,) * 6, "kd"))
        object.__setattr__(self, "xe_limit", _bounded(self.xe_limit, (FORCE_XE_LIMIT_BOUNDS,) * 6, "xe_limit"))


def validate_admittance_threshold(values: Sequence[Any]) -> tuple[float, ...]:
    """Admittance reaction threshold ``[N, N, N, Nm, Nm, Nm]`` within the SDK bounds."""
    bounds = (ADMITTANCE_THRESHOLD_FORCE_BOUNDS,) * 3 + (ADMITTANCE_THRESHOLD_TORQUE_BOUNDS,) * 3
    return _bounded(values, bounds, "admittance_threshold")


def validate_collision_thresholds(values: Sequence[Any]) -> tuple[float, ...]:
    """F/T collision threshold ``[N, N, N, Nm, Nm, Nm]`` within the SDK bounds."""
    bounds = (COLLISION_FORCE_THRESHOLD_BOUNDS,) * 3 + (COLLISION_TORQUE_THRESHOLD_BOUNDS,) * 3
    return _bounded(values, bounds, "collision_thresholds")


def validate_collision_rebound_distance(values: Sequence[Any], *, is_radian: bool = True) -> tuple[float, ...]:
    """Collision rebound ``[mm, mm, mm, rot x3]`` within the SDK bounds (rotation in rad or deg)."""
    lo, hi = COLLISION_REBOUND_ROT_DEG_BOUNDS
    rot = (math.radians(lo), math.radians(hi)) if is_radian else (lo, hi)
    return _bounded(values, (COLLISION_REBOUND_POS_MM_BOUNDS,) * 3 + (rot,) * 3, "rebound_distance")


def prepare_arm_for_motion(
    arm: Any,
    *,
    mode: int = 0,
    dof: int | None = None,
    settle_s: float | None = None,
) -> int:
    """Delegate arm preparation to ``safety.prepare_arm_for_motion`` (no fault clearing, state 2 check)."""
    return _prepare_arm_for_motion(arm, mode=mode, dof=dof, settle_s=settle_s, label="ft-sensor prepare")


# ---------------------------------------------------------------- controller wrapper


class XArmFTSensor:
    """Fail-closed wrapper around the xArm SDK F/T sensor commands of one connected controller."""

    def __init__(self, arm: Any, *, robot: str | None = None) -> None:
        if robot is not None and robot not in FT_SENSOR_ARMS:
            raise ValueError(f"{robot} does not support the AI1500 F/T sensor (use {', '.join(FT_SENSOR_ARMS)})")
        self.arm = arm
        self.robot = robot
        self._sdk_write_gate_verified = False

    def _ensure_sdk_write_gate(self) -> None:
        """Enforce minimum SDK version and controller model parity before writing to a real SDK handle."""
        if self._sdk_write_gate_verified:
            return
        if is_xarm_sdk_instance(self.arm):
            ensure_xarm_sdk_version(error_cls=SafetyGateError)
            if self.robot is not None:
                verify_controller_robot(self.arm, self.robot, strict=True)
            else:
                axis = _reported_positive_int(getattr(self.arm, "axis", None))
                device_type = _reported_positive_int(getattr(self.arm, "device_type", None))
                reported = robot_name_for_controller(axis, device_type)
                if reported is None:
                    raise SafetyGateError(
                        f"controller model is unknown or unreadable (axis={axis}, device_type={device_type}); "
                        "refusing F/T sensor command"
                    )
                if reported not in FT_SENSOR_ARMS:
                    raise SafetyGateError(
                        f"connected controller {reported} does not support the AI1500 F/T sensor "
                        f"(expected one of {', '.join(FT_SENSOR_ARMS)})"
                    )
                verify_controller_robot(self.arm, reported, strict=True)
        self._sdk_write_gate_verified = True

    # -- read-only (no get_ft_sensor_error) --
    def read_config(self) -> dict[str, Any]:
        """Controller F/T configuration (``get_ft_sensor_config``)."""
        return read_hardware_ft_sensor_config(self.arm)

    def read_mode(self) -> int:
        """Active F/T application mode (0 off, 1 admittance, 2 force)."""
        code = int(_sdk_code("get_ft_sensor_mode", self.arm.get_ft_sensor_mode(), allow_warning=True))
        return _choice(code, FT_MODES, "ft_mode")

    def read_wrench(self) -> dict[str, Any]:
        """Raw and compensated external wrench ``[Fx, Fy, Fz, Tx, Ty, Tz]`` (N, Nm)."""
        return read_hardware_ft_sensor(self.arm).as_dict()

    def read_status(self) -> dict[str, Any]:
        """Mode, enable flag and configuration, without the state-changing error query."""
        config = self.read_config()
        return {"mode": self.read_mode(), "enabled": config["ft_is_started"], "config": config}

    # -- gates --
    def read_error(self) -> tuple[int, str]:
        """F/T error code and description; on firmware v2.8.0 this drops controller state 2 to 5."""
        code = int(_sdk_code("get_ft_sensor_error", self.arm.get_ft_sensor_error()))
        return code, FT_SENSOR_ERROR_DESCRIPTIONS.get(code, "Unknown F/T sensor error")

    def _assert_healthy_for_active_ft(self) -> None:
        assert_controller_healthy(self.arm)
        code, message = self.read_error()
        if code != 0:
            raise SafetyGateError(f"F/T sensor has active error {code}: {message}; recover it manually")

    # -- configuration --
    def set_enable(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise ValueError(f"enabled must be a boolean, got {enabled!r}")
        self._ensure_sdk_write_gate()
        _sdk_code(f"set_ft_sensor_enable({enabled})", self.arm.set_ft_sensor_enable(enabled))

    def zero(self, *, settle_s: float = 0.2) -> None:
        """Zero the static bias; this overwrites the previous zero and payload compensation."""
        settle = _finite(settle_s, "settle_s")
        if settle < 0.0:
            raise ValueError("settle_s must be non-negative")
        self._ensure_sdk_write_gate()
        assert_controller_healthy(self.arm)
        _sdk_code("set_ft_sensor_zero", self.arm.set_ft_sensor_zero())
        time.sleep(settle)

    def identify_load_offset(self, *, confirm_real: bool = False) -> FTLoadOffset:
        """Run the controller's load identification; the wrist moves, so ``confirm_real`` is required."""
        if not confirm_real:
            raise SafetyGateError("identify_load_offset moves the arm; pass confirm_real=True (--confirm-real)")
        self._ensure_sdk_write_gate()
        self._assert_healthy_for_active_ft()
        prepare_arm_for_motion(self.arm)
        explicit_reject = False
        try:
            raw = self.arm.iden_ft_sensor_load_offset()
            code, _payload = _extract_sdk_code(raw)
            if code == 10:
                explicit_reject = True
                raise SafetyGateError(
                    "iden_ft_sensor_load_offset returned SDK code 10 (the controller marked the result invalid): "
                    "leave the wrist room to move (xArm 7, firmware v2.8.2: J6 +-90 deg, J7 0-180 deg at "
                    "J = [0, 0, 0, 90, 0, -, -] deg) and keep cables from pulling on the sensor"
                )
            if code != 0:
                if _is_explicit_reject_sdk_code(
                    code, allowed_reject_codes=_IDENTIFY_LOAD_EXPLICIT_REJECT_CODES
                ):
                    explicit_reject = True
                    raise SafetyGateError(f"iden_ft_sensor_load_offset failed with SDK code {code}")
                raise SafetyGateError(
                    f"iden_ft_sensor_load_offset outcome unknown (response={raw!r}, code={code!r})"
                )
            return FTLoadOffset.from_sdk_list(_sdk_code("iden_ft_sensor_load_offset", raw))
        except BaseException as exc:
            if not explicit_reject:
                _safe_stop(self.arm, primary_exc=exc)
            raise

    def set_load_offset(self, offset: FTLoadOffset, *, update_tcp_load: bool = False) -> None:
        """Write an identified load/zero offset. Keep ``update_tcp_load=False`` for the AI1500:
        SDK >= 1.18.20 then writes legacy-sensor defaults (0.270 kg, [-17, 9, 11.8] mm,
        +32 mm Z offset) into the TCP load."""
        self._ensure_sdk_write_gate()
        _sdk_code("set_ft_sensor_load_offset", self.arm.set_ft_sensor_load_offset(
            offset.to_sdk_list(), association_setting_tcp_load=bool(update_tcp_load)))

    def configure_admittance(self, params: FTAdmittanceParams, *,
                             reaction_threshold: Sequence[float] | None = None) -> None:
        threshold = validate_admittance_threshold(reaction_threshold) if reaction_threshold is not None else None
        self._ensure_sdk_write_gate()
        _sdk_code("set_ft_sensor_admittance_parameters", self.arm.set_ft_sensor_admittance_parameters(
            coord=params.coord, c_axis=list(params.c_axis), M=list(params.M), K=list(params.K), B=list(params.B)))
        if threshold is not None:
            _sdk_code("set_ft_admittance_ctrl_threshold", self.arm.set_ft_admittance_ctrl_threshold(list(threshold)))

    def configure_force_control(self, params: FTForceControlParams) -> None:
        self._ensure_sdk_write_gate()
        _sdk_code("set_ft_sensor_force_parameters", self.arm.set_ft_sensor_force_parameters(
            coord=params.coord, c_axis=list(params.c_axis), f_ref=list(params.f_ref), limits=list(params.limits),
            kp=list(params.kp), ki=list(params.ki), kd=list(params.kd), xe_limit=list(params.xe_limit)))

    def configure_collision_detection(self, *, enabled: bool | None = None, thresholds: Sequence[float] | None = None,
                                      rebound: bool | None = None, rebound_distance: Sequence[float] | None = None,
                                      is_radian: bool = True) -> None:
        """Validate every argument first, then write thresholds, rebound distance and switches."""
        checked_thresholds = validate_collision_thresholds(thresholds) if thresholds is not None else None
        checked_distance = (validate_collision_rebound_distance(rebound_distance, is_radian=is_radian)
                            if rebound_distance is not None else None)
        if any(v is not None for v in (checked_thresholds, checked_distance, rebound, enabled)):
            self._ensure_sdk_write_gate()
        if checked_thresholds is not None:
            _sdk_code("set_ft_collision_threshold", self.arm.set_ft_collision_threshold(list(checked_thresholds)))
        if checked_distance is not None:
            _sdk_code("set_ft_collision_reb_distance",
                      self.arm.set_ft_collision_reb_distance(list(checked_distance), is_radian=is_radian))
        if rebound is not None:
            _sdk_code("set_ft_collision_rebound", self.arm.set_ft_collision_rebound(bool(rebound)))
        if enabled is not None:
            _sdk_code("set_ft_collision_detection", self.arm.set_ft_collision_detection(bool(enabled)))

    # -- modes --
    def set_mode(self, mode: int, *, confirm_real: bool = False) -> None:
        """Switch the F/T mode; modes 1 and 2 let the arm move and need ``confirm_real``."""
        target = _choice(mode, FT_MODES, "mode")
        if target == FT_MODE_OFF:
            self._ensure_sdk_write_gate()
            _sdk_code(f"set_ft_sensor_mode({target})", self.arm.set_ft_sensor_mode(target))
            return
        if not confirm_real:
            raise SafetyGateError(f"F/T mode {target} lets the arm move; pass confirm_real=True (--confirm-real)")
        self._ensure_sdk_write_gate()
        self._assert_healthy_for_active_ft()
        prepare_arm_for_motion(self.arm)
        explicit_reject = False
        try:
            raw_mode = self.arm.set_ft_sensor_mode(target)
            mode_code, _ = _extract_sdk_code(raw_mode)
            if mode_code != 0:
                explicit_reject = _is_explicit_reject_sdk_code(
                    mode_code, allowed_reject_codes=_SET_MODE_EXPLICIT_REJECT_CODES
                )
                raise SafetyGateError(
                    f"set_ft_sensor_mode({target}) failed with SDK code {raw_mode!r}"
                )
            # Entering admittance/force mode leaves the controller in state 5 until set_state(0).
            _sdk_code("set_state(0)", self.arm.set_state(0))
            verify_ready_state(
                self.arm,
                label=f"set_ft_sensor_mode({target})/set_state(0)",
                allowed_states=REPORT_READY_STATES,
            )
        except BaseException as exc:
            if not explicit_reject:
                _safe_stop(self.arm, primary_exc=exc)
                try:
                    _sdk_code("set_ft_sensor_mode(0)", self.arm.set_ft_sensor_mode(FT_MODE_OFF), allow_warning=True)
                except Exception as revert_exc:
                    exc.add_note(f"cleanup revert set_ft_sensor_mode(0) failed: {revert_exc}")
            raise

    def stop_force_mode(self, *, disable_sensor: bool = False) -> None:
        """Return to mode 0 (and optionally disable the sensor); always attempts both calls."""
        self._ensure_sdk_write_gate()
        errors: list[Exception] = []
        try:
            mode_code = self.arm.set_ft_sensor_mode(FT_MODE_OFF)
            _sdk_code("set_ft_sensor_mode(0)", mode_code, allow_warning=True)
        except Exception as exc:
            errors.append(exc)
        if disable_sensor:
            try:
                disable_code = self.arm.set_ft_sensor_enable(False)
                _sdk_code("set_ft_sensor_enable(False)", disable_code, allow_warning=True)
            except Exception as exc:
                errors.append(exc)
        if errors:
            primary = errors[0]
            for extra in errors[1:]:
                primary.add_note(f"secondary cleanup failure: {extra}")
            raise primary

    @contextmanager
    def _session(self, configure, mode: int, *, confirm_real: bool, zero_on_enter: bool,
                 disable_on_exit: bool) -> Iterator[XArmFTSensor]:
        if not confirm_real:
            raise SafetyGateError("F/T control sessions let the arm move; pass confirm_real=True (--confirm-real)")
        self._ensure_sdk_write_gate()
        self._assert_healthy_for_active_ft()
        self.set_enable(True)
        time.sleep(0.2)
        primary_exc: BaseException | None = None
        try:
            if zero_on_enter:
                self.zero()
            configure()
            self.set_mode(mode, confirm_real=True)
            yield self
        except BaseException as exc:
            primary_exc = exc
            raise
        finally:
            if primary_exc is not None:
                _safe_stop(self.arm, primary_exc=primary_exc)
            try:
                self.stop_force_mode(disable_sensor=disable_on_exit)
            except BaseException as cleanup_exc:
                if primary_exc is not None:
                    primary_exc.add_note(f"cleanup stop_force_mode failed: {cleanup_exc}")
                else:
                    _safe_stop(self.arm, primary_exc=cleanup_exc)
                    raise

    def admittance_session(self, params: FTAdmittanceParams, *, confirm_real: bool = False,
                           reaction_threshold: Sequence[float] | None = None, zero_on_enter: bool = False,
                           disable_on_exit: bool = False):
        """Context manager: admittance control (mode 1) that always ends in mode 0."""
        return self._session(lambda: self.configure_admittance(params, reaction_threshold=reaction_threshold),
                             FT_MODE_ADMITTANCE, confirm_real=confirm_real, zero_on_enter=zero_on_enter,
                             disable_on_exit=disable_on_exit)

    def force_control_session(self, params: FTForceControlParams, *, confirm_real: bool = False,
                              zero_on_enter: bool = False, disable_on_exit: bool = False):
        """Context manager: force control (mode 2) that always ends in mode 0."""
        return self._session(lambda: self.configure_force_control(params), FT_MODE_FORCE, confirm_real=confirm_real,
                             zero_on_enter=zero_on_enter, disable_on_exit=disable_on_exit)


# ---------------------------------------------------------------- CLI

DEFAULT_ADMITTANCE = FTAdmittanceParams(
    coord=FT_COORD_TOOL, c_axis=(1, 1, 1, 0, 0, 0), M=(0.1, 0.1, 0.1, 0.002, 0.002, 0.002),
    K=(300.0, 300.0, 300.0, 4.0, 4.0, 4.0), B=(0.0,) * 6)
_MOTION_COMMANDS = ("identify-load", "admittance-test", "force-test")


def _force_params(fz_n: float) -> FTForceControlParams:
    return FTForceControlParams(
        coord=FT_COORD_TOOL, c_axis=(0, 0, 1, 0, 0, 0), f_ref=(0.0, 0.0, fz_n, 0.0, 0.0, 0.0), limits=(0.0,) * 6,
        kp=(0.001,) * 6, ki=(0.0,) * 6, kd=(0.0,) * 6, xe_limit=(10.0, 10.0, 10.0, 0.2, 0.2, 0.2))


def _connect(ip: str) -> Any:
    return connect_xarm_sdk(
        ip,
        is_radian=True,
        retry_connect=False,
        pre_check_sleep_s=0.5,
        sleep_fn=time.sleep,
        import_error_cls=SafetyGateError,
        connect_error_cls=SafetyGateError,
        import_error_msg=f"xarm-python-sdk>={MIN_XARM_SDK_VERSION_STR} ('xarm') is required to connect to a real robot",
        connect_error_msg=f"cannot connect to xArm controller at {ip}",
    )


def _stream(sensor: XArmFTSensor, duration_s: float, rate_hz: float) -> list[dict[str, Any]]:
    start = time.monotonic()
    deadline = start + duration_s
    samples = [sensor.read_wrench()]
    if duration_s <= 0.0:
        return samples
    period = 1.0 / rate_hz
    next_tick = start + period
    while True:
        now = time.monotonic()
        if now >= deadline:
            break
        sleep_s = min(max(0.0, next_tick - now), deadline - now)
        if sleep_s > 0.0:
            time.sleep(sleep_s)
        now_after = time.monotonic()
        if now_after >= deadline:
            break
        samples.append(sensor.read_wrench())
        next_tick = max(next_tick + period, time.monotonic())
    return samples


def _run(args: argparse.Namespace, arm: Any) -> dict[str, Any]:
    sensor = XArmFTSensor(arm, robot=args.robot)
    out: dict[str, Any] = {"command": args.command, "robot": args.robot}
    if args.command == "status":
        out.update(status=sensor.read_status(), samples=_stream(sensor, args.duration, args.rate_hz))
    elif args.command == "enable":
        sensor.set_enable(True)
        time.sleep(0.2)
        out.update(status=sensor.read_status(), reading=sensor.read_wrench())
    elif args.command == "disable":
        sensor.stop_force_mode(disable_sensor=True)
        time.sleep(0.1)
        out.update(status=sensor.read_status())
    elif args.command == "zero":
        sensor.set_enable(True)
        time.sleep(0.2)
        before = sensor.read_wrench()
        sensor.zero()
        out.update(before=before, after=sensor.read_wrench())
    elif args.command == "identify-load":
        sensor.set_enable(True)
        time.sleep(0.2)
        offset = sensor.identify_load_offset(confirm_real=args.confirm_real)
        out["load_offset"] = asdict(offset)
        if args.apply:
            sensor.set_load_offset(offset, update_tcp_load=args.update_tcp_load)
            out["applied"] = True
        if args.output:
            Path(args.output).write_text(json.dumps(out["load_offset"], indent=2) + "\n", encoding="utf-8")
    elif args.command == "admittance-test":
        with sensor.admittance_session(DEFAULT_ADMITTANCE, confirm_real=args.confirm_real, zero_on_enter=args.zero,
                                       disable_on_exit=args.disable_on_exit):
            out["samples"] = _stream(sensor, args.duration, args.rate_hz)
    elif args.command == "force-test":
        with sensor.force_control_session(_force_params(args.fz), confirm_real=args.confirm_real,
                                          zero_on_enter=args.zero, disable_on_exit=args.disable_on_exit):
            out["samples"] = _stream(sensor, args.duration, args.rate_hz)
    return out


def main(argv: Sequence[str] | None = None, *, connect=_connect) -> int:
    """``ufactory-mujoco ft-sensor``: status and control of a real AI1500 (exit 0 ok, 1 failed, 2 bad usage)."""
    parser = argparse.ArgumentParser(prog="ufactory-mujoco ft-sensor", description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("status", "enable", "disable", "zero", *_MOTION_COMMANDS))
    parser.add_argument("--robot", required=True, choices=FT_SENSOR_ARMS)
    parser.add_argument("--ip", default=None, help="controller IPv4 address (or XARM_IP)")
    parser.add_argument("--confirm-real", action="store_true",
                        help="authorize arm motion (required by identify-load, admittance-test, force-test)")
    parser.add_argument("--duration", type=float, default=None,
                        help="sampling time in s (status: 0 = one reading; admittance-test 5; force-test 2)")
    parser.add_argument("--rate-hz", type=float, default=20.0, help="sampling rate (default 20 Hz)")
    parser.add_argument("--zero", action="store_true", help="zero the sensor before an admittance/force test")
    parser.add_argument("--disable-on-exit", action="store_true", help="disable the sensor after a test")
    parser.add_argument("--fz", type=float, default=-2.0,
                        help="force-test reference Fz in N along tool Z, the force the arm applies (default -2: "
                             "the tool backs off toward the flange in free air; a positive value presses "
                             "against a surface ahead of the tool)")
    parser.add_argument("--apply", action="store_true", help="identify-load: write the result to the controller")
    parser.add_argument("--update-tcp-load", action="store_true",
                        help="identify-load --apply: also let the SDK set the TCP load (not recommended for AI1500)")
    parser.add_argument("--output", default=None, help="identify-load: write the result as JSON")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.duration is None:
        args.duration = {"admittance-test": 5.0, "force-test": 2.0}.get(args.command, 0.0)
    try:
        if args.command in _MOTION_COMMANDS and not args.confirm_real:
            raise SafetyGateError(f"{args.command} moves the arm; pass --confirm-real")
        if not (math.isfinite(args.duration) and args.duration >= 0.0
                and math.isfinite(args.rate_hz) and args.rate_hz > 0.0):
            raise ValueError("--duration must be >= 0 and --rate-hz > 0")
        if args.command == "force-test":
            _force_params(args.fz)
        ip = resolve_xarm_ip(args.ip)
        if not ip:
            raise ValueError("--ip or XARM_IP is required")
    except (SafetyGateError, ValueError) as exc:
        print(f"[Refused] {exc}", file=sys.stderr)
        return 2
    try:
        arm = connect(ip)
    except Exception as exc:
        print(f"[Failed] {exc}", file=sys.stderr)
        return 1
    motion_cmd = False
    try:
        verify_controller_robot(arm, args.robot, strict=True)
        motion_cmd = args.command in _MOTION_COMMANDS
        result = _run(args, arm)
    except BaseException as exc:
        if motion_cmd:
            _safe_stop(arm, primary_exc=exc)
        if isinstance(exc, Exception):
            print(f"[Failed] {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        raise
    finally:
        disconnect_xarm_sdk(arm)
    print(json.dumps(result, indent=2) if args.json else json.dumps(result))
    return 0
