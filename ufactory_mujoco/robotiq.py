"""Robotiq 2F-85 and 2F-140 linkage geometry, units, force curve, and PI+PD servo controller.

Pure Python/NumPy port of ``ufactory_genesis`` Robotiq modules (``robotiq.py``,
``robotiq_model.py``, and ``robotiq_controller.py``), with zero PyTorch or URDF dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, ClassVar

import numpy as np

from ._gripper_math import (
    ControlOutput as ControlOutput,
)
from ._gripper_math import (
    FourBarLinkageGeometry,
    _FourBarServoController,
    four_bar_drive_for_gap_m_vec,
    four_bar_pad_gap_m_vec,
)
from .g2 import checked

ROBOTIQ_2F_85_PREFIX = "robotiq_2f_85"
ROBOTIQ_2F_140_PREFIX = "robotiq_2f_140"
ROBOTIQ_ADAPTERS = frozenset((ROBOTIQ_2F_85_PREFIX, ROBOTIQ_2F_140_PREFIX))

ROBOTIQ_JOINT_SUFFIXES = (
    "drive_joint",
    "left_finger_joint",
    "left_inner_knuckle_joint",
    "right_outer_knuckle_joint",
    "right_finger_joint",
    "right_inner_knuckle_joint",
)


def robotiq_joint_names(prefix: str) -> tuple[str, ...]:
    """Return the 6 active + mimic joint names for a prefixed Robotiq gripper."""
    return tuple(f"{prefix}_{suffix}" for suffix in ROBOTIQ_JOINT_SUFFIXES)


ROBOTIQ_2F_85_JOINT_NAMES = robotiq_joint_names(ROBOTIQ_2F_85_PREFIX)
ROBOTIQ_2F_140_JOINT_NAMES = robotiq_joint_names(ROBOTIQ_2F_140_PREFIX)

ROBOTIQ_2F_85_CLOSED_GAP_MM = 0.0
ROBOTIQ_2F_85_OPEN_GAP_MM = 85.0
ROBOTIQ_2F_85_OPEN_GAP_M = ROBOTIQ_2F_85_OPEN_GAP_MM / 1000.0
ROBOTIQ_2F_85_SIM_OPEN_DRIVE = 0.0
ROBOTIQ_2F_85_SIM_CLOSE_DRIVE = 0.8014334346423151

ROBOTIQ_2F_140_CLOSED_GAP_MM = 0.0
ROBOTIQ_2F_140_OPEN_GAP_MM = 140.0
ROBOTIQ_2F_140_OPEN_GAP_M = ROBOTIQ_2F_140_OPEN_GAP_MM / 1000.0
ROBOTIQ_2F_140_SIM_OPEN_DRIVE = 0.0038593285902723817
ROBOTIQ_2F_140_SIM_CLOSE_DRIVE = 0.7665940156296729

ROBOTIQ_KP = 120.0
ROBOTIQ_KV = 10.0
ROBOTIQ_KI = 160.0
ROBOTIQ_ARMATURE = 0.02
ROBOTIQ_DAMPING = 0.1


@dataclass(frozen=True)
class RobotiqLinkageGeometry(FourBarLinkageGeometry):
    """Four-bar parallel-pad linkage dimensions from the Robotiq URDF and pad mesh."""

    _range_tol_m: ClassVar[float] = 1e-6


ROBOTIQ_2F_85_LINKAGE = RobotiqLinkageGeometry(
    base_joint_y_m=0.03060114,
    finger_joint_y_m=0.0371575,
    finger_joint_z_m=0.04342168,
    pad_inner_y_m=-0.02525864541530609,
    pad_center_z_m=0.032010000000000004,
    drive_lower_rad=ROBOTIQ_2F_85_SIM_OPEN_DRIVE,
    drive_upper_rad=ROBOTIQ_2F_85_SIM_CLOSE_DRIVE,
)

ROBOTIQ_2F_140_LINKAGE = RobotiqLinkageGeometry(
    base_joint_y_m=0.030601,
    finger_joint_y_m=0.066855,
    finger_joint_z_m=0.074366,
    pad_inner_y_m=-0.02716850000000001,
    pad_center_z_m=0.04772499999999999,
    drive_lower_rad=ROBOTIQ_2F_140_SIM_OPEN_DRIVE,
    drive_upper_rad=ROBOTIQ_2F_140_SIM_CLOSE_DRIVE,
)


@dataclass(frozen=True)
class RobotiqSpec:
    """Variant specification and conversions for one Robotiq 2F adaptive gripper."""

    adapter: str
    display_name: str
    prefix: str
    closed_gap_mm: float
    open_gap_mm: float
    speed_min_mm_s: float
    speed_max_mm_s: float
    force_min_n: float
    force_max_n: float
    linkage: RobotiqLinkageGeometry

    @property
    def closed_gap_m(self) -> float:
        return self.closed_gap_mm / 1000.0

    @property
    def open_gap_m(self) -> float:
        return self.open_gap_mm / 1000.0

    @property
    def joint_names(self) -> tuple[str, ...]:
        return robotiq_joint_names(self.prefix)

    @property
    def drive_joint_name(self) -> str:
        return f"{self.prefix}_drive_joint"

    def clamp_gap_m(self, gap_m: float) -> float:
        value = checked(gap_m, -math.inf, math.inf, "gap_m")
        return max(self.closed_gap_m, min(self.open_gap_m, value))

    def gap_m_to_sim_drive(self, gap_m: float) -> float:
        return self.linkage.drive_for_gap_m(self.clamp_gap_m(gap_m))

    def sim_drive_to_gap_m(self, drive: float) -> float:
        value = checked(drive, -math.inf, math.inf, "drive")
        clipped = max(self.linkage.drive_lower_rad, min(self.linkage.drive_upper_rad, value))
        return self.clamp_gap_m(self.linkage.pad_gap_m(clipped))

    def gap_m_to_register(self, gap_m: float) -> int:
        """Map pad gap in metres to xArm SDK Robotiq register ``[0=open .. 255=closed]``."""
        clamped = self.clamp_gap_m(gap_m)
        ratio_closed = 1.0 - (clamped - self.closed_gap_m) / (self.open_gap_m - self.closed_gap_m)
        return int(max(0, min(255, round(ratio_closed * 255.0))))

    def register_to_gap_m(self, register: int) -> float:
        """Map xArm SDK Robotiq register ``[0=open .. 255=closed]`` to pad gap in metres."""
        numeric = checked(register, -math.inf, math.inf, "register")
        clamped = max(0, min(255, int(numeric)))
        ratio_open = 1.0 - float(clamped) / 255.0
        return self.closed_gap_m + ratio_open * (self.open_gap_m - self.closed_gap_m)

    def speed_percent_to_mm_s(self, speed_percent: float) -> float:
        return _linear_speed_mm_s(
            self.speed_min_mm_s,
            self.speed_max_mm_s,
            checked(speed_percent, -math.inf, math.inf, "speed_percent"),
        )

    def force_percent_to_n(self, force_percent: float) -> float:
        return _linear_force_n(
            self.force_min_n,
            self.force_max_n,
            checked(force_percent, -math.inf, math.inf, "force_percent"),
        )


ROBOTIQ_2F_85_SPEC = RobotiqSpec(
    adapter="robotiq_2f_85",
    display_name="Robotiq 2F-85",
    prefix=ROBOTIQ_2F_85_PREFIX,
    closed_gap_mm=ROBOTIQ_2F_85_CLOSED_GAP_MM,
    open_gap_mm=ROBOTIQ_2F_85_OPEN_GAP_MM,
    speed_min_mm_s=20.0,
    speed_max_mm_s=150.0,
    force_min_n=20.0,
    force_max_n=235.0,
    linkage=ROBOTIQ_2F_85_LINKAGE,
)

ROBOTIQ_2F_140_SPEC = RobotiqSpec(
    adapter="robotiq_2f_140",
    display_name="Robotiq 2F-140",
    prefix=ROBOTIQ_2F_140_PREFIX,
    closed_gap_mm=ROBOTIQ_2F_140_CLOSED_GAP_MM,
    open_gap_mm=ROBOTIQ_2F_140_OPEN_GAP_MM,
    speed_min_mm_s=30.0,
    speed_max_mm_s=250.0,
    force_min_n=10.0,
    force_max_n=125.0,
    linkage=ROBOTIQ_2F_140_LINKAGE,
)

ROBOTIQ_SPECS: dict[str, RobotiqSpec] = {
    "robotiq_2f_85": ROBOTIQ_2F_85_SPEC,
    "robotiq_2f_140": ROBOTIQ_2F_140_SPEC,
}


def get_robotiq_spec(variant: str) -> RobotiqSpec:
    """Return the Robotiq variant spec for ``robotiq_2f_85`` or ``robotiq_2f_140``."""
    try:
        return ROBOTIQ_SPECS[str(variant)]
    except KeyError as exc:
        raise ValueError(f"unknown Robotiq variant: {variant}") from exc


def _linear_force_n(force_min_n: float, force_max_n: float, force_percent: float) -> float:
    pct = max(1.0, min(100.0, force_percent))
    return force_min_n + ((pct - 1.0) / 99.0) * (force_max_n - force_min_n)


def _linear_speed_mm_s(speed_min_mm_s: float, speed_max_mm_s: float, speed_percent: float) -> float:
    pct = max(0.0, min(100.0, speed_percent))
    return 0.0 if pct <= 0.0 else speed_min_mm_s + (pct / 100.0) * (speed_max_mm_s - speed_min_mm_s)


def robotiq_percent_to_register(percent: float) -> int:
    """Convert a percentage ``[0..100]`` to a Robotiq 8-bit register value ``[0..255]``."""
    value = checked(percent, -math.inf, math.inf, "percent")
    return int(max(0, min(255, round(max(0.0, min(100.0, value)) * 255.0 / 100.0))))


def robotiq_gap_m_to_sim_drive(variant: str, gap_m: float) -> float:
    return get_robotiq_spec(variant).gap_m_to_sim_drive(gap_m)


def robotiq_sim_drive_to_gap_m(variant: str, drive: float) -> float:
    return get_robotiq_spec(variant).sim_drive_to_gap_m(drive)


def robotiq_gap_m_to_register(variant: str, gap_m: float) -> int:
    return get_robotiq_spec(variant).gap_m_to_register(gap_m)


def robotiq_register_to_gap_m(variant: str, register: int) -> float:
    return get_robotiq_spec(variant).register_to_gap_m(register)


def robotiq_speed_mm_s(spec: RobotiqSpec, speed_percent: float) -> float:
    """Map speed percentage ``[0..100]`` to Robotiq jaw speed (mm/s)."""
    speed = checked(speed_percent, 0.0, 100.0, "speed_percent")
    return spec.speed_percent_to_mm_s(speed) if speed > 0.0 else 0.0


# ----------------------------------------------------------------------
# Force curve and calibrated model
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class RobotiqForceLookup:
    force_n: float
    requested_speed_mm_s: float
    force_percent: float
    outside_calibration: bool = False


class RobotiqForceCurve:
    """Linear datasheet steady-force curve across ``force_percent`` [1..100]."""

    def __init__(self, force_min_n: float, force_max_n: float) -> None:
        self.force_min_n = checked(force_min_n, 1e-6, 1e4, "force_min_n")
        self.force_max_n = checked(force_max_n, self.force_min_n, 1e4, "force_max_n")

    @property
    def maximum_force_n(self) -> float:
        return self.force_max_n

    def lookup(self, speed_mm_s: float, force_percent: float) -> RobotiqForceLookup:
        requested_speed = checked(speed_mm_s, 0.0, 1e4, "speed_mm_s")
        pct = checked(force_percent, 0.0, 100.0, "force_percent")
        return RobotiqForceLookup(
            force_n=_linear_force_n(self.force_min_n, self.force_max_n, pct),
            requested_speed_mm_s=requested_speed,
            force_percent=pct,
            outside_calibration=False,
        )


@dataclass(frozen=True)
class RobotiqModel:
    """Calibrated Robotiq 2F linkage and force curve, referred to the drive joint."""

    spec: RobotiqSpec
    linkage: RobotiqLinkageGeometry
    curve: RobotiqForceCurve
    reference_gap_mm: float

    @classmethod
    @lru_cache(maxsize=2)
    def load(cls, variant: str = "robotiq_2f_85") -> RobotiqModel:
        spec = get_robotiq_spec(variant)
        return cls(
            spec=spec,
            linkage=spec.linkage,
            curve=RobotiqForceCurve(spec.force_min_n, spec.force_max_n),
            reference_gap_mm=spec.open_gap_mm * 0.5,
        )

    @property
    def reference_jacobian_m_rad(self) -> float:
        q = self.linkage.drive_for_gap_m(self.reference_gap_mm / 1000.0)
        return self.linkage.gap_jacobian_m_per_rad(q)

    def torque_limit_nm(self, lookup: RobotiqForceLookup) -> float:
        return lookup.force_n * self.reference_jacobian_m_rad

    def static_force_n(self, lookup: RobotiqForceLookup, gap_mm: float) -> float:
        q = self.linkage.drive_for_gap_m(checked(gap_mm, 0.0, self.spec.open_gap_mm, "gap_mm") / 1000.0)
        return self.torque_limit_nm(lookup) / self.linkage.gap_jacobian_m_per_rad(q)

    def torque_utilization(self, drive_torque_nm: float) -> float:
        """Return normalized torque utilization ratio relative to peak model capacity."""
        torque = checked(drive_torque_nm, -math.inf, math.inf, "drive_torque_nm")
        peak_nm = self.curve.maximum_force_n * self.reference_jacobian_m_rad
        if peak_nm <= 0.0 or not math.isfinite(peak_nm):
            return torque
        return torque / peak_nm


# ----------------------------------------------------------------------
# Vectorized NumPy controller
# ----------------------------------------------------------------------

def robotiq_drive_for_gap_m(
    gap_m: np.ndarray,
    geometry: RobotiqLinkageGeometry,
    max_gap_m: float,
) -> np.ndarray:
    """Vectorized inverse linkage: pad gap (m) -> drive joint angle (rad)."""
    return four_bar_drive_for_gap_m_vec(gap_m, geometry, max_gap_m)


def robotiq_pad_gap_m(drive_rad: np.ndarray, geometry: RobotiqLinkageGeometry) -> np.ndarray:
    """Vectorized forward linkage: drive joint angle (rad) -> pad gap (m)."""
    return four_bar_pad_gap_m_vec(drive_rad, geometry)


class RobotiqController(_FourBarServoController):
    """Calibrated Robotiq 2F-85 / 2F-140 servo; every state and output is ``(num_envs,)``."""

    _force_percent_min = 0.0

    def __init__(
        self,
        model: RobotiqModel | str | None = None,
        *,
        num_envs: int = 1,
        dtype: Any = np.float64,
        initial_position_mm: float | None = None,
        kp: float = ROBOTIQ_KP,
        kv: float = ROBOTIQ_KV,
        ki: float = ROBOTIQ_KI,
    ) -> None:
        if model is None:
            resolved = RobotiqModel.load("robotiq_2f_85")
        elif isinstance(model, str):
            resolved = RobotiqModel.load(model)
        else:
            resolved = model
        self.model = resolved
        open_gap_mm = float(resolved.spec.open_gap_mm)
        self._init_servo_state(
            linkage=resolved.linkage,
            reference_jacobian_m_rad=resolved.reference_jacobian_m_rad,
            open_gap_mm=open_gap_mm,
            open_gap_m=float(resolved.spec.open_gap_m),
            num_envs=num_envs,
            dtype=dtype,
            initial_position_mm=open_gap_mm if initial_position_mm is None else initial_position_mm,
            kp=kp,
            kv=kv,
            ki=ki,
        )
        self._speed_min_mm_s = float(resolved.spec.speed_min_mm_s)
        self._speed_max_mm_s = float(resolved.spec.speed_max_mm_s)
        self._force_min_n = float(resolved.spec.force_min_n)
        self._force_max_n = float(resolved.spec.force_max_n)

    def speed_mm_s(self, percent: np.ndarray) -> np.ndarray:
        """Map speed percent ``[0..100]`` to jaw speed (mm/s)."""
        lo = self.dtype.type(self._speed_min_mm_s)
        hi = self.dtype.type(self._speed_max_mm_s)
        scaled = lo + (percent / self.dtype.type(100.0)) * (hi - lo)
        return np.where(percent > 0.0, scaled, 0.0).astype(self.dtype, copy=False)

    def _speed_mm_s_scalar(self, sp: float) -> float:
        return _linear_speed_mm_s(self._speed_min_mm_s, self._speed_max_mm_s, sp)

    def force_n(self) -> np.ndarray:
        lo = self.dtype.type(self._force_min_n)
        hi = self.dtype.type(self._force_max_n)
        eff = np.maximum(self.force_percent, self.dtype.type(1.0))
        scaled = lo + ((eff - self.dtype.type(1.0)) / self.dtype.type(99.0)) * (hi - lo)
        return scaled.astype(self.dtype, copy=False)

    def _scalar_torque_limit_nm(self) -> float:
        return (
            _linear_force_n(self._force_min_n, self._force_max_n, float(self.force_percent[0]))
            * self._ref_jacobian_m_rad
        )

    def force_lookup(self, env: int = 0) -> RobotiqForceLookup:
        """Calibration lookup of one environment, for telemetry."""
        speed = float(self.speed_mm_s(self.last_nonzero_speed_percent)[env])
        return self.model.curve.lookup(speed, float(self.force_percent[env]))
