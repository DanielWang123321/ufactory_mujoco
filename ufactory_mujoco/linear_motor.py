"""AL0700 700 mm Direct-Drive Linear Motor control, drag-chain deformation, and viewer support."""

from __future__ import annotations

import copy
import math
import re
import time
import weakref
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from . import viewer as viewer_mod
from ._sim_step import ft_sensor_needs_reset, step_with_arm_feedforward
from .collision_monitor import (
    ArmCollisionMonitor,
    ArmCollisionMonitorConfig,
    resolve_collision_monitor_config,
)
from .compose import compose_spec, initial_keyframe, load_model
from .ft_sensor import AI1500Reader, SensorReading, has_ft_sensor
from .grippers import GRIPPER_ACTUATOR_NAMES, GripperSpec, identify_gripper
from .joint_dynamics import DEFAULT_JOINT_DYNAMICS, JointDynamicsSelection
from .torque_monitor import (
    ArmTorqueMonitor,
    OverloadMode,
    TorqueOverloadError,
    TorqueOverloadSummary,
    TorqueOverloadWarning,
)

AL0700_STROKE_MM = 700.0
AL0700_SLIDE_JOINT = "al0700_slide"
AL0700_ACTUATOR = "al0700_position"
AL0700_DRAG_CHAIN_MESH = "al0700_part_35"

AL0700_ROTATION = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
AL0700_ORIGIN = np.array([0.3435, -0.03824, 0.042], dtype=float)

# CAD-frame drag chain landmarks from ufactory_robot_viewer/src/rail-drag-chain.ts (metres).
_BEND_END_Z = 0.12437742
_STRAIGHT_END_Z = 0.290
_BEND_CENTER_Y = 0.0104962
_ZERO_EXTENSION = 0.220
_ARM_JOINT_RE = re.compile(r"joint\d+")


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    return numeric


@dataclass(frozen=True)
class RailConfig:
    """Validated simulation, trajectory, and servo tolerances for AL0700."""

    total_mass_kg: float = 20.0
    carriage_mass_kg: float | None = None
    kp_n_per_m: float = 20000.0
    dampratio: float = 1.0
    max_force_n: float = 160.0
    max_speed_mm_s: float = 1000.0
    default_speed_mm_s: float = 100.0
    acceleration_mm_s2: float = 200.0
    position_tolerance_mm: float = 0.1
    velocity_tolerance_mm_s: float = 0.5
    settle_timeout_s: float = 3.0
    timestep_s: float = 0.001
    limit_timeconstant_s: float = 0.002
    force_saturation_limit_s: float = 0.05
    tracking_error_limit_mm: float = 30.0

    def __post_init__(self) -> None:
        fields = (
            ("total_mass_kg", self.total_mass_kg),
            ("kp_n_per_m", self.kp_n_per_m),
            ("dampratio", self.dampratio),
            ("max_force_n", self.max_force_n),
            ("max_speed_mm_s", self.max_speed_mm_s),
            ("default_speed_mm_s", self.default_speed_mm_s),
            ("acceleration_mm_s2", self.acceleration_mm_s2),
            ("position_tolerance_mm", self.position_tolerance_mm),
            ("velocity_tolerance_mm_s", self.velocity_tolerance_mm_s),
            ("settle_timeout_s", self.settle_timeout_s),
            ("timestep_s", self.timestep_s),
            ("limit_timeconstant_s", self.limit_timeconstant_s),
            ("force_saturation_limit_s", self.force_saturation_limit_s),
            ("tracking_error_limit_mm", self.tracking_error_limit_mm),
        )
        for name, raw in fields:
            val = _finite(raw, name)
            if val <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.carriage_mass_kg is not None:
            carriage = _finite(self.carriage_mass_kg, "carriage_mass_kg")
            if carriage <= 0.0 or carriage >= self.total_mass_kg:
                raise ValueError("carriage_mass_kg must be in (0, total_mass_kg)")
        if self.default_speed_mm_s > self.max_speed_mm_s:
            raise ValueError("default_speed_mm_s exceeds max_speed_mm_s")
        if self.limit_timeconstant_s < 2.0 * self.timestep_s:
            raise ValueError("limit_timeconstant_s must be at least twice timestep_s")


def _apply_rail_config_to_model(model: mujoco.MjModel, config: RailConfig) -> None:
    """Inject physical ``RailConfig`` fields onto ``model`` before constructing ``MjData``."""
    fixed_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "al0700_fixed")
    carriage_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "al0700_carriage")
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, AL0700_SLIDE_JOINT)
    actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, AL0700_ACTUATOR)
    if fixed_id < 0 or carriage_id < 0 or joint_id < 0 or actuator_id < 0:
        raise ValueError("Model is missing AL0700 fixed/carriage bodies or slide actuator")

    model.opt.timestep = config.timestep_s
    model.jnt_solref[joint_id, 0] = config.limit_timeconstant_s

    orig_fixed = float(model.body_mass[fixed_id])
    orig_carriage = float(model.body_mass[carriage_id])
    orig_total = orig_fixed + orig_carriage
    if orig_fixed <= 0.0 or orig_carriage <= 0.0 or orig_total <= 0.0:
        raise ValueError("Invalid AL0700 body mass in compiled model")

    if config.carriage_mass_kg is not None:
        target_carriage = config.carriage_mass_kg
        target_fixed = config.total_mass_kg - target_carriage
    else:
        scale = config.total_mass_kg / orig_total
        target_fixed = orig_fixed * scale
        target_carriage = orig_carriage * scale

    model.body_mass[fixed_id] = target_fixed
    model.body_inertia[fixed_id] *= target_fixed / orig_fixed
    model.body_mass[carriage_id] = target_carriage
    model.body_inertia[carriage_id] *= target_carriage / orig_carriage

    # Refresh dof_invweight0 with a scratch MjData so dampratio maps cleanly after mass changes.
    mujoco.mj_setConst(model, mujoco.MjData(model))

    dof = int(model.jnt_dofadr[joint_id])
    gear = float(model.actuator_gear[actuator_id, 0]) or 1.0
    inv_w = float(model.dof_invweight0[dof])
    if inv_w <= 0.0:
        raise ValueError(f"Invalid dof_invweight0 for {AL0700_SLIDE_JOINT}: {inv_w}")
    kp = config.kp_n_per_m
    eff_mass = 1.0 / (inv_w * gear * gear)
    kv = config.dampratio * 2.0 * math.sqrt(kp * eff_mass)
    model.actuator_gainprm[actuator_id, 0] = kp
    model.actuator_biasprm[actuator_id, 1] = -kp
    model.actuator_biasprm[actuator_id, 2] = -kv


def to_world(vertices: np.ndarray) -> np.ndarray:
    """Transform AL0700 CAD coordinates into MuJoCo world coordinates (metres)."""
    return np.asarray(vertices, dtype=float) @ AL0700_ROTATION.T + AL0700_ORIGIN


def deform_drag_chain(vertices: np.ndarray, travel_m: float) -> np.ndarray:
    """Compute drag-chain CAD vertex positions for a given rail travel (metres)."""
    travel = float(travel_m)
    output = np.array(vertices, dtype=float, copy=True)
    weight = np.clip((output[:, 2] - _BEND_END_Z) / (_STRAIGHT_END_Z - _BEND_END_Z), 0.0, 1.0)
    end_offset = np.where(output[:, 1] > _BEND_CENTER_Y, -travel, 0.0)
    output[:, 2] += (1.0 - weight) * (-_ZERO_EXTENSION - travel / 2.0) + weight * end_offset
    return output


def has_linear_motor(model: mujoco.MjModel) -> bool:
    """Return True if ``model`` contains the AL0700 slide joint and position actuator."""
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, AL0700_SLIDE_JOINT)
    actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, AL0700_ACTUATOR)
    if joint_id < 0 or actuator_id < 0:
        return False
    return (
        int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_SLIDE)
        and int(model.actuator_trntype[actuator_id]) == int(mujoco.mjtTrn.mjTRN_JOINT)
        and int(model.actuator_trnid[actuator_id, 0]) == joint_id
    )


class RailController:
    """Write only the named AL0700 rail actuator; the caller owns physics stepping."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        config: RailConfig | None = None,
        *,
        guard: Callable[[str], None] | None = None,
    ):
        self.model = model
        self.data = data
        self.config = RailConfig() if config is None else config
        self._guard = guard
        self.joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, AL0700_SLIDE_JOINT)
        self.actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, AL0700_ACTUATOR)
        if not has_linear_motor(model):
            raise ValueError("Model has no valid AL0700 slide/position actuator mapping")
        self.qpos_address = int(model.jnt_qposadr[self.joint_id])
        self.dof_address = int(model.jnt_dofadr[self.joint_id])
        self.reset()

    def hold_current(self) -> float:
        """Cancel any active trajectory and command the rail to hold its current finite position."""
        pos_m = float(self.data.qpos[self.qpos_address])
        if not math.isfinite(pos_m):
            return float(self.target_mm)
        hold_mm = float(np.clip(pos_m * 1000.0, 0.0, AL0700_STROKE_MM))
        hold_m = hold_mm / 1000.0
        self._start_m = hold_m
        self.target_mm = hold_mm
        self._start_time = float(self.data.time)
        self.duration_s = 0.0
        self.data.ctrl[self.actuator_id] = hold_m
        return hold_mm

    def reset(self) -> None:
        """Reset trajectory state to hold the current rail position."""
        self.target_mm = self.get_position_mm()
        self._start_m = self.target_mm / 1000.0
        self._start_time = float(self.data.time)
        self.duration_s = 0.0

    def get_position_mm(self) -> float:
        """Current carriage travel in millimetres."""
        return float(self.data.qpos[self.qpos_address] * 1000.0)

    def get_velocity_mm_s(self) -> float:
        """Current carriage velocity in millimetres/second."""
        return float(self.data.qvel[self.dof_address] * 1000.0)

    def set_target_mm(self, position_mm: float, speed_mm_s: float | None = None) -> None:
        """Start a rest-to-rest quintic command; ``speed_mm_s`` is its peak, not average."""
        if self._guard is not None:
            self._guard("rail.set_target_mm")
        target = _finite(position_mm, "position_mm")
        speed = _finite(
            self.config.default_speed_mm_s if speed_mm_s is None else speed_mm_s,
            "speed_mm_s",
        )
        if not 0.0 <= target <= AL0700_STROKE_MM:
            raise ValueError(f"position_mm must be within 0..{AL0700_STROKE_MM:g}")
        if not 0.0 < speed <= self.config.max_speed_mm_s:
            raise ValueError(f"speed_mm_s must be within (0, {self.config.max_speed_mm_s:g}]")
        current_mm = self.get_position_mm()
        self._start_m = current_mm / 1000.0
        self.target_mm = target
        self._start_time = float(self.data.time)
        distance_mm = abs(target - current_mm)
        # Quintic maxima: max(f') = 15/8, max(abs(f'')) = 10/sqrt(3).
        self.duration_s = max(
            1.875 * distance_mm / speed,
            math.sqrt((10.0 / math.sqrt(3.0)) * distance_mm / self.config.acceleration_mm_s2),
        )

    @property
    def trajectory_complete(self) -> bool:
        """True once the quintic command duration has elapsed."""
        return float(self.data.time) - self._start_time >= self.duration_s

    def settled(self) -> bool:
        """True when trajectory duration elapsed and position/velocity are within tolerances."""
        return (
            self.trajectory_complete
            and abs(self.get_position_mm() - self.target_mm) <= self.config.position_tolerance_mm
            and abs(self.get_velocity_mm_s()) <= self.config.velocity_tolerance_mm_s
        )

    def update(self, dt: float | None = None) -> None:
        """Advance the position command for the upcoming physics step (metres)."""
        step_dt = float(self.model.opt.timestep) if dt is None else _finite(dt, "dt")
        if step_dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.duration_s == 0.0:
            fraction = 1.0
        else:
            fraction = float(np.clip((float(self.data.time) + step_dt - self._start_time) / self.duration_s, 0.0, 1.0))
        smooth = fraction**3 * (10.0 + fraction * (-15.0 + 6.0 * fraction))
        self.data.ctrl[self.actuator_id] = self._start_m + (self.target_mm / 1000.0 - self._start_m) * smooth


_DRAG_CHAIN_BASE_CAD: weakref.WeakKeyDictionary[mujoco.MjModel, np.ndarray] = weakref.WeakKeyDictionary()


class DragChain:
    """Deform the visual-only AL0700 drag-chain mesh in its compiler-centred frame without drift."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, AL0700_DRAG_CHAIN_MESH)
        if self.mesh_id < 0:
            raise ValueError("Missing AL0700 drag-chain mesh")
        start = int(model.mesh_vertadr[self.mesh_id])
        count = int(model.mesh_vertnum[self.mesh_id])
        self.vertex_slice = slice(start, start + count)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.mesh_quat[self.mesh_id])
        self.rotation = rotation.reshape(3, 3)
        self.offset = model.mesh_pos[self.mesh_id].copy()
        cached_cad = _DRAG_CHAIN_BASE_CAD.get(model)
        if cached_cad is None:
            compiled = model.mesh_vert[self.vertex_slice].astype(float).copy()
            world = compiled @ self.rotation.T + self.offset
            cached_cad = (world - AL0700_ORIGIN) @ AL0700_ROTATION
            cached_cad.setflags(write=False)
            _DRAG_CHAIN_BASE_CAD[model] = cached_cad
        self.original_cad = cached_cad.copy()
        self.geom_ids = np.flatnonzero(model.geom_dataid == self.mesh_id)
        if any(model.geom_contype[g] or model.geom_conaffinity[g] for g in self.geom_ids):
            raise ValueError("Drag-chain mesh must be visual only")
        self._position: float | None = None
        self.update(0.0)

    def update(self, position_mm: float) -> bool:
        """Update CPU vertices and culling bounds; return True if a GPU mesh upload is needed."""
        position = min(AL0700_STROKE_MM, max(0.0, _finite(position_mm, "position_mm")))
        if self._position == position:
            return False
        world = to_world(deform_drag_chain(self.original_cad, position / 1000.0))
        local = (world - self.offset) @ self.rotation
        self.model.mesh_vert[self.vertex_slice] = local
        lower, upper = local.min(axis=0), local.max(axis=0)
        rbound = float(np.linalg.norm(local, axis=1).max())
        center = (lower + upper) / 2.0
        half = (upper - lower) / 2.0
        for geom in self.geom_ids:
            self.model.geom_rbound[geom] = rbound
            self.model.geom_aabb[geom, :3] = center
            self.model.geom_aabb[geom, 3:] = half
        self._position = position
        return True

    def cad_vertices(self) -> np.ndarray:
        """Recover current drag-chain vertices in untransformed CAD coordinates (metres)."""
        vertices = self.model.mesh_vert[self.vertex_slice].astype(float)
        return (vertices @ self.rotation.T + self.offset - AL0700_ORIGIN) @ AL0700_ROTATION

    def upload(self, renderer: mujoco.Renderer) -> None:
        """Upload deformed vertices to an offscreen renderer's OpenGL context."""
        renderer._gl_context.make_current()
        mujoco.mjr_uploadMesh(self.model, renderer._mjr_context, self.mesh_id)


def _infer_model_name(source: str | Path | mujoco.MjSpec | mujoco.MjModel) -> str:
    if isinstance(source, mujoco.MjSpec):
        return source.modelname.removesuffix(" scene") or "al0700"
    if isinstance(source, mujoco.MjModel):
        return "al0700_model"
    path = Path(source)
    if path.is_file():
        return path.parent.name if path.name == "scene.xml" else path.stem
    return str(source)


class RailSimulation:
    """MuJoCo simulation world with named rail, arm, optional gripper, and optional F/T sensor."""

    def __init__(
        self,
        model: str | Path | mujoco.MjSpec | mujoco.MjModel | None = None,
        *,
        arm: str | None = None,
        gripper: str | None = None,
        ft_sensor: bool = False,
        camera: str | None = None,
        config: RailConfig | None = None,
        joint_dynamics: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS,
        overload_mode: OverloadMode = "warn",
        overload_min_steps: int = 1,
        collision_sensitivity: int = 0,
        collision_rebound: bool = False,
        collision_monitor_config: ArmCollisionMonitorConfig | None = None,
        collision_dynamics_model: Any | None = None,
    ):
        has_components = any((arm is not None, gripper is not None, ft_sensor, camera is not None))
        if model is not None and has_components:
            raise ValueError("Specify either 'model' or composition arguments, not both")
        self.config = RailConfig() if config is None else config

        if has_components:
            if arm is None:
                raise ValueError("'arm' is required when specifying gripper, ft_sensor, or camera")
            spec = compose_spec(
                arm=arm,
                linear_motor=True,
                gripper=gripper,
                ft_sensor=ft_sensor,
                camera=camera,
                scene=True,
            )
            self.name = spec.modelname.removesuffix(" scene")
            self.model = load_model(spec, joint_dynamics=joint_dynamics)
        else:
            target: str | Path | mujoco.MjSpec | mujoco.MjModel = "al0700" if model is None else model
            self.name = _infer_model_name(target)
            orig_cached = _DRAG_CHAIN_BASE_CAD.get(target) if isinstance(target, mujoco.MjModel) else None
            if isinstance(target, mujoco.MjModel):
                target = copy.deepcopy(target)
            self.model = load_model(target, scene=True, joint_dynamics=joint_dynamics)
            if orig_cached is not None and self.model not in _DRAG_CHAIN_BASE_CAD:
                _DRAG_CHAIN_BASE_CAD[self.model] = orig_cached

        if not has_linear_motor(self.model):
            raise ValueError(f"Model {self.name!r} does not contain the AL0700 linear motor")
        _apply_rail_config_to_model(self.model, self.config)

        self.data = mujoco.MjData(self.model)
        key = initial_keyframe(self.model)
        if key >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, key)
        else:
            mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        self.rail = RailController(self.model, self.data, self.config)
        self.chain = DragChain(self.model)

        self.arm_actuators: dict[str, int] = {}
        self.gripper_actuator_id: int | None = None
        for actuator in range(self.model.nu):
            if actuator == self.rail.actuator_id:
                continue
            act_name = self.model.actuator(actuator).name or ""
            if act_name in GRIPPER_ACTUATOR_NAMES:
                if self.gripper_actuator_id is not None:
                    raise ValueError("Multiple gripper actuators are not supported")
                self.gripper_actuator_id = actuator
                continue
            if int(self.model.actuator_trntype[actuator]) != int(mujoco.mjtTrn.mjTRN_JOINT):
                raise ValueError(f"Unsupported non-joint actuator: {act_name!r}")
            joint_id = int(self.model.actuator_trnid[actuator, 0])
            joint_name = self.model.joint(joint_id).name or ""
            if not _ARM_JOINT_RE.fullmatch(joint_name):
                raise ValueError(f"Unexpected arm joint actuator target: {joint_name!r}")
            self.arm_actuators[joint_name] = actuator
        ordered_arm_actuators = [
            self.arm_actuators[jname]
            for jname in sorted(self.arm_actuators, key=lambda n: int(n[5:]))
        ]
        # Arm joint DOFs that receive the bias-force feedforward in step(), ordered joint1..N.
        self._arm_dofs = np.array(
            [int(self.model.jnt_dofadr[self.model.actuator_trnid[a, 0]]) for a in ordered_arm_actuators],
            dtype=np.intp,
        )
        self._torque_monitor = ArmTorqueMonitor(
            self.model,
            ordered_arm_actuators,
            mode=overload_mode,
            min_steps=overload_min_steps,
        )
        col_cfg = resolve_collision_monitor_config(
            sensitivity=collision_sensitivity,
            rebound=collision_rebound,
            config=collision_monitor_config,
        )
        self._collision_monitor = ArmCollisionMonitor(
            self.model,
            ordered_arm_actuators,
            config=col_cfg,
            dynamics_model=collision_dynamics_model,
            on_hold=lambda _data: self.rail.hold_current(),
        )
        self.rail._guard = lambda action: self._collision_monitor.assert_not_latched(self.data, phase=action)

        self.gripper_spec: GripperSpec | None = identify_gripper(self.model)
        self.ft_sensor: AI1500Reader | None = None
        self._ft_reading: SensorReading | None = None
        if has_ft_sensor(self.model):
            self.ft_sensor = AI1500Reader(self.model, self.data)
            self._ft_reading = self._read_ft_sensor()

    def __enter__(self) -> RailSimulation:
        return self

    def __exit__(self, *_exc) -> None:
        return None

    @property
    def torque_monitor(self) -> ArmTorqueMonitor:
        """Arm joint torque overload monitor for the rail-mounted manipulator."""
        return self._torque_monitor

    def torque_overload_summary(self) -> TorqueOverloadSummary:
        """Return aggregated arm torque overload and utilization statistics."""
        return self._torque_monitor.summary()

    def reset_torque_monitor(self) -> None:
        """Reset accumulated torque overload statistics and episode state."""
        self._torque_monitor.reset()

    @property
    def collision_monitor(self) -> ArmCollisionMonitor:
        """C31 current-dynamics collision monitor for the rail-mounted manipulator."""
        return self._collision_monitor

    @property
    def collision_sensitivity(self) -> int:
        """Active C31 collision sensitivity (0=disabled, 1..5=enabled)."""
        return self._collision_monitor.sensitivity

    def set_collision_sensitivity(self, value: int) -> None:
        """Set C31 collision sensitivity (0=off, 1..5=on) and clear accumulated credits."""
        self._collision_monitor.set_sensitivity(value)

    def set_collision_rebound(self, enabled: bool) -> None:
        """Enable or disable post-collision joint rebound on C31 trigger."""
        self._collision_monitor.set_rebound(enabled)

    def clean_collision_error(self) -> None:
        """Clear any latched C31 collision error, rebound lock, and credit integrators."""
        self._collision_monitor.clean_error()

    @property
    def last_collision_event(self) -> dict[str, Any] | None:
        """JSON-serializable event dict for the latched or last triggered C31 collision."""
        return self._collision_monitor.last_event_dict

    def reset(self) -> None:
        """Reset physics state, rail trajectory, drag-chain visuals, torque/collision monitors, and F/T sensor.

        Clears any latched C31 collision error because the world returns to its initial keyframe.
        """
        key = initial_keyframe(self.model)
        if key >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, key)
        else:
            mujoco.mj_resetData(self.model, self.data)
        self.data.qfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.rail.reset()
        self.chain.update(self.rail.get_position_mm())
        self._torque_monitor.reset()
        self._collision_monitor.clean_error()
        if self.ft_sensor is not None:
            self.ft_sensor.reset()
            self._ft_reading = self._read_ft_sensor()

    def set_arm_target_rad(self, joint: str, value: float) -> None:
        """Set one arm actuator target independently of the rail (radians)."""
        self._collision_monitor.assert_not_latched(self.data, phase="set_arm_target_rad")
        if joint not in self.arm_actuators:
            raise ValueError(f"Unknown arm joint: {joint}")
        angle = _finite(value, "joint target")
        actuator = self.arm_actuators[joint]
        low, high = self.model.actuator_ctrlrange[actuator]
        if not low <= angle <= high:
            raise ValueError(f"{joint} target outside [{low}, {high}] rad")
        self.data.ctrl[actuator] = angle

    def get_arm_positions_rad(self) -> dict[str, float]:
        """Return current arm joint angles keyed by joint name (radians)."""
        positions: dict[str, float] = {}
        for joint_name, actuator in self.arm_actuators.items():
            joint_id = int(self.model.actuator_trnid[actuator, 0])
            positions[joint_name] = float(self.data.qpos[int(self.model.jnt_qposadr[joint_id])])
        return positions

    def set_gripper_ctrl(self, value: float) -> None:
        """Set the mounted jaw gripper actuator command within its MJCF ctrlrange."""
        if self.gripper_actuator_id is None:
            raise ValueError("Model has no gripper actuator")
        self._collision_monitor.assert_not_latched(self.data, phase="rail.set_gripper_ctrl")
        target = _finite(value, "gripper ctrl")
        low, high = self.model.actuator_ctrlrange[self.gripper_actuator_id]
        if not low <= target <= high:
            raise ValueError(f"gripper ctrl outside [{low}, {high}]")
        self.data.ctrl[self.gripper_actuator_id] = target

    def get_ft_sensor_reading(self) -> SensorReading:
        """Return the latest 200 Hz AI1500 force/torque reading when an F/T sensor is mounted."""
        if self.ft_sensor is None or self._ft_reading is None:
            raise ValueError("Model has no AI1500 force/torque sensor")
        return self._ft_reading

    def _update_ft_sensor(self, *, reset: bool = False, zero: bool = False) -> SensorReading:
        """Update, reset, or tare the F/T sensor with the same arm feedforward that ``step`` applies.

        The reader re-runs ``mj_forward``; without the feedforward the arm would be
        evaluated as accelerating under gravity instead of holding its pose, and without
        restoring ``data.actuator_force`` the post-integration ``mj_forward`` would overwrite
        the step's peak/saturated actuator force.
        """
        if self.ft_sensor is None:
            raise ValueError("Model has no AI1500 force/torque sensor")
        dofs = self._arm_dofs
        saved_actuator_force = self.data.actuator_force.copy()
        prev_applied: np.ndarray | None = None
        if dofs.size:
            prev_applied = np.array(self.data.qfrc_applied[dofs], dtype=np.float64, copy=True)
            mujoco.mj_forward(self.model, self.data)
            self.data.qfrc_applied[dofs] = prev_applied + self.data.qfrc_bias[dofs]
        try:
            if zero:
                self.ft_sensor.zero()
            if reset:
                self.ft_sensor.reset()
            reading = self.ft_sensor.update()
        finally:
            if dofs.size and prev_applied is not None:
                self.data.qfrc_applied[dofs] = prev_applied
            self.data.actuator_force[:] = saved_actuator_force
        self._ft_reading = reading
        return reading

    def _read_ft_sensor(self) -> SensorReading:
        return self._update_ft_sensor()

    def reset_ft_sensor(self) -> SensorReading:
        """Reset the 200 Hz sample schedule and take an immediate gravity-compensated reading."""
        return self._update_ft_sensor(reset=True)

    def zero_ft_sensor(self) -> SensorReading:
        """Tare the F/T sensor with arm gravity feedforward so ``ext`` reads zero."""
        return self._update_ft_sensor(reset=True, zero=True)

    def _step_rebound(self) -> None:
        """Advance physics during C31 rebound while holding the rail target constant."""
        step_with_arm_feedforward(
            self.model,
            self.data,
            self._arm_dofs,
            torque_monitor=self._torque_monitor,
            capture_snapshot=False,
        )
        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
            raise RuntimeError("Non-finite simulation state")
        if bool(self.data.warning.number.any()):
            raise RuntimeError("MuJoCo reported a simulation warning")
        if self.ft_sensor is not None:
            if ft_sensor_needs_reset(self.ft_sensor, float(self.data.time), float(self.model.opt.timestep)):
                self.ft_sensor.reset()
            self._ft_reading = self._read_ft_sensor()

    def step(self) -> None:
        """Update the rail command and step physics by one timestep.

        As in ``SimRobot``, the arm joints get current-step bias-force feedforward
        computed between ``mj_step1`` and ``mj_step2`` so targets hold without droop.
        """
        self._collision_monitor.assert_not_latched(self.data, phase="rail.step")
        self.rail.update()
        capture = self._collision_monitor.active
        snapshot = step_with_arm_feedforward(
            self.model,
            self.data,
            self._arm_dofs,
            torque_monitor=self._torque_monitor,
            capture_snapshot=capture,
            defer_torque_emit=True,
        )
        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
            raise RuntimeError("Non-finite simulation state")
        if bool(self.data.warning.number.any()):
            raise RuntimeError("MuJoCo reported a simulation warning")
        collision_exc: Exception | None = None
        if snapshot is not None:
            try:
                self._collision_monitor.observe_and_handle(
                    snapshot, self.data, step_fn=self._step_rebound, phase="rail.step"
                )
            except Exception as exc:
                collision_exc = exc
        if collision_exc is not None:
            try:
                self._torque_monitor.flush_pending()
            except (TorqueOverloadError, TorqueOverloadWarning) as torque_exc:
                collision_exc.add_note(f"concurrent torque overload: {torque_exc}")
            raise collision_exc
        self._torque_monitor.flush_pending()
        if self.ft_sensor is not None:
            if ft_sensor_needs_reset(self.ft_sensor, float(self.data.time), float(self.model.opt.timestep)):
                self.ft_sensor.reset()
            self._ft_reading = self._read_ft_sensor()

    def refresh_visuals(self) -> bool:
        """Run forward kinematics and update the drag-chain mesh vertices for current rail travel."""
        mujoco.mj_forward(self.model, self.data)
        return self.chain.update(self.rail.get_position_mm())

    def move_to(
        self,
        target_mm: float,
        speed_mm_s: float | None = None,
        viewer: RailViewer | None = None,
    ) -> dict[str, float | bool]:
        """Run one bounded move to ``target_mm`` and return measured motion metrics."""
        return move_to_rail_position(self, target_mm, speed_mm_s=speed_mm_s, viewer=viewer)


class RailViewer(viewer_mod.PassiveViewer):
    """Passive MuJoCo viewer configured for AL0700 with thread-safe drag-chain mesh uploads."""

    def __init__(self, simulation: RailSimulation):
        viewer_mod.configure_backend()
        super().__init__(simulation.model, simulation.data)
        self._simulation = simulation
        with self.lock():
            self._handle.opt.geomgroup[3] = False

    def lock(self):
        """Return the MuJoCo passive viewer mutex context manager."""
        return self._handle.lock()

    def update_chain(self) -> None:
        """Deform CPU drag-chain vertices under lock, upload outside lock, and sync viewer."""
        with self.lock():
            changed = self._simulation.refresh_visuals()
        # update_mesh locks internally: calling it while holding lock deadlocks.
        if changed:
            self._handle.update_mesh(self._simulation.chain.mesh_id)
        self.sync()


def create_rail_viewer(simulation: RailSimulation) -> RailViewer:
    """Create a ``RailViewer`` bound to ``simulation``."""
    return RailViewer(simulation)


def move_to_rail_position(
    simulation: RailSimulation,
    target_mm: float,
    speed_mm_s: float | None = None,
    viewer: RailViewer | None = None,
) -> dict[str, float | bool]:
    """Run one bounded AL0700 move, validating settling, travel limits, force, saturation, tracking, and contacts."""
    rail = simulation.rail
    simulation.collision_monitor.assert_not_latched(simulation.data, phase="rail.move_to")
    aid = rail.actuator_id
    if bool(simulation.model.actuator_forcelimited[aid]):
        lo_f, hi_f = simulation.model.actuator_forcerange[aid]
        actuator_limit = min(abs(float(lo_f)), abs(float(hi_f)))
        effective_force_limit = min(rail.config.max_force_n, actuator_limit)
    else:
        effective_force_limit = rail.config.max_force_n
    with viewer.lock() if viewer else nullcontext():
        rail.set_target_mm(target_mm, speed_mm_s)
    deadline = float(simulation.data.time) + rail.duration_s + rail.config.settle_timeout_s
    start_time = float(simulation.data.time)
    peak_force = 0.0
    peak_velocity = 0.0
    saturated_run = 0
    max_saturated_steps = 0
    peak_tracking_error = 0.0
    pos0 = rail.get_position_mm()
    min_position, max_position = pos0, pos0
    worst_contact = 0.0
    next_frame = float(simulation.data.time)
    start_wall = time.monotonic()

    while float(simulation.data.time) < deadline:
        if viewer and not viewer.is_running():
            raise InterruptedError("Viewer closed before move completed")
        with viewer.lock() if viewer else nullcontext():
            simulation.step()
            force = abs(float(simulation.data.actuator_force[aid]))
            peak_force = max(peak_force, force)
            if force >= effective_force_limit - 1e-6:
                saturated_run += 1
                max_saturated_steps = max(max_saturated_steps, saturated_run)
            else:
                saturated_run = 0
            peak_velocity = max(peak_velocity, abs(rail.get_velocity_mm_s()))
            position = rail.get_position_mm()
            track_err = abs(position - float(simulation.data.ctrl[aid]) * 1000.0)
            peak_tracking_error = max(peak_tracking_error, track_err)
            min_position = min(min_position, position)
            max_position = max(max_position, position)
            for contact in simulation.data.contact[: simulation.data.ncon]:
                worst_contact = min(worst_contact, float(contact.dist))
        if viewer and float(simulation.data.time) >= next_frame:
            viewer.update_chain()
            next_frame = float(simulation.data.time) + 1.0 / 30.0
            remaining = start_wall + float(simulation.data.time) - start_time - time.monotonic()
            if remaining > 0.0:
                time.sleep(remaining)
        if rail.settled():
            break

    if viewer:
        viewer.update_chain()
    else:
        simulation.refresh_visuals()

    final_pos = rail.get_position_mm()
    max_force_saturation_s = max_saturated_steps * float(simulation.model.opt.timestep)
    report: dict[str, float | bool] = {
        "target_mm": float(rail.target_mm),
        "position_mm": final_pos,
        "error_mm": abs(final_pos - float(rail.target_mm)),
        "velocity_mm_s": rail.get_velocity_mm_s(),
        "duration_s": float(simulation.data.time) - start_time,
        "trajectory_s": rail.duration_s,
        "peak_force_n": peak_force,
        "max_force_saturation_s": max_force_saturation_s,
        "peak_tracking_error_mm": peak_tracking_error,
        "min_position_mm": min_position,
        "max_position_mm": max_position,
        "peak_velocity_mm_s": peak_velocity,
        "worst_contact_m": worst_contact,
        "settled": rail.settled(),
    }
    if not report["settled"]:
        raise RuntimeError(f"Rail failed to settle within {rail.config.settle_timeout_s} s: {report}")
    if min_position < -0.1 or max_position > AL0700_STROKE_MM + 0.1:
        raise RuntimeError(f"Rail exceeded travel tolerance: {report}")
    if worst_contact < -0.00005:
        raise RuntimeError(f"Unexpected penetration: {report}")
    if peak_force > rail.config.max_force_n + 1e-6:
        raise RuntimeError(f"Rail exceeded force limit: {report}")
    if max_force_saturation_s > rail.config.force_saturation_limit_s + 1e-9:
        raise RuntimeError(f"Rail remained force-saturated: {report}")
    if peak_tracking_error > rail.config.tracking_error_limit_mm:
        raise RuntimeError(f"Rail exceeded tracking error limit: {report}")
    return report
