"""MuJoCo backend for RobotInterface: position-actuated arm with quintic
joint interpolation, optional passive viewer, IK-based TCP moves, and
optional gripper control.
"""

from collections.abc import Callable, Sequence
from contextlib import contextmanager
import copy
import math
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from .bio_g2 import BioG2ControlOutput, BioGripperG2Controller, MuJoCoBioG2Adapter
from .bio_g2 import (
    MAX_GAP_MM as BIO_G2_MAX_GAP_MM,
    MIN_GAP_MM as BIO_G2_MIN_GAP_MM,
    STROKE_PER_FINGER_M as BIO_G2_STROKE_M,
    q_to_gap as bio_g2_q_to_gap,
)
from .ft_sensor import AI1500Reader, SensorReading, has_ft_sensor
from .g2 import ControlOutput, G2Controller, checked
from .g2 import (
    GRIPPER_G2_SIM_CLOSE_DRIVE,
    GRIPPER_G2_SIM_OPEN_DRIVE,
    G2Model,
    gripper_g2_gap_m_to_sim_drive,
    gripper_g2_sim_drive_to_gap_m,
)
from .grippers import (
    GRIPPER_ACTUATOR_NAMES,
    GripperSpec,
    bilateral_finger_contact,
    bodies_in_contact,
    drive_to_gap,
    gap_to_position,
    identify_gripper,
    measured_bio_g2_gap_m,
    measured_g2_pad_gap_mm,
    measured_robotiq_pad_gap_mm,
    position_to_gap,
    require_bilateral_contact,
)
from ._sim_step import ft_sensor_needs_reset, step_with_arm_feedforward
from .collision_monitor import (
    ArmCollisionMonitor,
    ArmCollisionMonitorConfig,
    CollisionMonitorError,
    resolve_collision_monitor_config,
)
from .robotiq import (
    ROBOTIQ_ADAPTERS,
    RobotiqController,
    RobotiqModel,
    robotiq_gap_m_to_sim_drive,
    robotiq_sim_drive_to_gap_m,
)
from .kinematics import manipulability, solve_ik_trajectory, solve_joint_velocity, tcp_line_targets
from .compose import initial_keyframe, load_model, load_spec
from .joint_dynamics import DEFAULT_JOINT_DYNAMICS, JointDynamicsSelection, arm_for_model_name, model_name
from .linear_motor import AL0700_SLIDE_JOINT, has_linear_motor
from .robots import model_dir
from .robot_interface import RobotInterface
from .servo_lag import (
    ServoLagConfig,
    ServoLagFilter,
    apply_mujoco_actuator_delay,
    extract_pd_tau_s,
    resolve_servo_lag_config,
    seed_mujoco_actuator_history,
)
from .torque_monitor import ArmTorqueMonitor, OverloadMode, TorqueOverloadSummary
from .trajectory import JointTrajectory
from .viewer import PassiveViewer, configure_low_power_rendering

_MODEL_PATH = model_dir("xarm6") / "scene.xml"


def _quintic(t: np.ndarray, q0: np.ndarray, q1: np.ndarray, T: float) -> np.ndarray:
    """Zero vel/acc quintic interpolation, t in [0, T]."""
    s = np.clip(t / T, 0.0, 1.0)
    s5 = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    return q0 + (q1 - q0) * s5[:, None]


class SimRobot(RobotInterface):
    """MuJoCo implementation of ``RobotInterface``.

    Arm position servos, an optional gripper (calibrated G2 servo when present), IK helpers
    and an optional passive viewer. ``model_path`` is a model name, MJCF path, ``MjSpec`` or
    ``MjModel`` (deep-copied when passed in-memory so runtime tweaks never mutate caller state),
    and defaults to the bundled xArm6 scene.

    The arm starts at rest from the model's initial keyframe (``init`` when present, else
    ``home``, the all-zero joints; see ``compose.initial_keyframe``). ``start`` overrides it with
    arm joint angles ``(n_arm,)`` or a TCP pose ``(pos, quat)`` (wxyz), solved by IK from the
    ``ready`` keyframe. It is applied before the viewer opens.

    ``joint_dynamics`` selects the arm joint dynamics profile and optional per-unit calibration
    (default: ``compensated``; see ``ufactory_mujoco.joint_dynamics``); None keeps the MJCF joint
    values. It is not applied to an ``MjModel``.

    ``servo_lag`` optionally enables the arm servo lag layer (default ``None`` / disabled with
    zero overhead; accepts ``"off"``, ``"delay_lpf"``, ``"mujoco_delay"``, or a
    :class:`~ufactory_mujoco.servo_lag.ServoLagConfig`).
    """
    def __init__(self, model_path: str | Path | mujoco.MjSpec | mujoco.MjModel = _MODEL_PATH,
                 timestep: float | None = None,
                 viewer: bool = False, *, viewer_hz: float = 30.0,
                 low_power_rendering: bool = False,
                 start: Sequence[float] | tuple[Sequence[float], Sequence[float]] | None = None,
                 joint_dynamics: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS,
                 overload_mode: OverloadMode = "warn",
                 overload_min_steps: int = 1,
                 collision_sensitivity: int = 0,
                 collision_rebound: bool = False,
                 collision_monitor_config: ArmCollisionMonitorConfig | None = None,
                 collision_dynamics_model: Any | None = None,
                 servo_lag: ServoLagConfig | str | None = None):
        if not np.isfinite(viewer_hz) or viewer_hz <= 0:
            raise ValueError("viewer_hz must be finite and positive")
        lag_requested: ServoLagConfig | None
        if servo_lag is None:
            lag_requested = None
        elif isinstance(servo_lag, str):
            lag_requested = ServoLagConfig(mode=servo_lag)  # type: ignore[arg-type]
        elif isinstance(servo_lag, ServoLagConfig):
            lag_requested = servo_lag
        else:
            raise TypeError(
                f"servo_lag must be None, mode string, or ServoLagConfig; got {type(servo_lag).__name__}"
            )
        if lag_requested is not None and lag_requested.mode == "mujoco_delay":
            if isinstance(model_path, mujoco.MjModel):
                raise ValueError("servo_lag mode='mujoco_delay' requires a model name, path, or MjSpec (not MjModel)")
            spec = load_spec(model_path)
            if any(j.name == AL0700_SLIDE_JOINT for j in spec.joints):
                raise ValueError(
                    "Models with the AL0700 linear motor are not supported by SimRobot; "
                    "use ufactory_mujoco.RailSimulation / RailController instead."
                )
            if timestep is not None:
                spec.option.timestep = float(timestep)
            arm_guess = arm_for_model_name(spec.modelname)
            arm_acts = [
                a.name
                for a in spec.actuators
                if int(a.trntype) == int(mujoco.mjtTrn.mjTRN_JOINT) and a.name not in GRIPPER_ACTUATOR_NAMES
            ]
            if arm_acts:
                lag_pre = resolve_servo_lag_config(lag_requested, robot_key=arm_guess, dof=len(arm_acts))
                apply_mujoco_actuator_delay(spec, arm_acts, lag_pre, dt_s=float(spec.option.timestep))
            loaded_model = load_model(spec, joint_dynamics=joint_dynamics)
            arm = arm_for_model_name(model_name(loaded_model))
            self.model = loaded_model
        else:
            loaded_model = load_model(model_path, joint_dynamics=joint_dynamics)
            self.model = copy.deepcopy(loaded_model) if isinstance(model_path, mujoco.MjModel) else loaded_model
            arm = arm_for_model_name(model_name(self.model))
        injected = joint_dynamics is not None and not isinstance(model_path, mujoco.MjModel)
        #: JSON-ready record of the injected joint dynamics, None when the MJCF values are used
        self.joint_dynamics_record = joint_dynamics.record(arm) if injected and arm is not None else None
        if has_linear_motor(self.model):
            raise ValueError(
                "Models with the AL0700 linear motor are not supported by SimRobot; "
                "use ufactory_mujoco.RailSimulation / RailController instead."
            )
        if low_power_rendering:
            configure_low_power_rendering(self.model)
        if timestep is not None:
            self.model.opt.timestep = timestep
        self.data = mujoco.MjData(self.model)
        # separate MjData for IK/FK evaluation: never touched by the viewer thread
        self.eval_data = mujoco.MjData(self.model)
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        if site_id < 0:
            site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "link_tcp")
        self._site = site_id

        # --- Detect gripper actuator and collect explicit arm joint/actuator indices ---
        self._gripper_actuator_id: int | None = None
        self._gripper_ctrl_range: np.ndarray | None = None
        arm_act_ids: list[int] = []
        arm_jnt_ids: list[int] = []
        arm_qpos_ids: list[int] = []
        arm_dof_ids: list[int] = []

        for i in range(self.model.nu):
            name = self.model.actuator(i).name
            if name in GRIPPER_ACTUATOR_NAMES and self._gripper_actuator_id is None:
                self._gripper_actuator_id = i
                self._gripper_ctrl_range = self.model.actuator(i).ctrlrange.copy()
                continue
            if int(self.model.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                jnt_id = int(self.model.actuator_trnid[i, 0])
                if int(self.model.jnt_type[jnt_id]) in (
                    int(mujoco.mjtJoint.mjJNT_HINGE),
                    int(mujoco.mjtJoint.mjJNT_SLIDE),
                ):
                    arm_act_ids.append(i)
                    arm_jnt_ids.append(jnt_id)
                    arm_qpos_ids.append(int(self.model.jnt_qposadr[jnt_id]))
                    arm_dof_ids.append(int(self.model.jnt_dofadr[jnt_id]))

        self._arm_act_ids = np.asarray(arm_act_ids, dtype=np.intp)
        self._arm_jnt_ids = np.asarray(arm_jnt_ids, dtype=np.intp)
        self._arm_qpos_ids = np.asarray(arm_qpos_ids, dtype=np.intp)
        self._arm_dof_ids = np.asarray(arm_dof_ids, dtype=np.intp)
        self._n_arm_actuators: int = int(len(self._arm_act_ids))
        self._n_arm_qpos: int = int(len(self._arm_qpos_ids))
        self._n_arm_dof: int = int(len(self._arm_dof_ids))
        self._gripper_open_ctrl: float = 0.0
        self._gripper_close_ctrl: float = 0.0
        if self._gripper_actuator_id is not None:
            lo, hi = self._gripper_ctrl_range
            open_key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "open")
            close_key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "close")
            if open_key >= 0 and close_key >= 0:
                self._gripper_open_ctrl = float(self.model.key(open_key).ctrl[self._gripper_actuator_id])
                self._gripper_close_ctrl = float(self.model.key(close_key).ctrl[self._gripper_actuator_id])
            else:
                self._gripper_open_ctrl = 0.0
                self._gripper_close_ctrl = float(hi if abs(hi) > abs(lo) else lo)

        self._gripper_spec: GripperSpec | None = identify_gripper(self.model)
        if (
            self._gripper_actuator_id is not None
            and self._gripper_spec is not None
            and self._gripper_spec.kind == "jaw"
            and self._gripper_spec.drive_range_rad[0] != self._gripper_spec.drive_range_rad[1]
        ):
            self._gripper_open_ctrl = float(self._gripper_spec.drive_range_rad[0])
            self._gripper_close_ctrl = float(self._gripper_spec.drive_range_rad[1])

        self._g2_model: G2Model | None = None
        self._g2_controller: G2Controller | None = None
        self._g2_driver_qpos_adr: int | None = None
        self._g2_driver_dof_adr: int | None = None
        self._g2_last_output: ControlOutput | None = None
        self._bio_g2_adapter: MuJoCoBioG2Adapter | None = None
        self._bio_g2_controller: BioGripperG2Controller | None = None
        self._bio_g2_last_output: BioG2ControlOutput | None = None
        self._robotiq_model: RobotiqModel | None = None
        self._robotiq_controller: RobotiqController | None = None
        self._robotiq_driver_qpos_adr: int | None = None
        self._robotiq_driver_dof_adr: int | None = None
        self._robotiq_last_output: ControlOutput | None = None
        self._last_active_gripper_speed_percent: float = 100.0
        self._step_hooks: list[Callable[[], None]] = []
        self._collision_phase: str = ""

        self._arm_q_lo = np.full(self._n_arm_qpos, -np.inf, dtype=np.float64)
        self._arm_q_hi = np.full(self._n_arm_qpos, np.inf, dtype=np.float64)
        for idx, j in enumerate(self._arm_jnt_ids):
            if int(self.model.jnt_limited[j]):
                self._arm_q_lo[idx] = float(self.model.jnt_range[j, 0])
                self._arm_q_hi[idx] = float(self.model.jnt_range[j, 1])

        # --- Initialise state ---
        self._viewer = None
        key = initial_keyframe(self.model)
        if key >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, key)
        else:
            mujoco.mj_resetData(self.model, self.data)
        # Keyframes define only the robot joints; restore floating scene props
        # (e.g. the pick-place cube) to their authored qpos0 pose.
        for j in range(self.model.njnt):
            if int(self.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                adr = self.model.jnt_qposadr[j]
                self.data.qpos[adr:adr + 7] = self.model.qpos0[adr:adr + 7]
        if start is not None:
            start_q = self._start_joints(start)
            if self._n_arm_qpos > 0:
                self.data.qpos[self._arm_qpos_ids] = start_q
        if self._n_arm_actuators > 0:
            self.data.ctrl[self._arm_act_ids] = self.data.qpos[self._arm_qpos_ids]
        self._servo_lag_filter: ServoLagFilter | None = None
        self._arm_cmd_q: np.ndarray | None = None
        if lag_requested is not None and lag_requested.enabled and self._n_arm_actuators > 0:
            pd_taus = extract_pd_tau_s(self.model, self._arm_act_ids.tolist())
            lag_cfg = resolve_servo_lag_config(
                lag_requested,
                robot_key=arm,
                dof=self._n_arm_actuators,
                pd_tau_s=pd_taus,
            )
            self._servo_lag_filter = ServoLagFilter(
                lag_cfg,
                dof=self._n_arm_actuators,
                num_envs=1,
                dt_s=float(self.model.opt.timestep),
            )
            init_q = self.data.qpos[self._arm_qpos_ids].copy()
            self._arm_cmd_q = init_q.copy()
            self._servo_lag_filter.reset(initial_q=init_q)
            if lag_cfg.mode == "mujoco_delay":
                seed_mujoco_actuator_history(self.model, self.data, self._arm_act_ids.tolist(), init_q)

        if (
            self._gripper_spec is not None
            and self._gripper_spec.name == "gripper_g2"
            and self._gripper_actuator_id is not None
        ):
            self._gripper_open_ctrl = GRIPPER_G2_SIM_OPEN_DRIVE
            self._gripper_close_ctrl = GRIPPER_G2_SIM_CLOSE_DRIVE
            init_res = self._init_four_bar_servo(
                self._gripper_spec,
                gripper_g2_sim_drive_to_gap_m,
                gripper_g2_gap_m_to_sim_drive,
                lambda gap_mm: (g2_m := G2Model.load(), G2Controller(g2_m, initial_position_mm=gap_mm)),
            )
            if init_res is not None:
                self._g2_driver_qpos_adr, self._g2_driver_dof_adr, self._g2_model, self._g2_controller = init_res
        elif (
            self._gripper_spec is not None
            and self._gripper_spec.name == "bio_gripper_g2"
            and self._gripper_actuator_id is not None
        ):
            self._gripper_open_ctrl = BIO_G2_STROKE_M
            self._gripper_close_ctrl = 0.0
            self._bio_g2_adapter = MuJoCoBioG2Adapter(
                self.model, self.data, self._gripper_actuator_id
            )
            qr, _, ql, _ = self._bio_g2_adapter.state()
            init_gap_mm = float(np.clip(bio_g2_q_to_gap(qr, ql), BIO_G2_MIN_GAP_MM, BIO_G2_MAX_GAP_MM))
            self._bio_g2_controller = BioGripperG2Controller(self._bio_g2_adapter)
            self._bio_g2_controller.reset(init_gap_mm)
            self._bio_g2_controller.command(init_gap_mm, speed_percent=100.0, force_percent=100.0)
        elif (
            self._gripper_spec is not None
            and self._gripper_spec.name in ROBOTIQ_ADAPTERS
            and self._gripper_actuator_id is not None
        ):
            variant = self._gripper_spec.name
            init_res = self._init_four_bar_servo(
                self._gripper_spec,
                lambda q, _v=variant: robotiq_sim_drive_to_gap_m(_v, q),
                lambda gap_m, _v=variant: robotiq_gap_m_to_sim_drive(_v, gap_m),
                lambda gap_mm, _v=variant: (
                    rm := RobotiqModel.load(_v),
                    RobotiqController(rm, initial_position_mm=gap_mm),
                ),
            )
            if init_res is not None:
                (
                    self._robotiq_driver_qpos_adr,
                    self._robotiq_driver_dof_adr,
                    self._robotiq_model,
                    self._robotiq_controller,
                ) = init_res

        mujoco.mj_forward(self.model, self.data)
        self._torque_monitor = ArmTorqueMonitor(
            self.model,
            self._arm_act_ids.tolist(),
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
            self._arm_act_ids.tolist(),
            robot_key=arm,
            config=col_cfg,
            dynamics_model=collision_dynamics_model,
            on_hold=self._on_collision_hold,
        )
        self._ft_sensor: AI1500Reader | None = None
        self._ft_sensor_last_reading: SensorReading | None = None
        if has_ft_sensor(self.model):
            self._ft_sensor = AI1500Reader(self.model, self.data)
            self._update_ft_sensor()
        if viewer:
            self._viewer = PassiveViewer(self.model, self.data)
        # wall-clock origin for real-time sync (only used when viewer is open)
        self._wall_start = time.monotonic() - self.data.time
        self._viewer_interval = 1.0 / viewer_hz
        self._last_viewer_sync = time.monotonic()

    # -- arm state ---------------------------------------------------------
    @property
    def n_arm(self) -> int:
        """Arm joint count, excluding gripper joints."""
        return self._n_arm_qpos

    @property
    def n_arm_actuators(self) -> int:
        """Number of arm actuators (excluding gripper actuator)."""
        return self._n_arm_actuators

    @property
    def torque_monitor(self) -> ArmTorqueMonitor:
        """Arm joint torque overload monitor tracking combined feedforward + feedback torques."""
        return self._torque_monitor

    def torque_overload_summary(self) -> TorqueOverloadSummary:
        """Return aggregated arm torque overload and utilization statistics."""
        return self._torque_monitor.summary()

    def reset_torque_monitor(self) -> None:
        """Reset accumulated torque overload statistics and episode state."""
        self._torque_monitor.reset()

    @property
    def servo_lag_filter(self) -> ServoLagFilter | None:
        """Optional servo lag filter instance, or ``None`` when disabled."""
        return self._servo_lag_filter

    @property
    def collision_monitor(self) -> ArmCollisionMonitor:
        """C31 current-dynamics collision monitor for the simulated arm."""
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

    def _assert_no_collision_latch(self, action: str) -> None:
        self._collision_monitor.assert_not_latched(self.data, phase=action)

    @contextmanager
    def collision_phase(self, phase: str):
        """Temporarily label the active task phase recorded on C31 collision events."""
        previous = self._collision_phase
        self._collision_phase = str(phase)
        try:
            yield
        finally:
            self._collision_phase = previous

    @property
    def has_viewer(self) -> bool:
        """Whether an interactive viewer window was opened for this session."""
        return self._viewer is not None

    @property
    def viewer_is_running(self) -> bool:
        """Whether an interactive viewer is currently open and running."""
        return self._viewer is not None and self._viewer.is_running()

    def sync_viewer(self) -> None:
        """Synchronize the passive viewer immediately if one is open."""
        if self._viewer is not None:
            self._viewer.sync()


    def _start_joints(self, start) -> np.ndarray:
        """Arm joints for ``start``: joint angles ``(n_arm,)`` or a TCP pose ``(pos, quat)``."""
        if len(start) == 2 and np.size(start[0]) == 3 and np.size(start[1]) == 4:
            pos, quat = start
            seed = self.data.qpos.copy()
            ready = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "ready")
            if ready >= 0 and self._n_arm_qpos > 0:
                seed[self._arm_qpos_ids] = self.model.key(ready).qpos[self._arm_qpos_ids]
            q, ok = self.solve_tcp(pos, quat, q_init=seed)
            if not ok:
                raise ValueError(f"start TCP pose {np.asarray(pos).tolist()} is not reachable")
            return self._require_arm_q(q[self._arm_qpos_ids], "start")
        return self._require_arm_q(start, "start")

    def _require_arm_q(self, q: np.ndarray, name: str) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        if q.shape != (self.n_arm,):
            raise ValueError(f"{name} must have shape ({self.n_arm},), got {q.shape}")
        if not np.all(np.isfinite(q)):
            raise ValueError(f"{name} must contain only finite values")
        if self.n_arm > 0 and (
            np.any(q < self._arm_q_lo - 1e-4) or np.any(q > self._arm_q_hi + 1e-4)
        ):
            raise ValueError(
                f"{name} exceeds arm joint limits [{self._arm_q_lo.tolist()}, {self._arm_q_hi.tolist()}], "
                f"got {q.tolist()}"
            )
        return q

    def get_joint_positions(self) -> np.ndarray:
        """Arm joint positions only (excludes gripper joints)."""
        return self.data.qpos[self._arm_qpos_ids].copy()

    def get_tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """TCP pose: (position (3,), orientation quaternion wxyz (4,))."""
        pos = self.data.site_xpos[self._site].copy()
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self._site])
        return pos, quat

    # -- stepping ----------------------------------------------------------
    def _sync(self, *, force: bool = False) -> None:
        if self._viewer is not None:
            now = time.monotonic()
            if force or now - self._last_viewer_sync >= self._viewer_interval:
                self._viewer.sync()
                self._last_viewer_sync = time.monotonic()

    def _apply_4bar_controller(
        self,
        controller: G2Controller | RobotiqController,
        q_adr: int,
        v_adr: int,
        measured_gap_mm: float,
    ) -> ControlOutput:
        assert self._gripper_actuator_id is not None
        q_drv = float(self.data.qpos[q_adr])
        v_drv = float(self.data.qvel[v_adr])
        dt = float(self.model.opt.timestep)
        output = controller.update(q_drv, v_drv, dt, measured_gap_mm=measured_gap_mm)
        limit = float(output.torque_limit_nm[0])
        self.model.actuator_forcerange[self._gripper_actuator_id] = (-limit, limit)
        vel_bias = (controller.kv / controller.kp) * float(output.velocity_rad_s[0])
        self.data.ctrl[self._gripper_actuator_id] = float(output.position_rad[0]) + vel_bias
        return output

    def _update_gripper_controllers(self) -> None:
        if (
            self._g2_controller is not None
            and self._gripper_actuator_id is not None
            and self._g2_driver_qpos_adr is not None
            and self._g2_driver_dof_adr is not None
        ):
            self._g2_last_output = self._apply_4bar_controller(
                self._g2_controller,
                self._g2_driver_qpos_adr,
                self._g2_driver_dof_adr,
                measured_g2_pad_gap_mm(self.model, self.data),
            )
        elif (
            self._robotiq_controller is not None
            and self._gripper_actuator_id is not None
            and self._robotiq_driver_qpos_adr is not None
            and self._robotiq_driver_dof_adr is not None
            and self._gripper_spec is not None
        ):
            self._robotiq_last_output = self._apply_4bar_controller(
                self._robotiq_controller,
                self._robotiq_driver_qpos_adr,
                self._robotiq_driver_dof_adr,
                measured_robotiq_pad_gap_mm(self.model, self.data, self._gripper_spec.name),
            )
        elif self._bio_g2_controller is not None:
            dt = float(self.model.opt.timestep)
            self._bio_g2_last_output = self._bio_g2_controller.apply(dt)

    def _on_collision_hold(self, data: mujoco.MjData) -> None:
        if self._servo_lag_filter is None or self._n_arm_actuators == 0:
            return
        q_hold = np.array(data.ctrl[self._arm_act_ids], dtype=np.float64, copy=True)
        if not np.all(np.isfinite(q_hold)):
            return
        self._arm_cmd_q = q_hold.copy()
        self._servo_lag_filter.reset(initial_q=q_hold)
        if self._servo_lag_filter.config.mode == "mujoco_delay":
            seed_mujoco_actuator_history(self.model, data, self._arm_act_ids.tolist(), q_hold)

    def _step_rebound(self) -> None:
        """One physics step during C31 rebound without re-entering collision checks."""
        if (
            self._servo_lag_filter is not None
            and self._servo_lag_filter.config.mode == "mujoco_delay"
            and self._n_arm_actuators > 0
        ):
            q_rebound = np.array(self.data.ctrl[self._arm_act_ids], dtype=np.float64, copy=True)
            if np.all(np.isfinite(q_rebound)):
                seed_mujoco_actuator_history(self.model, self.data, self._arm_act_ids.tolist(), q_rebound)
        step_with_arm_feedforward(
            self.model,
            self.data,
            self._arm_dof_ids,
            before_step2=self._update_gripper_controllers,
            torque_monitor=self._torque_monitor,
            capture_snapshot=False,
        )
        if self._ft_sensor is not None:
            needs_reset = ft_sensor_needs_reset(
                self._ft_sensor, float(self.data.time), float(self.model.opt.timestep)
            )
            self._update_ft_sensor(reset=needs_reset)
        if self._viewer is not None:
            wall_elapsed = time.monotonic() - self._wall_start
            sim_ahead = self.data.time - wall_elapsed
            if sim_ahead > 0:
                time.sleep(sim_ahead)
        self._sync()

    def _write_arm_target(self, q: np.ndarray) -> None:
        if self._servo_lag_filter is not None:
            self._arm_cmd_q = np.asarray(q, dtype=np.float64).copy()
        else:
            self.data.ctrl[self._arm_act_ids] = q

    def _current_arm_target(self) -> np.ndarray:
        if self._servo_lag_filter is not None and self._arm_cmd_q is not None:
            return self._arm_cmd_q.copy()
        return self.data.ctrl[self._arm_act_ids].copy()

    def _step(self) -> None:
        """One physics step with current-step gravity-compensation feedforward (like real
        xArm position mode, which has model-based compensation built in)."""
        self._assert_no_collision_latch("step")
        if self._servo_lag_filter is not None and self._arm_cmd_q is not None:
            lag_out = self._servo_lag_filter.step(self._arm_cmd_q, dt_s=float(self.model.opt.timestep))
            self.data.ctrl[self._arm_act_ids] = lag_out.ctrl_q
        capture = self._collision_monitor.active
        torque_errors: list[BaseException] = []
        snapshot = step_with_arm_feedforward(
            self.model,
            self.data,
            self._arm_dof_ids,
            before_step2=self._update_gripper_controllers,
            torque_monitor=self._torque_monitor,
            capture_snapshot=capture,
            out_torque_error=torque_errors,
        )
        collision_exc: CollisionMonitorError | None = None
        if (
            snapshot is not None
            and np.all(np.isfinite(self.data.qpos))
            and np.all(np.isfinite(self.data.qvel))
        ):
            try:
                self._collision_monitor.observe_and_handle(
                    snapshot,
                    self.data,
                    step_fn=self._step_rebound,
                    phase=self._collision_phase,
                )
            except CollisionMonitorError as exc:
                self._sync(force=True)
                collision_exc = exc
        if collision_exc is not None:
            if torque_errors:
                collision_exc.add_note(f"concurrent torque overload: {torque_errors[0]}")
            raise collision_exc
        if torque_errors:
            raise torque_errors[0]
        if self._ft_sensor is not None:
            needs_reset = ft_sensor_needs_reset(
                self._ft_sensor, float(self.data.time), float(self.model.opt.timestep)
            )
            self._update_ft_sensor(reset=needs_reset)
        for hook in tuple(self._step_hooks):
            hook()
        # real-time sync: sleep until wall-clock catches up with sim time
        if self._viewer is not None:
            wall_elapsed = time.monotonic() - self._wall_start
            sim_ahead = self.data.time - wall_elapsed
            if sim_ahead > 0:
                time.sleep(sim_ahead)
        self._sync()

    def step(self) -> None:
        """Advance simulation by one physics step with arm gravity compensation."""
        self._step()

    @contextmanager
    def step_hook(self, callback: Callable[[], None]):
        """Register ``callback`` to run immediately after each ``mj_step`` inside the ``with`` block."""
        self._step_hooks.append(callback)
        try:
            yield
        finally:
            if callback in self._step_hooks:
                self._step_hooks.remove(callback)

    def _step_until(self, condition, timeout: float) -> None:
        self._assert_no_collision_latch("settle")
        t0 = self.data.time
        while self.data.time - t0 < timeout:
            if self._viewer is not None and not self._viewer.is_running():
                return
            self._step()
            if condition():
                break
        self._sync(force=True)

    def settle(self, duration: float = 1.0) -> None:
        """Step physics for a while (let the arm reach current ctrl)."""
        self._step_until(lambda: False, duration)

    def settle_until(self, condition, timeout: float) -> bool:
        """Step physics until ``condition()`` holds; return False on timeout."""
        self._assert_no_collision_latch("settle_until")
        t0 = self.data.time
        while self.data.time - t0 < timeout:
            if self._viewer is not None and not self._viewer.is_running():
                return False
            self._step()
            if condition():
                self._sync(force=True)
                return True
        self._sync(force=True)
        return False

    # -- arm commands ------------------------------------------------------
    def set_joint_positions(self, q: np.ndarray) -> None:
        """Set arm joint targets only (does not affect gripper)."""
        self._assert_no_collision_latch("set_joint_positions")
        q = self._require_arm_q(q, "q")
        self._write_arm_target(q)

    def move_joints(self, q_goal: np.ndarray, duration: float, wait: bool = True) -> None:
        """Move the arm to ``q_goal`` with quintic interpolation over ``duration`` s, from the last command."""
        self._assert_no_collision_latch("move_joints")
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("duration must be finite and positive")
        q_goal = self._require_arm_q(q_goal, "q_goal")
        # Continue the previous position command. Restarting from measured
        # qpos would introduce a target jump whenever the servo still lags.
        q0 = self._current_arm_target()
        n_steps = int(np.ceil(duration / self.model.opt.timestep))
        times = np.minimum(np.arange(1, n_steps + 1) * self.model.opt.timestep, duration)
        traj = _quintic(times, q0, q_goal, duration)
        for q in traj:
            if self._viewer is not None and not self._viewer.is_running():
                return
            self._write_arm_target(q)
            self._step()
            if self._viewer is not None and not self._viewer.is_running():
                return
        if wait:
            self.settle(0.3)

    def move_tcp(self, pos: np.ndarray, quat: np.ndarray, duration: float,
                 wait: bool = True, *, steps: int = 50) -> None:
        """Move along a straight Cartesian path with shortest-path rotation."""
        self._assert_no_collision_latch("move_tcp")
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("duration must be finite and positive")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
            raise ValueError(f"steps must be a positive integer, got {steps!r}")
        pos = np.asarray(pos, dtype=float)
        if pos.shape != (3,) or not np.all(np.isfinite(pos)):
            raise ValueError(f"pos must be a finite 3-element vector, got {pos.shape}")
        if quat is not None:
            quat_arr = np.asarray(quat, dtype=float)
            if quat_arr.shape != (4,) or not np.all(np.isfinite(quat_arr)):
                raise ValueError(f"quat must be a finite 4-element quaternion, got shape {quat_arr.shape}")
            q_norm = float(np.linalg.norm(quat_arr))
            if q_norm <= 1e-12:
                raise ValueError("quat must be a non-zero quaternion")
            quat = quat_arr / q_norm
        pos0, quat0 = self.get_tcp_pose()
        waypoints, quat_traj = tcp_line_targets(pos0, quat0, pos, quat, steps)
        # solve IK per waypoint on the isolated eval_data (viewer thread never
        # touches it), then track the joint path with quintic segments.
        # Use full qpos as q_start so IK preserves gripper state.
        q_start = self.data.qpos.copy()
        q_traj, ok = solve_ik_trajectory(self.model, self.eval_data, self._tcp_site_name(),
                                         waypoints, quat_traj, q_start)
        if not ok:
            raise RuntimeError(f"IK did not converge for target pos={pos} quat={quat}")
        seg = duration / steps
        for q in q_traj:
            if self._viewer is not None and not self._viewer.is_running():
                return
            # IK returns full qpos; extract arm portion for move_joints
            self.move_joints(q[self._arm_qpos_ids], seg, wait=False)
        if wait:
            self.settle(0.3)

    def execute_trajectory(self, traj: JointTrajectory, wait: bool = True) -> None:
        """Execute a time-parameterized JointTrajectory.

        Interpolates control targets at simulation timestep resolution model.opt.timestep.
        """
        self._assert_no_collision_latch("execute_trajectory")
        if traj.n_joints != self.n_arm:
            raise ValueError(
                f"trajectory n_joints must be {self.n_arm}, got {traj.n_joints}"
            )
        if traj.n_steps == 0:
            return
        if self.n_arm > 0 and (
            np.any(traj.q < self._arm_q_lo[None, :] - 1e-4)
            or np.any(traj.q > self._arm_q_hi[None, :] + 1e-4)
        ):
            raise ValueError("trajectory contains joint positions outside arm joint limits")

        dt_sim = self.model.opt.timestep
        t_start = float(traj.times[0])
        t_end = float(traj.times[-1])
        cur_t = t_start

        while cur_t <= t_end + 0.5 * dt_sim:
            q_target, _, _ = traj.sample(cur_t)
            self._write_arm_target(q_target)
            self._step()
            if self._viewer is not None and not self._viewer.is_running():
                return
            cur_t += dt_sim

        # Ensure exact final configuration
        self._write_arm_target(traj.q[-1])
        if wait:
            self.settle(0.3)


    def ik_trajectory(self, waypoints_pos: np.ndarray, quat: np.ndarray | None,
                      pos_tol: float = 5e-5) -> tuple[np.ndarray, bool]:
        """IK along Cartesian waypoints using the isolated eval_data."""
        # Use full qpos so IK operates on the complete kinematic chain
        return solve_ik_trajectory(self.model, self.eval_data, self._tcp_site_name(),
                                   np.asarray(waypoints_pos, dtype=float), quat,
                                   self.data.qpos.copy(), pos_tol=pos_tol)

    def fk_positions(self, q_traj: np.ndarray) -> np.ndarray:
        """FK of a joint trajectory -> TCP positions (N,3) on eval_data.

        q_traj rows may be arm-only (n_arm,) or full (nq,).
        """
        out = np.empty((len(q_traj), 3))
        for i, q in enumerate(q_traj):
            if len(q) == self._n_arm_qpos:
                full = self.data.qpos.copy()
                full[self._arm_qpos_ids] = q
                self.eval_data.qpos[:] = full
            elif len(q) < self.model.nq:
                full = self.data.qpos.copy()
                full[:len(q)] = q
                self.eval_data.qpos[:] = full
            else:
                self.eval_data.qpos[:] = q
            mujoco.mj_forward(self.model, self.eval_data)
            out[i] = self.eval_data.site_xpos[self._site]
        return out

    def solve_tcp_velocity(self, twist: np.ndarray, q: np.ndarray | None = None, *,
                           damping: float = 1e-3) -> np.ndarray:
        """Velocity-level IK: arm joint velocity ``(n_arm,)`` for desired TCP twist [v; omega] (world)."""
        q_full = self._eval_qpos(q, "q")
        qd_full = solve_joint_velocity(self.model, self.eval_data,
                                       self.model.site(self._site).name, twist, q_full,
                                       damping=damping)
        return qd_full[self._arm_dof_ids]

    def tcp_manipulability(self, q: np.ndarray | None = None, *,
                           include_rotation: bool = True) -> float:
        """Yoshikawa manipulability of the TCP; near 0 at singularities."""
        q_full = self._eval_qpos(q, "q")
        return manipulability(self.model, self.eval_data,
                              self.model.site(self._site).name, q_full,
                              include_rotation=include_rotation)

    # -- gripper control ---------------------------------------------------
    @property
    def has_gripper(self) -> bool:
        """Whether a gripper actuator is present."""
        return self._gripper_actuator_id is not None

    @property
    def gripper_kind(self) -> str:
        """``none``, ``jaw``, or ``vacuum``."""
        if self._gripper_spec is None:
            return "none"
        return self._gripper_spec.kind

    @property
    def g2_controller(self) -> G2Controller | None:
        """Calibrated Gripper G2 controller instance when Gripper G2 is mounted."""
        return self._g2_controller

    @property
    def bio_g2_controller(self) -> BioGripperG2Controller | None:
        """Calibrated Bio Gripper G2 controller instance when Bio Gripper G2 is mounted."""
        return self._bio_g2_controller

    @property
    def robotiq_controller(self) -> RobotiqController | None:
        """Calibrated Robotiq 2F-85 / 2F-140 controller instance when mounted."""
        return self._robotiq_controller

    # -- force/torque sensor -----------------------------------------------
    @property
    def has_ft_sensor(self) -> bool:
        """Whether an AI1500 6-axis force/torque sensor is present in the model."""
        return self._ft_sensor is not None

    @property
    def ft_sensor(self) -> AI1500Reader | None:
        """Attached AI1500Reader instance, or None when no sensor is present."""
        return self._ft_sensor

    @property
    def ft_sensor_reading(self) -> SensorReading | None:
        """Most recent 6-axis sensor reading, or None when no sensor is present."""
        return self._ft_sensor_last_reading

    def _update_ft_sensor(self, *, reset: bool = False, zero: bool = False) -> SensorReading:
        if self._ft_sensor is None:
            raise NotImplementedError("This robot has no force/torque sensor")
        dofs = self._arm_dof_ids
        prev_applied: np.ndarray | None = None
        if dofs.size:
            # Match _step()'s gravity-compensated arm state so mj_forward does not
            # evaluate F/T readings as if the arm were free-falling without compensation.
            prev_applied = np.array(self.data.qfrc_applied[dofs], dtype=np.float64, copy=True)
            mujoco.mj_forward(self.model, self.data)
            self.data.qfrc_applied[dofs] = prev_applied + self.data.qfrc_bias[dofs]
        try:
            if zero:
                self._ft_sensor.zero()
            if reset:
                self._ft_sensor.reset()
            reading = self._ft_sensor.update()
        finally:
            if dofs.size and prev_applied is not None:
                self.data.qfrc_applied[dofs] = prev_applied
        self._ft_sensor_last_reading = reading
        return reading

    def get_ft_sensor_reading(self) -> SensorReading:
        """Refresh and return the current 6-axis force/torque sensor reading."""
        return self._update_ft_sensor()

    def reset_ft_sensor(self) -> SensorReading:
        """Reset the 200 Hz sample schedule and take an immediate reading."""
        return self._update_ft_sensor(reset=True)

    def zero_ft_sensor(self) -> SensorReading:
        """Tare the F/T sensor at the current state so ``ext`` reads zero."""
        return self._update_ft_sensor(reset=True, zero=True)

    @property
    def gripper_control_output(self) -> ControlOutput | BioG2ControlOutput | None:
        """Most recent control output from the calibrated G2, Bio G2, or Robotiq controller."""
        if self._g2_last_output is not None:
            return self._g2_last_output
        if self._robotiq_last_output is not None:
            return self._robotiq_last_output
        return self._bio_g2_last_output

    @property
    def gripper_actuator_id(self) -> int | None:
        """Actuator index of the attached gripper, or ``None`` if none is present."""
        return self._gripper_actuator_id

    @property
    def gripper_ctrl_range(self) -> tuple[float, float] | None:
        """Actuator control range ``(lo, hi)`` of the attached gripper, or ``None``."""
        if self._gripper_ctrl_range is None:
            return None
        return (float(self._gripper_ctrl_range[0]), float(self._gripper_ctrl_range[1]))

    @property
    def gripper_qpos(self) -> np.ndarray:
        """Non-arm joint positions (e.g. gripper mechanism joints), copied as 1-D array."""
        if self._n_arm_qpos == 0:
            return self.data.qpos.copy()
        mask = np.ones(self.model.nq, dtype=bool)
        mask[self._arm_qpos_ids] = False
        return self.data.qpos[mask].copy()

    def gripper_wait_duration(self) -> float:
        """Recommended settle duration in seconds for the current gripper command."""
        return self._g2_wait_duration()

    def get_gripper_position(self) -> float:
        """Current gripper target (0.0 = fully open, 1.0 = fully closed)."""
        if not self.has_gripper:
            raise NotImplementedError("This robot has no gripper")
        if (
            self._g2_controller is not None
            or self._bio_g2_controller is not None
            or self._robotiq_controller is not None
        ) and self._gripper_spec is not None:
            return gap_to_position(self._gripper_spec, self.get_gripper_gap())
        ctrl = self.data.ctrl[self._gripper_actuator_id]
        span = self._gripper_close_ctrl - self._gripper_open_ctrl
        if abs(span) < 1e-12:
            return 0.0
        return float(np.clip((ctrl - self._gripper_open_ctrl) / span, 0.0, 1.0))

    def _init_four_bar_servo(
        self,
        spec: GripperSpec,
        drive_to_gap_fn: Callable[[float], float],
        gap_to_drive_fn: Callable[[float], float],
        build_servo_fn: Callable[[float], tuple[Any, Any]],
    ) -> tuple[int, int, Any, Any] | None:
        if self._gripper_actuator_id is None or not spec.drive_joint_name:
            return None
        drv_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, spec.drive_joint_name)
        if drv_jnt < 0:
            return None
        qpos_adr = int(self.model.jnt_qposadr[drv_jnt])
        dof_adr = int(self.model.jnt_dofadr[drv_jnt])
        # Allow controller integral preload + velocity feedforward bias beyond nominal stroke range.
        self.model.actuator_ctrllimited[self._gripper_actuator_id] = 0
        init_q = float(self.data.qpos[qpos_adr])
        init_gap_mm = drive_to_gap_fn(init_q) * 1000.0
        servo_model, controller = build_servo_fn(init_gap_mm)
        controller.command(init_gap_mm, speed_percent=100.0, force_percent=100.0)
        limit = float(controller.torque_limit_nm[0])
        self.model.actuator_forcerange[self._gripper_actuator_id] = (-limit, limit)
        self.data.ctrl[self._gripper_actuator_id] = gap_to_drive_fn(init_gap_mm / 1000.0)
        return qpos_adr, dof_adr, servo_model, controller

    def _command_four_bar_servo(
        self,
        controller: Any,
        gap_m: float,
        speed_percent: float | None,
        force_percent: float | None,
        gap_to_drive_fn: Callable[[float], float],
    ) -> None:
        spd, frc = self._resolve_gripper_speed_force(
            float(controller.speed_percent[0]),
            float(controller.force_percent[0]),
            speed_percent,
            force_percent,
        )
        controller.command(gap_m * 1000.0, speed_percent=spd, force_percent=frc)
        limit = float(controller.torque_limit_nm[0])
        self.model.actuator_forcerange[self._gripper_actuator_id] = (-limit, limit)
        if spd > 0.0:
            self.data.ctrl[self._gripper_actuator_id] = gap_to_drive_fn(gap_m)

    def _resolve_gripper_speed_force(
        self,
        cur_speed: float,
        cur_force: float,
        speed_percent: float | None,
        force_percent: float | None,
    ) -> tuple[float, float]:
        if speed_percent is None:
            spd = self._last_active_gripper_speed_percent if cur_speed <= 0.0 else cur_speed
        else:
            spd = checked(speed_percent, 0.0, 100.0, "speed_percent")
            if spd > 0.0:
                self._last_active_gripper_speed_percent = spd
        if force_percent is None:
            frc = cur_force
        else:
            frc_min = self._gripper_spec.force_percent_min if self._gripper_spec is not None else 1.0
            frc = checked(force_percent, frc_min, 100.0, "force_percent")
        return spd, frc

    def set_gripper(
        self,
        pos: float,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        """Set gripper target (0.0 = fully open, 1.0 = fully closed).

        In simulation, Gripper G2, Bio Gripper G2, and Robotiq 2F-85/2F-140 pause jaw motion
        when ``speed_percent=0`` while holding contact preload, and automatically resume at
        the last positive speed when ``speed_percent=None``; other grippers reject ``speed_percent=0``.
        """
        if not self.has_gripper:
            raise NotImplementedError("This robot has no gripper")
        self._assert_no_collision_latch("set_gripper")
        pos_f = checked(pos, -math.inf, math.inf, "pos")
        pos_clamped = float(np.clip(pos_f, 0.0, 1.0))
        if (
            self._gripper_spec is not None
            and self._gripper_spec.has_calibrated_sim_servo
            and (
                self._g2_controller is not None
                or self._bio_g2_controller is not None
                or self._robotiq_controller is not None
            )
        ):
            gap_m = position_to_gap(self._gripper_spec, pos_clamped)
            self.set_gripper_gap(gap_m, speed_percent=speed_percent, force_percent=force_percent)
            return
        if speed_percent is not None:
            spd_f = checked(speed_percent, 0.0, 100.0, "speed_percent")
            if spd_f == 0.0 and not (
                self._gripper_spec is not None and self._gripper_spec.sim_supports_zero_speed_pause
            ):
                label = self._gripper_spec.name if self._gripper_spec is not None else "gripper"
                raise ValueError(
                    f"{label} simulation backend does not support speed_percent=0 pause semantics"
                )
        if force_percent is not None:
            checked(force_percent, 0.0, 100.0, "force_percent")
        target_ctrl = self._gripper_open_ctrl + pos_clamped * (self._gripper_close_ctrl - self._gripper_open_ctrl)
        self.data.ctrl[self._gripper_actuator_id] = target_ctrl

    def get_gripper_gap(self, *, measured: bool = False) -> float:
        """Finger gap in meters: the commanded target, or the physical pad gap when ``measured``."""
        spec = self._require_jaw()
        if measured:
            return self._measured_gripper_gap(spec)
        if self._g2_controller is not None:
            return float(self._g2_controller.position_mm[0] / 1000.0)
        if self._robotiq_controller is not None:
            return float(self._robotiq_controller.position_mm[0] / 1000.0)
        if self._bio_g2_controller is not None:
            return float(self._bio_g2_controller.position_mm / 1000.0)
        return position_to_gap(spec, self.get_gripper_position())

    def _measured_gripper_gap(self, spec: GripperSpec) -> float:
        if self._g2_controller is not None:
            return measured_g2_pad_gap_mm(self.model, self.data) / 1000.0
        if self._robotiq_controller is not None:
            return measured_robotiq_pad_gap_mm(self.model, self.data, spec.name) / 1000.0
        if self._bio_g2_controller is not None or spec.name == "bio_gripper_g2":
            return measured_bio_g2_gap_m(self.model, self.data)
        if (
            self._gripper_actuator_id is not None
            and int(self.model.actuator_trntype[self._gripper_actuator_id]) == int(mujoco.mjtTrn.mjTRN_JOINT)
        ):
            jnt_id = int(self.model.actuator_trnid[self._gripper_actuator_id, 0])
            drive_qpos = float(self.data.qpos[int(self.model.jnt_qposadr[jnt_id])])
        elif self._n_arm_qpos < self.model.nq:
            drive_qpos = float(self.data.qpos[self._n_arm_qpos])
        else:
            drive_qpos = 0.0
        return drive_to_gap(
            spec,
            drive_qpos,
            open_ctrl=self._gripper_open_ctrl,
            close_ctrl=self._gripper_close_ctrl,
        )

    def set_gripper_gap(
        self,
        gap_m: float,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        """Command a finger gap in meters for simulation grippers.

        In simulation, Gripper G2, Bio Gripper G2, and Robotiq 2F-85/2F-140 pause jaw motion
        when ``speed_percent=0`` while holding contact preload, and resume at the last positive
        speed when ``speed_percent`` is omitted; uncalibrated jaws reject ``speed_percent=0``.
        """
        if self.gripper_kind == "vacuum":
            raise NotImplementedError("vacuum gripper has no jaw gap")
        spec = self._require_jaw()
        self._assert_no_collision_latch("set_gripper_gap")
        gap_f = checked(gap_m, -math.inf, math.inf, "gap_m")
        norm_pos = gap_to_position(spec, gap_f)
        if self._g2_controller is not None and self._gripper_actuator_id is not None:
            self._command_four_bar_servo(
                self._g2_controller,
                gap_f,
                speed_percent,
                force_percent,
                gripper_g2_gap_m_to_sim_drive,
            )
            return
        if self._robotiq_controller is not None and self._gripper_actuator_id is not None:
            self._command_four_bar_servo(
                self._robotiq_controller,
                gap_f,
                speed_percent,
                force_percent,
                lambda g, _n=spec.name: robotiq_gap_m_to_sim_drive(_n, g),
            )
            return
        if self._bio_g2_controller is not None:
            spd, frc = self._resolve_gripper_speed_force(
                float(self._bio_g2_controller.speed_percent),
                float(self._bio_g2_controller.force_percent),
                speed_percent,
                force_percent,
            )
            self._bio_g2_controller.command(gap_f * 1000.0, speed_percent=spd, force_percent=frc)
            return
        self.set_gripper(norm_pos, speed_percent=speed_percent, force_percent=force_percent)

    def bilateral_finger_contact(self, object_body: str) -> bool:
        """Whether both finger pads touch ``object_body``."""
        spec = self._require_jaw()
        return bilateral_finger_contact(self.model, self.data, spec, object_body)

    def require_bilateral_contact(self, object_body: str) -> None:
        """Raise GraspError unless both finger pads touch ``object_body``."""
        spec = self._require_jaw()
        require_bilateral_contact(self.model, self.data, spec, object_body)

    def cup_contact(self, object_body: str) -> bool:
        """Whether the vacuum cup touches ``object_body``."""
        if self.gripper_kind != "vacuum" or self._gripper_spec is None:
            raise NotImplementedError("This robot has no vacuum cup")
        return bodies_in_contact(
            self.model, self.data, self._gripper_spec.cup_body, object_body,
        )


    def _g2_wait_duration(self) -> float:
        if self._g2_controller is not None:
            spd_mm_s = float(self._g2_controller.requested_speed_mm_s[0])
            if spd_mm_s <= 0.0:
                return 0.5
            travel_mm = abs(float(self._g2_controller.position_mm[0] - self._g2_controller.reference_gap_mm[0]))
            return max(0.5, travel_mm / spd_mm_s + 0.12)
        if self._robotiq_controller is not None:
            spd_mm_s = float(self._robotiq_controller.requested_speed_mm_s[0])
            if spd_mm_s <= 0.0:
                return 0.5
            travel_mm = abs(
                float(self._robotiq_controller.position_mm[0] - self._robotiq_controller.reference_gap_mm[0])
            )
            return max(0.5, travel_mm / spd_mm_s + 0.12)
        if self._bio_g2_controller is not None:
            if self._bio_g2_controller.paused or self._bio_g2_controller.speed_mm_s <= 0.0:
                return 0.5
            gap_spd_mm_s = 2.0 * float(self._bio_g2_controller.speed_mm_s)
            travel_mm = abs(
                float(self._bio_g2_controller.position_mm - bio_g2_q_to_gap(self._bio_g2_controller.reference_q_m))
            )
            return max(0.5, travel_mm / gap_spd_mm_s + 0.12)
        return 0.5

    def open_gripper(
        self,
        wait: bool = True,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        """Fully open the gripper."""
        if not self.has_gripper:
            raise NotImplementedError("This robot has no gripper")
        self._assert_no_collision_latch("open_gripper")
        if speed_percent is None and force_percent is None:
            self.set_gripper(0.0)
        else:
            self.set_gripper(0.0, speed_percent=speed_percent, force_percent=force_percent)
        if wait:
            self.settle(self._g2_wait_duration())

    def close_gripper(
        self,
        wait: bool = True,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        """Fully close the gripper."""
        if not self.has_gripper:
            raise NotImplementedError("This robot has no gripper")
        self._assert_no_collision_latch("close_gripper")
        if speed_percent is None and force_percent is None:
            self.set_gripper(1.0)
        else:
            self.set_gripper(1.0, speed_percent=speed_percent, force_percent=force_percent)
        if wait:
            self.settle(self._g2_wait_duration())

    # -- misc --------------------------------------------------------------

    def close(self) -> None:
        """Close the viewer if one is open."""
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
