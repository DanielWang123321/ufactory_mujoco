"""Closed-loop MuJoCo, CLI, and XArmRobot safety tests for C31 collision monitoring."""

from __future__ import annotations

import copy
import json
import math
import warnings
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
from _helpers import SYNTHETIC_XARM6_SN, synthetic_calibration_path

from ufactory_mujoco import (
    ERROR_COLLISION,
    ArmCollisionMonitorConfig,
    ArmDynamics,
    CollisionMonitorError,
    CollisionWarning,
    RailSimulation,
    SafetyGateError,
    SimRobot,
    TorqueOverloadWarning,
    XArmRobot,
    attach_payload,
    compose_spec,
    load_model,
    load_task_config,
)
from ufactory_mujoco._sim_step import step_with_arm_feedforward
from ufactory_mujoco.cli import main as cli_main
from ufactory_mujoco.joint_dynamics import (
    PROFILE_COMPENSATED,
    PROFILE_RAW,
    JointDynamicsSelection,
)
from ufactory_mujoco.safety import authorize_real_motion
from ufactory_mujoco.tasks import _common as tasks_common
from ufactory_mujoco.tasks import dynamics as dynamics_task
from ufactory_mujoco.tasks._common import TASK_START
from ufactory_mujoco.tasks.pick_place import run_pick_place


def _xarm6_with_obstacle_spec(
    *,
    pos: tuple[float, float, float] = (0.35, 0.20, 0.35),
    size: tuple[float, float, float] = (0.08, 0.08, 0.40),
    fixed: bool = True,
    density: float = 10000.0,
) -> mujoco.MjSpec:
    spec = compose_spec("xarm6")
    body = spec.worldbody.add_body(name="obstacle", pos=list(pos))
    if not fixed:
        body.add_freejoint(name="obstacle_free")
    geom = body.add_geom(name="obs_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(size))
    geom.density = density
    geom.friction = [0.8, 0.005, 0.0001]
    return spec


def _make_collision_free_goal(robot: str) -> np.ndarray:
    if robot == "lite6":
        return np.array([0.35, 0.35, 0.55, 0.25, 0.35, -0.25])
    if robot == "xarm5":
        return np.array([0.35, -0.45, -0.45, 0.30, -0.25])
    if robot == "xarm7":
        return np.array([0.35, -0.45, 0.20, 0.45, 0.25, 0.30, -0.25])
    return np.array([0.35, -0.45, -0.45, 0.35, 0.25, 0.30])


@pytest.mark.parametrize("profile", [PROFILE_COMPENSATED, PROFILE_RAW])
@pytest.mark.parametrize("arm", ["lite6", "xarm5", "xarm6", "xarm7", "uf850"])
def test_freespace_motion_zero_false_c31_triggers(arm: str, profile: str) -> None:
    sel = JointDynamicsSelection(profile=profile)
    with SimRobot(
        arm,
        joint_dynamics=sel,
        overload_mode="ignore",
        collision_sensitivity=5,
    ) as robot:
        assert robot.collision_sensitivity == 5
        q_goal = _make_collision_free_goal(arm)
        robot.move_joints(q_goal, duration=0.8)
        assert not robot.collision_monitor.is_latched
        assert robot.collision_monitor.error_code == 0
        assert np.max(robot.collision_monitor.detector.credits) == pytest.approx(0.0)


@pytest.mark.parametrize("sensitivity", [3, 5])
def test_xarm6_g2_pick_place_zero_false_c31_triggers(sensitivity: int) -> None:
    cfg = load_task_config(preset=("pick_place", "xarm6"))
    with SimRobot(
        cfg.scene_spec(),
        start=TASK_START,
        collision_sensitivity=sensitivity,
    ) as robot:
        results = run_pick_place(robot, cfg, cycles=1)
        assert len(results) == 1
        assert results[0]["cube_lifted"] is True
        assert results[0]["place_error_mm"] < 50.0
        assert not robot.collision_monitor.is_latched
        assert np.max(robot.collision_monitor.detector.credits) == pytest.approx(0.0)


def test_rail_simulation_zero_false_positives_and_obstacle_trigger() -> None:
    with RailSimulation(arm="xarm6", collision_sensitivity=3) as sim:
        assert sim.collision_sensitivity == 3
        report = sim.move_to(250.0, speed_mm_s=400.0)
        assert report["settled"] is True
        assert not sim.collision_monitor.is_latched
        assert np.max(sim.collision_monitor.detector.credits) == pytest.approx(0.0)

    # Rail-mounted xArm6 hitting a fixed obstacle placed along its swept path (arm sits at -90 deg on AL0700).
    spec = compose_spec(arm="xarm6", linear_motor=True, scene=True)
    obs = spec.worldbody.add_body(name="rail_obstacle", pos=[0.23, -0.42, 0.35])
    obs.add_geom(name="rail_obs_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.08, 0.08, 0.35])
    q_start = np.array([0.0, 0.3, -0.8, 0.0, 0.0, 0.0])
    with RailSimulation(spec, collision_sensitivity=3, collision_rebound=True, overload_mode="ignore") as sim:
        for i in range(6):
            jname = f"joint{i + 1}"
            jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            sim.data.qpos[int(sim.model.jnt_qposadr[jid])] = q_start[i]
            sim.set_arm_target_rad(jname, float(q_start[i]))
        mujoco.mj_forward(sim.model, sim.data)

        dt = float(sim.model.opt.timestep)
        n_steps = int(round(1.0 / dt))
        triggered: CollisionMonitorError | None = None
        for k in range(1, n_steps + 1):
            s = k / n_steps
            s5 = 10 * s**3 - 15 * s**4 + 6 * s**5
            sim.set_arm_target_rad("joint1", float(q_start[0] + 1.2 * s5))
            try:
                sim.step()
            except CollisionMonitorError as exc:
                triggered = exc
                break
        assert triggered is not None
        assert triggered.error_code == ERROR_COLLISION == 31
        assert sim.collision_monitor.is_latched
        assert sim.collision_monitor.latched_rebounded is True
        sim.reset()
        assert not sim.collision_monitor.is_latched
        assert sim.collision_monitor.error_code == 0


def test_default_sensitivity_zero_has_no_dynamics_clone() -> None:
    with SimRobot("xarm6") as robot:
        assert robot.collision_sensitivity == 0
        assert not robot.collision_monitor.active
        assert robot.collision_monitor._dyn_model is None
        robot.step()
        assert robot.collision_monitor._dyn_model is None


@pytest.mark.parametrize("fixed_obstacle", [True, False])
def test_obstacle_impact_triggers_c31_and_rebound_unloads_contact(fixed_obstacle: bool) -> None:
    q_start = np.array([0.0, 0.3, -0.8, 0.0, 0.0, 0.0])
    q_goal = q_start + np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    obs_spec = _xarm6_with_obstacle_spec(
        pos=(0.35, 0.20, 0.35) if fixed_obstacle else (0.35, 0.20, 0.20),
        size=(0.08, 0.08, 0.40) if fixed_obstacle else (0.08, 0.08, 0.20),
        fixed=fixed_obstacle,
        density=10000.0,
    )

    with SimRobot(
        obs_spec,
        start=q_start,
        overload_mode="ignore",
        collision_sensitivity=3,
        collision_rebound=True,
    ) as robot:
        with pytest.raises(CollisionMonitorError) as exc_info:
            robot.move_joints(q_goal, duration=1.0)
        err = exc_info.value
        assert err.error_code == ERROR_COLLISION == 31
        assert err.result.triggered is True
        assert err.result.rebound_joint is not None
        assert err.result.rebound_direction in (-1.0, 1.0)
        assert robot.collision_monitor.is_latched
        assert robot.collision_monitor.latched_rebounded is True
        # Contact force unloaded or reduced along rebound direction
        ev = robot.last_collision_event
        assert ev is not None
        assert ev["error_code"] == 31
        assert ev["rebound_enabled"] is True

    # Negative control: sensitivity=0 never triggers C31 on the same obstacle.
    with SimRobot(obs_spec, start=q_start, overload_mode="ignore", collision_sensitivity=0) as robot_off:
        robot_off.move_joints(q_goal, duration=0.8)
        assert not robot_off.collision_monitor.is_latched


def test_rebound_moves_joint_in_rebound_direction_and_reduces_torque() -> None:
    # Sliding heavy obstacle placed in front of outstretched arm; capture pre-rebound torque via on_trigger.
    q_start = np.array([0.0, 0.3, -0.8, 0.0, 0.0, 0.0])
    q_goal = q_start + np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    obs_spec = _xarm6_with_obstacle_spec(pos=(0.35, 0.20, 0.20), size=(0.08, 0.08, 0.20), fixed=False)
    captured: dict[str, float | int] = {}

    def _on_trigger(res) -> None:
        rj = int(res.rebound_joint)
        captured["rj"] = rj
        captured["q_before"] = float(robot.data.qpos[rj])
        captured["dir"] = float(res.rebound_direction)
        captured["tau_before"] = float(abs(res.tau_measured_nm[rj]))

    cfg = ArmCollisionMonitorConfig(sensitivity=3, rebound_enabled=True, rebound_angle_rad=0.05, rebound_duration_s=0.1)
    with SimRobot(obs_spec, start=q_start, overload_mode="ignore", collision_monitor_config=cfg) as robot:
        robot.collision_monitor._on_trigger = _on_trigger
        with pytest.raises(CollisionMonitorError):
            robot.move_joints(q_goal, duration=1.0)
        rj = int(captured["rj"])
        q_after = float(robot.data.qpos[rj])
        tau_after = float(abs(robot.data.qfrc_actuator[rj]))
        assert (q_after - float(captured["q_before"])) * float(captured["dir"]) > 0.005
        assert tau_after < float(captured["tau_before"])


def test_ultra_low_speed_pressing_suppressed_by_speed_gate() -> None:
    q_start = np.array([0.0, 0.3, -0.8, 0.0, 0.0, 0.0])
    obs_spec = _xarm6_with_obstacle_spec(pos=(0.35, 0.20, 0.35), size=(0.08, 0.08, 0.40), fixed=True)
    # First locate joint1 contact angle with C31 disabled.
    with SimRobot(obs_spec, start=q_start, overload_mode="ignore", collision_sensitivity=0) as probe:
        dt = float(probe.model.opt.timestep)
        q_contact = None
        for k in range(1, 500):
            probe.data.ctrl[0] = q_start[0] + 0.002 * k
            probe.step()
            if probe.data.ncon > 0:
                q_contact = float(probe.data.qpos[0])
                break
        assert q_contact is not None

    # Creep at 0.005 rad/s (< 0.01 rad/s gate) past contact so residual builds > 15 Nm while credits stay 0.
    q_near = q_start.copy()
    q_near[0] = q_contact - 0.001
    with SimRobot(obs_spec, start=q_near, overload_mode="ignore", collision_sensitivity=3) as robot:
        dt = float(robot.model.opt.timestep)
        max_diff = 0.0
        for k in range(1, 2000):
            robot.data.ctrl[0] = q_near[0] + 0.005 * (k * dt)
            robot.step()
            last = robot.collision_monitor.last_result
            assert last is not None
            assert not last.triggered
            assert float(last.credits[0]) == 0.0
            max_diff = max(max_diff, float(last.tau_diff_nm[0]))
        assert max_diff > 15.0


def test_set_tcp_load_matches_attach_payload_and_detects_unmodeled_payload() -> None:
    sel = JointDynamicsSelection(profile=PROFILE_COMPENSATED)
    com = [0.01, -0.02, 0.05]
    mass = 4.0

    # Numerical equivalence: parallel-axis set_tcp_load vs attach_payload
    ref_dyn = ArmDynamics("xarm6", payload=(mass, com), joint_dynamics=sel)
    with SimRobot("xarm6", joint_dynamics=sel, collision_sensitivity=3) as robot:
        mon = robot.collision_monitor
        mon.set_tcp_load(mass, com)
        mon._ensure_dynamics_model()
        assert mon._dyn_model is not None and mon._dyn_data is not None
        rng = np.random.default_rng(7)
        for _ in range(10):
            q = rng.uniform(-0.8, 0.8, size=6)
            qd = rng.uniform(-1.0, 1.0, size=6)
            qdd = rng.uniform(-2.0, 2.0, size=6)
            tau_ref = ref_dyn.inverse_dynamics(q, qd, qdd)
            d = mon._dyn_data
            d.qpos[:6] = q
            d.qvel[:6] = qd
            d.qacc[:6] = qdd
            d.qfrc_applied[:] = 0.0
            d.ctrl[:] = 0.0
            mujoco.mj_inverse(mon._dyn_model, d)
            np.testing.assert_allclose(d.qfrc_inverse[:6], tau_ref, rtol=0.0, atol=1e-9)

        # Restoring mass=0 returns exact unloaded inverse dynamics.
        unloaded_dyn = ArmDynamics("xarm6", joint_dynamics=sel)
        mon.set_tcp_load(0.0, [0.0, 0.0, 0.0])
        q = np.array([0.1, 0.4, -0.5, 0.2, 0.3, -0.1])
        d.qpos[:6] = q
        d.qvel[:] = 0.0
        d.qacc[:] = 0.0
        mujoco.mj_inverse(mon._dyn_model, d)
        np.testing.assert_allclose(d.qfrc_inverse[:6], unloaded_dyn.gravity(q), rtol=0.0, atol=1e-10)

    # Positive case: physical 4 kg payload against nominal 0 kg model triggers C31 (keep link6 well above floor).
    phys_model = attach_payload("xarm6", mass, com, joint_dynamics=sel)
    q0 = np.array([0.0, 0.1, -0.3, 0.0, 0.0, 0.0])
    q1 = np.array([0.0, 0.6, -0.6, 0.0, 0.0, 0.0])
    with SimRobot(
        phys_model,
        start=q0,
        joint_dynamics=None,
        overload_mode="ignore",
        collision_sensitivity=3,
        collision_dynamics_model="xarm6",
    ) as robot_mismatch:
        with pytest.raises(CollisionMonitorError) as exc_info:
            robot_mismatch.move_joints(q1, duration=1.5)
        assert exc_info.value.error_code == ERROR_COLLISION == 31

    # Negative control: informing nominal monitor of the 4 kg payload yields zero false triggers.
    with SimRobot(
        phys_model,
        start=q0,
        joint_dynamics=None,
        overload_mode="ignore",
        collision_sensitivity=3,
        collision_dynamics_model="xarm6",
    ) as robot_modeled:
        robot_modeled.collision_monitor.set_tcp_load(mass, com)
        robot_modeled.move_joints(q1, duration=1.5)
        assert not robot_modeled.collision_monitor.is_latched
        assert np.max(robot_modeled.collision_monitor.detector.credits) == pytest.approx(0.0)


def test_latch_gates_reset_rebound_lock_hook_isolation_and_modes() -> None:
    q_start = np.array([0.0, 0.3, -0.8, 0.0, 0.0, 0.0])
    q_goal = q_start + np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    obs_spec = _xarm6_with_obstacle_spec()

    class _HookBoom(RuntimeError):
        pass

    def _boom(_res) -> None:
        raise _HookBoom("hook failure")

    cfg = ArmCollisionMonitorConfig(
        sensitivity=3, rebound_enabled=True, rebound_angle_rad=0.05, rebound_duration_s=0.05
    )
    with SimRobot(obs_spec, start=q_start, overload_mode="ignore", collision_monitor_config=cfg) as robot:
        robot.collision_monitor._on_trigger = _boom
        with pytest.raises(CollisionMonitorError) as exc_info:
            robot.move_joints(q_goal, duration=1.0)
        assert isinstance(exc_info.value.on_trigger_error, _HookBoom)
        assert robot.collision_monitor.is_latched
        assert robot.collision_monitor.latched_rebounded is True

        # Subsequent motion commands are gated by the latch.
        for fn in (
            lambda: robot.step(),
            lambda: robot.set_joint_positions(q_start),
            lambda: robot.move_joints(q_start, duration=0.2),
            lambda: robot.settle(0.1),
        ):
            with pytest.raises(CollisionMonitorError):
                fn()

        # reset() clears credits but MUST preserve latch and single-shot rebound lock.
        robot.collision_monitor.reset()
        assert robot.collision_monitor.is_latched
        assert robot.collision_monitor.latched_rebounded is True
        step_calls = 0

        def _count_step() -> None:
            nonlocal step_calls
            step_calls += 1

        robot.collision_monitor.execute_rebound(
            robot.data,
            step_fn=_count_step,
            dt_s=float(robot.model.opt.timestep),
            result=exc_info.value.result,
        )
        assert step_calls == 0

        # clean_collision_error() releases the latch so motion can resume.
        robot.clean_collision_error()
        assert not robot.collision_monitor.is_latched
        robot.set_joint_positions(q_start)

    # mode="warn" emits one CollisionWarning without raising, and coexists with ArmTorqueMonitor.
    cfg_warn = ArmCollisionMonitorConfig(sensitivity=3, mode="warn")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", CollisionWarning)
        warnings.simplefilter("always", TorqueOverloadWarning)
        with SimRobot(obs_spec, start=q_start, overload_mode="warn", collision_monitor_config=cfg_warn) as robot_w:
            robot_w.move_joints(q_goal, duration=1.0)
            assert robot_w.collision_monitor.is_latched
            col_warns = [w for w in caught if issubclass(w.category, CollisionWarning)]
            assert len(col_warns) == 1

    # mode="record" records collision silently without warnings or exceptions.
    cfg_rec = ArmCollisionMonitorConfig(sensitivity=3, mode="record")
    with warnings.catch_warnings(record=True) as caught_r:
        warnings.simplefilter("always", CollisionWarning)
        with SimRobot(obs_spec, start=q_start, overload_mode="ignore", collision_monitor_config=cfg_rec) as robot_r:
            robot_r.move_joints(q_goal, duration=1.0)
            assert robot_r.collision_monitor.is_latched
            assert robot_r.last_collision_event is not None
            assert robot_r.last_collision_event["error_code"] == 31
            assert [w for w in caught_r if issubclass(w.category, CollisionWarning)] == []


def test_cli_collision_flags_reports_and_hardware_rejection(tmp_path: Path) -> None:
    # Reject --collision-sensitivity / --collision-rebound in hardware/controller modes.
    for cmd in ("pick-place", "box-pack"):
        with pytest.raises(SystemExit) as sys_exc1:
            cli_main([cmd, "--mode", "sdk-sim", "--collision-sensitivity", "3"])
        assert sys_exc1.value.code == 2
        with pytest.raises(SystemExit) as sys_exc2:
            cli_main([cmd, "--mode", "real", "--collision-rebound"])
        assert sys_exc2.value.code == 2
    with pytest.raises(SystemExit) as sys_exc:
        cli_main(["dynamics", "--mode", "real-read-only", "--collision-sensitivity", "3"])
    assert sys_exc.value.code == 2

    # dynamics --mode sim passes with --collision-sensitivity 3
    dyn_report = tmp_path / "dyn.json"
    with pytest.raises(SystemExit) as dyn_exc:
        cli_main([
            "dynamics", "--robot", "xarm6", "--headless", "--collision-sensitivity", "3", "--report", str(dyn_report)
        ])
    assert dyn_exc.value.code == 0
    dyn_data = json.loads(dyn_report.read_text(encoding="utf-8"))
    assert dyn_data["success"] is True

    # pick-place preserves full JSON report when CollisionMonitorError interrupts execution.
    pp_report = tmp_path / "pp_c31.json"

    class _InterruptingSimRobot(SimRobot):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._trip_steps = 0

        def _step(self):
            self._trip_steps += 1
            if self._trip_steps == 5:
                from ufactory_mujoco.collision_detection import CollisionCheckResult

                res = CollisionCheckResult(
                    triggered=True,
                    error_code=ERROR_COLLISION,
                    sensitivity=self.collision_sensitivity,
                    tau_theory_nm=np.zeros(self.n_arm),
                    tau_measured_nm=np.full(self.n_arm, 30.0),
                    tau_diff_nm=np.full(self.n_arm, 30.0),
                    credits=np.full(self.n_arm, 30.0),
                    trigger_joint=0,
                    rebound_joint=0,
                    rebound_direction=-1.0,
                    max_tau_diff_joint=0,
                    max_credit_joint=0,
                    active_levels=(1,) * self.n_arm,
                    message="synthetic C31 collision",
                )
                raise CollisionMonitorError(res, step=5, sim_time=0.01, phase="approach")
            super()._step()

    with patch("ufactory_mujoco.tasks.pick_place.SimRobot", _InterruptingSimRobot):
        with pytest.raises(SystemExit) as pp_exc:
            cli_main([
                "pick-place", "--robot", "xarm6", "--headless",
                "--collision-sensitivity", "3", "--report", str(pp_report),
            ])
    assert pp_exc.value.code == 1
    pp_data = json.loads(pp_report.read_text(encoding="utf-8"))
    assert pp_data["ok"] is False
    assert pp_data["success"] is False
    assert pp_data["completed"] is False
    assert pp_data["preflight_ok"] is True
    assert pp_data["error_code"] == 31
    assert pp_data["collision_event"]["error_code"] == 31
    assert pp_data["collision_event"]["message"] == "synthetic C31 collision"


def test_dynamics_run_checks_preserves_collision_event_on_interrupt() -> None:
    from ufactory_mujoco.collision_detection import CollisionCheckResult

    class _TripMonitored(dynamics_task.MonitoredSimRobot):
        def _step(self):
            res = CollisionCheckResult(
                triggered=True,
                error_code=ERROR_COLLISION,
                sensitivity=self.collision_sensitivity,
                tau_theory_nm=np.zeros(self.n_arm),
                tau_measured_nm=np.full(self.n_arm, 25.0),
                tau_diff_nm=np.full(self.n_arm, 25.0),
                credits=np.full(self.n_arm, 30.0),
                trigger_joint=0,
                rebound_joint=0,
                rebound_direction=1.0,
                max_tau_diff_joint=0,
                max_credit_joint=0,
                active_levels=(1,) * self.n_arm,
                message="synthetic dynamics C31",
            )
            raise CollisionMonitorError(res, step=1, sim_time=0.002)

    with patch("ufactory_mujoco.tasks.dynamics.MonitoredSimRobot", _TripMonitored):
        rep = dynamics_task.run_checks("xarm6", samples=4, seed=0, viewer=False, collision_sensitivity=3)
    assert rep["success"] is False
    assert rep["completed"] is False
    assert rep["error_code"] == 31
    assert rep["motion"]["collision_event"]["error_code"] == 31


def test_xarm_robot_collision_sensitivity_and_rebound_gates() -> None:
    calib_path = synthetic_calibration_path("xarm6", serial_number=SYNTHETIC_XARM6_SN)

    class _MinimalArm:
        def __init__(self, *, use_rpc: bool = True, rpc_code: int = 0, report_type: str = "rich") -> None:
            self.connected = True
            self.axis = 6
            self.device_type = 6
            self.serial_number = SYNTHETIC_XARM6_SN
            self.error_code = 0
            self.warn_code = 0
            self.state = 2
            self.mode = 0
            self.tcp_offset = [0.0] * 6
            self.tcp_load = [0.0, [0.0, 0.0, 0.0]]
            self.report_type = report_type
            self.collision_sensitivity = 2
            self.is_collision_rebound = False
            self._use_rpc = use_rpc
            self._rpc_code = rpc_code
            self.writes: list[tuple[str, object]] = []
            if use_rpc:
                self.get_collision_sensitivity = self._get_cs
                self.get_collision_rebound = self._get_cr

        def _get_cs(self):
            return (self._rpc_code, self.collision_sensitivity)

        def _get_cr(self):
            return (self._rpc_code, 1 if self.is_collision_rebound else 0)

        def get_robot_sn(self):
            return (0, self.serial_number)

        def get_err_warn_code(self):
            return (0, [self.error_code, self.warn_code])

        def get_state(self):
            return (0, self.state)

        def get_tcp_offset(self, is_radian=True):
            return (0, list(self.tcp_offset))

        def get_tcp_load(self):
            return (0, list(self.tcp_load))

        def get_ft_sensor_enable(self):
            return (0, 0)

        def get_servo_angle(self, is_radian=True, is_real=True):
            return (0, [0.0] * 7)

        def set_collision_sensitivity(self, value: int, wait: bool = True) -> int:
            self.writes.append(("set_collision_sensitivity", (value, wait)))
            self.collision_sensitivity = value
            return 0

        def set_collision_rebound(self, on: bool) -> int:
            self.writes.append(("set_collision_rebound", on))
            self.is_collision_rebound = on
            return 0

    # Read-only RPC read works and writes are refused.
    rpc_arm = _MinimalArm(use_rpc=True)
    with XArmRobot(robot="xarm6", calibration=calib_path, read_only=True, arm_api=rpc_arm) as ro:
        assert ro.get_collision_sensitivity() == 2
        assert ro.get_collision_rebound() is False
        assert rpc_arm.writes == []
        with pytest.raises(SafetyGateError):
            ro.set_collision_sensitivity(4)
        with pytest.raises(SafetyGateError):
            ro.set_collision_rebound(True)
        assert rpc_arm.writes == []

    # RPC error fails closed.
    err_arm = _MinimalArm(use_rpc=True, rpc_code=-8)
    with XArmRobot(robot="xarm6", calibration=calib_path, read_only=True, arm_api=err_arm) as ro_err:
        with pytest.raises(SafetyGateError, match="-8"):
            ro_err.get_collision_sensitivity()
        with pytest.raises(SafetyGateError, match="-8"):
            ro_err.get_collision_rebound()

    # Rich-report fallback works only when report_type == "rich" and packet length >= 574.
    rich_arm = _MinimalArm(use_rpc=False, report_type="rich")
    rich_arm.collision_sensitivity = 4
    rich_arm.is_collision_rebound = True
    rich_arm.report_data_size = 574
    with XArmRobot(robot="xarm6", calibration=calib_path, read_only=True, arm_api=rich_arm) as ro_rich:
        assert ro_rich.get_collision_sensitivity() == 4
        assert ro_rich.get_collision_rebound() is True

    rich_short = _MinimalArm(use_rpc=False, report_type="rich")
    rich_short.collision_sensitivity = 3
    rich_short.is_collision_rebound = False
    rich_short.report_data_size = 245
    with XArmRobot(robot="xarm6", calibration=calib_path, read_only=True, arm_api=rich_short) as ro_short:
        assert ro_short.get_collision_sensitivity() == 3
        assert ro_short.get_collision_rebound() is None

    normal_arm = _MinimalArm(use_rpc=False, report_type="normal")
    with XArmRobot(robot="xarm6", calibration=calib_path, read_only=True, arm_api=normal_arm) as ro_norm:
        assert ro_norm.get_collision_sensitivity() is None
        assert ro_norm.get_collision_rebound() is None

    # Unlocked session validates inputs and forwards writes.
    rw_arm = _MinimalArm(use_rpc=True)
    approval = authorize_real_motion(
        rw_arm, robot="xarm6", calibration=calib_path, preflight_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(robot="xarm6", calibration=calib_path, read_only=False, approval=approval, arm_api=rw_arm) as rw:
        with pytest.raises(TypeError):
            rw.set_collision_sensitivity(True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            rw.set_collision_sensitivity(6)
        with pytest.raises(TypeError):
            rw.set_collision_rebound(1)  # type: ignore[arg-type]
        assert rw_arm.writes == []
        rw.set_collision_sensitivity(5, wait=False)
        rw.set_collision_rebound(True)
        assert rw_arm.writes == [
            ("set_collision_sensitivity", (5, False)),
            ("set_collision_rebound", True),
        ]
        assert rw.get_collision_sensitivity() == 5
        assert rw.get_collision_rebound() is True


def _disturb_link1(robot: SimRobot | RailSimulation) -> None:
    robot.data.xfrc_applied[robot.model.body("link1").id, 5] = -20.0


def _trip_arm_disturbance(robot: SimRobot) -> CollisionMonitorError:
    _disturb_link1(robot)
    q = robot.get_joint_positions().copy()
    q[0] -= 0.4
    with pytest.raises(CollisionMonitorError) as exc_info:
        robot.move_joints(q, duration=1.0)
    robot.data.xfrc_applied[:] = 0.0
    assert exc_info.value.error_code == ERROR_COLLISION
    return exc_info.value


def _trip_rail_disturbance(sim: RailSimulation) -> CollisionMonitorError:
    _disturb_link1(sim)
    with pytest.raises(CollisionMonitorError) as exc_info:
        for k in range(1, 500):
            sim.set_arm_target_rad("joint1", -k * 0.0004)
            sim.step()
    sim.data.xfrc_applied[:] = 0.0
    assert exc_info.value.error_code == ERROR_COLLISION
    return exc_info.value


def _lspb_joint_positions(
    q_start: np.ndarray,
    q_end: np.ndarray,
    *,
    rate_hz: float,
    v_max: float,
    a_max: float,
) -> np.ndarray:
    delta = np.asarray(q_end, dtype=np.float64) - np.asarray(q_start, dtype=np.float64)
    dist = float(np.max(np.abs(delta)))
    if dist == 0.0:
        return np.asarray(q_start, dtype=np.float64)[None, :]
    if dist >= v_max * v_max / a_max:
        t_acc = v_max / a_max
        t_flat = (dist - v_max * v_max / a_max) / v_max
        total = 2.0 * t_acc + t_flat
    else:
        t_acc = math.sqrt(dist / a_max)
        t_flat = 0.0
        total = 2.0 * t_acc
    n = int(math.ceil(total * rate_hz))
    times = np.arange(n, dtype=np.float64) / rate_hz
    s = np.empty(n, dtype=np.float64)
    for i, t in enumerate(times):
        if t <= t_acc:
            s[i] = 0.5 * a_max * t * t
        elif t <= t_acc + t_flat:
            s[i] = 0.5 * a_max * t_acc * t_acc + v_max * (t - t_acc)
        elif t < total:
            tr = total - t
            s[i] = dist - 0.5 * a_max * tr * tr
        else:
            s[i] = dist
    return np.asarray(q_start, dtype=np.float64)[None, :] + (s / dist)[:, None] * delta[None, :]


def _arm_obstacle_normal_force(model: mujoco.MjModel, data: mujoco.MjData, obstacle_geom: int) -> float:
    wrench = np.empty(6, dtype=np.float64)
    normal = 0.0
    for idx in range(int(data.ncon)):
        contact = data.contact[idx]
        g1, g2 = int(contact.geom1), int(contact.geom2)
        if g1 != obstacle_geom and g2 != obstacle_geom:
            continue
        other = g2 if g1 == obstacle_geom else g1
        if int(model.geom_bodyid[other]) == 0:
            continue
        mujoco.mj_contactForce(model, data, idx, wrench)
        normal += float(wrench[0])
    return normal


def test_rejected_rail_and_gripper_commands_do_not_queue() -> None:
    with RailSimulation(arm="xarm6", gripper="gripper_g2", collision_sensitivity=3) as sim:
        _trip_rail_disturbance(sim)
        old_target = sim.rail.target_mm
        old_grip = float(sim.data.ctrl[sim.gripper_actuator_id])
        for fn in (
            lambda: sim.move_to(500.0, speed_mm_s=500.0),
            lambda: sim.rail.set_target_mm(500.0, speed_mm_s=500.0),
            lambda: sim.set_gripper_ctrl(old_grip + 0.2),
        ):
            with pytest.raises(CollisionMonitorError):
                fn()
        assert sim.rail.target_mm == old_target
        assert float(sim.data.ctrl[sim.gripper_actuator_id]) == old_grip
        sim.clean_collision_error()
        for _ in range(500):
            sim.step()
        assert sim.rail.target_mm == old_target

    scene = load_task_config(preset=("pick_place", "xarm6")).scene_spec()
    with SimRobot(scene, start=TASK_START, collision_sensitivity=3) as robot:
        _trip_arm_disturbance(robot)
        initial_gap = robot.get_gripper_gap()
        for fn in (
            lambda: robot.close_gripper(wait=True),
            lambda: robot.close_gripper(wait=False),
            lambda: robot.open_gripper(wait=False),
            lambda: robot.set_gripper(1.0),
            lambda: robot.set_gripper_gap(0.01),
        ):
            with pytest.raises(CollisionMonitorError):
                fn()
            assert robot.get_gripper_gap() == initial_gap
        robot.clean_collision_error()
        robot.settle(0.2)
        assert robot.get_gripper_gap() == initial_gap


@pytest.mark.parametrize("rebound", [False, True])
def test_rail_command_continuity_after_c31_and_replan(rebound: bool) -> None:
    with RailSimulation(arm="xarm6", collision_sensitivity=3, collision_rebound=rebound) as sim:
        sim.rail.set_target_mm(650.0, 800.0)
        for _ in range(2000):
            sim.step()
        _trip_rail_disturbance(sim)
        cmd_after_latch = float(sim.data.ctrl[sim.rail.actuator_id] * 1000.0)
        max_step_mm = float(sim.rail.config.max_speed_mm_s * sim.model.opt.timestep)
        sim.clean_collision_error()
        sim.step()
        delta = abs(float(sim.data.ctrl[sim.rail.actuator_id] * 1000.0) - cmd_after_latch)
        assert delta <= max_step_mm

        prev_cmd = float(sim.data.ctrl[sim.rail.actuator_id] * 1000.0)
        sim.rail.set_target_mm(prev_cmd + 120.0, 400.0)
        for _ in range(300):
            sim.step()
            cur_cmd = float(sim.data.ctrl[sim.rail.actuator_id] * 1000.0)
            assert abs(cur_cmd - prev_cmd) <= max_step_mm + 1e-9
            prev_cmd = cur_cmd


def test_post_step_hook_and_rebound_failures_preserve_c31_and_reports(tmp_path: Path) -> None:
    # Trigger step hook exception cannot skip C31 latch (both raise and record modes).
    for mode in ("raise", "record"):
        cfg = ArmCollisionMonitorConfig(sensitivity=3, mode=mode)
        with SimRobot("xarm6", collision_monitor_config=cfg) as robot:
            _disturb_link1(robot)

            def _fail_on_trigger() -> None:
                if robot.data.time >= 0.15:
                    raise RuntimeError("telemetry failed")

            with robot.step_hook(_fail_on_trigger):
                expected_exc = CollisionMonitorError if mode == "raise" else RuntimeError
                with pytest.raises(expected_exc):
                    robot.move_joints([-0.4, 0.0, 0.0, 0.0, 0.0, 0.0], 1.0)
            assert robot.collision_monitor.is_latched

    # Rebound step exception preserves latch, holds finite pose, prevents retry, and keeps C31.
    with SimRobot("xarm6", collision_sensitivity=3, collision_rebound=True) as robot:
        rebound_calls = 0

        def _fail_rebound() -> None:
            nonlocal rebound_calls
            rebound_calls += 1
            raise RuntimeError("rebound step failed")

        with patch.object(robot, "_step_rebound", side_effect=_fail_rebound):
            err = _trip_arm_disturbance(robot)
        assert isinstance(err.rebound_error, RuntimeError)
        assert isinstance(err.__cause__, RuntimeError)
        assert rebound_calls == 1
        assert robot.collision_monitor.is_latched
        np.testing.assert_allclose(robot.data.ctrl[:6], robot.data.qpos[:6], atol=1e-12)
        robot.collision_monitor.execute_rebound(
            robot.data, step_fn=_fail_rebound, dt_s=float(robot.model.opt.timestep)
        )
        assert rebound_calls == 1

    # pick-place and box-pack keep error_code=31, preflight_ok=True, non-empty phase on rebound failure.
    class _MismatchFailedRebound(SimRobot):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.collision_monitor.set_tcp_load(5.0, [0.0, 0.0, 0.021])

        def _step_rebound(self) -> None:
            raise RuntimeError("injected rebound failure")

    for cmd in ("pick-place", "box-pack"):
        report_path = tmp_path / f"{cmd}-rebound-fail.json"
        mod = f"ufactory_mujoco.tasks.{cmd.replace('-', '_')}.SimRobot"
        with patch(mod, _MismatchFailedRebound):
            with pytest.raises(SystemExit) as sys_exc:
                cli_main([
                    cmd, "--collision-sensitivity", "5", "--collision-rebound",
                    "--headless", "--report", str(report_path),
                ])
        assert sys_exc.value.code == 1
        data = json.loads(report_path.read_text(encoding="utf-8"))
        assert data["completed"] is False
        assert data["preflight_ok"] is True
        assert data["error_code"] == ERROR_COLLISION
        assert data["collision_event"]["error_code"] == ERROR_COLLISION
        assert data["collision_event"]["phase"]
        assert "injected rebound failure" in data["error"]


@pytest.mark.parametrize(
    "enabled,report_type",
    [(False, "rich"), (True, "normal"), (True, "real"), (True, "rich")],
)
def test_xarm_api_unavailable_report_returns_none(enabled: bool, report_type: str) -> None:
    sdk = pytest.importorskip("xarm.wrapper")
    api = sdk.XArmAPI(do_not_open=True, enable_report=enabled, report_type=report_type)
    reader = XArmRobot.__new__(XArmRobot)
    reader._arm = api
    assert not api.connected
    assert (reader.get_collision_sensitivity(), reader.get_collision_rebound()) == (None, None)


def test_xarm_api_connected_rich_report_reads_zero_and_false() -> None:
    import struct

    sdk = pytest.importorskip("xarm.wrapper")
    report_mod = pytest.importorskip("xarm.x3.report")

    class _ConnectedStream:
        connected = True

    api = sdk.XArmAPI(do_not_open=True, enable_report=True, report_type="rich")
    inner = api._arm
    inner._stream = _ConnectedStream()
    inner._stream_report = _ConnectedStream()
    inner._first_report_over = True
    inner._collision_sensitivity = 0
    inner._is_collision_rebound = 0
    reader = XArmRobot.__new__(XArmRobot)
    reader._arm = api

    # B09: short packet (245 bytes) has not reported collision rebound -> must return None (not False).
    short_pkt = bytearray(245)
    struct.pack_into(">I", short_pkt, 0, 245)
    rd = report_mod.ReportDataStructure.create(30002, is_radian=True)
    rd.update(bytes(short_pkt))
    inner.report_data = rd
    assert reader.get_collision_sensitivity() == 0
    assert reader.get_collision_rebound() is None

    # Full packet (>= 574 bytes) reports byte 573 explicitly as 0 (False) or 1 (True).
    for byte_val, expected in ((0, False), (1, True)):
        long_pkt = bytearray(574)
        struct.pack_into(">I", long_pkt, 0, 574)
        long_pkt[573] = byte_val
        rd_long = report_mod.ReportDataStructure.create(30002, is_radian=True)
        rd_long.update(bytes(long_pkt))
        inner.report_data = rd_long
        inner._is_collision_rebound = byte_val
        assert reader.get_collision_rebound() is expected


@pytest.mark.parametrize(
    "integrator",
    [
        mujoco.mjtIntegrator.mjINT_EULER,
        mujoco.mjtIntegrator.mjINT_IMPLICIT,
        mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    ],
)
@pytest.mark.parametrize("source", ["qacc", "finite_diff"])
def test_free_space_j5_has_no_false_positive_across_integrators(
    integrator: mujoco.mjtIntegrator, source: str
) -> None:
    cfg = ArmCollisionMonitorConfig(sensitivity=5, qdd_source=source)
    with SimRobot("xarm6", timestep=0.004, collision_monitor_config=cfg) as robot:
        robot.model.opt.integrator = integrator
        robot.move_joints([0.0, 0.0, 0.0, 0.0, 1.25, 0.0], duration=0.85)
        assert not robot.collision_monitor.is_latched
        last = robot.collision_monitor.last_result
        assert last is not None
        assert float(np.max(last.credits)) == 0.0


def test_finite_diff_rail_multi_dof_and_rk4_safety() -> None:
    cfg = ArmCollisionMonitorConfig(sensitivity=5, qdd_source="finite_diff")
    with RailSimulation(arm="xarm6", collision_monitor_config=cfg) as sim:
        sim.model.opt.timestep = 0.004
        sim.rail.set_target_mm(500.0, 800.0)
        peak = 0.0
        for k in range(220):
            u = min(1.0, k / 212.0)
            s = u**3 * (10.0 + u * (-15.0 + 6.0 * u))
            sim.set_arm_target_rad("joint5", 1.25 * s)
            sim.step()
            last = sim.collision_monitor.last_result
            if last is not None:
                peak = max(peak, float(np.max(last.tau_diff_nm)))
        assert not sim.collision_monitor.is_latched
        assert peak < 1e-6

    # RK4 must never enable mjENBL_INVDISCRETE (MuJoCo raises FatalError on RK4 + invdiscrete).
    with SimRobot("xarm6", timestep=0.004, collision_monitor_config=cfg) as robot:
        robot.model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
        robot.step()
        dyn_model = robot.collision_monitor._dyn_model
        assert dyn_model is not None
        assert not (dyn_model.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_INVDISCRETE))


def test_event_snapshot_is_frozen_and_reset_revokes_pending_rebound() -> None:
    with SimRobot("xarm6", collision_sensitivity=3, collision_rebound=False) as robot:
        event = _trip_arm_disturbance(robot).event_dict()
        t_latched = float(robot.data.time)
        robot.set_collision_rebound(True)
        assert robot.last_collision_event == event
        robot.collision_monitor.reset()
        assert robot.collision_monitor.is_latched
        robot.collision_monitor.execute_rebound(
            robot.data, dt_s=float(robot.model.opt.timestep), step_fn=robot._step_rebound
        )
        assert float(robot.data.time) == t_latched

    # Pending rebound created in record mode must also be revoked by reset().
    cfg_rec = ArmCollisionMonitorConfig(sensitivity=3, mode="record", rebound_enabled=True)
    with SimRobot("xarm6", collision_monitor_config=cfg_rec) as robot_r:
        _disturb_link1(robot_r)
        robot_r.move_joints([-0.4, 0.0, 0.0, 0.0, 0.0, 0.0], duration=0.4)
        assert robot_r.collision_monitor.is_latched
        t_before = float(robot_r.data.time)
        robot_r.collision_monitor.reset()
        robot_r.collision_monitor.execute_rebound(
            robot_r.data, dt_s=float(robot_r.model.opt.timestep), step_fn=robot_r._step_rebound
        )
        assert float(robot_r.data.time) == t_before


@pytest.mark.parametrize("rebound", [False, True])
def test_dynamics_report_counts_trigger_step_and_separates_rebound_time(rebound: bool) -> None:
    from ufactory_mujoco.config import resolve_arm_scene

    scene = resolve_arm_scene("xarm6", None, "scene")
    with dynamics_task.MonitoredSimRobot(
        scene,
        dynamics_task.make_checker(scene),
        collision_sensitivity=3,
        collision_rebound=rebound,
    ) as robot:
        _disturb_link1(robot)
        segment = dynamics_task.MotionSegment("J1", np.array([-0.4, 0.0, 0.0, 0.0, 0.0, 0.0]), 1.0)
        report = dynamics_task.execute_motion(robot, [segment])
        event = report["collision_event"]
        assert report["error_code"] == ERROR_COLLISION
        assert event["phase"] == "J1"
        assert (report["steps"], report["simulated_seconds"]) == (event["step"], event["time_s"])
        if rebound:
            assert report["rebound_steps"] > 0
            assert report["rebound_seconds"] == pytest.approx(0.1)


def test_non_sim_modes_reject_explicit_zero_sensitivity_before_dispatch() -> None:
    for cmd in ("pick-place", "box-pack", "dynamics"):
        modes = ["sdk-sim", "real", "real-read-only" if cmd == "dynamics" else "dry-run"]
        for mode in modes:
            for extra in (
                ["--collision-sensitivity", "0"],
                ["--collision-sensitivity", "3"],
                ["--collision-rebound"],
            ):
                with (
                    patch.object(tasks_common, "_run_hardware_manipulation") as arm_mock,
                    patch.object(dynamics_task, "run_hardware_dynamics_validation") as dyn_mock,
                ):
                    with pytest.raises(SystemExit) as sys_exc:
                        cli_main([cmd, "--mode", mode, "--headless", *extra])
                assert sys_exc.value.code == 2
                arm_mock.assert_not_called()
                dyn_mock.assert_not_called()


def test_genesis_reference_4kg_trajectory_metrics() -> None:
    """Record Genesis reference 4 kg LSPB trajectory diagnostics without tuning thresholds."""
    raw = JointDynamicsSelection(profile=PROFILE_RAW)
    start = np.array([0.0, 0.15, -0.50, 0.0, 0.35, 0.0])
    end = start.copy()
    end[1] = 0.45
    commands = _lspb_joint_positions(start, end, rate_hz=250.0, v_max=0.5, a_max=3.0)
    payload = attach_payload("xarm6", 4.0, [0.0, 0.0, 0.021], joint_dynamics=raw)
    ixx = 4.0 * (3.0 * 0.055**2 + 0.042**2) / 12.0
    payload.body("tcp_payload").inertia[:] = [ixx, ixx, 0.5 * 4.0 * 0.055**2]
    mujoco.mj_setConst(payload, mujoco.MjData(payload))

    # Modeled 4 kg payload produces zero contacts, zero residual, and zero credits.
    with SimRobot(
        payload, start=start, timestep=0.002, collision_sensitivity=3, overload_mode="ignore"
    ) as matched:
        for target in commands:
            matched.set_joint_positions(target)
            matched.step()
            matched.step()
            assert matched.data.ncon == 0
        assert not matched.collision_monitor.is_latched
        assert float(np.max(matched.collision_monitor.detector.credits)) == 0.0

    # Bare-arm monitor stays below Lv1 (15 Nm) and below 30 credits on MuJoCo's trajectory.
    dt = 0.002
    with SimRobot(
        payload,
        start=start,
        timestep=dt,
        collision_sensitivity=3,
        collision_dynamics_model="xarm6",
        overload_mode="ignore",
    ) as bare:
        qds: list[float] = []
        diffs: list[float] = []
        levels: list[int] = []
        credits_j2: list[float] = []
        for target in commands:
            bare.set_joint_positions(target)
            for _ in range(2):
                bare.step()
                assert bare.data.ncon == 0
                res = bare.collision_monitor.last_result
                assert res is not None
                qds.append(float(bare.data.qvel[1]))
                diffs.append(float(res.tau_diff_nm[1]))
                levels.append(int(res.active_levels[1]))
                credits_j2.append(float(res.credits[1]))
        assert not bare.collision_monitor.is_latched
        qd_arr = np.asarray(qds)
        diff_arr = np.asarray(diffs)
        lvl_arr = np.asarray(levels)
        assert float(np.max(np.abs(qd_arr))) == pytest.approx(0.5, abs=0.03)
        assert float(np.max(diff_arr)) < 15.0
        assert int(np.sum(lvl_arr == 1)) == 0
        assert int(np.sum(lvl_arr == 2)) > 0
        assert int(np.sum(lvl_arr == 3)) * dt > 0.5
        assert max(credits_j2) < 30.0
        # Quantify Coulomb dry-friction vs Genesis tanh(qd / 0.05) mismatch at low speed.
        low_speed = (np.abs(qd_arr) > 0.01) & (np.abs(qd_arr) < 0.25)
        assert np.any(low_speed)
        fl2 = float(bare.model.dof_frictionloss[1])
        max_tanh_gap = float(np.max(fl2 * (1.0 - np.tanh(np.abs(qd_arr[low_speed]) / 0.05))))
        assert max_tanh_gap > 2.0


def test_genesis_sliding_obstacle_and_same_state_rebound_impulse() -> None:
    """Compare rebound vs hold-at-trigger normal contact impulse via mj_contactForce."""
    raw = JointDynamicsSelection(profile=PROFILE_RAW)
    # 1) Genesis reference sliding obstacle scenario.
    start = np.array([0.0, 0.35, -0.55, 0.0, 0.2, 0.0])
    end = start.copy()
    end[0] = 0.85
    hit = start.copy()
    hit[0] = 0.45
    commands = _lspb_joint_positions(start, end, rate_hz=250.0, v_max=0.6, a_max=4.0)
    fk_model = load_model("xarm6", joint_dynamics=raw)
    fk_data = mujoco.MjData(fk_model)
    fk_data.qpos[:6] = hit
    mujoco.mj_forward(fk_model, fk_data)
    p = fk_data.body("link6").xpos.copy()
    h = float(p[2]) + 0.15
    ref_spec = compose_spec("xarm6")
    box = ref_spec.worldbody.add_body(name="obs_body", pos=[float(p[0]), float(p[1]), h / 2.0])
    box.add_freejoint()
    geom = box.add_geom(name="obs_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.07, 0.07, h / 2.0])
    geom.density = 10000.0
    geom.friction = [0.8, 0.005, 0.0001]
    ref_model = load_model(ref_spec, joint_dynamics=raw)
    with SimRobot(
        ref_model,
        start=start,
        timestep=0.002,
        collision_sensitivity=3,
        collision_rebound=True,
        overload_mode="ignore",
    ) as robot:
        obs_gid = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, "obs_box")
        first_contact_t: float | None = None
        with pytest.raises(CollisionMonitorError) as exc_info:
            for target in commands:
                robot.set_joint_positions(target)
                for _ in range(2):
                    robot.step()
                    if first_contact_t is None and _arm_obstacle_normal_force(
                        robot.model, robot.data, obs_gid
                    ) > 0.0:
                        first_contact_t = float(robot.data.time)
        assert first_contact_t is not None
        assert exc_info.value.error_code == ERROR_COLLISION
        assert exc_info.value.result.rebound_joint is not None
        assert exc_info.value.sim_time > first_contact_t

    # 2) Same-state 100 ms normal contact impulse comparison (rebound vs hold at trigger).
    q_start = np.array([0.0, 0.3, -0.8, 0.0, 0.0, 0.0])
    q_goal = q_start + np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    for fixed in (True, False):
        spec = (
            _xarm6_with_obstacle_spec()
            if fixed
            else _xarm6_with_obstacle_spec(pos=(0.35, 0.20, 0.20), size=(0.08, 0.08, 0.20), fixed=False)
        )
        model = load_model(spec, joint_dynamics=raw)
        with SimRobot(
            model,
            start=q_start,
            overload_mode="ignore",
            collision_sensitivity=3,
            collision_rebound=True,
        ) as robot:
            obs_gid = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, "obs_box")
            dt = float(robot.model.opt.timestep)
            rebound_forces: list[float] = []
            hold_forces: list[float] = []
            normal_before = 0.0
            orig_step_rebound = robot._step_rebound

            def _measure_rebound(
                _orig=orig_step_rebound,
                _rebound_forces=rebound_forces,
                _obs_gid=obs_gid,
            ) -> None:
                _orig()
                _rebound_forces.append(_arm_obstacle_normal_force(robot.model, robot.data, _obs_gid))

            def _on_trigger(
                _res,
                _obs_gid=obs_gid,
                _dt=dt,
                _hold_forces=hold_forces,
            ) -> None:
                nonlocal normal_before
                normal_before = _arm_obstacle_normal_force(robot.model, robot.data, _obs_gid)
                hold = copy.copy(robot.data)
                hold.ctrl[:6] = hold.qpos[:6]
                for _ in range(int(round(0.1 / _dt))):
                    step_with_arm_feedforward(robot.model, hold, slice(0, 6))
                    _hold_forces.append(_arm_obstacle_normal_force(robot.model, hold, _obs_gid))

            robot._step_rebound = _measure_rebound  # type: ignore[method-assign]
            robot.collision_monitor._on_trigger = _on_trigger
            with pytest.raises(CollisionMonitorError):
                robot.move_joints(q_goal, duration=1.0)

            assert len(rebound_forces) == len(hold_forces) == int(round(0.1 / dt))
            rebound_impulse = sum(rebound_forces) * dt
            hold_impulse = sum(hold_forces) * dt
            if fixed:
                assert rebound_impulse < hold_impulse
            else:
                assert rebound_impulse <= hold_impulse
            assert rebound_forces[-1] <= normal_before
            assert rebound_forces[-1] <= hold_forces[-1]


def test_b03_rk4_free_space_no_false_positive_and_real_contact_triggers() -> None:
    """B03: RK4 stage-0 sampling eliminates false C31 on free-space motion while catching real disturbances/contacts."""
    cfg = ArmCollisionMonitorConfig(sensitivity=5, qdd_source="finite_diff")
    with SimRobot("xarm6", timestep=0.004, collision_monitor_config=cfg) as robot:
        robot.model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
        peak = 0.0
        for k in range(220):
            u = min(1.0, k / 212.0)
            s = u**3 * (10.0 + u * (-15.0 + 6.0 * u))
            q = np.zeros(6)
            q[4] = 1.25 * s
            robot.set_joint_positions(q)
            robot.step()
            last = robot.collision_monitor.last_result
            if last is not None:
                peak = max(peak, float(np.max(last.tau_diff_nm)))
        assert not robot.collision_monitor.is_latched
        assert peak < 1e-6

    # Real external torque disturbance triggers C31 under RK4 just as under IMPLICITFAST.
    times: dict[str, float] = {}
    for label, integ in (
        ("implicitfast", mujoco.mjtIntegrator.mjINT_IMPLICITFAST),
        ("rk4", mujoco.mjtIntegrator.mjINT_RK4),
    ):
        with SimRobot("xarm6", timestep=0.002, collision_sensitivity=5, overload_mode="ignore") as robot:
            robot.model.opt.integrator = integ
            _disturb_link1(robot)
            q = robot.get_joint_positions().copy()
            q[0] -= 0.4
            with pytest.raises(CollisionMonitorError) as exc_info:
                robot.move_joints(q, duration=0.5)
            times[label] = exc_info.value.sim_time
    assert abs(times["rk4"] - times["implicitfast"]) <= 0.004

    # Real obstacle contact triggers C31 under RK4.
    spec = _xarm6_with_obstacle_spec()
    model = load_model(spec)
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    q_start = np.array([0.0, 0.3, -0.8, 0.0, 0.0, 0.0])
    with SimRobot(model, start=q_start, timestep=0.002, collision_sensitivity=3, overload_mode="ignore") as robot:
        with pytest.raises(CollisionMonitorError) as exc_info:
            robot.move_joints(q_start + np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0]), duration=1.0)
        assert exc_info.value.error_code == ERROR_COLLISION


def test_b04_overload_raise_does_not_skip_c31_update_on_arm() -> None:
    """B04: overload_mode='raise' updates C31 credit and latch for the completed step."""
    q0 = np.array([0.0, 0.3, -0.8, 0.0, 0.0, 0.0])
    q_tgt = np.array([0.0, -0.2, -0.8, 0.0, 0.0, 0.0])
    results: dict[str, tuple[float, bool]] = {}
    for ov_mode in ("ignore", "raise"):
        cfg = ArmCollisionMonitorConfig(sensitivity=5, mode="record")
        with SimRobot(
            "xarm6",
            start=q0,
            timestep=0.002,
            collision_monitor_config=cfg,
            overload_mode=ov_mode,  # type: ignore[arg-type]
            overload_min_steps=75,
        ) as robot:
            robot.set_joint_positions(q_tgt)
            robot.data.qfrc_applied[1] = 250.0
            caught = False
            for _ in range(75):
                try:
                    robot.step()
                except Exception as exc:
                    if type(exc).__name__ == "TorqueOverloadError":
                        caught = True
                    else:
                        raise
            if ov_mode == "raise":
                assert caught
            last = robot.collision_monitor.last_result
            assert last is not None
            results[ov_mode] = (float(np.max(last.credits)), robot.collision_monitor.is_latched)
    assert results["raise"][1] is True and results["ignore"][1] is True
    assert results["raise"][0] == pytest.approx(results["ignore"][0], abs=1e-9)


def test_a06_reordered_actuators_preserve_c31_servo_lag_and_velocity_ik() -> None:
    """A06: swapping J1/J6 actuator declarations keeps C31, servo lag, mujoco_delay, and velocity IK identical."""
    import re
    from pathlib import Path

    from ufactory_mujoco import ArmCollisionMonitor, SimRobot
    from ufactory_mujoco.compose import load_spec

    def _reordered_xarm6(swapped: bool) -> mujoco.MjSpec:
        spec = load_spec("xarm6")
        spec.meshdir = str(Path(spec.modelfiledir) / spec.meshdir)
        xml = spec.to_xml()
        acts = re.findall(r'    <general name="act.*', xml)
        assert len(acts) == 6
        if swapped:
            xml = xml.replace(acts[0], "__SWAP__").replace(acts[5], acts[0]).replace("__SWAP__", acts[5])
        return mujoco.MjSpec.from_string(xml)

    results = []
    for swapped in (False, True):
        cfg = ArmCollisionMonitorConfig(sensitivity=5, mode="record")
        with SimRobot(
            _reordered_xarm6(swapped),
            start=[0.0, 0.3, -0.8, 0.0, 0.0, 0.0],
            timestep=0.002,
            servo_lag="delay_lpf",
            collision_monitor_config=cfg,
            viewer=False,
        ) as robot:
            j6_idx = list(robot._arm_dof_ids).index(int(robot.model.joint("joint6").dofadr[0]))
            assert j6_idx == 5
            assert robot.collision_monitor.detector.joint_coefficients.torque_scale[j6_idx] == pytest.approx(0.5)
            assert robot.servo_lag_filter is not None
            assert robot.servo_lag_filter.config.lpf_tau_ms[j6_idx] == pytest.approx(62.0)

            twist = np.array([0.01, 0.0, 0.01, 0.0, 0.01, 0.0])
            np.testing.assert_allclose(
                robot.solve_tcp_velocity(twist),
                robot.solve_tcp_velocity(twist, q=robot.get_joint_positions()),
                atol=1e-12,
            )

        with SimRobot(
            _reordered_xarm6(swapped),
            start=[0.0, 0.3, -0.8, 0.0, 0.0, 0.0],
            timestep=0.002,
            collision_monitor_config=cfg,
            viewer=False,
        ) as robot_cl:
            q = robot_cl.get_joint_positions()
            robot_cl.data.qfrc_applied[5] = 3.5
            first_hit = None
            traj = []
            for step_i in range(1, 101):
                q[5] += 0.001
                robot_cl.set_joint_positions(q)
                robot_cl.step()
                traj.append(robot_cl.data.qpos.copy())
                res = robot_cl.collision_monitor.last_result
                if res is not None and res.triggered and first_hit is None:
                    first_hit = step_i
            results.append((first_hit, np.asarray(traj)))

    assert results[0][0] == 75 and results[1][0] == 75
    np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-12)

    # Direct ArmCollisionMonitor construction with reordered actuator_ids still assigns small-joint coeff to joint6.
    swapped_model = _reordered_xarm6(True).compile()
    mon_direct = ArmCollisionMonitor(
        swapped_model,
        list(range(6)),
        robot_key="xarm6",
        config=ArmCollisionMonitorConfig(sensitivity=5, mode="record"),
    )
    assert mon_direct._joint_names[0] == "joint6"
    assert mon_direct.detector.joint_coefficients.torque_scale[0] == pytest.approx(0.5)
    assert mon_direct.detector.joint_coefficients.torque_scale[5] == pytest.approx(1.0)

    # Duplicate actuator driving the same joint raises ValueError explicitly.
    dup_xml = """<mujoco model="dup_arm">
      <worldbody><body name="b1"><joint name="joint1" type="hinge"/><geom type="sphere" size="0.05"/></body></worldbody>
      <actuator>
        <position name="a1" joint="joint1" kp="10"/>
        <position name="a2" joint="joint1" kp="10"/>
      </actuator>
    </mujoco>"""
    with pytest.raises(ValueError, match="ambiguous arm actuator mapping"):
        SimRobot(mujoco.MjModel.from_xml_string(dup_xml), viewer=False)


def test_a10_overload_warning_as_error_still_observes_and_latches_c31() -> None:
    """A10: escalating TorqueOverloadWarning to error still delivers the step snapshot to C31 on arm & rail."""
    from ufactory_mujoco import RailSimulation, SimRobot, TorqueOverloadWarning

    for mode in ("ignore", "warn", "raise"):
        with (
            SimRobot(
                "xarm6",
                start=[0.0, 0.3, -0.8, 0.0, 0.0, 0.0],
                timestep=0.002,
                collision_sensitivity=5,
                overload_mode=mode,
                overload_min_steps=75,
                viewer=False,
            ) as robot,
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error", TorqueOverloadWarning)
            robot.set_joint_positions(np.array([0.0, -0.2, -0.8, 0.0, 0.0, 0.0]))
            robot.data.qfrc_applied[1] = 250.0
            with pytest.raises(CollisionMonitorError):
                for _ in range(75):
                    robot.step()
            assert robot.collision_monitor.step_count == 75
            assert robot.collision_monitor.is_latched is True

    # Also verify RailSimulation under -W error TorqueOverloadWarning.
    with (
        RailSimulation(
            "xarm6_with_al0700",
            collision_sensitivity=5,
            overload_mode="warn",
            overload_min_steps=1,
        ) as rail,
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error", TorqueOverloadWarning)
        j2_aid = int(rail.torque_monitor._act_ids[1])
        rail.model.actuator_forcerange[j2_aid] = [-1.0, 1.0]
        with pytest.raises(TorqueOverloadWarning):
            rail.step()
        assert rail.collision_monitor.step_count == 1
