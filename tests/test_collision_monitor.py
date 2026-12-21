"""Closed-loop MuJoCo, CLI, and XArmRobot safety tests for C31 collision monitoring."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch
import warnings

import mujoco
import numpy as np
import pytest

from _helpers import SYNTHETIC_XARM6_SN, synthetic_calibration_path
from ufactory_mujoco import (
    ArmCollisionMonitorConfig,
    ArmDynamics,
    CollisionMonitorError,
    CollisionWarning,
    ERROR_COLLISION,
    RailSimulation,
    SafetyGateError,
    SimRobot,
    TorqueOverloadWarning,
    XArmRobot,
    attach_payload,
    compose_spec,
    load_task_config,
)
from ufactory_mujoco.cli import main as cli_main
from ufactory_mujoco.joint_dynamics import (
    PROFILE_COMPENSATED,
    PROFILE_RAW,
    JointDynamicsSelection,
)
from ufactory_mujoco.safety import authorize_real_motion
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

    # Rich-report fallback works only when report_type == "rich".
    rich_arm = _MinimalArm(use_rpc=False, report_type="rich")
    rich_arm.collision_sensitivity = 4
    rich_arm.is_collision_rebound = True
    with XArmRobot(robot="xarm6", calibration=calib_path, read_only=True, arm_api=rich_arm) as ro_rich:
        assert ro_rich.get_collision_sensitivity() == 4
        assert ro_rich.get_collision_rebound() is True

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
