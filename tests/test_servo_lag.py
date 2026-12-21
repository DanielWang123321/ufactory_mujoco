"""Unit tests for the opt-in servo lag layer (ufactory_mujoco.servo_lag)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import mujoco
from mujoco import rollout
import numpy as np
import pytest

from ufactory_mujoco import (
    SERVO_LAG_PRESETS,
    CollisionMonitorError,
    ServoLagConfig,
    ServoLagFilter,
    SimRobot,
    apply_mujoco_actuator_delay,
    compose_spec,
    resolve_model_path,
    resolve_servo_lag_config,
    resolve_servo_lag_preset,
    seed_mujoco_actuator_history,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_LOCAL_RECORDING_ENV = "UFACTORY_SERVO_LAG_RECORDING_DIR"


def test_presets_and_config_validation() -> None:
    expected_dofs = {"lite6": 6, "xarm5": 5, "xarm6": 6, "xarm7": 7, "uf850": 6}
    for arm, dof in expected_dofs.items():
        preset = resolve_servo_lag_preset(arm)
        assert len(preset.delay_ms) == dof
        assert len(preset.lpf_tau_ms) == dof
        assert all(d > 0.0 for d in preset.delay_ms)
        assert all(t > 0.0 for t in preset.lpf_tau_ms)
    assert resolve_servo_lag_preset("xarm6_1305") == SERVO_LAG_PRESETS["xarm6"]

    assert not resolve_servo_lag_config(None).enabled
    assert not resolve_servo_lag_config("off").enabled
    cfg = resolve_servo_lag_config("delay_lpf", robot_key="xarm6")
    assert cfg.enabled and cfg.delay_ms == SERVO_LAG_PRESETS["xarm6"].delay_ms

    with pytest.raises(ValueError):
        ServoLagConfig(mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ServoLagConfig(mode="delay_lpf", delay_ms=(-1.0,))
    with pytest.raises(ValueError):
        ServoLagConfig(mode="delay_lpf", delay_ms=(True,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ServoLagConfig(mode="delay_lpf", delay_ms=(10.0, 10.0), lpf_tau_ms=(20.0,))


def test_off_mode_is_passthrough() -> None:
    flt = ServoLagFilter(ServoLagConfig(mode="off"), dof=3, num_envs=2, dt_s=0.004)
    q = np.array([[0.1, -0.2, 0.3], [0.4, 0.5, -0.6]])
    out = flt.step(q, dt_s=0.004)
    np.testing.assert_allclose(out.ctrl_q, q)
    np.testing.assert_allclose(out.filtered_q, q)
    np.testing.assert_allclose(out.filtered_qd, 0.0)


def test_pure_delay_fractional_step_linear_interpolation() -> None:
    # dt = 4 ms, delay = 10 ms => 2.5 steps exact linear interpolation.
    cfg = ServoLagConfig(mode="delay_lpf", delay_ms=(10.0,), lpf_tau_ms=(0.0,), compensate_pd_lag=False)
    flt = ServoLagFilter(cfg, dof=1, num_envs=1, dt_s=0.004)
    flt.reset(initial_q=np.array([0.0]))
    seq = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    outs = [float(flt.step(np.array([v]), dt_s=0.004).filtered_q[0]) for v in seq]
    # At k=0:0, k=1:0, k=2:0, k=3:0.5 (avg of k=1->1 and k=0->0), k=4:1.5, k=5:2.5
    np.testing.assert_allclose(outs, [0.0, 0.0, 0.0, 0.5, 1.5, 2.5], atol=1e-12)


def test_first_order_lpf_step_response_and_state_roundtrip() -> None:
    dt = 0.004
    tau_ms = 40.0
    cfg = ServoLagConfig(mode="delay_lpf", delay_ms=(8.0,), lpf_tau_ms=(tau_ms,), compensate_pd_lag=False)
    flt = ServoLagFilter(cfg, dof=1, num_envs=1, dt_s=dt)
    flt.reset(initial_q=np.array([0.0]))
    alpha = dt / (tau_ms * 1e-3 + dt)
    expected = 0.0
    for k in range(25):
        out = flt.step(np.array([1.0]), dt_s=dt)
        if k >= 2:
            expected += alpha * (1.0 - expected)
        np.testing.assert_allclose(out.filtered_q[0], expected, atol=1e-12)
        if k == 10:
            saved = flt.state_dict()
            clone = ServoLagFilter(cfg, dof=1, num_envs=1, dt_s=dt)
            clone.load_state_dict(saved)
            assert np.allclose(clone.step(np.array([1.0]), dt_s=dt).filtered_q[0], expected + alpha * (1.0 - expected))


def test_partial_env_reset_is_isolated() -> None:
    cfg = ServoLagConfig(mode="delay_lpf", delay_ms=(12.0, 12.0), lpf_tau_ms=(40.0, 40.0), compensate_pd_lag=False)
    flt = ServoLagFilter(cfg, dof=2, num_envs=4, dt_s=0.004)
    flt.reset(initial_q=np.zeros((4, 2)))
    for _ in range(10):
        flt.step(np.ones((4, 2)), dt_s=0.004)
    before = flt.state_dict()["lpf_q"].copy()
    flt.reset(envs_idx=[1, 3], initial_q=np.full((2, 2), -0.5))
    after = flt.step(np.ones((4, 2)), dt_s=0.004).filtered_q
    assert after[0, 0] > before[0, 0]
    assert after[2, 0] > before[2, 0]
    assert after[1, 0] == pytest.approx(-0.5)
    assert after[3, 0] == pytest.approx(-0.5)


def test_pd_velocity_lead_compensation() -> None:
    dt = 0.004
    cfg = ServoLagConfig(
        mode="delay_lpf",
        delay_ms=(0.0,),
        lpf_tau_ms=(0.0,),
        compensate_pd_lag=True,
        pd_tau_s=(0.1,),
    )
    flt = ServoLagFilter(cfg, dof=1, num_envs=1, dt_s=dt)
    flt.reset(initial_q=np.array([0.0]))
    # Ramp at 2.0 rad/s => qd_eff = 2.0, lead = 0.1 * 2.0 = 0.2
    out = flt.step(np.array([2.0 * dt]), dt_s=dt)
    np.testing.assert_allclose(out.filtered_qd[0], 2.0, atol=1e-12)
    np.testing.assert_allclose(out.ctrl_q[0], 2.0 * dt + 0.2, atol=1e-12)


def test_mujoco_native_delay_matches_rollout_and_isolates_envs() -> None:
    spec = compose_spec("xarm6")
    spec.option.timestep = 0.004
    arm_acts = [a.name for a in spec.actuators]
    cfg = resolve_servo_lag_config(
        ServoLagConfig(mode="mujoco_delay", compensate_pd_lag=False),
        robot_key="xarm6",
        dof=len(arm_acts),
    )
    apply_mujoco_actuator_delay(spec, arm_acts, cfg, dt_s=0.004)
    model = spec.compile()
    assert model.nhistory > 0
    assert np.allclose(model.actuator_delay, 0.028)

    data = mujoco.MjData(model)
    init_q = np.array([0.1, -0.2, -0.3, 0.0, 0.4, 0.0])
    data.qpos[:6] = init_q
    data.ctrl[:6] = init_q
    seed_mujoco_actuator_history(model, data, list(range(6)), init_q)
    mujoco.mj_forward(model, data)

    nstate = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    s0 = np.zeros((2, nstate))
    mujoco.mj_getState(model, data, s0[0], mujoco.mjtState.mjSTATE_FULLPHYSICS)
    s0[1] = s0[0]
    ctrl = np.broadcast_to(init_q[None, None, :], (2, 12, 6)).copy()
    ctrl[0, :, 0] += 0.5  # Step env 0 joint 0 only.
    out = np.zeros((2, 12, nstate))
    rollout.rollout(model, data, s0, ctrl, state=out)
    # 28 ms / 4 ms = 7 steps delay: first 7 steps stay near init_q[0], then move.
    assert np.max(np.abs(out[0, :6, 1] - init_q[0])) < 0.01
    assert out[0, -1, 1] > init_q[0] + 0.05
    # Env 1 stays isolated.
    assert abs(out[1, -1, 1] - init_q[0]) < 0.02


def test_sim_robot_servo_lag_modes() -> None:
    r_off = SimRobot("xarm6")
    assert r_off.servo_lag_filter is None

    r_lpf = SimRobot("xarm6", servo_lag="delay_lpf")
    assert r_lpf.servo_lag_filter is not None
    q_goal = np.array([0.2, -0.1, -0.2, 0.0, 0.2, 0.0])
    r_lpf.move_joints(q_goal, duration=0.4, wait=True)
    np.testing.assert_allclose(r_lpf.get_joint_positions(), q_goal, atol=0.02)

    r_mj = SimRobot("xarm6", servo_lag="mujoco_delay")
    assert r_mj.model.nhistory > 0
    r_mj.move_joints(q_goal, duration=0.4, wait=True)
    np.testing.assert_allclose(r_mj.get_joint_positions(), q_goal, atol=0.02)

    with pytest.raises(ValueError, match="mujoco_delay"):
        SimRobot(r_off.model, servo_lag="mujoco_delay")


def test_synthetic_tracking_improves_with_pd_lead_compensation() -> None:
    """T01: self-contained step + multi-sine test (no private recordings or device serials)."""
    dt = 0.002
    t = np.arange(0.0, 2.0, dt)
    cmd = np.zeros((len(t), 6), dtype=np.float64)
    cmd[:, 0] = 0.25 * (t >= 0.1) + 0.15 * np.sin(2.0 * np.pi * 0.8 * t)
    cmd[:, 1] = -0.20 * np.sin(2.0 * np.pi * 0.5 * t)
    cmd[:, 4] = 0.18 * np.sin(2.0 * np.pi * 1.2 * t)

    # Generate reference response from the identified delay + LPF plant directly.
    preset = resolve_servo_lag_preset("xarm6")
    ref_flt = ServoLagFilter(
        ServoLagConfig(mode="delay_lpf", delay_ms=preset.delay_ms, lpf_tau_ms=preset.lpf_tau_ms,
                       compensate_pd_lag=False),
        dof=6, num_envs=1, dt_s=dt,
    )
    ref_flt.reset(initial_q=cmd[0])
    ref_q = np.stack([ref_flt.step(cmd[k], dt_s=dt).ctrl_q for k in range(len(t))], axis=0)

    def replay_rmse(lag_mode: str | None, compensate: bool = True) -> float:
        robot = SimRobot("xarm6", timestep=dt, servo_lag=None if lag_mode is None else ServoLagConfig(
            mode=lag_mode,  # type: ignore[arg-type]
            compensate_pd_lag=compensate,
        ))
        robot.set_joint_positions(cmd[0])
        robot.data.qpos[:6] = cmd[0]
        robot.data.ctrl[:6] = cmd[0]
        if robot.servo_lag_filter is not None:
            robot.servo_lag_filter.reset(initial_q=cmd[0])
        mujoco.mj_forward(robot.model, robot.data)
        qs = np.empty_like(cmd)
        for k in range(len(cmd)):
            robot.set_joint_positions(cmd[k])
            robot.step()
            qs[k] = robot.get_joint_positions()
        trim = int(0.25 / dt)
        return float(np.degrees(np.sqrt(np.mean((qs[trim:] - ref_q[trim:]) ** 2))))

    rmse_bare = replay_rmse(None)
    rmse_stacked = replay_rmse("delay_lpf", compensate=False)
    rmse_lead = replay_rmse("delay_lpf", compensate=True)
    rmse_mj_lead = replay_rmse("mujoco_delay", compensate=True)
    assert rmse_stacked > rmse_bare
    assert rmse_lead < rmse_stacked * 0.5
    assert rmse_mj_lead < rmse_stacked * 0.5


def test_b07_bool_mask_reset_and_b08_unrecognized_model_guard() -> None:
    """B07: boolean mask resets only masked envs & rejects floats. B08: unknown model requires explicit lag."""
    flt = ServoLagFilter(
        ServoLagConfig(mode="delay_lpf", delay_ms=(4.0,), lpf_tau_ms=(0.0,), compensate_pd_lag=False),
        dof=1, num_envs=4, dt_s=0.002,
    )
    flt.reset(initial_q=np.array([[0.0], [1.0], [2.0], [3.0]]))
    flt.reset(envs_idx=np.array([False, False, False, True]), initial_q=np.array([9.0]))
    np.testing.assert_allclose(flt._lpf_q.ravel(), [0.0, 1.0, 2.0, 9.0])
    with pytest.raises(ValueError, match="boolean"):
        flt.reset(envs_idx=np.array([True, False]), initial_q=np.array([0.0]))
    with pytest.raises(ValueError, match="integer"):
        flt.reset(envs_idx=np.array([0.5]), initial_q=np.array([0.0]))
    with pytest.raises(ValueError, match="scalar bool"):
        flt.reset(envs_idx=True, initial_q=np.array([0.0]))

    spec = mujoco.MjSpec.from_file(str(resolve_model_path("xarm6", scene=False)))
    spec.modelname = "custom"
    with pytest.raises(ValueError, match="explicit delay_ms and lpf_tau_ms"):
        SimRobot(spec, timestep=0.002, servo_lag="mujoco_delay")

    explicit_zero = ServoLagConfig(
        mode="mujoco_delay", delay_ms=(0.0,) * 6, lpf_tau_ms=(0.0,) * 6, compensate_pd_lag=False
    )
    with SimRobot(spec, timestep=0.002, servo_lag=explicit_zero) as r_zero:
        assert r_zero.model.nhistory == 0
        assert r_zero.servo_lag_filter is not None


@pytest.mark.skipif(not os.environ.get(_LOCAL_RECORDING_ENV), reason="optional local recording env unset")
def test_optional_local_recording_replay_improves_tracking_with_lead_compensation() -> None:
    run = Path(os.environ[_LOCAL_RECORDING_ENV])
    if not (run / "raw_timeseries.npz").is_file():
        pytest.skip(f"recording missing raw_timeseries.npz: {run}")
    _ = json.loads((run / "manifest.json").read_text())
    z = np.load(run / "raw_timeseries.npz")
    ts = (z["timestamp_us"] - z["timestamp_us"][0]) * 1e-6
    dt = 0.002
    t = np.arange(0.0, ts[-1], dt)
    cmd = np.stack([np.interp(t, ts, z["target_q"][:, j]) for j in range(6)], 1)
    act = np.stack([np.interp(t, ts, z["actual_q"][:, j]) for j in range(6)], 1)

    def replay_rmse(lag_mode: str | None, compensate: bool = True) -> float:
        robot = SimRobot("xarm6", timestep=dt, servo_lag=None if lag_mode is None else ServoLagConfig(
            mode=lag_mode,  # type: ignore[arg-type]
            compensate_pd_lag=compensate,
        ))
        robot.set_joint_positions(cmd[0])
        robot.data.qpos[:6] = cmd[0]
        robot.data.ctrl[:6] = cmd[0]
        if robot.servo_lag_filter is not None:
            robot.servo_lag_filter.reset(initial_q=cmd[0])
        mujoco.mj_forward(robot.model, robot.data)
        qs = np.empty_like(cmd)
        for k in range(len(cmd)):
            robot.set_joint_positions(cmd[k])
            robot.step()
            qs[k] = robot.get_joint_positions()
        trim = int(3.0 / dt)
        return float(np.degrees(np.sqrt(np.mean((qs[trim:-trim] - act[trim:-trim]) ** 2))))

    rmse_bare = replay_rmse(None)
    rmse_stacked = replay_rmse("delay_lpf", compensate=False)
    rmse_lead = replay_rmse("delay_lpf", compensate=True)
    assert rmse_stacked > rmse_bare * 2.0
    assert rmse_lead < rmse_bare * 0.65


def test_seed_mujoco_actuator_history_strictly_ascending_at_nonzero_time() -> None:
    spec = compose_spec("xarm6")
    spec.option.timestep = 0.004
    arm_acts = [a.name for a in spec.actuators]
    cfg = resolve_servo_lag_config(
        ServoLagConfig(mode="mujoco_delay", compensate_pd_lag=False),
        robot_key="xarm6",
        dof=len(arm_acts),
    )
    apply_mujoco_actuator_delay(spec, arm_acts, cfg, dt_s=0.004)
    model = spec.compile()
    data = mujoco.MjData(model)
    data.time = 1.25
    q0 = np.array([0.2, -0.3, -0.4, 0.1, 0.2, -0.1])
    seed_mujoco_actuator_history(model, data, list(range(6)), q0)

    adr = int(model.actuator_historyadr[0])
    nsample = int(model.actuator_history[0, 0])
    times_before = data.history[adr + 2 : adr + 2 + nsample].copy()
    assert np.all(np.diff(times_before) > 0.0)
    assert times_before[-1] == pytest.approx(data.time - model.opt.timestep)
    assert times_before[-1] < data.time

    data.qpos[:6] = q0
    data.ctrl[:6] = q0
    mujoco.mj_step(model, data)
    times_after = np.sort(data.history[adr + 2 : adr + 2 + nsample])
    assert np.all(np.diff(times_after) > 0.0)

    bad_q = q0.copy()
    bad_q[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        seed_mujoco_actuator_history(model, data, list(range(6)), bad_q)


def test_lazy_buffer_seed_uses_reset_initial_q() -> None:
    cfg = ServoLagConfig(mode="delay_lpf", delay_ms=(12.0,), lpf_tau_ms=(0.0,), compensate_pd_lag=False)
    flt = ServoLagFilter(cfg, dof=1, num_envs=1)  # dt_s omitted intentionally
    flt.reset(initial_q=np.array([0.25]))
    out = flt.step(np.array([1.5]), dt_s=0.004)
    assert out.filtered_q[0] == pytest.approx(0.25)
    assert out.ctrl_q[0] == pytest.approx(0.25)


def test_config_lpf_pd_mismatch_and_state_dict_validation() -> None:
    with pytest.raises(ValueError, match="lpf_tau_ms"):
        ServoLagConfig(mode="delay_lpf", lpf_tau_ms=(10.0, 20.0), pd_tau_s=(0.1,))

    cfg = ServoLagConfig(mode="delay_lpf", delay_ms=(8.0,), lpf_tau_ms=(20.0,), compensate_pd_lag=False)
    flt = ServoLagFilter(cfg, dof=1, num_envs=1, dt_s=0.004)
    flt.reset(initial_q=np.array([0.0]))
    flt.step(np.array([0.3]), dt_s=0.004)

    for key in ("lpf_q", "prev_eff_q", "delay_buf"):
        bad_state = flt.state_dict()
        bad_arr = np.array(bad_state[key], copy=True)
        bad_arr.flat[0] = np.nan if key != "delay_buf" else np.inf
        bad_state[key] = bad_arr
        with pytest.raises(ValueError, match="finite"):
            flt.load_state_dict(bad_state)

    bad_head = flt.state_dict()
    bad_head["head"] = True
    with pytest.raises(ValueError, match="integer"):
        flt.load_state_dict(bad_head)


def test_sim_robot_mujoco_delay_path_spec_armless_and_rail_guard() -> None:
    q_goal = np.array([0.15, -0.1, -0.2, 0.0, 0.2, 0.0])

    # XML Path loading works.
    xml_path = resolve_model_path("xarm6")
    with SimRobot(xml_path, servo_lag="mujoco_delay") as r_path:
        assert r_path.model.nhistory > 0
        r_path.move_joints(q_goal, duration=0.3, wait=True)
        np.testing.assert_allclose(r_path.get_joint_positions(), q_goal, atol=0.025)

    # Passing MjSpec does not mutate caller spec.
    spec = compose_spec("xarm6")
    assert spec.actuators[0].delay == pytest.approx(0.0)
    with SimRobot(spec, servo_lag="mujoco_delay") as r_spec:
        assert r_spec.model.nhistory > 0
    assert spec.actuators[0].delay == pytest.approx(0.0)

    # Armless model skips servo lag cleanly.
    with SimRobot("gripper_g2", servo_lag="mujoco_delay") as r_arm_less:
        assert r_arm_less.servo_lag_filter is None

    # Rail model raises AL0700 unsupported error instead of preset mismatch.
    with pytest.raises(ValueError, match="AL0700"):
        SimRobot("xarm6_with_al0700", servo_lag="mujoco_delay")


@pytest.mark.parametrize("lag_mode", ["delay_lpf", "mujoco_delay"])
@pytest.mark.parametrize("rebound", [False, True])
def test_sim_robot_servo_lag_c31_hold_and_rebound_no_replay(lag_mode: str, rebound: bool) -> None:
    spec = compose_spec("xarm6")
    body = spec.worldbody.add_body(name="obstacle", pos=[0.35, 0.20, 0.35])
    geom = body.add_geom(name="obs_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.08, 0.08, 0.40])
    geom.density = 10000.0
    geom.friction = [0.8, 0.005, 0.0001]

    q_start = np.array([0.0, 0.3, -0.8, 0.0, 0.0, 0.0])
    q_goal = q_start + np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    with SimRobot(
        spec,
        start=q_start,
        timestep=0.002,
        overload_mode="ignore",
        collision_sensitivity=3,
        collision_rebound=rebound,
        servo_lag=lag_mode,
    ) as robot:
        with pytest.raises(CollisionMonitorError):
            robot.move_joints(q_goal, duration=1.0, wait=True)
        assert robot.collision_monitor.is_latched
        q_after_latch = robot.get_joint_positions().copy()
        ctrl_after_latch = robot.data.ctrl[robot._arm_act_ids].copy()

        # Clearing the latch and stepping must hold the stopped/rebounded pose, not replay q_goal.
        robot.clean_collision_error()
        for _ in range(100):
            robot.step()
        np.testing.assert_allclose(robot.data.ctrl[robot._arm_act_ids], ctrl_after_latch, atol=1e-4)
        np.testing.assert_allclose(robot.get_joint_positions(), q_after_latch, atol=0.03)
        assert float(np.linalg.norm(robot.get_joint_positions() - q_goal)) > 0.2
