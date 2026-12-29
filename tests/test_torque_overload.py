"""Tests for runtime arm joint torque overload detection (SimRobot, RailSimulation, tasks.dynamics)."""

from __future__ import annotations

import warnings
from pathlib import Path

import mujoco
import numpy as np
import pytest

from ufactory_mujoco import (
    ArmTorqueMonitor,
    RailSimulation,
    SimRobot,
    TorqueOverloadError,
    TorqueOverloadEvent,
    TorqueOverloadSummary,
    TorqueOverloadWarning,
    load_model,
    model_dir,
    resolve_arm_scene,
)
from ufactory_mujoco.tasks import dynamics as dynamics_task


def _loaded_xarm6_spec(payload_kg: float = 0.0) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(resolve_arm_scene("xarm6", None, "scene")))
    if payload_kg > 0.0:
        site = next(s for s in spec.sites if s.name == "attachment_site")
        body = site.parent
        payload = body.add_body(name="heavy_payload", pos=[0.0, 0.0, 0.05])
        payload.mass = payload_kg
        payload.inertia = [0.02, 0.02, 0.02]
    return spec


def test_unloaded_smooth_motion_has_zero_overload() -> None:
    """Normal smooth motion stays within hardware forcerange and emits no overload warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", TorqueOverloadWarning)
        with SimRobot("xarm6") as robot:
            q0 = robot.get_joint_positions()
            q1 = q0 + np.array([0.2, -0.3, -0.2, 0.2, 0.3, 0.1])
            robot.move_joints(q1, duration=0.4)
            summary = robot.torque_overload_summary()

    overload_warns = [w for w in caught if issubclass(w.category, TorqueOverloadWarning)]
    assert overload_warns == []
    assert isinstance(summary, TorqueOverloadSummary)
    assert summary.steps > 100
    assert summary.overload_steps == 0
    assert summary.overload_episodes == 0
    assert summary.max_contiguous_overload_steps == 0
    assert 0.0 < summary.max_utilization <= 1.0
    assert summary.max_feedforward_utilization <= 1.0
    assert summary.peak_event is None
    assert all(count == 0 for count in summary.per_joint_overload_steps.values())


def test_warn_mode_emits_once_per_contiguous_episode() -> None:
    """Default warn mode warns once per contiguous overload episode and warns again after recovery."""
    # Hold out horizontally with a 25 kg overload payload so joint2/joint3 ff exceeds actuator limits immediately.
    spec = _loaded_xarm6_spec(payload_kg=25.0)
    horizontal_q = np.array([0.0, 1.3, 0.0, 0.0, 0.0, 0.0])

    with SimRobot(spec, start=horizontal_q) as robot:
        assert robot.torque_monitor.mode == "warn"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", TorqueOverloadWarning)
            for _ in range(15):
                robot.step()
            episode1 = robot.torque_overload_summary()
            warns1 = [w for w in caught if issubclass(w.category, TorqueOverloadWarning)]
            assert len(warns1) == 1
            assert episode1.overload_steps == 15
            assert episode1.overload_episodes == 1
            assert episode1.max_contiguous_overload_steps == 15
            assert episode1.max_utilization > 1.0
            assert episode1.peak_event is not None
            assert isinstance(episode1.peak_event, TorqueOverloadEvent)

            # Move to upright posture where gravity torque fits inside limits to close the episode.
            robot.data.qpos[: robot.n_arm] = 0.0
            robot.data.qvel[: robot.n_arm] = 0.0
            robot.data.ctrl[: robot.n_arm] = 0.0
            mujoco.mj_forward(robot.model, robot.data)
            for _ in range(10):
                robot.step()

            # Re-enter overloaded posture and confirm a second episode emits a second warning.
            robot.data.qpos[: robot.n_arm] = horizontal_q
            robot.data.qvel[: robot.n_arm] = 0.0
            robot.data.ctrl[: robot.n_arm] = horizontal_q
            mujoco.mj_forward(robot.model, robot.data)
            for _ in range(10):
                robot.step()
            episode2 = robot.torque_overload_summary()
            warns2 = [w for w in caught if issubclass(w.category, TorqueOverloadWarning)]
            assert len(warns2) == 2
            assert episode2.overload_episodes == 2
            assert episode2.overload_steps == 25

        robot.reset_torque_monitor()
        cleared = robot.torque_overload_summary()
        assert cleared.steps == 0
        assert cleared.overload_steps == 0
        assert cleared.overload_episodes == 0
        assert cleared.peak_event is None


def test_raise_mode_raises_and_clears_qfrc_applied() -> None:
    """raise mode raises TorqueOverloadError with event details and still zeros data.qfrc_applied."""
    spec = _loaded_xarm6_spec(payload_kg=25.0)
    horizontal_q = np.array([0.0, 1.3, 0.0, 0.0, 0.0, 0.0])

    with SimRobot(spec, start=horizontal_q, overload_mode="raise") as robot:
        with pytest.raises(TorqueOverloadError) as exc_info:
            robot.step()
        event = exc_info.value.event
        assert event.step == 0
        assert event.utilization > 1.0
        assert event.excess > 0.0
        assert event.joint_name.startswith("joint")
        assert np.all(robot.data.qfrc_applied == 0.0)


def test_ignore_mode_and_min_steps_filtering() -> None:
    """ignore mode records stats silently; min_steps filters brief transients."""
    spec = _loaded_xarm6_spec(payload_kg=25.0)
    horizontal_q = np.array([0.0, 1.3, 0.0, 0.0, 0.0, 0.0])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", TorqueOverloadWarning)
        with SimRobot(spec, start=horizontal_q, overload_mode="ignore") as robot:
            for _ in range(5):
                robot.step()
            summary = robot.torque_overload_summary()
    assert [w for w in caught if issubclass(w.category, TorqueOverloadWarning)] == []
    assert summary.overload_steps == 5
    assert summary.max_utilization > 1.0
    assert summary.peak_event is not None

    # min_steps=5: 2-step overloaded run does not warn; clean upright step resets; 5-step run warns once.
    with SimRobot(spec, start=horizontal_q, overload_mode="warn", overload_min_steps=5) as robot:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", TorqueOverloadWarning)
            robot.step()
            robot.step()
            assert [w for w in caught if issubclass(w.category, TorqueOverloadWarning)] == []
            assert robot.torque_overload_summary().overload_episodes == 0
            assert robot.torque_overload_summary().overload_steps == 2

            # Clean upright step resets contiguous counter.
            robot.data.qpos[: robot.n_arm] = 0.0
            robot.data.qvel[: robot.n_arm] = 0.0
            robot.data.ctrl[: robot.n_arm] = 0.0
            mujoco.mj_forward(robot.model, robot.data)
            robot.step()
            assert robot.torque_overload_summary().overload_steps == 2

            robot.data.qpos[: robot.n_arm] = horizontal_q
            robot.data.qvel[: robot.n_arm] = 0.0
            robot.data.ctrl[: robot.n_arm] = horizontal_q
            mujoco.mj_forward(robot.model, robot.data)
            for _ in range(5):
                robot.step()
            assert len([w for w in caught if issubclass(w.category, TorqueOverloadWarning)]) == 1
            assert robot.torque_overload_summary().overload_episodes == 1
            assert robot.torque_overload_summary().overload_steps == 7


def test_rail_simulation_overload_detection() -> None:
    """RailSimulation monitors arm joints and clears qfrc_applied even in raise mode."""
    with RailSimulation("xarm6_with_al0700", overload_mode="warn") as sim:
        sim.step()
        assert sim.torque_overload_summary().overload_steps == 0

    tight_warn_model = load_model("xarm6_with_al0700")
    j2_act = mujoco.mj_name2id(tight_warn_model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act2")
    tight_warn_model.actuator_forcerange[j2_act] = [-1.0, 1.0]
    with RailSimulation(tight_warn_model, overload_mode="warn") as sim:
        sim.set_arm_target_rad("joint2", 1.2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", TorqueOverloadWarning)
            for _ in range(5):
                sim.step()
            assert len([w for w in caught if issubclass(w.category, TorqueOverloadWarning)]) == 1
            assert sim.torque_overload_summary().overload_steps == 5

    tight_raise_model = load_model("xarm6_with_al0700")
    j2_act = mujoco.mj_name2id(tight_raise_model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act2")
    tight_raise_model.actuator_forcerange[j2_act] = [-1.0, 1.0]
    with RailSimulation(tight_raise_model, overload_mode="raise") as sim:
        sim.set_arm_target_rad("joint2", 1.2)
        with pytest.raises(TorqueOverloadError):
            sim.step()
        assert np.all(sim.data.qfrc_applied == 0.0)


def test_dynamics_monitored_sim_robot_fails_on_torque_overload(tmp_path: Path) -> None:
    """tasks.dynamics MonitoredSimRobot fails validation if combined arm torque exceeds limits."""
    # Build a temporary xArm6 scene with a 25 kg tip payload so normal motion triggers overload.
    src_scene = resolve_arm_scene("xarm6", None, "scene")
    xml_text = src_scene.read_text(encoding="utf-8")
    assets_link = tmp_path / "assets"
    assets_link.symlink_to(model_dir("xarm6") / "assets")
    (tmp_path / "xarm6.xml").write_text(
        (model_dir("xarm6") / "xarm6.xml")
        .read_text(encoding="utf-8")
        .replace(
            '<site name="attachment_site" pos="0 0 0"/>',
            '<site name="attachment_site" pos="0 0 0"/>'
            '<body name="overload_mass" pos="0 0 0.05">'
            '<inertial pos="0 0 0" mass="25" diaginertia="0.02 0.02 0.02"/>'
            "</body>",
        ),
        encoding="utf-8",
    )
    overloaded_scene = tmp_path / "scene.xml"
    overloaded_scene.write_text(xml_text, encoding="utf-8")

    checker = dynamics_task.make_checker(overloaded_scene)
    with dynamics_task.MonitoredSimRobot(overloaded_scene, checker) as robot:
        segments = (dynamics_task.MotionSegment("overloaded", np.array([0.0, 1.3, 0.0, 0.0, 0.0, 0.0]), 0.4),)
        report = dynamics_task.execute_motion(robot, segments)
    assert not report["success"]
    assert report["torque_overload_steps"] > 0
    assert report["max_total_torque_utilization"] > 1.0
    assert any("arm torque overload" in failure for failure in report["failures"])


def test_monitor_argument_validation() -> None:
    """ArmTorqueMonitor validates mode, min_steps, tol, and actuator range bounds."""
    model = mujoco.MjModel.from_xml_path(str(resolve_arm_scene("xarm6", None, "scene")))
    with pytest.raises(ValueError, match="overload mode"):
        ArmTorqueMonitor(model, [0], mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_steps"):
        ArmTorqueMonitor(model, [0], min_steps=0)
    with pytest.raises(ValueError, match="min_steps"):
        ArmTorqueMonitor(model, [0], min_steps=True)
    with pytest.raises(ValueError, match="tol"):
        ArmTorqueMonitor(model, [0], tol=-1e-3)
    with pytest.raises(IndexError):
        ArmTorqueMonitor(model, [model.nu])


def test_runtime_forcerange_changes_update_monitor_limits() -> None:
    """Issue #09: runtime tighten/widen/re-tighten of forcerange updates counts, alerts, and events."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", TorqueOverloadWarning)
        with SimRobot("xarm6", overload_mode="warn") as robot:
            # Tighten joint2 after construction
            robot.model.actuator_forcerange[1] = [-1.0, 1.0]
            robot.step()
            s1 = robot.torque_overload_summary()
            assert s1.overload_steps == 1
            assert s1.overload_episodes == 1
            assert s1.peak_event is not None
            assert s1.peak_event.joint_name == "joint2"
            assert s1.peak_event.limit_low == pytest.approx(-1.0)
            assert s1.peak_event.limit_high == pytest.approx(1.0)
            warns1 = [w for w in caught if issubclass(w.category, TorqueOverloadWarning)]
            assert len(warns1) == 1
            assert "[-1.000, 1.000]" in str(warns1[0].message)

            # Widen back within torque range -> no new overload, closes episode
            robot.model.actuator_forcerange[1] = [-50.0, 50.0]
            for _ in range(3):
                robot.step()
            s2 = robot.torque_overload_summary()
            assert s2.overload_steps == 1
            assert s2.overload_episodes == 1

            # Re-tighten to +-2 Nm -> triggers a second overload episode with live [-2, 2] limits
            robot.model.actuator_forcerange[1] = [-2.0, 2.0]
            robot.step()
            s3 = robot.torque_overload_summary()
            assert s3.overload_steps == 2
            assert s3.overload_episodes == 2
            warns2 = [w for w in caught if issubclass(w.category, TorqueOverloadWarning)]
            assert len(warns2) == 2
            assert "[-2.000, 2.000]" in str(warns2[1].message)

    # raise mode reflects current tightened limits in TorqueOverloadError.event
    with SimRobot("xarm6", overload_mode="raise") as robot_raise:
        robot_raise.model.actuator_forcerange[1] = [-2.0, 2.0]
        with pytest.raises(TorqueOverloadError) as exc_info:
            robot_raise.step()
        assert exc_info.value.event.limit_low == pytest.approx(-2.0)
        assert exc_info.value.event.limit_high == pytest.approx(2.0)

    # Actuator starting with (0, 0) forcerange is tracked if given finite non-zero limits later
    model = mujoco.MjModel.from_xml_path(str(resolve_arm_scene("xarm6", None, "scene")))
    model.actuator_forcerange[1] = [0.0, 0.0]
    monitor = ArmTorqueMonitor(model, [1], mode="raise")
    data = mujoco.MjData(model)
    model.actuator_forcerange[1] = [-1.5, 1.5]
    with pytest.raises(TorqueOverloadError) as exc_info2:
        monitor.check_step(data, tau_ff=np.array([4.0]))
    assert exc_info2.value.event.limit_low == pytest.approx(-1.5)
    assert exc_info2.value.event.limit_high == pytest.approx(1.5)


def test_nonfinite_torques_raise_and_do_not_count_as_recovery() -> None:
    """Issue #11: non-finite ff or fb torques raise ValueError and never clear contiguous overload state."""
    model = mujoco.MjModel.from_xml_path(str(resolve_arm_scene("xarm6", None, "scene")))

    for mode in ("raise", "warn", "ignore"):
        mon1 = ArmTorqueMonitor(model, [1], mode=mode)
        data = mujoco.MjData(model)
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="Non-finite feedforward"):
                mon1.check_step(data, tau_ff=np.array([bad_val]))
            assert mon1.summary().steps == 0
            assert mon1.summary().max_utilization == 0.0
            assert mon1.summary().overload_steps == 0

            data.actuator_force[1] = bad_val
            with pytest.raises(ValueError, match="Non-finite feedback"):
                mon1.check_step(data, tau_ff=np.array([0.0]))
            data.actuator_force[1] = 0.0
            assert mon1.summary().steps == 0

        # Overflow to Inf when summing huge finite ff and fb
        data.actuator_force[1] = 1e308
        with pytest.raises(ValueError, match="Non-finite total"):
            mon1.check_step(data, tau_ff=np.array([1e308]))
        data.actuator_force[1] = 0.0

    # Invalid NaN samples between overload steps must NOT reset _contiguous or split an episode
    model.actuator_forcerange[1] = [-1.0, 1.0]
    mon_multi = ArmTorqueMonitor(model, range(6), mode="warn", min_steps=2)
    data = mujoco.MjData(model)
    ff_over = np.array([0.0, 5.0, 0.0, 0.0, 0.0, 0.0])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", TorqueOverloadWarning)
        # Step 1: overload (contiguous = 1)
        mon_multi.check_step(data, tau_ff=ff_over)
        assert mon_multi.summary().overload_steps == 1
        assert mon_multi.summary().overload_episodes == 0

        # Invalid NaN feedforward & feedback on later joint -> raises ValueError, preserves contiguous == 1
        with pytest.raises(ValueError, match="Non-finite feedforward"):
            mon_multi.check_step(data, tau_ff=np.array([0.0, 0.0, float("nan"), 0.0, 0.0, 0.0]))
        data.actuator_force[3] = float("nan")
        with pytest.raises(ValueError, match="Non-finite feedback"):
            mon_multi.check_step(data, tau_ff=np.zeros(6))
        data.actuator_force[3] = 0.0
        assert mon_multi.summary().steps == 1

        # Step 2: overload completes contiguous == 2 -> triggers the single episode
        mon_multi.check_step(data, tau_ff=ff_over)
        assert mon_multi.summary().steps == 2
        assert mon_multi.summary().overload_steps == 2
        assert mon_multi.summary().overload_episodes == 1
        assert len([w for w in caught if issubclass(w.category, TorqueOverloadWarning)]) == 1

        # Active episode must NOT close on a NaN sample and reopen on the next overload step
        with pytest.raises(ValueError, match="Non-finite feedforward"):
            mon_multi.check_step(data, tau_ff=np.array([0.0, float("nan"), 0.0, 0.0, 0.0, 0.0]))
        mon_multi.check_step(data, tau_ff=ff_over)
        assert mon_multi.summary().overload_episodes == 1
        assert len([w for w in caught if issubclass(w.category, TorqueOverloadWarning)]) == 1


def test_raise_mode_continues_raising_and_asymmetric_utilization() -> None:
    """P2-1: raise mode keeps raising on continued overload; non-zero-crossing ranges stay finite."""
    from ufactory_mujoco.torque_monitor import _signed_utilization

    # Strictly positive range [10, 20] -> centered midpoint utilization, finite when below 10
    assert _signed_utilization(15.0, 10.0, 20.0) == pytest.approx(0.0)
    assert _signed_utilization(10.0, 10.0, 20.0) == pytest.approx(1.0)
    assert _signed_utilization(20.0, 10.0, 20.0) == pytest.approx(1.0)
    assert _signed_utilization(5.0, 10.0, 20.0) == pytest.approx(2.0)
    assert _signed_utilization(0.0, 10.0, 20.0) == pytest.approx(3.0)

    # Zero-bounded range [0, 20] -> 0 maps to 0.0, negative overload is finite > 1.0
    assert _signed_utilization(0.0, 0.0, 20.0) == pytest.approx(0.0)
    assert _signed_utilization(10.0, 0.0, 20.0) == pytest.approx(0.5)
    assert _signed_utilization(-10.0, 0.0, 20.0) == pytest.approx(1.5)
    assert _signed_utilization(5.0, -20.0, 0.0) == pytest.approx(1.25)

    model = mujoco.MjModel.from_xml_path(str(resolve_arm_scene("xarm6", None, "scene")))
    model.actuator_forcerange[1] = [-1.0, 1.0]
    data = mujoco.MjData(model)
    mon = ArmTorqueMonitor(model, [1], mode="raise", min_steps=1)
    for step_idx in range(3):
        with pytest.raises(TorqueOverloadError) as exc_info:
            mon.check_step(data, tau_ff=np.array([3.0]))
        assert exc_info.value.event.step == step_idx
    assert mon.summary().overload_steps == 3
    assert mon.summary().overload_episodes == 1


def test_m08_forcelimited_degenerate_limits_validation_and_external_qfrc() -> None:
    """M08: honor actuator_forcelimited, enforce [0,0], reject bad configs/tau_ff, preserve external qfrc_applied."""
    import math

    from ufactory_mujoco._sim_step import step_with_arm_feedforward

    model = mujoco.MjModel.from_xml_path(str(resolve_arm_scene("xarm6", None, "scene")))
    data = mujoco.MjData(model)

    # 1. forcelimited == 0 skips check even when forcerange is tiny.
    model.actuator_forcelimited[1] = 0
    model.actuator_forcerange[1] = [-0.1, 0.1]
    mon_unlim = ArmTorqueMonitor(model, [1], mode="raise")
    assert mon_unlim.check_step(data, tau_ff=np.array([100.0])) is None
    assert mon_unlim.summary().overload_steps == 0

    # 2. forcelimited == 1 with forcerange == [0, 0] flags non-zero ff and accepts zero.
    model.actuator_forcelimited[1] = 1
    model.actuator_forcerange[1] = [0.0, 0.0]
    mon_zero = ArmTorqueMonitor(model, [1], mode="raise")
    assert mon_zero.check_step(data, tau_ff=np.array([0.0])) is None
    with pytest.raises(TorqueOverloadError) as exc_zero:
        mon_zero.check_step(data, tau_ff=np.array([1.0]))
    assert math.isinf(exc_zero.value.event.utilization)

    # 3. Inverted forcerange raises ValueError.
    model.actuator_forcerange[1] = [5.0, -5.0]
    with pytest.raises(ValueError, match="Invalid actuator forcerange"):
        ArmTorqueMonitor(model, [1], mode="raise").check_step(data, tau_ff=np.array([0.0]))

    # 4. Duplicate actuator id, same-joint multiple actuators, and non-1-DOF joint raise ValueError.
    with pytest.raises(ValueError, match="Duplicate actuator id"):
        ArmTorqueMonitor(model, [0, 0])

    dup_spec = mujoco.MjSpec()
    b = dup_spec.worldbody.add_body(name="arm")
    b.add_joint(name="j1", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1])
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05], mass=1.0)
    a1 = dup_spec.add_actuator(name="a1", target="j1")
    a1.trntype = mujoco.mjtTrn.mjTRN_JOINT
    a2 = dup_spec.add_actuator(name="a2", target="j1")
    a2.trntype = mujoco.mjtTrn.mjTRN_JOINT
    dup_model = dup_spec.compile()
    with pytest.raises(ValueError, match="Multiple actuators"):
        ArmTorqueMonitor(dup_model, [0, 1])

    ball_spec = mujoco.MjSpec()
    bb = ball_spec.worldbody.add_body(name="ball_b")
    bb.add_joint(name="jb", type=mujoco.mjtJoint.mjJNT_BALL)
    bb.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05], mass=1.0)
    ab = ball_spec.add_actuator(name="ab", target="jb")
    ab.trntype = mujoco.mjtTrn.mjTRN_JOINT
    ball_model = ball_spec.compile()
    with pytest.raises(ValueError, match="non-1-DOF"):
        ArmTorqueMonitor(ball_model, [0])

    # 5. Wrong-length or 2-D tau_ff raises ValueError.
    model2 = mujoco.MjModel.from_xml_path(str(resolve_arm_scene("xarm6", None, "scene")))
    mon_ok = ArmTorqueMonitor(model2, [0, 1], mode="raise")
    for bad_ff in (np.zeros(3), np.zeros(20), np.zeros((1, 2))):
        with pytest.raises(ValueError, match="tau_ff"):
            mon_ok.check_step(data, tau_ff=bad_ff)

    # 6. step_with_arm_feedforward & _update_ft_sensor preserve external qfrc_applied and isolate monitor tau_ff.
    with SimRobot("xarm6_with_ft_sensor", overload_mode="ignore") as bot:
        ext = np.array([0.5, -1.25, 0.75, 0.0, 0.0, 0.0])
        bot.data.qfrc_applied[bot._arm_dof_ids] = ext
        bot.step()
        np.testing.assert_allclose(bot.data.qfrc_applied[bot._arm_dof_ids], ext, rtol=0.0, atol=0.0)
        bot.get_ft_sensor_reading()
        np.testing.assert_allclose(bot.data.qfrc_applied[bot._arm_dof_ids], ext, rtol=0.0, atol=0.0)

    # Verify monitor receives pure gravity feedforward without external disturbance torque.
    m_ext = mujoco.MjModel.from_xml_path(str(resolve_arm_scene("xarm6", None, "scene")))
    m_ext.actuator_forcerange[1] = [-50.0, 50.0]
    d_ext = mujoco.MjData(m_ext)
    d_ext.qpos[:] = [0.0, -0.5, -0.5, 0.0, 0.5, 0.0]
    d_ext.ctrl[:] = d_ext.qpos[:]
    d_ext.qfrc_applied[1] = 200.0
    mon_ext = ArmTorqueMonitor(m_ext, range(6), mode="ignore")
    step_with_arm_feedforward(m_ext, d_ext, np.arange(6), torque_monitor=mon_ext)
    np.testing.assert_allclose(d_ext.qfrc_applied[1], 200.0, rtol=0.0, atol=0.0)
    assert mon_ext.summary().max_feedforward_utilization < 1.0


def test_l03_torque_overload_warning_points_to_caller() -> None:
    """L03: TorqueOverloadWarning points to this test file across check_step/SimRobot/RailSimulation."""
    from ufactory_mujoco.linear_motor import RailSimulation

    this_file = __file__
    model = mujoco.MjModel.from_xml_path(str(resolve_arm_scene("xarm6", None, "scene")))
    model.actuator_forcerange[1] = [-1.0, 1.0]
    data = mujoco.MjData(model)
    mon = ArmTorqueMonitor(model, [1], mode="warn")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", TorqueOverloadWarning)
        mon.check_step(data, tau_ff=np.array([5.0]))
    assert caught and caught[0].filename == this_file

    with SimRobot("xarm6", overload_mode="warn") as robot:
        robot.model.actuator_forcerange[1] = [-1.0, 1.0]
        with warnings.catch_warnings(record=True) as caught_step:
            warnings.simplefilter("always", TorqueOverloadWarning)
            robot.step()
        assert caught_step and caught_step[0].filename == this_file

        robot.reset_torque_monitor()
        with warnings.catch_warnings(record=True) as caught_move:
            warnings.simplefilter("always", TorqueOverloadWarning)
            robot.move_joints(robot.get_joint_positions(), duration=0.02, wait=False)
        assert caught_move and caught_move[0].filename == this_file

    with RailSimulation("xarm6_with_al0700", overload_mode="warn") as rail:
        j2_aid = int(rail.torque_monitor._act_ids[1])
        rail.model.actuator_forcerange[j2_aid] = [-1.0, 1.0]
        with warnings.catch_warnings(record=True) as caught_rail:
            warnings.simplefilter("always", TorqueOverloadWarning)
            rail.step()
        assert caught_rail and caught_rail[0].filename == this_file


def test_b05_reordered_actuators_use_explicit_dof_order() -> None:
    """B05: feedforward torques map by DOF id when actuators are reordered relative to DOFs."""
    from ufactory_mujoco._sim_step import step_with_arm_feedforward
    xml = """<mujoco model="reorder">
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <body name="b1"><joint name="jz" type="slide" axis="0 0 1"/><geom type="sphere" size="0.05" mass="1"/></body>
        <body name="b2"><joint name="jx" type="slide" axis="1 0 0"/><geom type="sphere" size="0.05" mass="1"/></body>
      </worldbody>
      <actuator>
        <position name="ax" joint="jx" kp="100" kv="10" forcelimited="true" forcerange="-1 1"/>
        <position name="az" joint="jz" kp="100" kv="10" forcelimited="true" forcerange="-20 20"/>
      </actuator>
    </mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mon = ArmTorqueMonitor(m, [0, 1], mode="ignore")
    step_with_arm_feedforward(m, d, np.array([0, 1]), torque_monitor=mon)
    summary = mon.summary()
    assert summary.overload_steps == 0
    assert summary.max_feedforward_utilization == pytest.approx(9.81 / 20.0, abs=1e-6)

    # Reordered actuators: tau_ff is always expected in monitored arm-actuator order.
    assert mon.check_step(d, tau_ff=np.array([0.0, 9.81])) is None
    with pytest.raises(ValueError, match="tau_ff must be 1-D of length 2"):
        mon.check_step(d, tau_ff=np.array([0.0]))
