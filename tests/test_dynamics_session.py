"""RealRobotSession dynamics safety, sim-collision, and fail-closed state-machine tests."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from _helpers import (
    SYNTHETIC_XARM6_SN,
    make_mock_arm_api,
    synthetic_calibration_path,
)
from _helpers import (
    init_manual_real_session as _init_manual_session,
)
from _helpers import (
    make_sim_session_mock_arm as _make_sim_session_mock_arm,
)
from _helpers import (
    wire_fake_sdk_session as _wire_fake_sdk_session,
)

from ufactory_mujoco.dynamics import (
    DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S,
    MAX_DYNAMICS_MOVE_SPEED_DEG_S,
    MAX_DYNAMICS_MOVE_SPEED_RAD_S,
    SafePose,
    validate_dynamics_move_speed,
)
from ufactory_mujoco.dynamics import cli as dyn_cli
from ufactory_mujoco.dynamics.profiles import (
    dynamics_default_configs,
    get_robot_runtime_profile,
)
from ufactory_mujoco.dynamics.session import RealRobotSession, RobotMotionError
from ufactory_mujoco.safety import (
    SafetyGateError,
    authorize_controller_sim,
    authorize_dynamics_hardware_check,
    authorize_real_motion,
)

ROOT = Path(__file__).resolve().parent.parent
ALL_ROBOTS = ("xarm5", "xarm6", "xarm7", "lite6", "uf850")


def test_check_controller_tcp_offset_z_blocks_nonzero_offset_below_table(monkeypatch):
    monkeypatch.setattr("ufactory_mujoco.calibration.time.sleep", lambda *_a: None)
    arm = make_mock_arm_api()
    arm.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]

    def fk(angles, input_is_radian=True, return_is_radian=True):
        del input_is_radian, return_is_radian
        if np.allclose(angles, np.zeros(6)):
            return 0, [207.0, 0.0, -60.0, 3.14, 0.0, 0.0]
        return 0, [300.0, 0.0, 200.0, 3.14, 0.0, 0.0]

    arm.get_forward_kinematics.side_effect = fk
    session = _init_manual_session(arm)

    poses = [
        SafePose("0", np.array([0.5, -0.5, 0.0, 0.0, 0.0, 0.0]), 200.0),
        SafePose("9", np.zeros(6), 112.0),
    ]
    reasons = dyn_cli._check_controller_tcp_offset_z(session, poses, np.zeros(6))
    assert reasons == ["home: EE z -60.00 mm <= 0.00 mm"]

    arm.tcp_offset = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert dyn_cli._check_controller_tcp_offset_z(session, poses, np.zeros(6)) == []



def test_configure_for_dynamics_re_enables_after_gravity_and_load():
    arm = make_mock_arm_api()
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.return_value = 0
    arm.set_gravity_direction.return_value = 0
    arm.set_tcp_load.return_value = 0
    arm.set_report_tau_or_i.return_value = 0

    session = _init_manual_session(arm, unlock_dynamics=True)
    session.configure_for_dynamics()
    arm.set_gravity_direction.assert_called_once_with([0.0, 0.0, -1.0])
    arm.set_tcp_load.assert_called_once_with(0, [0, 0, 0])
    arm.set_report_tau_or_i.assert_called_once_with(0)
    call_names = [call_item[0] for call_item in arm.mock_calls]
    idx_grav = call_names.index("set_gravity_direction")
    idx_load = call_names.index("set_tcp_load")
    assert idx_grav < idx_load
    assert "motion_enable" in call_names[idx_grav + 1 : idx_load]
    assert "motion_enable" in call_names[idx_load + 1 :]



def test_real_robot_session_enforces_read_only_and_sim_isolation(monkeypatch):
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)
    arm = make_mock_arm_api()
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.return_value = 0
    arm.set_gravity_direction.return_value = 0
    arm.set_tcp_load.return_value = 0
    arm.set_report_tau_or_i.return_value = 0
    arm.set_simulation_robot.return_value = 0
    arm.set_self_collision_detection.return_value = 0
    arm.get_joint_states.return_value = (0, [np.zeros(7).tolist(), np.zeros(7).tolist(), np.zeros(7).tolist()])
    arm.set_servo_angle.return_value = 0

    session = _init_manual_session(arm)

    # Read-only by default: refuses configuration and motion
    with pytest.raises(SafetyGateError, match="read-only"):
        session.configure_for_dynamics()
    with pytest.raises(SafetyGateError, match="read-only"):
        session.configure_for_simulation_collision_check()
    with pytest.raises(SafetyGateError, match="read-only"):
        session.move_to(np.zeros(6), speed_rad_s=0.1)

    # Task-scoped MotionApproval cannot unlock RealRobotSession
    calib_path = synthetic_calibration_path("xarm6", serial_number=arm.get_robot_sn()[1])
    task_approval = authorize_real_motion(
        arm, robot="xarm6", calibration=calib_path, preflight_ok=True, confirm_real=True, cycles=1
    )
    with pytest.raises(SafetyGateError, match="scope"):
        session.unlock_motion(task_approval)

    # ControllerSimApproval allows simulation setup & virtual motion only when is_simulation_robot=True
    sim_approval, _ = authorize_controller_sim(
        arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    session.unlock_controller_sim(sim_approval)
    assert session.simulation_unlocked and not session.motion_unlocked
    with pytest.raises(SafetyGateError, match="read-only"):
        session.configure_for_dynamics()
    arm.is_simulation_robot = False
    with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
        session.move_to(np.full(6, 0.1), speed_rad_s=0.1)
    arm.set_servo_angle.assert_not_called()

    arm.set_state.side_effect = lambda st=0: setattr(arm, "state", 2 if st == 0 else st) or 0
    arm.get_state.side_effect = lambda: (0, arm.state)
    arm.set_simulation_robot.side_effect = (
        lambda on_off=False: setattr(arm, "is_simulation_robot", bool(on_off)) or 0
    )
    arm.set_self_collision_detection.side_effect = (
        lambda val: setattr(arm, "self_collision_params", [bool(val), 0, [0] * 6]) or 0
    )
    session.configure_for_simulation_collision_check()
    assert arm.is_simulation_robot is True
    assert session.move_to(np.full(6, 0.1), speed_rad_s=0.1) == 0
    assert arm.set_servo_angle.call_count == 1



def test_ensure_ready_refuses_faulted_controller_and_checks_post_enable_state(monkeypatch):
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    arm = make_mock_arm_api()
    session = _init_manual_session(arm)
    session.unlock_motion(authorize_dynamics_hardware_check(arm, robot="xarm6", confirm_real=True))
    arm.get_err_warn_code.return_value = (0, [22, 0])
    arm.get_state.return_value = (0, 4)

    with pytest.raises(SafetyGateError, match="controller is not healthy"):
        session.ensure_ready()
    arm.clean_error.assert_not_called()

    # Initial stop states (4/5) succeed when error_code == 0 and set_state(0) transitions to 2
    for init_state in (4, 5):
        arm_ok = make_mock_arm_api()
        arm_ok.state = init_state
        arm_ok.motion_enable.return_value = 0
        arm_ok.set_mode.return_value = 0
        arm_ok.set_state.side_effect = lambda st=0, _a=arm_ok: setattr(_a, "state", 2 if st == 0 else st) or 0
        arm_ok.get_state.side_effect = lambda _a=arm_ok: (0, _a.state)
        s_ok = _init_manual_session(arm_ok)
        s_ok.unlock_motion(authorize_dynamics_hardware_check(arm_ok, robot="xarm6", confirm_real=True))
        s_ok.ensure_ready()
        arm_ok.set_state.assert_called_once_with(0)

    # Post-enable get_state() returning STOP(4) or DECEL_STOP(5) stops and fails closed
    for bad_post in (4, 5):
        arm2 = make_mock_arm_api()
        arm2.motion_enable.return_value = 0
        arm2.set_mode.return_value = 0
        arm2.set_state.side_effect = (
            lambda st=0, _a=arm2, _bp=bad_post: setattr(_a, "state", _bp if st == 0 else st) or 0
        )
        arm2.get_state.side_effect = lambda _a=arm2: (0, _a.state)
        session2 = _init_manual_session(arm2)
        session2.unlock_motion(authorize_dynamics_hardware_check(arm2, robot="xarm6", confirm_real=True))
        with pytest.raises(SafetyGateError, match="did not enter ready state"):
            session2.ensure_ready()
        assert arm2.set_state.call_args_list[-1].args == (4,)



def test_real_robot_collect_hold_samples_uses_statistics():
    arm = make_mock_arm_api()
    arm.get_joint_states.return_value = (0, [np.zeros(7).tolist(), np.zeros(7).tolist(), np.ones(7).tolist()])
    arm.get_joints_torque.return_value = (0, np.ones(7).tolist())
    session = _init_manual_session(arm)

    sample = session.collect_hold_samples(duration_s=0.0)
    assert sample.n_samples == 1
    np.testing.assert_allclose(sample.tau, np.ones(6))
    np.testing.assert_allclose(sample.tau_direct, np.ones(6))



def test_run_sim_collision_chain_records_order_and_failure():
    arm = make_mock_arm_api()
    arm.error_code = 0
    session = _init_manual_session(arm)

    def move_to(q, *, speed_rad_s, wait, move_strategy):
        del speed_rad_s, wait, move_strategy
        if float(np.asarray(q)[0]) == 0.2:
            raise RobotMotionError(
                "collision",
                code=22,
                waypoint_index=1,
                waypoint_count=1,
                target_q=q,
                waypoint_q=q,
            )
        return 0

    session.move_to = move_to
    poses = [
        ("0", np.zeros(6)),
        ("bad", np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])),
        ("next", np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0])),
    ]
    results = dyn_cli.run_sim_collision_chain(
        session,
        poses,
        speed_rad_s=DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S,
        move_strategy="direct",
    )
    assert [r.passed for r in results] == [True, False, False]
    assert results[1].error_code == 22
    assert results[2].error_code == 22
    assert "skipped after self-collision" in results[2].message



def test_validate_dynamics_move_speed_and_runtime_defaults():
    assert MAX_DYNAMICS_MOVE_SPEED_DEG_S == 40.0
    assert math.isclose(MAX_DYNAMICS_MOVE_SPEED_RAD_S, math.radians(40.0), rel_tol=0.0, abs_tol=1e-12)
    assert validate_dynamics_move_speed(0.1) == pytest.approx(0.1)
    assert validate_dynamics_move_speed(math.radians(40.0)) <= MAX_DYNAMICS_MOVE_SPEED_RAD_S
    for robot_key in ALL_ROBOTS:
        speed = get_robot_runtime_profile(robot_key).dynamics.default_move_speed_rad_s
        assert 0.0 < speed <= MAX_DYNAMICS_MOVE_SPEED_RAD_S
    for bad_speed in (0.0, -0.1, float("nan"), float("inf"), 0.70, math.radians(40.01)):
        with pytest.raises(ValueError):
            validate_dynamics_move_speed(bad_speed)



def test_xarm_robot_caps_joint_speed_when_configured():
    from ufactory_mujoco.safety import authorize_real_motion
    from ufactory_mujoco.xarm_robot import XArmRobot

    calib_path = synthetic_calibration_path("xarm6", serial_number=SYNTHETIC_XARM6_SN)
    arm = make_mock_arm_api()
    arm.connected = True
    arm.error_code = 0
    arm.warn_code = 0
    arm.state = 2
    arm.axis = 6
    arm.get_err_warn_code.return_value = (0, [0, 0])
    arm.get_state.return_value = (0, 2)
    arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm.get_servo_angle.return_value = (0, [0.0] * 7)
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.return_value = 0
    arm.set_servo_angle.return_value = 0

    approval = authorize_real_motion(
        arm, robot="xarm6", calibration=calib_path, preflight_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(
        robot="xarm6",
        calibration=calib_path,
        read_only=False,
        approval=approval,
        arm_api=arm,
        max_joint_speed_rad_s=MAX_DYNAMICS_MOVE_SPEED_RAD_S,
    ) as robot:
        robot.move_joints(np.array([0.8, 0.0, 0.0, 0.0, 0.0, 0.0]), duration=0.5, wait=True)

    assert arm.set_servo_angle.call_count == 1
    cmd_speed = arm.set_servo_angle.call_args.kwargs["speed"]
    assert cmd_speed <= MAX_DYNAMICS_MOVE_SPEED_RAD_S



def test_real_robot_session_premotion_drift_and_return_home_propagation(monkeypatch):
    from ufactory_mujoco.dynamics.session import PreMotionCheckError

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)
    arm = make_mock_arm_api()
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.return_value = 0
    arm.set_servo_angle.return_value = 0

    session = _init_manual_session(arm, unlock_dynamics=True)

    # Dual-read sees > 1 deg drift -> raises PreMotionCheckError BEFORE motion_enable / set_servo_angle
    drifted = np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
    arm.get_joint_states.return_value = (0, [drifted.tolist(), [0.0] * 6, [0.0] * 6])
    with pytest.raises(PreMotionCheckError, match="drifted before motion start"):
        session.move_to(np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0]), expected_start_q=np.zeros(6))
    arm.set_servo_angle.assert_not_called()
    arm.motion_enable.assert_not_called()

    # return_home propagates motion errors rather than swallowing with [WARN]
    arm.get_joint_states.return_value = (0, [[0.2, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0] * 6, [0.0] * 6])
    arm.set_servo_angle.return_value = 11
    with pytest.raises(RobotMotionError, match="code=11"):
        session.return_home(expected_start_q=np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0]))



def test_session_sim_only_aborts_if_sim_exits_during_ready_or_waypoints(monkeypatch):
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    for bad_flag in (False, None, "false"):
        arm = make_mock_arm_api()
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0
        arm.set_servo_angle.return_value = 0
        arm.get_joint_states.return_value = (0, [[0.0] * 7, [0.0] * 7, [0.0] * 7])
        arm.is_simulation_robot = False

        def set_state_flip(state=0, _arm=arm, _bf=bad_flag):
            if int(state) == 0 and _arm.is_simulation_robot is True:
                _arm.is_simulation_robot = _bf
            _arm.state = 2 if int(state) == 0 else int(state)
            return 0

        arm.set_state.side_effect = set_state_flip
        session = _init_manual_session(arm, unlock_sim=True)
        arm.is_simulation_robot = True
        with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
            session.move_to(np.full(6, 0.1), speed_rad_s=0.1)
        arm.set_servo_angle.assert_not_called()

    # Exits simulation between axis-sequential waypoints -> waypoint 2 is not sent
    arm2 = make_mock_arm_api()
    arm2.motion_enable.return_value = 0
    arm2.set_mode.return_value = 0
    arm2.set_state.return_value = 0
    current_q = [0.0] * 6

    def servo_move(angle=None, **_kw):
        current_q[:] = list(angle)
        arm2.is_simulation_robot = False
        return 0

    arm2.set_servo_angle.side_effect = servo_move
    arm2.get_joint_states.side_effect = lambda **_kw: (0, [list(current_q), [0.0] * 6, [0.0] * 6])
    session2 = _init_manual_session(arm2, unlock_sim=True)
    arm2.is_simulation_robot = True
    with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
        session2.move_to(np.array([0.1, 0.2, 0.0, 0.0, 0.0, 0.0]), speed_rad_s=0.1, move_strategy="axis-sequential")
    assert arm2.set_servo_angle.call_count == 1



def test_session_blocks_post_ready_start_drift_and_invalid_feedback_for_sampling_and_home(monkeypatch):
    from ufactory_mujoco.dynamics.session import PreMotionCheckError

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    for action_name in ("sample_at_hold", "return_home", "invalid_feedback"):
        arm = make_mock_arm_api()
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0
        arm.set_servo_angle.return_value = 0
        read_idx = {"n": 0}
        drifted = [math.radians(3.0), 0.0, 0.0, 0.0, 0.0, 0.0]

        def get_joints(_read_idx=read_idx, _action_name=action_name, _drifted=drifted, **_kw):
            _read_idx["n"] += 1
            if _read_idx["n"] == 1:
                return (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
            if _action_name == "invalid_feedback":
                return (0, [[float("nan")] * 6, [0.0] * 6, [0.0] * 6])
            return (0, [_drifted, [0.0] * 6, [0.0] * 6])

        arm.get_joint_states.side_effect = get_joints
        arm.set_state.side_effect = (
            lambda state=0, _arm=arm: setattr(_arm, "state", 2 if int(state) == 0 else int(state)) or 0
        )
        arm.get_state.side_effect = lambda _arm=arm: (0, _arm.state)

        session = _init_manual_session(
            arm, home_qpos=np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0]), unlock_dynamics=True
        )

        with pytest.raises(PreMotionCheckError):
            if action_name == "return_home":
                session.return_home(expected_start_q=np.zeros(6))
            else:
                session.sample_at_hold(np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0]), expected_start_q=np.zeros(6))
        arm.set_servo_angle.assert_not_called()

    # Drift between axis-sequential waypoints aborts before next waypoint
    arm_seq = make_mock_arm_api()
    arm_seq.motion_enable.return_value = 0
    arm_seq.set_mode.return_value = 0
    arm_seq.set_state.return_value = 0
    seq_q = [0.0] * 6

    def seq_move(angle=None, **_kw):
        seq_q[:] = list(angle)
        seq_q[0] += math.radians(3.0)  # drifted after waypoint 1
        return 0

    arm_seq.set_servo_angle.side_effect = seq_move
    arm_seq.get_joint_states.side_effect = lambda **_kw: (0, [list(seq_q), [0.0] * 6, [0.0] * 6])
    session_seq = _init_manual_session(arm_seq, unlock_dynamics=True)
    with pytest.raises(PreMotionCheckError, match="drifted"):
        session_seq.move_to(
            np.array([0.1, 0.2, 0.0, 0.0, 0.0, 0.0]),
            speed_rad_s=0.1,
            move_strategy="axis-sequential",
        )
    assert arm_seq.set_servo_angle.call_count == 1



def test_sim_cleanup_auth_preexisting_sim_and_self_collision_readability(monkeypatch):
    from ufactory_mujoco.dynamics.session import controller_settings_changes, read_controller_settings

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    _new_session = _init_manual_session

    # #05a: Read-only and MotionApproval-only sessions cannot call finish_simulation_collision_check
    ro_arm = make_mock_arm_api()
    ro_session = _new_session(ro_arm)
    before = read_controller_settings(ro_arm)
    with pytest.raises(SafetyGateError, match="read-only|ControllerSimApproval"):
        ro_session.finish_simulation_collision_check(before)
    ro_session.unlock_motion(authorize_dynamics_hardware_check(ro_arm, robot="xarm6", confirm_real=True))
    with pytest.raises(SafetyGateError, match="ControllerSimApproval"):
        ro_session.finish_simulation_collision_check(before)
    ro_arm.set_state.assert_not_called()
    ro_arm.set_simulation_robot.assert_not_called()
    ro_arm.set_self_collision_detection.assert_not_called()
    ro_arm.motion_enable.assert_not_called()

    # #05b: Authorized session that never configured check performs zero writes on finish
    auth_arm = make_mock_arm_api()
    auth_session = _new_session(auth_arm)
    sim_app, _ = authorize_controller_sim(auth_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0)
    auth_session.unlock_controller_sim(sim_app)
    assert (
        auth_session.finish_simulation_collision_check(
            read_controller_settings(auth_arm), settle_timeout_s=0.0
        )
        == []
    )
    auth_arm.set_state.assert_not_called()
    auth_arm.set_simulation_robot.assert_not_called()
    auth_arm.set_self_collision_detection.assert_not_called()
    auth_arm.motion_enable.assert_not_called()
    auth_arm.set_mode.assert_not_called()

    # #05c: Pre-existing simulation mode is preserved by session cleanup (never calls set_simulation_robot(False))
    pre_arm = make_mock_arm_api()
    pre_arm.motion_enable.return_value = 0
    pre_arm.set_mode.return_value = 0
    pre_arm.set_state.return_value = 0
    pre_arm.set_self_collision_detection.side_effect = (
        lambda val: setattr(pre_arm, "self_collision_params", [bool(val), 0, [0] * 6]) or 0
    )
    pre_session = _new_session(pre_arm)
    pre_app, _ = authorize_controller_sim(pre_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0)
    pre_session.unlock_controller_sim(pre_app)
    pre_arm.is_simulation_robot = True
    pre_before = read_controller_settings(pre_arm)
    pre_session.configure_for_simulation_collision_check()
    pre_arm.set_simulation_robot.assert_not_called()
    problems = pre_session.finish_simulation_collision_check(pre_before, settle_timeout_s=0.0)
    assert problems == []
    assert pre_arm.is_simulation_robot is True
    pre_arm.set_simulation_robot.assert_not_called()

    # #06a: Missing/unreadable self_collision_params refuses configure (zero writes) and reports failure on finish
    for bad_sc in (None, [], [None, 0, []]):
        bad_arm = make_mock_arm_api()
        bad_arm.self_collision_params = bad_sc
        bad_session = _new_session(bad_arm)
        sim_app2, _ = authorize_controller_sim(
            bad_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
        )
        bad_session.unlock_controller_sim(sim_app2)
        bad_before = read_controller_settings(bad_arm)
        with pytest.raises(SafetyGateError, match="self_collision"):
            bad_session.configure_for_simulation_collision_check()
        bad_arm.set_self_collision_detection.assert_not_called()
        bad_arm.set_simulation_robot.assert_not_called()
        errs = bad_session.finish_simulation_collision_check(bad_before, settle_timeout_s=0.0)
        assert errs
        assert any("self_collision_detection" in e for e in errs)
        assert any("self_collision_detection" in e for e in controller_settings_changes(bad_before, bad_before))

    # #06b: Readable initial self_collision True and False both restore properly
    for init_sc in (False, True):
        sc_arm = make_mock_arm_api()
        sc_arm.self_collision_params = [init_sc, 0, [0] * 6]
        sc_arm.motion_enable.return_value = 0
        sc_arm.set_mode.return_value = 0
        sc_arm.set_state.side_effect = lambda st=0, _a=sc_arm: setattr(_a, "state", 2 if st == 0 else st) or 0
        sc_arm.get_state.side_effect = lambda _a=sc_arm: (0, _a.state)

        def sim_switch(on_off=False, _a=sc_arm):
            _a.is_simulation_robot = bool(on_off)
            if not on_off:
                _a.self_collision_params = [False, 0, [0] * 6]  # simulate firmware clearing SC on exit
            return 0

        sc_arm.set_simulation_robot.side_effect = sim_switch
        sc_arm.set_self_collision_detection.side_effect = (
            lambda val, _a=sc_arm: setattr(_a, "self_collision_params", [bool(val), 0, [0] * 6]) or 0
        )
        sc_session = _new_session(sc_arm)
        sc_app, _ = authorize_controller_sim(sc_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0)
        sc_session.unlock_controller_sim(sc_app)
        sc_before = read_controller_settings(sc_arm)
        sc_session.configure_for_simulation_collision_check()
        assert sc_arm.self_collision_params[0] is True
        assert sc_session.finish_simulation_collision_check(sc_before, settle_timeout_s=0.0) == []
        assert sc_arm.self_collision_params[0] is init_sc

    # cli_sim_collision_check refuses pre-existing simulation mode before any writes
    pre_cli_arm = make_mock_arm_api()
    pre_cli_arm.is_simulation_robot = True
    _wire_fake_sdk_session(monkeypatch, pre_cli_arm)
    with pytest.raises(SafetyGateError, match="already in simulation"):
        dyn_cli.cli_sim_collision_check(
            ["--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim", "--poses", "0"]
        )
    pre_cli_arm.set_simulation_robot.assert_not_called()
    pre_cli_arm.set_self_collision_detection.assert_not_called()
    pre_cli_arm.motion_enable.assert_not_called()
    pre_cli_arm.disconnect.assert_called_once()



def test_r01_move_to_rechecks_simulation_after_final_joint_read(monkeypatch):
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    for bad_flag in (False, None):
        arm = make_mock_arm_api()
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0
        arm.set_state.return_value = 0
        arm.set_servo_angle.return_value = 0
        arm.get_joint_states.return_value = (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
        reads = {"n": 0}

        def read_virtual(servo_id=None, is_radian=True, is_real=False, _a=arm, _bf=bad_flag, _r=reads):
            del servo_id, is_radian
            if not is_real:
                _r["n"] += 1
                if _r["n"] == 2:
                    _a.is_simulation_robot = _bf
            return (0, [0.0] * 6)

        arm.get_servo_angle.side_effect = read_virtual
        session = _init_manual_session(arm, unlock_sim=True)
        arm.is_simulation_robot = True
        with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
            session.move_to(np.full(6, 0.1), speed_rad_s=0.1)
        arm.set_servo_angle.assert_not_called()

        # Multi-segment axis-sequential: final read before waypoint 2 exits simulation -> waypoint 2 blocked
        arm3 = make_mock_arm_api()
        arm3.motion_enable.return_value = 0
        arm3.set_mode.return_value = 0
        arm3.set_state.return_value = 0
        arm3.get_joint_states.return_value = (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
        cur = [0.0] * 6
        arm3.set_servo_angle.side_effect = (
            lambda angle=None, _c=cur, **_kw: _c.__setitem__(slice(None), list(angle)) or 0
        )
        w2_reads = {"n": 0}

        def read_joints_wp2(servo_id=None, is_radian=True, is_real=False, _a=arm3, _bf=bad_flag, _r=w2_reads, _c=cur):
            del servo_id, is_radian
            if not is_real:
                _r["n"] += 1
                if _r["n"] == 3:
                    _a.is_simulation_robot = _bf
            return (0, [0.0] * 6 if is_real else list(_c))

        arm3.get_servo_angle.side_effect = read_joints_wp2
        session3 = _init_manual_session(arm3, unlock_sim=True)
        arm3.is_simulation_robot = True
        with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
            session3.move_to(
                np.array([0.1, 0.2, 0.0, 0.0, 0.0, 0.0]),
                speed_rad_s=0.1,
                move_strategy="axis-sequential",
            )
        assert arm3.set_servo_angle.call_count == 1



def test_r03_sim_collision_aborts_chain_on_external_stop_or_sim_loss(monkeypatch, tmp_path):
    arm_stop = _make_sim_session_mock_arm()
    arm_lost = _make_sim_session_mock_arm()

    def stop_after_home(*_a, **_kw):
        arm_stop.state = 4
        return 0

    arm_stop.set_servo_angle.side_effect = stop_after_home
    _wire_fake_sdk_session(monkeypatch, arm_stop)
    with pytest.raises(SafetyGateError, match="STOP"):
        dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0,1", "--report", str(tmp_path / "r03_stop.csv"),
            ]
        )
    assert arm_stop.set_servo_angle.call_count == 1
    assert arm_stop.state == 4
    assert arm_stop.is_simulation_robot is False
    stop_cleanup_idx = max(i for i, c in enumerate(arm_stop.mock_calls) if c[0] == "set_state" and c[1] == (4,))
    assert not any(c[0] == "set_state" and c[1] == (0,) for c in arm_stop.mock_calls[stop_cleanup_idx + 1 :])
    arm_stop.disconnect.assert_called_once()

    def lose_sim_after_home(*_a, **_kw):
        arm_lost.is_simulation_robot = False
        return 0

    arm_lost.set_servo_angle.side_effect = lose_sim_after_home
    _wire_fake_sdk_session(monkeypatch, arm_lost)
    with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
        dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0,1", "--report", str(tmp_path / "r03_sim_lost.csv"),
            ]
        )
    assert arm_lost.set_servo_angle.call_count == 1
    assert arm_lost.state == 4
    assert arm_lost.is_simulation_robot is False
    lost_cleanup_idx = max(i for i, c in enumerate(arm_lost.mock_calls) if c[0] == "set_state" and c[1] == (4,))
    assert not any(c[0] == "set_state" and c[1] == (0,) for c in arm_lost.mock_calls[lost_cleanup_idx + 1 :])
    arm_lost.disconnect.assert_called_once()



def test_r04_configure_sim_collision_verifies_sc_readback(monkeypatch, tmp_path):
    clock = {"t": 0.0}

    def fake_monotonic() -> float:
        return clock["t"]

    def fake_sleep(dt: float) -> None:
        clock["t"] += max(float(dt), 0.6)

    arm_stay_off = _make_sim_session_mock_arm()
    arm_unreadable = _make_sim_session_mock_arm()
    arm_clear_stay_off = _make_sim_session_mock_arm()
    arm_clear_recover = _make_sim_session_mock_arm()

    # Case 1a: initial SC=False, set_self_collision_detection(True) returns 0 but readback stays False
    arm_stay_off.self_collision_params = [False, 0, [0] * 6]
    arm_stay_off.set_self_collision_detection.side_effect = None
    arm_stay_off.set_self_collision_detection.return_value = 0
    _wire_fake_sdk_session(monkeypatch, arm_stay_off)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", fake_sleep)
    with pytest.raises(SafetyGateError, match="self_collision_detection"):
        dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / "r04_stay_off.csv"),
            ]
        )
    arm_stay_off.set_servo_angle.assert_not_called()
    assert arm_stay_off.is_simulation_robot is False
    arm_stay_off.disconnect.assert_called_once()

    # Case 1b: initial SC=False, set_self_collision_detection(True) returns 0 but readback becomes None
    clock["t"] = 0.0
    arm_unreadable.self_collision_params = [False, 0, [0] * 6]
    arm_unreadable.set_self_collision_detection.side_effect = (
        lambda _v, _a=arm_unreadable: setattr(_a, "self_collision_params", None) or 0
    )
    _wire_fake_sdk_session(monkeypatch, arm_unreadable)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", fake_sleep)
    with pytest.raises(SafetyGateError, match="self_collision_detection"):
        dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / "r04_unreadable.csv"),
            ]
        )
    arm_unreadable.set_servo_angle.assert_not_called()
    assert arm_unreadable.is_simulation_robot is False
    arm_unreadable.disconnect.assert_called_once()

    # Case 2a: initial SC=True, entering sim clears SC to False and re-enable readback stays False
    clock["t"] = 0.0
    arm_clear_stay_off.self_collision_params = [True, 0, [0] * 6]

    def sim_switch_clears(on_off=False, _a=arm_clear_stay_off):
        _a.is_simulation_robot = bool(on_off)
        _a.self_collision_params = [False, 0, [0] * 6]
        return 0

    arm_clear_stay_off.set_simulation_robot.side_effect = sim_switch_clears
    arm_clear_stay_off.set_self_collision_detection.side_effect = None
    arm_clear_stay_off.set_self_collision_detection.return_value = 0
    _wire_fake_sdk_session(monkeypatch, arm_clear_stay_off)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", fake_sleep)
    with pytest.raises(SafetyGateError, match="self_collision_detection"):
        dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / "r04_clear_stay_off.csv"),
            ]
        )
    arm_clear_stay_off.set_servo_angle.assert_not_called()
    assert arm_clear_stay_off.is_simulation_robot is False
    arm_clear_stay_off.disconnect.assert_called_once()

    # Case 2b: initial SC=True, entering sim clears SC to False, re-enabling works and check passes
    clock["t"] = 0.0
    arm_clear_recover.self_collision_params = [True, 0, [0] * 6]

    def sim_switch_clears_ok(on_off=False, _a=arm_clear_recover):
        _a.is_simulation_robot = bool(on_off)
        _a.self_collision_params = [False, 0, [0] * 6]
        return 0

    arm_clear_recover.set_simulation_robot.side_effect = sim_switch_clears_ok
    _wire_fake_sdk_session(monkeypatch, arm_clear_recover)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", fake_sleep)
    rc = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "r04_clear_recover.csv"),
        ]
    )
    assert rc == 0
    assert arm_clear_recover.self_collision_params[0] is True
    assert arm_clear_recover.set_servo_angle.call_count >= 1
    arm_clear_recover.disconnect.assert_called_once()



def test_r07_move_to_rejects_async_axis_sequential_and_checks_single_wait_false(monkeypatch):
    from ufactory_mujoco.dynamics.session import PreMotionCheckError

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    arm = make_mock_arm_api()
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.return_value = 0
    arm.set_servo_angle.return_value = 0
    arm.get_joint_states.return_value = (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
    session = _init_manual_session(arm, unlock_dynamics=True)

    with pytest.raises(ValueError, match="axis-sequential"):
        session.move_to(
            np.array([0.1, 0.2, 0.0, 0.0, 0.0, 0.0]),
            speed_rad_s=0.1,
            wait=False,
            move_strategy="axis-sequential",
        )
    arm.set_servo_angle.assert_not_called()
    arm.motion_enable.assert_not_called()

    # Single-waypoint wait=False still runs normally and enforces drift check
    assert session.move_to(np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]), speed_rad_s=0.1, wait=False) == 0
    assert arm.set_servo_angle.call_count == 1
    assert arm.set_servo_angle.call_args.kwargs["wait"] is False

    # Synchronous axis-sequential checks J3 drift between segment 1 and segment 2
    arm_seq = make_mock_arm_api()
    arm_seq.motion_enable.return_value = 0
    arm_seq.set_mode.return_value = 0
    arm_seq.set_state.return_value = 0
    cur_q = [0.0] * 6

    def move_j1_then_drift_j3(angle=None, **_kw):
        cur_q[:] = list(angle)
        cur_q[2] += math.radians(3.0)
        return 0

    arm_seq.set_servo_angle.side_effect = move_j1_then_drift_j3
    arm_seq.get_joint_states.side_effect = lambda **_kw: (0, [list(cur_q), [0.0] * 6, [0.0] * 6])
    s_seq = _init_manual_session(arm_seq, unlock_dynamics=True)
    with pytest.raises(PreMotionCheckError, match="drifted"):
        s_seq.move_to(
            np.array([0.1, 0.2, 0.0, 0.0, 0.0, 0.0]),
            speed_rad_s=0.1,
            wait=True,
            move_strategy="axis-sequential",
        )
    assert arm_seq.set_servo_angle.call_count == 1



def test_r09_invalid_live_get_state_fails_closed_across_cleanup_and_restore(monkeypatch, tmp_path, capsys):
    from ufactory_mujoco.dynamics.session import ControllerConfigSnapshot, read_controller_settings

    bad_responses = ((0, 4.0), None, (0, 2.9))
    # Pre-create all mock arms before _wire_fake_sdk_session patches XArmAPI
    cli_entry_arms = {repr(br): _make_sim_session_mock_arm() for br in bad_responses}
    cli_post_arms = {repr(br): _make_sim_session_mock_arm() for br in bad_responses}
    cli_ok_arm = _make_sim_session_mock_arm()
    finish_arms = {repr(br): _make_sim_session_mock_arm() for br in bad_responses}
    finish_ok_arm = _make_sim_session_mock_arm()
    restore_arms = {repr(br): make_mock_arm_api() for br in bad_responses}
    restore_ok_arm = make_mock_arm_api()

    orig_finish = RealRobotSession.finish_simulation_collision_check

    # (a) cli_sim_collision_check cleanup-entry injection: rc == 1, no re-enable after set_state(4)
    for idx, bad_res in enumerate(bad_responses):
        arm = cli_entry_arms[repr(bad_res)]
        inject_once = {"armed": False}

        def read_state_entry(_a=arm, _inj=inject_once, _br=bad_res):
            if _inj["armed"]:
                _inj["armed"] = False
                return _br
            return (0, _a.state)

        arm.get_state.side_effect = read_state_entry

        def wrap_finish(self, before, *args, _inj=inject_once, **kwargs):
            _inj["armed"] = True
            return orig_finish(self, before, *args, **kwargs)

        _wire_fake_sdk_session(monkeypatch, arm)
        monkeypatch.setattr(RealRobotSession, "finish_simulation_collision_check", wrap_finish)
        capsys.readouterr()
        rc = dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / f"r09_entry_{idx}.csv"),
            ]
        )
        out = capsys.readouterr().out
        monkeypatch.setattr(RealRobotSession, "finish_simulation_collision_check", orig_finish)
        assert rc == 1
        assert "[CLEANUP ERROR]" in out
        assert "get_state()" in out
        assert arm.is_simulation_robot is False
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        post_stop = [c for c in arm.mock_calls[stop_idx + 1 :] if c[0] in ("motion_enable", "set_state")]
        assert post_stop == []
        arm.disconnect.assert_called_once()

    # (b) cli_sim_collision_check post-last-move injection: SafetyGateError, no re-enable after set_state(4)
    for idx, bad_res in enumerate(bad_responses):
        arm = cli_post_arms[repr(bad_res)]
        moves = {"n": 0}
        injected = {"done": False}
        arm.set_servo_angle.side_effect = (
            lambda *_a, _m=moves, **_kw: _m.__setitem__("n", _m["n"] + 1) or 0
        )

        def read_state_post(_a=arm, _m=moves, _inj=injected, _br=bad_res):
            if _m["n"] == 2 and not _inj["done"]:
                _inj["done"] = True
                return _br
            return (0, _a.state)

        arm.get_state.side_effect = read_state_post
        _wire_fake_sdk_session(monkeypatch, arm)
        with pytest.raises(SafetyGateError, match="get_state"):
            dyn_cli.cli_sim_collision_check(
                [
                    "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                    "--poses", "0", "--report", str(tmp_path / f"r09_post_{idx}.csv"),
                ]
            )
        assert arm.is_simulation_robot is False
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        post_stop = [c for c in arm.mock_calls[stop_idx + 1 :] if c[0] in ("motion_enable", "set_state")]
        assert post_stop == []
        arm.disconnect.assert_called_once()

    # Control: valid (0, 2) completes normally and re-enables ready state
    _wire_fake_sdk_session(monkeypatch, cli_ok_arm)
    rc_ok = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "r09_ok.csv"),
        ]
    )
    assert rc_ok == 0
    assert cli_ok_arm.state == 2
    assert cli_ok_arm.is_simulation_robot is False
    cli_ok_arm.disconnect.assert_called_once()

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    # (c) Direct finish_simulation_collision_check
    for bad_res in bad_responses:
        arm = finish_arms[repr(bad_res)]
        s = _init_manual_session(arm)
        sim_app, _ = authorize_controller_sim(arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0)
        s.unlock_controller_sim(sim_app)
        before = read_controller_settings(arm)
        s.configure_for_simulation_collision_check()
        arm.motion_enable.reset_mock()
        arm.set_state.reset_mock()
        once = {"used": False}

        def read_once(_a=arm, _o=once, _br=bad_res):
            if not _o["used"]:
                _o["used"] = True
                return _br
            return (0, _a.state)

        arm.get_state.side_effect = read_once
        problems = s.finish_simulation_collision_check(before, settle_timeout_s=0.0)
        assert any("get_state()" in p for p in problems)
        assert arm.is_simulation_robot is False
        assert arm.motion_enable.call_count == 0
        assert arm.set_state.call_args_list == [((4,), {})]

    s_fok = _init_manual_session(finish_ok_arm)
    sim_app_fok, _ = authorize_controller_sim(
        finish_ok_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    s_fok.unlock_controller_sim(sim_app_fok)
    before_fok = read_controller_settings(finish_ok_arm)
    s_fok.configure_for_simulation_collision_check()
    finish_ok_arm.set_state.reset_mock()
    assert s_fok.finish_simulation_collision_check(before_fok, settle_timeout_s=0.0) == []
    assert finish_ok_arm.state == 2
    assert finish_ok_arm.set_state.call_args_list == [((4,), {}), ((0,), {})]

    # (e) Direct restore_controller_config
    snap = ControllerConfigSnapshot(
        tcp_load=(0.8, [0.0, 0.0, 40.0]),
        tcp_offset=[0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
        gravity_direction=[0.0, 0.0, -1.0],
        report_tau_or_i=1,
    )
    for bad_res in bad_responses:
        arm = restore_arms[repr(bad_res)]
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0
        arm.set_state.return_value = 0
        once = {"used": False}

        def read_once_res(_a=arm, _o=once, _br=bad_res):
            if not _o["used"]:
                _o["used"] = True
                return _br
            return (0, 2)

        arm.get_state.side_effect = read_once_res
        s = _init_manual_session(arm)
        s._config_snapshot = snap
        s._modified_dynamics = True
        s._modified_tcp_offset = True
        errs = s.restore_controller_config(preserve_stop=False)
        assert any("unreadable/invalid" in e and "get_state()" in e for e in errs)
        assert any("unrestored tcp_offset" in e for e in errs)
        assert any("unrestored tcp_load" in e for e in errs)
        arm.set_tcp_offset.assert_not_called()
        arm.set_gravity_direction.assert_not_called()
        arm.set_tcp_load.assert_not_called()
        arm.set_report_tau_or_i.assert_not_called()
        arm.motion_enable.assert_not_called()

    restore_ok_arm.motion_enable.return_value = 0
    restore_ok_arm.set_mode.return_value = 0
    restore_ok_arm.set_state.return_value = 0
    restore_ok_arm.set_tcp_offset.return_value = 0
    restore_ok_arm.set_gravity_direction.return_value = 0
    restore_ok_arm.set_tcp_load.return_value = 0
    restore_ok_arm.set_report_tau_or_i.return_value = 0
    s_rok = _init_manual_session(restore_ok_arm)
    s_rok.unlock_motion(authorize_dynamics_hardware_check(restore_ok_arm, robot="xarm6", confirm_real=True))
    s_rok._config_snapshot = snap
    s_rok._modified_dynamics = True
    s_rok._modified_tcp_offset = True
    assert s_rok.restore_controller_config(preserve_stop=False) == []
    restore_ok_arm.set_tcp_offset.assert_called_once()
    restore_ok_arm.set_tcp_load.assert_called_once()



def test_r10_sim_collision_aborts_when_self_collision_drops_mid_session(monkeypatch, tmp_path):
    cases = [
        (init_sc, drop_val, stage)
        for init_sc in (False, True)
        for drop_val in (False, None)
        for stage in ("during_homing_read", "after_homing", "between_axis_waypoints")
    ]
    arms = [_make_sim_session_mock_arm() for _ in cases]
    ok_arms = [_make_sim_session_mock_arm(), _make_sim_session_mock_arm()]

    for idx, ((init_sc, drop_val, stage), arm) in enumerate(zip(cases, arms, strict=True)):
        arm.self_collision_params = [init_sc, 0, [0] * 6]
        reads = {"n": 0}
        moves = {"n": 0}
        cur_q = [0.0] * 6

        arm.get_joint_states.side_effect = None
        arm.get_joint_states.return_value = (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
        if stage == "during_homing_read":
            def on_read_homing(servo_id=None, is_radian=True, is_real=False, _a=arm, _r=reads, _dv=drop_val, _c=cur_q):
                del servo_id, is_radian
                if _a.is_simulation_robot and not is_real:
                    _r["n"] += 1
                    if _r["n"] == 1:
                        _a.self_collision_params = None if _dv is None else [_dv, 0, [0] * 6]
                return (0, [0.0] * 6 if is_real else list(_c))

            arm.get_servo_angle.side_effect = on_read_homing
            extra_args: list[str] = []
        elif stage == "after_homing":
            def on_move_after_home(*_a, angle=None, _arm=arm, _m=moves, _c=cur_q, _dv=drop_val, **_kw):
                _m["n"] += 1
                if angle is not None and _arm.is_simulation_robot:
                    _c[:] = list(angle)
                if _m["n"] == 1:
                    _arm.self_collision_params = None if _dv is None else [_dv, 0, [0] * 6]
                return 0

            arm.set_servo_angle.side_effect = on_move_after_home
            arm.get_servo_angle.side_effect = lambda servo_id=None, is_radian=True, is_real=False, _a=arm, _c=cur_q: (
                0,
                [0.0] * 6 if (is_real or not _a.is_simulation_robot) else list(_c),
            )
            extra_args = []
        else:
            def on_move_wp(*_a, angle=None, _arm=arm, _m=moves, _c=cur_q, _dv=drop_val, **_kw):
                _m["n"] += 1
                if angle is not None and _arm.is_simulation_robot:
                    _c[:] = list(angle)
                # Drop SC after pose 0's 1st axis-sequential waypoint (homing is move 1, wp1 is move 2)
                if _m["n"] == 2:
                    _arm.self_collision_params = None if _dv is None else [_dv, 0, [0] * 6]
                return 0

            arm.set_servo_angle.side_effect = on_move_wp
            arm.get_servo_angle.side_effect = lambda servo_id=None, is_radian=True, is_real=False, _a=arm, _c=cur_q: (
                0,
                [0.0] * 6 if (is_real or not _a.is_simulation_robot) else list(_c),
            )
            extra_args = ["--move-strategy", "axis-sequential"]

        _wire_fake_sdk_session(monkeypatch, arm)
        with pytest.raises(SafetyGateError, match="self_collision_detection"):
            dyn_cli.cli_sim_collision_check(
                [
                    "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                    "--poses", "0", "--report", str(tmp_path / f"r10_{idx}.csv"),
                    *extra_args,
                ]
            )
        expected_calls = {"during_homing_read": 0, "after_homing": 1, "between_axis_waypoints": 2}[stage]
        assert arm.set_servo_angle.call_count == expected_calls
        assert arm.is_simulation_robot is False
        assert arm.self_collision_params == [init_sc, 0, [0] * 6]
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        post_stop = [c for c in arm.mock_calls[stop_idx + 1 :] if c[0] in ("motion_enable", "set_state")]
        assert post_stop == []
        arm.disconnect.assert_called_once()

    # Normal control group passes and restores initial SC
    for init_sc, arm_ok in zip((False, True), ok_arms, strict=True):
        arm_ok.self_collision_params = [init_sc, 0, [0] * 6]
        _wire_fake_sdk_session(monkeypatch, arm_ok)
        rc = dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / f"r10_ok_{init_sc}.csv"),
            ]
        )
        assert rc == 0
        assert arm_ok.self_collision_params[0] is init_sc
        assert arm_ok.is_simulation_robot is False
        arm_ok.disconnect.assert_called_once()



def test_r11_last_pose_stop_or_sim_loss_and_cleanup_entry_fail_closed(monkeypatch, tmp_path, capsys):
    from ufactory_mujoco.dynamics.session import read_controller_settings

    # Pre-create all mock arms before _wire_fake_sdk_session
    post_modes = ("stop4", "sim_false", "sim_none")
    post_arms = {m: _make_sim_session_mock_arm() for m in post_modes}
    entry_modes = ("stop4", "sim_false", "sim_none")
    cli_entry_arms = {m: _make_sim_session_mock_arm() for m in entry_modes}
    cli_ok_arm = _make_sim_session_mock_arm()
    cli_ctrl_c_arm = _make_sim_session_mock_arm()
    direct_finish_arms = {m: _make_sim_session_mock_arm() for m in entry_modes}
    direct_finish_ok = _make_sim_session_mock_arm()

    # (a) Last pose set_servo_angle() flips state=4 or is_simulation_robot=False/None before returning 0
    for mode in post_modes:
        arm = post_arms[mode]
        arm.self_collision_params = [False, 0, [0] * 6]
        moves = {"n": 0}

        def on_move_last(*_a, _m=moves, _arm=arm, _mode=mode, **_kw):
            _m["n"] += 1
            if _m["n"] == 2:
                if _mode == "stop4":
                    _arm.state = 4
                elif _mode == "sim_false":
                    _arm.is_simulation_robot = False
                else:
                    _arm.is_simulation_robot = None
            return 0

        arm.set_servo_angle.side_effect = on_move_last
        _wire_fake_sdk_session(monkeypatch, arm)
        capsys.readouterr()
        expected_pat = "STOP" if mode == "stop4" else "not in confirmed simulation mode"
        with pytest.raises(SafetyGateError, match=expected_pat):
            dyn_cli.cli_sim_collision_check(
                [
                    "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                    "--poses", "0", "--report", str(tmp_path / f"r11_last_{mode}.csv"),
                ]
            )
        out = capsys.readouterr().out
        assert "1/1 poses passed" not in out
        assert arm.is_simulation_robot is False
        assert arm.self_collision_params[0] is False
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        post_stop = [c for c in arm.mock_calls[stop_idx + 1 :] if c[0] in ("motion_enable", "set_state")]
        assert post_stop == []
        arm.disconnect.assert_called_once()

    # (b) External STOP / sim loss occurring between last pose and finish_simulation_collision_check
    orig_finish = RealRobotSession.finish_simulation_collision_check
    for mode in entry_modes:
        arm = cli_entry_arms[mode]

        def wrap_finish(self, before, *args, _arm=arm, _mode=mode, **kwargs):
            if _mode == "stop4":
                _arm.state = 4
            elif _mode == "sim_false":
                _arm.is_simulation_robot = False
            else:
                _arm.is_simulation_robot = None
            return orig_finish(self, before, *args, **kwargs)

        _wire_fake_sdk_session(monkeypatch, arm)
        monkeypatch.setattr(RealRobotSession, "finish_simulation_collision_check", wrap_finish)
        capsys.readouterr()
        rc = dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / f"r11_entry_{mode}.csv"),
            ]
        )
        out = capsys.readouterr().out
        monkeypatch.setattr(RealRobotSession, "finish_simulation_collision_check", orig_finish)
        assert rc == 1
        assert "[CLEANUP ERROR]" in out
        if mode == "stop4":
            assert "STOP state (4)" in out
        else:
            assert "lost simulation mode" in out
        assert arm.is_simulation_robot is False
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        post_stop = [c for c in arm.mock_calls[stop_idx + 1 :] if c[0] in ("motion_enable", "set_state")]
        assert post_stop == []
        arm.disconnect.assert_called_once()

    # (c) Normal control group: cleanup's own set_state(4) must NOT trigger false positive
    _wire_fake_sdk_session(monkeypatch, cli_ok_arm)
    capsys.readouterr()
    rc_ok = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "r11_ok.csv"),
        ]
    )
    out_ok = capsys.readouterr().out
    assert rc_ok == 0
    assert "SUMMARY: 1/1 poses passed, 0 failed" in out_ok
    assert "[CLEANUP ERROR]" not in out_ok
    assert cli_ok_arm.state == 2
    assert cli_ok_arm.is_simulation_robot is False
    cli_ok_arm.disconnect.assert_called_once()

    # Ctrl-C path where session.stop() sets STOP and cleanup succeeds must NOT misreport external STOP
    cli_ctrl_c_arm.set_servo_angle.side_effect = KeyboardInterrupt
    _wire_fake_sdk_session(monkeypatch, cli_ctrl_c_arm)
    capsys.readouterr()
    rc_c = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "r11_ctrl_c.csv"),
        ]
    )
    out_c = capsys.readouterr().out
    assert rc_c == 130
    assert "[CLEANUP ERROR]" not in out_c
    assert cli_ctrl_c_arm.state == 4
    assert cli_ctrl_c_arm.is_simulation_robot is False
    cli_ctrl_c_arm.disconnect.assert_called_once()

    # (d) Direct finish_simulation_collision_check and disable_simulation_robot entry checks + healthy controls
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)
    for mode in entry_modes:
        f_arm = direct_finish_arms[mode]
        s_f = _init_manual_session(f_arm)
        app_f, _ = authorize_controller_sim(f_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0)
        s_f.unlock_controller_sim(app_f)
        before_f = read_controller_settings(f_arm)
        s_f.configure_for_simulation_collision_check()
        f_arm.motion_enable.reset_mock()
        f_arm.set_state.reset_mock()
        if mode == "stop4":
            f_arm.state = 4
        elif mode == "sim_false":
            f_arm.is_simulation_robot = False
        else:
            f_arm.is_simulation_robot = None
        probs = s_f.finish_simulation_collision_check(before_f, settle_timeout_s=0.0)
        assert probs
        assert ("STOP state (4)" if mode == "stop4" else "lost simulation mode") in "; ".join(probs)
        assert f_arm.motion_enable.call_count == 0
        assert f_arm.set_state.call_args_list == [((4,), {})]

    s_fok = _init_manual_session(direct_finish_ok)
    app_fok, _ = authorize_controller_sim(
        direct_finish_ok, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    s_fok.unlock_controller_sim(app_fok)
    before_fok = read_controller_settings(direct_finish_ok)
    s_fok.configure_for_simulation_collision_check()
    assert s_fok.finish_simulation_collision_check(before_fok, settle_timeout_s=0.0) == []


def test_h1_ensure_ready_requires_authorization_and_sim_checks(monkeypatch):
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    # 1) Read-only session cannot trigger motion_enable / set_mode / set_state via ensure_ready()
    ro_arm = _make_sim_session_mock_arm()
    ro_session = _init_manual_session(ro_arm)
    with pytest.raises(SafetyGateError, match="read-only"):
        ro_session.ensure_ready()
    ro_arm.motion_enable.assert_not_called()
    ro_arm.set_mode.assert_not_called()
    ro_arm.set_state.assert_not_called()

    # 2) Wrong-robot approval is rejected before enabling
    wrong_arm = _make_sim_session_mock_arm()
    wrong_arm.axis = 7
    wrong_arm.device_type = 7
    wrong_arm.get_robot_sn.return_value = (0, "XS130502F56A0C")
    wrong_session = _init_manual_session(wrong_arm, dof=6)
    wrong_app = authorize_dynamics_hardware_check(wrong_arm, robot="xarm7", confirm_real=True)
    with pytest.raises(SafetyGateError, match="does not match session"):
        wrong_session.unlock_motion(wrong_app)
    wrong_sim_app, _ = authorize_controller_sim(
        wrong_arm, robot="xarm7", confirm_controller_sim=True, stillness_window_s=0.0
    )
    with pytest.raises(SafetyGateError, match="does not match session"):
        wrong_session.unlock_controller_sim(wrong_sim_app)

    # 3) Simulation-only session requires active simulation mode on public ensure_ready()
    sim_arm = _make_sim_session_mock_arm()
    sim_arm.is_simulation_robot = False
    sim_session = _init_manual_session(sim_arm)
    sim_app, _ = authorize_controller_sim(
        sim_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    sim_session.unlock_controller_sim(sim_app)
    with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
        sim_session.ensure_ready()
    sim_arm.motion_enable.assert_not_called()
    sim_arm.set_mode.assert_not_called()
    sim_arm.set_state.assert_not_called()

    # Authorized sim-collision lifecycle can transition into and out of simulation mode
    before = _make_sim_session_mock_arm()
    del before
    from ufactory_mujoco.dynamics.session import read_controller_settings

    snap_before = read_controller_settings(sim_arm)
    sim_session.configure_for_simulation_collision_check(simulation_timeout_s=0.0, self_collision_timeout_s=0.0)
    assert sim_arm.is_simulation_robot is True
    # Public ensure_ready succeeds while simulation is active, and fails if simulation drops
    sim_session.ensure_ready()
    sim_arm.is_simulation_robot = False
    with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
        sim_session.ensure_ready()
    sim_arm.is_simulation_robot = True
    assert sim_session.finish_simulation_collision_check(snap_before, settle_timeout_s=0.0) == []

    # 4) STOP latch blocks re-enable unless allow_stop=True, and authorized recovery works
    hw_arm = _make_sim_session_mock_arm()
    hw_session = _init_manual_session(hw_arm)
    hw_session.unlock_motion(authorize_dynamics_hardware_check(hw_arm, robot="xarm6", confirm_real=True))
    hw_session.ensure_ready()
    hw_session.stop()
    with pytest.raises(SafetyGateError, match="STOP state"):
        hw_session.ensure_ready()
    hw_session._stopped = False
    hw_session.ensure_ready(allow_stop=True)
    assert hw_arm.state == 2



def test_m3_session_settings_and_snapshot_share_low_level_readers():
    from types import SimpleNamespace

    from ufactory_mujoco.dynamics.session import (
        _capture_controller_snapshot,
        read_controller_settings,
    )

    class _TrapArm:
        def __init__(self, *, tau_res):
            self.tcp_load = [1.0, [0.0, 0.0, 20.0]]
            self.tcp_offset = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0]
            self.gravity_direction = [0.0, 0.0, -1.0]
            self.self_collision_params = [1]
            self._tau_res = tau_res

        def get_report_tau_or_i(self):
            return self._tau_res

        @property
        def is_simulation_robot(self):
            raise AssertionError("_capture_controller_snapshot must not read is_simulation_robot")

    # _capture_controller_snapshot never touches is_simulation_robot and parses nested/list fields
    arm_trap = _TrapArm(tau_res=(0, 1))
    snap = _capture_controller_snapshot(arm_trap)
    assert snap.tcp_load == (1.0, [0.0, 0.0, 20.0])
    assert snap.tcp_offset == [1.0, 2.0, 3.0, 0.0, 0.0, 0.0]
    assert snap.gravity_direction == [0.0, 0.0, -1.0]
    assert snap.report_tau_or_i == 1
    assert snap.self_collision_detection is True

    # Both reject bool report_tau_or_i / unreadable values identically
    bad_tau = SimpleNamespace(
        tcp_load=[0.5, "bad"],
        tcp_offset=[0.0, 0.0],
        gravity_direction=[0.0, float("nan"), -1.0],
        self_collision_params=[True],
        is_simulation_robot=False,
        get_report_tau_or_i=lambda: (0, True),
    )
    settings_bad = read_controller_settings(bad_tau)
    snap_bad = _capture_controller_snapshot(bad_tau)
    assert settings_bad.report_tau_or_i is None and snap_bad.report_tau_or_i is None
    assert settings_bad.tcp_load is None and snap_bad.tcp_load is None
    assert settings_bad.tcp_offset == (0.0, 0.0) and snap_bad.tcp_offset is None
    assert settings_bad.gravity_direction is None and snap_bad.gravity_direction is None
    assert settings_bad.self_collision_detection is True and snap_bad.self_collision_detection is True
    assert settings_bad.simulation_robot is False

    # Normal flat vs nested comparison/restore representation
    good_arm = SimpleNamespace(
        tcp_load=[0.82, [1.0, 2.0, 3.0]],
        tcp_offset=[0.0, 0.0, 50.0, 0.0, 0.0, 0.0],
        gravity_direction=[0.0, 0.0, -1.0],
        self_collision_params=[0],
        is_simulation_robot=True,
        get_report_tau_or_i=lambda: (False, 1),
    )
    settings_good = read_controller_settings(good_arm)
    snap_good = _capture_controller_snapshot(good_arm)
    assert settings_good.tcp_load == (0.82, 1.0, 2.0, 3.0)
    assert snap_good.tcp_load == (0.82, [1.0, 2.0, 3.0])
    # Code False (bool) rejected strictly in _read_report_tau_or_i
    assert settings_good.report_tau_or_i is None and snap_good.report_tau_or_i is None
    assert settings_good.self_collision_detection is False and snap_good.self_collision_detection is False
    assert settings_good.simulation_robot is True



def test_uncertain_motion_outcome_stops_and_preserves_stop_without_restoring_config(
    monkeypatch, tmp_path
):
    """Issue 3: post-command uncertain failures stop and skip config restore; pre-motion failures still restore."""
    from ufactory_mujoco.dynamics.session import ControllerConfigSnapshot

    def _make_configured_arm():
        arm = make_mock_arm_api()
        arm.tcp_load = [0.82, [0.0, 0.0, 48.0]]
        arm.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
        arm.gravity_direction = [0.0, 0.0, -1.0]
        arm.self_collision_params = [False, 0, [0] * 6]
        arm.get_report_tau_or_i.return_value = (0, 1)
        arm.get_joints_torque.return_value = (0, [0.0] * 7)
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0
        arm.set_tcp_offset.return_value = 0
        arm.set_gravity_direction.return_value = 0
        arm.set_tcp_load.return_value = 0
        arm.set_report_tau_or_i.return_value = 0
        arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
        arm.get_joint_states.return_value = (0, [[0.0] * 7, [0.0] * 7, [0.0] * 7])
        arm.set_state.side_effect = lambda s=0, _a=arm: setattr(_a, "state", 2 if int(s) == 0 else int(s)) or 0
        arm.get_state.side_effect = lambda _a=arm: (0, _a.state)
        return arm

    # Pre-create all autospec arms before _wire_fake_sdk_session replaces xarm.wrapper.XArmAPI.
    mode_arms = {m: _make_configured_arm() for m in ("oserror", "runtimeerror", "ret_neg1")}
    arm_pre = _make_configured_arm()
    arm_rh = _make_configured_arm()
    arm_moving = _make_configured_arm()

    # 1) Sampling failures after issuing set_servo_angle (state=1): OSError, RuntimeError, return -1
    for mode, arm in mode_arms.items():

        def _fail_servo(*_a, _arm=arm, _m=mode, **_kw):
            _arm.state = 1
            if _m == "oserror":
                raise OSError("socket timeout during set_servo_angle")
            if _m == "runtimeerror":
                raise RuntimeError("sdk runtime error during set_servo_angle")
            return -1

        arm.set_servo_angle.side_effect = _fail_servo
        _wire_fake_sdk_session(monkeypatch, arm)
        monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda _ip: "XI130505L56A01")

        cli_args = [
            "--robot", "xarm6",
            "--ip", "192.0.2.1",
            "--confirm-real",
            "--nominal-model",
            "--clear-tcp-offset",
            "--clear-tcp-load",
            "--poses", "0",
            "--report", str(tmp_path / f"uncertain_{mode}.csv"),
        ]
        if mode == "oserror":
            with pytest.raises(OSError, match="socket timeout"):
                dyn_cli.cli_hardware_check(cli_args)
        else:
            rc = dyn_cli.cli_hardware_check(cli_args)
            assert rc == 1

        servo_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_servo_angle")
        post_calls = arm.mock_calls[servo_idx + 1 :]
        assert ("set_state", (4,)) in [(c[0], c[1]) for c in post_calls]
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        post_stop_names = [c[0] for c in arm.mock_calls[stop_idx + 1 :]]
        for forbidden in (
            "set_state",
            "motion_enable",
            "set_mode",
            "set_gravity_direction",
            "set_tcp_load",
            "set_tcp_offset",
            "set_report_tau_or_i",
        ):
            assert forbidden not in post_stop_names, f"{mode}: unexpected {forbidden} after STOP"
        assert arm.state == 4
        arm.disconnect.assert_called_once()

    # 2) Pre-motion drift before ensure_ready (step_index=None) still restores controller config
    reads_pre = {"n": 0}

    def _pre_drift(**_kw):
        reads_pre["n"] += 1
        # Drift between initial read and move_to pre-ready start check (before ensure_ready)
        if reads_pre["n"] >= 2:
            return (0, [[0.5, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0] * 6, [0.0] * 6])
        return (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])

    arm_pre.get_joint_states.side_effect = _pre_drift
    _wire_fake_sdk_session(monkeypatch, arm_pre)
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda _ip: "XI130505L56A01")
    rc_pre = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6",
            "--ip", "192.0.2.1",
            "--confirm-real",
            "--nominal-model",
            "--clear-tcp-offset",
            "--clear-tcp-load",
            "--poses", "0",
            "--report", str(tmp_path / "pre_motion_drift.csv"),
        ]
    )
    assert rc_pre == 1
    arm_pre.set_servo_angle.assert_not_called()
    assert not any(c[0] == "set_state" and c[1] == (4,) for c in arm_pre.mock_calls)
    arm_pre.set_tcp_offset.assert_any_call([0.0, 0.0, 172.0, 0.0, 0.0, 0.0])
    arm_pre.set_gravity_direction.assert_any_call([0.0, 0.0, -1.0])
    arm_pre.set_tcp_load.assert_any_call(0.82, [0.0, 0.0, 48.0])
    arm_pre.set_report_tau_or_i.assert_any_call(1)
    arm_pre.disconnect.assert_called_once()

    # 3) return_home motion failure stops and skips config restore
    rh_moves = {"n": 0}

    def _rh_fail(*_a, **_kw):
        rh_moves["n"] += 1
        if rh_moves["n"] >= 2:
            arm_rh.state = 1
            return -1
        return 0

    arm_rh.set_servo_angle.side_effect = _rh_fail
    _wire_fake_sdk_session(monkeypatch, arm_rh)
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda _ip: "XI130505L56A01")
    rc_rh = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6",
            "--ip", "192.0.2.1",
            "--confirm-real",
            "--nominal-model",
            "--clear-tcp-offset",
            "--clear-tcp-load",
            "--sample-duration", "0.05",
            "--poses", "0",
            "--report", str(tmp_path / "return_home_uncertain.csv"),
        ]
    )
    assert rc_rh == 1
    stop_rh_idx = max(i for i, c in enumerate(arm_rh.mock_calls) if c[0] == "set_state" and c[1] == (4,))
    assert not any(
        c[0] in ("set_state", "set_gravity_direction", "set_tcp_load", "set_tcp_offset", "set_report_tau_or_i")
        for c in arm_rh.mock_calls[stop_rh_idx + 1 :]
    )
    assert arm_rh.state == 4
    arm_rh.disconnect.assert_called_once()

    # 4) Direct restore_controller_config refuses when controller is still in motion (state=1)
    arm_moving.state = 1
    s_moving = _init_manual_session(arm_moving)
    s_moving._config_snapshot = ControllerConfigSnapshot(
        tcp_load=(0.82, [0.0, 0.0, 48.0]),
        tcp_offset=[0.0, 0.0, 172.0, 0.0, 0.0, 0.0],
        gravity_direction=[0.0, 0.0, -1.0],
        report_tau_or_i=1,
    )
    s_moving._modified_dynamics = True
    s_moving._modified_tcp_offset = True
    errs_moving = s_moving.restore_controller_config(preserve_stop=False)
    assert any("still in motion (state=1)" in e for e in errs_moving)
    assert any("unrestored tcp_offset" in e for e in errs_moving)
    arm_moving.set_tcp_offset.assert_not_called()
    arm_moving.set_gravity_direction.assert_not_called()
    arm_moving.set_tcp_load.assert_not_called()
    arm_moving.set_report_tau_or_i.assert_not_called()
    arm_moving.set_state.assert_not_called()



def test_h01_sim_collision_axis_sequential_and_return_to_physical_pose(monkeypatch, tmp_path):
    """H01: controller sim reads virtual servo angles (not stationary physical encoders)."""
    arm = _make_sim_session_mock_arm()
    arm2 = _make_sim_session_mock_arm()

    def _track_virtual(*_a, angle=None, _arm=arm, **_kw):
        if angle is not None:
            target = _arm._virtual_q if _arm.is_simulation_robot else _arm._physical_q
            target[: len(angle)] = list(angle)
        return 0

    arm.set_servo_angle.side_effect = _track_virtual
    with monkeypatch.context() as mp:
        _wire_fake_sdk_session(mp, arm)
        csv_path = tmp_path / "h01_axis_seq.csv"
        rc = dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0,1", "--move-strategy", "axis-sequential",
                "--report", str(csv_path),
            ]
        )
    assert rc == 0
    assert csv_path.is_file()
    configs = dict(dynamics_default_configs("xarm6"))
    q0 = np.asarray(configs["0"], dtype=np.float64)
    q1 = np.asarray(configs["1"], dtype=np.float64)
    sent_angles = [np.asarray(c.kwargs["angle"], dtype=np.float64) for c in arm.set_servo_angle.call_args_list]
    assert len(sent_angles) == 12
    # First waypoint of pose 1 must keep pose 0's J2..J6 instead of reverting to stationary physical [0]*6.
    np.testing.assert_allclose(sent_angles[6], [q1[0], q0[1], q0[2], q0[3], q0[4], q0[5]])
    np.testing.assert_allclose(arm._physical_q, [0.0] * 7)

    # Moving virtual arm away from physical pose and then back to physical pose must NOT skip as a no-op.
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)
    arm2.self_collision_params = [True, 0, [0] * 6]
    live_err2 = {"err": 0}
    arm2.get_err_warn_code.side_effect = lambda: (0, [live_err2["err"], 0])
    s2 = _init_manual_session(arm2)
    sim_app2, _ = authorize_controller_sim(
        arm2, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    s2.unlock_controller_sim(sim_app2)
    arm2.is_simulation_robot = True
    s2._sim_collision_active = True
    s2._sim_collision_sim_requested = True

    moves2 = {"n": 0}

    def on_move_back(*_a, angle=None, **_kw):
        moves2["n"] += 1
        if angle is not None:
            arm2._virtual_q[: len(angle)] = list(angle)
        if moves2["n"] == 2:
            live_err2["err"] = 22
            arm2.state = 4
            return 1
        return 0

    arm2.set_servo_angle.side_effect = on_move_back
    chain = dyn_cli.run_sim_collision_chain(
        s2,
        [
            ("away", np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0])),
            ("back_to_physical", np.zeros(6)),
            ("after_collision", np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])),
        ],
        speed_rad_s=0.5,
        move_strategy="axis-sequential",
    )
    assert moves2["n"] == 2
    assert [r.passed for r in chain] == [True, False, False]
    assert chain[1].error_code == 22
    assert chain[2].error_code == 22
    assert "skipped after self-collision" in chain[2].message



def test_h02_sim_collision_sdk_c22_error_codes_delayed_attr_and_pre_homing(monkeypatch, tmp_path, capsys):
    """H02: live get_err_warn_code resolves C22 even when SDK returns 1/-9 and arm.error_code lags."""
    import csv

    ret_arms = {sdk_ret: _make_sim_session_mock_arm() for sdk_ret in (1, -9)}
    arm_lag = _make_sim_session_mock_arm()
    arm_non_c22 = _make_sim_session_mock_arm()
    home_arms = {rv: _make_sim_session_mock_arm() for rv in (1, 0)}

    # 1) Pose collision returning APIState.HAS_ERROR=1 or EMERGENCY_STOP=-9 with lagging arm.error_code=0
    for sdk_ret, arm in ret_arms.items():
        live_err = {"err": 0}
        arm.get_err_warn_code.side_effect = lambda _le=live_err: (0, [_le["err"], 0])
        moves = {"n": 0}

        def on_move(*_a, angle=None, _arm=arm, _m=moves, _le=live_err, _ret=sdk_ret, **_kw):
            _m["n"] += 1
            if angle is not None and _arm.is_simulation_robot:
                _arm._virtual_q[: len(angle)] = list(angle)
            if _m["n"] == 3:
                _le["err"] = 22
                _arm.error_code = 0  # async port 30002 report cache not yet updated
                _arm.state = 4
                return _ret
            return 0

        arm.set_servo_angle.side_effect = on_move
        with monkeypatch.context() as mp:
            _wire_fake_sdk_session(mp, arm)
            csv_path = tmp_path / f"h02_ret_{sdk_ret}.csv"
            capsys.readouterr()
            rc = dyn_cli.cli_sim_collision_check(
                [
                    "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                    "--poses", "0,1,2", "--report", str(csv_path),
                ]
            )
        out = capsys.readouterr().out
        assert rc == 1
        assert "[CLEANUP ERROR]" not in out
        assert csv_path.is_file()
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert [r["pose"] for r in rows] == ["0", "1", "2"]
        assert rows[0]["passed"] == "True"
        assert rows[1]["passed"] == "False" and rows[1]["error_code"] == "22"
        assert rows[2]["passed"] == "False" and rows[2]["error_code"] == "22"
        assert "skipped after self-collision" in rows[2]["message"]
        assert arm.state == 4
        assert arm.is_simulation_robot is False
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        assert [c for c in arm.mock_calls[stop_idx + 1 :] if c[0] in ("motion_enable", "set_state")] == []

    # 2) Direct return=0 + STOP(4) with lagging arm.error_code=0 while get_err_warn_code reports 22
    live_err_lag = {"err": 0}
    arm_lag.get_err_warn_code.side_effect = lambda: (0, [live_err_lag["err"], 0])
    moves_lag = {"n": 0}

    def on_move_lag(*_a, angle=None, **_kw):
        moves_lag["n"] += 1
        if angle is not None:
            arm_lag._virtual_q[: len(angle)] = list(angle)
        if moves_lag["n"] == 2:
            live_err_lag["err"] = 22
            arm_lag.error_code = 0
            arm_lag.state = 4
        return 0

    arm_lag.set_servo_angle.side_effect = on_move_lag
    with monkeypatch.context() as mp:
        _wire_fake_sdk_session(mp, arm_lag)
        csv_lag = tmp_path / "h02_lag.csv"
        capsys.readouterr()
        rc_lag = dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0,1", "--report", str(csv_lag),
            ]
        )
    assert rc_lag == 1
    assert "[CLEANUP ERROR]" not in capsys.readouterr().out
    with csv_lag.open("r", encoding="utf-8", newline="") as fh:
        rows_lag = list(csv.DictReader(fh))
    assert rows_lag[0]["error_code"] == "22"
    assert rows_lag[1]["error_code"] == "22"
    assert "skipped after self-collision" in rows_lag[1]["message"]

    # 3) Non-C22 RobotMotionError aborts chain cleanly and writes partial CSV
    live_non_c22 = {"err": 0}
    arm_non_c22.get_err_warn_code.side_effect = lambda: (0, [live_non_c22["err"], 0])
    moves_non = {"n": 0}

    def on_move_non_c22(*_a, angle=None, **_kw):
        moves_non["n"] += 1
        if angle is not None:
            arm_non_c22._virtual_q[: len(angle)] = list(angle)
        if moves_non["n"] == 3:
            live_non_c22["err"] = 19
            arm_non_c22.state = 4
            return 1
        return 0

    arm_non_c22.set_servo_angle.side_effect = on_move_non_c22
    with monkeypatch.context() as mp:
        _wire_fake_sdk_session(mp, arm_non_c22)
        csv_non = tmp_path / "h02_non_c22.csv"
        rc_non = dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0,1,2", "--report", str(csv_non),
            ]
        )
    assert rc_non == 1
    with csv_non.open("r", encoding="utf-8", newline="") as fh:
        rows_non = list(csv.DictReader(fh))
    assert [r["pose"] for r in rows_non] == ["0", "1"]
    assert rows_non[0]["passed"] == "True"
    assert rows_non[1]["passed"] == "False" and rows_non[1]["error_code"] == "19"

    # 4) Pre-homing C22 (both sdk_ret=1 and return=0+STOP) writes __home__ + skipped poses CSV without crashing
    for case_idx, (ret_val, arm_home) in enumerate(home_arms.items()):
        arm_home._physical_q[:6] = [0.2, 0.0, 0.0, 0.0, 0.0, 0.0]
        live_home = {"err": 0}
        arm_home.get_err_warn_code.side_effect = lambda _lh=live_home: (0, [_lh["err"], 0])

        def on_home_c22(*_a, _ah=arm_home, _lh=live_home, _rv=ret_val, **_kw):
            _lh["err"] = 22
            _ah.error_code = 0
            _ah.state = 4
            return _rv

        arm_home.set_servo_angle.side_effect = on_home_c22
        with monkeypatch.context() as mp:
            _wire_fake_sdk_session(mp, arm_home)
            csv_home = tmp_path / f"h02_prehome_{case_idx}.csv"
            capsys.readouterr()
            rc_home = dyn_cli.cli_sim_collision_check(
                [
                    "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                    "--poses", "0,1", "--report", str(csv_home),
                ]
            )
        assert rc_home == 1
        assert "[CLEANUP ERROR]" not in capsys.readouterr().out
        with csv_home.open("r", encoding="utf-8", newline="") as fh:
            rows_home = list(csv.DictReader(fh))
        assert [r["pose"] for r in rows_home] == ["__home__", "0", "1"]
        assert all(r["passed"] == "False" and r["error_code"] == "22" for r in rows_home)
        assert "pre-homing" in rows_home[1]["message"]
        assert arm_home.state == 4
        assert arm_home.is_simulation_robot is False
        stop_idx_h = max(i for i, c in enumerate(arm_home.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        assert [c for c in arm_home.mock_calls[stop_idx_h + 1 :] if c[0] in ("motion_enable", "set_state")] == []



def test_h04_session_latches_stop_on_initial_enable_window_and_aborts_restore(monkeypatch):
    """H04: initial enable-window STOP latches _stopped; restore aborts without clearing STOP via gravity/load."""
    from ufactory_mujoco.dynamics.session import ControllerConfigSnapshot

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    # A1) Initial ensure_ready() failing during 0.5s ready settle window latches _stopped=True
    arm_win = make_mock_arm_api()
    arm_win.state = 4
    arm_win.motion_enable.return_value = 0
    arm_win.set_mode.return_value = 0
    arm_win.set_state.side_effect = lambda s=0: setattr(arm_win, "state", 4) or 0
    arm_win.get_state.side_effect = lambda: (0, arm_win.state)
    s_win = _init_manual_session(arm_win)
    s_win.unlock_motion(authorize_dynamics_hardware_check(arm_win, robot="xarm6", confirm_real=True))
    with pytest.raises(SafetyGateError, match="did not enter ready state"):
        s_win.ensure_ready()
    assert s_win._stopped is True
    arm_win.set_state.reset_mock()
    arm_win.motion_enable.reset_mock()
    with pytest.raises(SafetyGateError, match="STOP state"):
        s_win.ensure_ready()
    arm_win.set_state.assert_not_called()
    arm_win.motion_enable.assert_not_called()

    # A2) Initial ensure_ready() failing in set_mode() stops controller and latches _stopped=True
    arm_mode = make_mock_arm_api()
    arm_mode.state = 4
    arm_mode.motion_enable.return_value = 0
    arm_mode.set_mode.return_value = -1
    arm_mode.set_state.side_effect = lambda s=0: setattr(arm_mode, "state", int(s)) or 0
    arm_mode.get_state.side_effect = lambda: (0, arm_mode.state)
    s_mode = _init_manual_session(arm_mode)
    s_mode.unlock_motion(authorize_dynamics_hardware_check(arm_mode, robot="xarm6", confirm_real=True))
    with pytest.raises(SafetyGateError, match="set_mode\\(0\\) failed"):
        s_mode.ensure_ready()
    assert s_mode._stopped is True
    arm_mode.set_state.reset_mock()
    with pytest.raises(SafetyGateError, match="STOP state"):
        s_mode.ensure_ready()
    arm_mode.set_state.assert_not_called()

    # B) restore_controller_config() stops immediately if ensure_ready fails after set_tcp_offset
    arm_res = make_mock_arm_api()
    arm_res.state = 2
    arm_res.motion_enable.return_value = 0
    arm_res.set_mode.return_value = 0
    arm_res.set_tcp_offset.return_value = 0
    arm_res.set_gravity_direction.side_effect = lambda *_a, **_kw: setattr(arm_res, "state", 5) or 0
    arm_res.set_tcp_load.return_value = 0
    arm_res.set_report_tau_or_i.return_value = 0
    set_state_calls: list[int] = []

    def _res_set_state(s=0):
        set_state_calls.append(int(s))
        arm_res.state = 4  # firmware enters STOP when trying to re-ready after set_tcp_offset
        return 0

    arm_res.set_state.side_effect = _res_set_state
    arm_res.get_state.side_effect = lambda: (0, arm_res.state)

    s_res = _init_manual_session(arm_res)
    s_res.unlock_motion(authorize_dynamics_hardware_check(arm_res, robot="xarm6", confirm_real=True))
    s_res._config_snapshot = ControllerConfigSnapshot(
        tcp_load=(0.82, [0.0, 0.0, 48.0]),
        tcp_offset=[0.0, 0.0, 172.0, 0.0, 0.0, 0.0],
        gravity_direction=[0.0, 0.0, -1.0],
        report_tau_or_i=1,
    )
    s_res._modified_tcp_offset = True
    s_res._modified_dynamics = True
    errs = s_res.restore_controller_config(preserve_stop=False)
    assert s_res._stopped is True
    assert s_res._modified_dynamics is True
    assert any("ensure_ready after set_tcp_offset failed" in e for e in errs)
    assert any("aborted remaining controller config restore" in e for e in errs)
    assert any("unrestored gravity_direction" in e for e in errs)
    assert any("unrestored tcp_load" in e for e in errs)
    assert any("unrestored report_tau_or_i" in e for e in errs)
    arm_res.set_gravity_direction.assert_not_called()
    arm_res.set_tcp_load.assert_not_called()
    arm_res.set_report_tau_or_i.assert_not_called()
    assert set_state_calls[-1] == 4
    assert 0 not in set_state_calls[set_state_calls.index(4) :]



def test_m03_finish_sim_cleanup_isolates_property_errors_and_second_ctrl_c(monkeypatch):
    """M03: property errors and second KeyboardInterrupt do not skip self-collision restore or flag reset."""
    from ufactory_mujoco.dynamics._session_helpers import ControllerSettings

    class _ExplodingArm:
        axis, device_type, connected = 6, 6, True
        warn_code = 0
        state = 2
        mode = 0
        sn = SYNTHETIC_XARM6_SN
        tcp_offset = [0.0] * 6
        tcp_load = [0.0, [0.0, 0.0, 0.0]]
        gravity_direction = [0.0, 0.0, -1.0]

        def __init__(self) -> None:
            self.sc_calls: list[bool] = []
            self.sim_calls: list[bool] = []

        @property
        def error_code(self):
            raise RuntimeError("error_code read failed")

        @property
        def is_simulation_robot(self):
            raise RuntimeError("sim flag read failed")

        @property
        def self_collision_params(self):
            raise RuntimeError("sc read failed")

        def get_err_warn_code(self):
            raise RuntimeError("err/warn rpc failed")

        def get_state(self):
            return 0, 2

        def get_robot_sn(self):
            return 0, self.sn

        def get_report_tau_or_i(self):
            return 0, 0

        def set_state(self, _s):
            return 0

        def set_simulation_robot(self, on_off=False):
            self.sim_calls.append(bool(on_off))
            return 0

        def set_self_collision_detection(self, on_off):
            self.sc_calls.append(bool(on_off))
            return 0

    bad_arm = _ExplodingArm()
    bad_arm.set_state = lambda s: setattr(bad_arm, "state", 2 if s == 0 else s) or 0  # type: ignore[method-assign]
    bad_arm.get_state = lambda: (0, bad_arm.state)  # type: ignore[method-assign]
    s = _init_manual_session(bad_arm)
    # Bypass health check error_code property only for unlocking sim.
    ref_arm = make_mock_arm_api()
    ref_arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    s._sim_approval = authorize_controller_sim(ref_arm, robot="xarm6", confirm_controller_sim=True)[0]
    s._sim_collision_active = True
    s._sim_collision_sim_requested = True
    s._sim_collision_sc_requested = True
    before = ControllerSettings(
        tcp_offset=(0.0,) * 6,
        gravity_direction=(0.0, 0.0, -1.0),
        tcp_load=(0.0, 0.0, 0.0, 0.0),
        report_tau_or_i=0,
        self_collision_detection=False,
        simulation_robot=False,
    )
    probs = s.finish_simulation_collision_check(before, simulation_timeout_s=0.0, settle_timeout_s=0.0)
    assert bad_arm.sim_calls == [False]
    assert bad_arm.sc_calls == [False]
    assert any("error_code" in p for p in probs)
    assert any("simulation flag" in p for p in probs)
    # H01: because simulation exit could not be confirmed, pending flags stay set.
    assert s._sim_collision_sim_requested is True
    assert s._stopped is True

    # Secondary KeyboardInterrupt during wait_for_simulation_robot(False) still restores self-collision & resets flags.
    arm_ki = make_mock_arm_api()
    arm_ki.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_ki.set_state.side_effect = lambda st=0: setattr(arm_ki, "state", 2 if st == 0 else st) or 0
    arm_ki.get_state.side_effect = lambda: (0, arm_ki.state)
    arm_ki.set_simulation_robot.side_effect = (
        lambda on_off=False: setattr(arm_ki, "is_simulation_robot", bool(on_off)) or 0
    )
    arm_ki.set_self_collision_detection.side_effect = (
        lambda val: setattr(arm_ki, "self_collision_params", [int(bool(val)), 0]) or 0
    )
    arm_ki.is_simulation_robot = False
    arm_ki.self_collision_params = [1, 0]
    s_ki = _init_manual_session(arm_ki)
    s_ki.unlock_controller_sim(authorize_controller_sim(arm_ki, robot="xarm6", confirm_controller_sim=True)[0])
    arm_ki.is_simulation_robot = True
    s_ki._sim_collision_active = True
    s_ki._sim_collision_sim_requested = True
    s_ki._sim_collision_sc_requested = True

    def _raise_ki(*_a, **_kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(s_ki, "wait_for_simulation_robot", _raise_ki)
    with pytest.raises(KeyboardInterrupt):
        s_ki.finish_simulation_collision_check(before, simulation_timeout_s=1.0, settle_timeout_s=0.0)
    arm_ki.set_self_collision_detection.assert_called_once_with(False)
    assert s_ki._sim_collision_active is False
    assert s_ki._sim_collision_sim_requested is False
    assert s_ki._sim_collision_sc_requested is False



def test_h01_b10_h03_session_stop_confirm_and_config_restore(monkeypatch):
    """H01, B10, H03: STOP confirmation gate, STOP between state reads, and uncertain config write tracking."""
    from ufactory_mujoco.dynamics._session_helpers import ControllerConfigSnapshot, ControllerSettings

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.safety.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    before = ControllerSettings(
        tcp_offset=(0.0,) * 6,
        gravity_direction=(0.0, 0.0, -1.0),
        tcp_load=(0.0, 0.0, 0.0, 0.0),
        report_tau_or_i=0,
        self_collision_detection=False,
        simulation_robot=False,
    )

    # H01: finish_simulation_collision_check & disable_simulation_robot refuse to exit sim if STOP unconfirmed.
    for fail_mode in ("ret_neg", "exc", "readback_2"):
        arm = make_mock_arm_api()
        arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
        arm.is_simulation_robot = False
        arm.self_collision_params = [0, 0]
        arm.set_simulation_robot.side_effect = (
            lambda on_off=False, _a=arm: setattr(_a, "is_simulation_robot", bool(on_off)) or 0
        )
        arm.set_self_collision_detection.side_effect = (
            lambda val, _a=arm: setattr(_a, "self_collision_params", [int(bool(val)), 0]) or 0
        )
        arm.set_state.side_effect = lambda st=0, _a=arm: setattr(_a, "state", 2 if st == 0 else st) or 0
        arm.get_state.side_effect = lambda _a=arm: (0, _a.state)
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0

        s = _init_manual_session(arm)
        s.unlock_controller_sim(authorize_controller_sim(arm, robot="xarm6", confirm_controller_sim=True)[0])
        s.configure_for_simulation_collision_check(simulation_timeout_s=0.0, self_collision_timeout_s=0.0)
        arm.set_simulation_robot.reset_mock()
        arm.set_self_collision_detection.reset_mock()
        arm.motion_enable.reset_mock()

        def _bad_stop(st=0, _m=fail_mode, _a=arm):
            if st == 4:
                if _m == "ret_neg":
                    return -1
                if _m == "exc":
                    raise RuntimeError("stop failed")
                _a.state = 2
                return 0
            return 0

        arm.set_state.side_effect = _bad_stop
        probs = s.finish_simulation_collision_check(before, simulation_timeout_s=0.0, settle_timeout_s=0.0)
        assert any("unrestored simulation_robot" in p for p in probs)
        assert any("unrestored self_collision_detection" in p for p in probs)
        arm.set_simulation_robot.assert_not_called()
        arm.set_self_collision_detection.assert_not_called()
        arm.motion_enable.assert_not_called()
        assert s._sim_collision_sim_requested is True
        assert s._sim_collision_sc_requested is True
        assert s._stopped is True

    # B10: STOP occurring between two state reads (first 2, then 4) aborts with zero writes.
    arm_b10 = make_mock_arm_api()
    arm_b10.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    states = iter([(0, 2), (0, 4)])
    arm_b10.get_state.side_effect = lambda: next(states, (0, 4))
    s_b10 = _init_manual_session(arm_b10)
    s_b10._config_snapshot = ControllerConfigSnapshot(
        tcp_load=(0.5, [0.0, 0.0, 20.0]),
        tcp_offset=[0.0, 0.0, 80.0, 0.0, 0.0, 0.0],
        gravity_direction=[0.0, 0.0, -1.0],
        report_tau_or_i=1,
    )
    s_b10._modified_tcp_offset = True
    s_b10._modified_dynamics = True
    b10_errs = s_b10.restore_controller_config(preserve_stop=False)
    assert any("STOP state" in e for e in b10_errs)
    assert any("unrestored tcp_offset" in e for e in b10_errs)
    arm_b10.set_tcp_offset.assert_not_called()
    arm_b10.set_gravity_direction.assert_not_called()
    assert s_b10._stopped is True

    # H03: timeout after controller actually applied tcp_offset=0 still marks uncertain & restores on cleanup.
    arm_h03 = make_mock_arm_api()
    arm_h03.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_h03.tcp_offset = [0.0, 0.0, 80.0, 0.0, 0.0, 0.0]
    arm_h03.tcp_load = [0.5, [0.0, 0.0, 20.0]]
    arm_h03.gravity_direction = [0.0, 0.0, 1.0]
    arm_h03.get_report_tau_or_i.return_value = (0, 1)
    arm_h03.motion_enable.return_value = 0
    arm_h03.set_mode.return_value = 0
    arm_h03.set_state.side_effect = lambda st=0: setattr(arm_h03, "state", 2 if st == 0 else st) or 0
    arm_h03.get_state.side_effect = lambda: (0, arm_h03.state)

    def _timeout_offset(vals, **_kw):
        arm_h03.tcp_offset = list(vals)
        raise TimeoutError("tcp_offset ack lost")

    arm_h03.set_tcp_offset.side_effect = _timeout_offset
    s_h03 = _init_manual_session(arm_h03)
    s_h03.unlock_motion(authorize_dynamics_hardware_check(arm_h03, robot="xarm6", confirm_real=True))
    with pytest.raises(TimeoutError):
        s_h03.configure_for_dynamics(clear_tcp_offset=True)
    assert s_h03._modified_tcp_offset is True
    assert "tcp_offset" in s_h03._uncertain_config_fields
    import time as _h03_time

    arm_h03._last_report_time = _h03_time.monotonic() - 1.0
    emit_h03 = _attach_sync_report_callbacks(arm_h03)
    arm_h03.set_tcp_offset.side_effect = (
        lambda vals, **_kw: (
            setattr(arm_h03, "tcp_offset", list(vals)),
            setattr(arm_h03, "_last_report_time", _h03_time.monotonic() + 1.0),
            emit_h03(),
            0,
        )[-1]
    )
    errs_h03 = s_h03.restore_controller_config(preserve_stop=False)
    assert errs_h03 == []
    assert arm_h03.tcp_offset == [0.0, 0.0, 80.0, 0.0, 0.0, 0.0]

    # H03: gravity_direction timeout with STOP state reports manual check instead of returning [].
    arm_h03g = make_mock_arm_api()
    arm_h03g.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_h03g.gravity_direction = [0.0, 0.0, 1.0]
    arm_h03g.tcp_load = [0.5, [0.0, 0.0, 20.0]]
    arm_h03g.get_report_tau_or_i.return_value = (0, 1)
    arm_h03g.motion_enable.return_value = 0
    arm_h03g.set_mode.return_value = 0
    arm_h03g.set_state.side_effect = lambda st=0: setattr(arm_h03g, "state", 2 if st == 0 else st) or 0
    arm_h03g.get_state.side_effect = lambda: (0, arm_h03g.state)
    arm_h03g.set_gravity_direction.side_effect = TimeoutError("gravity ack lost")
    s_h03g = _init_manual_session(arm_h03g)
    s_h03g.unlock_motion(authorize_dynamics_hardware_check(arm_h03g, robot="xarm6", confirm_real=True))
    with pytest.raises(TimeoutError):
        s_h03g.configure_for_dynamics(clear_tcp_offset=False)
    arm_h03g.state = 4
    g_errs = s_h03g.restore_controller_config(preserve_stop=False)
    assert any("gravity_direction" in e for e in g_errs)


def test_a01_a02_a09_sim_cleanup_interrupt_sim_lost_delayed_restore_and_state_whitelist(monkeypatch):
    """A01, A02, A09: fail-closed STOP interrupt/sim-lost, fresh readback restore, and restore state whitelist."""
    import time
    from typing import Any

    from ufactory_mujoco.dynamics._session_helpers import (
        ControllerConfigSnapshot,
        ControllerSettings,
        read_controller_settings,
    )

    before_false = ControllerSettings(
        tcp_offset=(0.0,) * 6,
        gravity_direction=(0.0, 0.0, -1.0),
        tcp_load=(0.0, 0.0, 0.0, 0.0),
        report_tau_or_i=0,
        self_collision_detection=False,
        simulation_robot=False,
    )

    # A01-1: KeyboardInterrupt during set_state(4) or get_state() polling keeps self-collision ON & pending flags.
    for ki_stage in ("stop_call", "poll_call"):
        arm = make_mock_arm_api()
        arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
        arm.is_simulation_robot = False
        arm.self_collision_params = [0, 0]
        arm.set_simulation_robot.side_effect = (
            lambda on_off=False, _a=arm: setattr(_a, "is_simulation_robot", bool(on_off)) or 0
        )
        arm.set_self_collision_detection.side_effect = (
            lambda val, _a=arm: setattr(_a, "self_collision_params", [int(bool(val)), 0]) or 0
        )
        arm.set_state.side_effect = lambda st=0, _a=arm: setattr(_a, "state", 2 if st == 0 else st) or 0
        arm.get_state.side_effect = lambda _a=arm: (0, _a.state)
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0

        s = _init_manual_session(arm)
        s.unlock_controller_sim(authorize_controller_sim(arm, robot="xarm6", confirm_controller_sim=True)[0])
        s.configure_for_simulation_collision_check(simulation_timeout_s=0.0, self_collision_timeout_s=0.0)
        arm.set_simulation_robot.reset_mock()
        arm.set_self_collision_detection.reset_mock()

        if ki_stage == "stop_call":
            def _ki_stop(st=0):
                if st == 4:
                    raise KeyboardInterrupt("stop interrupted")
                return 0
            arm.set_state.side_effect = _ki_stop
        else:
            call_count = {"n": 0}
            def _ki_poll(_cc=call_count):
                _cc["n"] += 1
                if _cc["n"] >= 2:
                    raise KeyboardInterrupt("poll interrupted")
                return (0, 2)
            arm.get_state.side_effect = _ki_poll

        with pytest.raises(KeyboardInterrupt):
            s.finish_simulation_collision_check(before_false, simulation_timeout_s=0.0, settle_timeout_s=0.0)
        arm.set_simulation_robot.assert_not_called()
        arm.set_self_collision_detection.assert_not_called()
        assert arm.self_collision_params[0] == 1
        assert s._sim_collision_sim_requested is True
        assert s._sim_collision_sc_requested is True
        assert s._stopped is True

    # A01-2: authorized while sim=False, sim becomes True before configure, then lost while state=1 before cleanup.
    arm_lost = make_mock_arm_api()
    arm_lost.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_lost.is_simulation_robot = False
    arm_lost.self_collision_params = [0, 0]
    arm_lost.set_self_collision_detection.side_effect = (
        lambda val: setattr(arm_lost, "self_collision_params", [int(bool(val)), 0]) or 0
    )
    arm_lost.set_state.side_effect = lambda st=0: setattr(arm_lost, "state", 2 if st == 0 else st) or 0
    arm_lost.get_state.side_effect = lambda: (0, arm_lost.state)
    arm_lost.motion_enable.return_value = 0
    arm_lost.set_mode.return_value = 0
    s_lost = _init_manual_session(arm_lost)
    s_lost.unlock_controller_sim(authorize_controller_sim(arm_lost, robot="xarm6", confirm_controller_sim=True)[0])
    arm_lost.is_simulation_robot = True
    before_sim_true = read_controller_settings(arm_lost)
    s_lost.configure_for_simulation_collision_check(simulation_timeout_s=0.0, self_collision_timeout_s=0.0)
    arm_lost.set_self_collision_detection.reset_mock()
    arm_lost.set_state.reset_mock()
    arm_lost.is_simulation_robot = False
    arm_lost.state = 1
    probs_lost = s_lost.finish_simulation_collision_check(
        before_sim_true, simulation_timeout_s=0.0, settle_timeout_s=0.0
    )
    assert any("lost simulation mode" in p for p in probs_lost)
    assert any("unrestored self_collision_detection" in p for p in probs_lost)
    arm_lost.set_state.assert_called_with(4)
    arm_lost.set_self_collision_detection.assert_not_called()
    assert arm_lost.self_collision_params[0] == 1
    assert s_lost._sim_collision_sc_requested is True
    assert s_lost._stopped is True

    # A02: stale cached report after write timeout (code 3) must NOT skip restore across offset/load/gravity;
    # when a report timestamp exists, fresh readback newer than the write is required before clearing pending flags.
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda _s: None)
    for field in ("tcp_offset", "gravity_direction", "tcp_load"):
        arm_d = make_mock_arm_api()
        arm_d.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
        arm_d.tcp_offset = [0.0, 0.0, 75.0, 0.0, 0.0, 0.0]
        arm_d.gravity_direction = [0.0, 1.0, 0.0]
        arm_d.tcp_load = [1.2, [0.0, 0.0, 30.0]]
        arm_d.get_report_tau_or_i.return_value = (0, 1)
        arm_d.motion_enable.return_value = 0
        arm_d.set_mode.return_value = 0
        arm_d.set_state.side_effect = lambda st=0, _a=arm_d: setattr(_a, "state", 2 if st == 0 else st) or 0
        arm_d.get_state.side_effect = lambda _a=arm_d: (0, _a.state)
        arm_d._last_report_time = time.monotonic() - 1.0
        emit_d = _attach_sync_report_callbacks(arm_d)
        actual: dict[str, Any] = {
            "tcp_offset": list(arm_d.tcp_offset),
            "gravity_direction": list(arm_d.gravity_direction),
            "tcp_load": [1.2, [0.0, 0.0, 30.0]],
        }

        def _make_writer(fname: str, target_field: str = field, _act=actual):
            def _write(*a, **_kw):
                val = [a[0], list(a[1])] if fname == "tcp_load" else list(a[0])
                _act[fname] = val
                is_zero_cmd = val in ([0, 0, 0, 0, 0, 0], [0.0, 0.0, -1.0], [0, [0, 0, 0]])
                return 3 if (fname == target_field and is_zero_cmd) else 0
            return _write

        arm_d.set_tcp_offset.side_effect = _make_writer("tcp_offset")
        arm_d.set_gravity_direction.side_effect = _make_writer("gravity_direction")
        arm_d.set_tcp_load.side_effect = _make_writer("tcp_load")
        arm_d.set_report_tau_or_i.return_value = 0

        s_d = _init_manual_session(arm_d)
        s_d.unlock_motion(authorize_dynamics_hardware_check(arm_d, robot="xarm6", confirm_real=True))
        with pytest.raises(RuntimeError, match="failed with code 3"):
            s_d.configure_for_dynamics(clear_tcp_offset=(field == "tcp_offset"))
        # Stale report timestamp never advances -> restore still writes back original value,
        # AND retains pending uncertain flag with manual verification notice.
        errs_stale = s_d.restore_controller_config(preserve_stop=False)
        assert any("no fresh report after write" in e and field in e for e in errs_stale)
        assert field in s_d._uncertain_config_fields
        if field == "tcp_offset":
            assert actual["tcp_offset"] == [0.0, 0.0, 75.0, 0.0, 0.0, 0.0]
        elif field == "gravity_direction":
            assert actual["gravity_direction"] == [0.0, 1.0, 0.0]
        else:
            assert actual["tcp_load"] == [1.2, [0.0, 0.0, 30.0]]

        # Once a fresh report arrives after the write, second restore confirms and clears flags.
        def _advance_report(fname: str, _a=arm_d, _act=actual, _emit=emit_d):
            def _write(*a, **_kw):
                val = [a[0], list(a[1])] if fname == "tcp_load" else list(a[0])
                _act[fname] = val
                setattr(_a, fname, val)
                _a._last_report_time = time.monotonic() + 1.0
                _emit()
                return 0
            return _write

        arm_d.set_tcp_offset.side_effect = _advance_report("tcp_offset")
        arm_d.set_gravity_direction.side_effect = _advance_report("gravity_direction")
        arm_d.set_tcp_load.side_effect = _advance_report("tcp_load")
        assert s_d.restore_controller_config(preserve_stop=False) == []
        assert field not in s_d._uncertain_config_fields

    # A09: paused (3) and unknown (99) states are rejected with zero writes; states 2 and 5 are allowed.
    for blocked_state, expect_substr in ((3, "paused (state=3)"), (99, "state=99")):
        arm_st = make_mock_arm_api()
        arm_st.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
        arm_st.state = blocked_state
        arm_st.get_state.side_effect = lambda _s=blocked_state: (0, _s)
        s_st = _init_manual_session(arm_st)
        s_st._config_snapshot = ControllerConfigSnapshot(
            tcp_offset=[0.0, 0.0, 75.0, 0.0, 0.0, 0.0],
            gravity_direction=[0.0, 0.0, -1.0],
            tcp_load=(0.5, [0.0, 0.0, 20.0]),
            report_tau_or_i=1,
        )
        s_st._modified_tcp_offset = True
        s_st._modified_dynamics = True
        errs_st = s_st.restore_controller_config(preserve_stop=False)
        assert any(expect_substr in e for e in errs_st)
        assert any("unrestored tcp_offset" in e for e in errs_st)
        arm_st.set_tcp_offset.assert_not_called()
        arm_st.motion_enable.assert_not_called()
        assert s_st._modified_tcp_offset is True

    for allowed_state in (2, 5):
        arm_ok = make_mock_arm_api()
        arm_ok.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
        arm_ok.state = allowed_state
        arm_ok.set_state.side_effect = lambda st=0, _a=arm_ok: setattr(_a, "state", 2 if st == 0 else st) or 0
        arm_ok.get_state.side_effect = lambda _a=arm_ok: (0, _a.state)
        arm_ok.motion_enable.return_value = 0
        arm_ok.set_mode.return_value = 0
        arm_ok.set_tcp_offset.return_value = 0
        s_ok = _init_manual_session(arm_ok)
        s_ok.unlock_motion(authorize_dynamics_hardware_check(arm_ok, robot="xarm6", confirm_real=True))
        s_ok._config_snapshot = ControllerConfigSnapshot(tcp_offset=[0.0, 0.0, 75.0, 0.0, 0.0, 0.0])
        s_ok._modified_tcp_offset = True
        assert s_ok.restore_controller_config(preserve_stop=False) == []
        arm_ok.set_tcp_offset.assert_called_once()


def test_session_unlock_rejects_cross_device_tokens_and_verifies_model_and_sn():
    """06: MotionApproval and ControllerSimApproval cannot unlock another controller (even of the same model)."""
    arm_a = _make_sim_session_mock_arm()
    arm_a.get_robot_sn.return_value = (0, "XI130500AAAA01")
    arm_b = _make_sim_session_mock_arm()
    arm_b.get_robot_sn.return_value = (0, "XI130500BBBB02")

    tok_a = authorize_dynamics_hardware_check(arm_a, robot="xarm6", confirm_real=True)
    sim_a, _ = authorize_controller_sim(
        arm_a, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )

    # 1) Same model (xarm6) but different SN (and robot_key=None on session): rejected, remains read-only.
    sess_b = _init_manual_session(arm_b)
    sess_b._robot_key = None
    with pytest.raises(SafetyGateError, match="serial_number"):
        sess_b.unlock_motion(tok_a)
    assert sess_b.motion_unlocked is False and sess_b.read_only is True
    arm_b.get_robot_sn.assert_called()

    sim_sess_b = _init_manual_session(arm_b)
    sim_sess_b._robot_key = None
    with pytest.raises(SafetyGateError, match="bound to a different controller"):
        sim_sess_b.unlock_controller_sim(sim_a)
    assert sim_sess_b.simulation_unlocked is False

    # 2) Unreadable SN on target controller: motion unlock fails closed; no-SN sim token still rejects cross-arm.
    arm_no_sn_1 = _make_sim_session_mock_arm()
    arm_no_sn_1.get_robot_sn.return_value = (1, "")
    arm_no_sn_2 = _make_sim_session_mock_arm()
    arm_no_sn_2.get_robot_sn.return_value = (1, "")

    sess_no_sn = _init_manual_session(arm_no_sn_1)
    with pytest.raises(SafetyGateError, match="serial number"):
        sess_no_sn.unlock_motion(tok_a)
    assert sess_no_sn.motion_unlocked is False

    sim_no_sn_1, _ = authorize_controller_sim(
        arm_no_sn_1, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    assert sim_no_sn_1.serial_number is None
    sess_other_no_sn = _init_manual_session(arm_no_sn_2)
    with pytest.raises(SafetyGateError, match="bound to a different controller"):
        sess_other_no_sn.unlock_controller_sim(sim_no_sn_1)
    assert sess_other_no_sn.simulation_unlocked is False

    # Own session without SN succeeds for controller-sim, and locks _robot_key when omitted.
    sess_no_sn._robot_key = None
    sess_no_sn.unlock_controller_sim(sim_no_sn_1)
    assert sess_no_sn.simulation_unlocked is True and sess_no_sn._robot_key == "xarm6"

    # 3) Session created with robot_key=None still verifies actual controller model before unlocking.
    arm_7 = _make_sim_session_mock_arm()
    arm_7.axis = 7
    arm_7.device_type = 7
    arm_7.get_robot_sn.return_value = (0, "XI130500AAAA01")
    sess_untyped = _init_manual_session(arm_7)
    sess_untyped._robot_key = None
    with pytest.raises(SafetyGateError, match="xarm7|DOF"):
        sess_untyped.unlock_motion(tok_a)
    assert sess_untyped.motion_unlocked is False


def test_sim_cleanup_waits_for_sc_readback_in_stop_before_ready_restore(monkeypatch):
    """02: finish_simulation_collision_check confirms SC readback in STOP before clearing flags or re-enabling."""
    import time
    from unittest.mock import patch

    from ufactory_mujoco.dynamics._session_helpers import read_controller_settings

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.safety.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    # 1) Ack=0 without self_collision_params change: stays in STOP(4), keeps pending flags, no _ensure_ready.
    arm_ack = _make_sim_session_mock_arm()
    arm_ack.self_collision_params = [True, 0, [0] * 6]
    s_ack = _init_manual_session(arm_ack, unlock_sim=True)
    before_ack = read_controller_settings(arm_ack)
    s_ack.configure_for_simulation_collision_check(simulation_timeout_s=0.0, self_collision_timeout_s=0.0)

    def _leave_sim_drops_sc(on_off=False):
        arm_ack.is_simulation_robot = bool(on_off)
        if not on_off:
            arm_ack.self_collision_params = [False, 0, [0] * 6]
        return 0

    arm_ack.set_simulation_robot.side_effect = _leave_sim_drops_sc
    arm_ack.set_self_collision_detection.side_effect = lambda _val: 0
    arm_ack.motion_enable.reset_mock()
    arm_ack.set_state.reset_mock()
    probs_ack = s_ack.finish_simulation_collision_check(
        before_ack, simulation_timeout_s=0.0, settle_timeout_s=0.0
    )
    assert any("self_collision_detection" in p for p in probs_ack)
    assert arm_ack.state == 4
    assert [c.args for c in arm_ack.set_state.call_args_list] == [(4,)]
    arm_ack.motion_enable.assert_not_called()
    assert s_ack._sim_collision_sc_requested is True
    assert s_ack._sim_collision_active is True

    # 2) Delayed readback change within settle_timeout_s: waits in STOP, then clears flags & restores ready.
    arm_del = _make_sim_session_mock_arm()
    arm_del.self_collision_params = [True, 0, [0] * 6]
    s_del = _init_manual_session(arm_del, unlock_sim=True)
    before_del = read_controller_settings(arm_del)
    s_del.configure_for_simulation_collision_check(simulation_timeout_s=0.0, self_collision_timeout_s=0.0)
    arm_del.set_simulation_robot.side_effect = (
        lambda on_off=False: (
            setattr(arm_del, "is_simulation_robot", bool(on_off)),
            setattr(arm_del, "self_collision_params", [False, 0, [0] * 6]) if not on_off else None,
            0,
        )[-1]
    )
    arm_del.set_self_collision_detection.side_effect = lambda _val: 0
    sc_reads = {"n": 0}
    enable_seen_sc: list[bool] = []
    orig_read_sc = arm_del.__dict__

    def _delayed_sleep(_dt):
        sc_reads["n"] += 1
        if sc_reads["n"] >= 2:
            arm_del.self_collision_params = [True, 0, [0] * 6]

    del orig_read_sc
    arm_del.motion_enable.side_effect = (
        lambda enable=True: (enable_seen_sc.append(bool(arm_del.self_collision_params[0])), 0)[-1]
    )
    with patch("ufactory_mujoco.dynamics.session.time.sleep", side_effect=_delayed_sleep):
        probs_del = s_del.finish_simulation_collision_check(
            before_del, simulation_timeout_s=0.0, settle_timeout_s=1.0
        )
    assert probs_del == []
    assert arm_del.state == 2
    assert enable_seen_sc == [True]
    assert s_del._sim_collision_sc_requested is False
    assert s_del._sim_collision_active is False

    # 3) Readback timeout expires before SC updates: keeps STOP(4), keeps pending flags, no ready restore.
    arm_to = _make_sim_session_mock_arm()
    arm_to.self_collision_params = [True, 0, [0] * 6]
    s_to = _init_manual_session(arm_to, unlock_sim=True)
    before_to = read_controller_settings(arm_to)
    s_to.configure_for_simulation_collision_check(simulation_timeout_s=0.0, self_collision_timeout_s=0.0)
    arm_to.set_simulation_robot.side_effect = (
        lambda on_off=False: (
            setattr(arm_to, "is_simulation_robot", bool(on_off)),
            setattr(arm_to, "self_collision_params", [False, 0, [0] * 6]) if not on_off else None,
            0,
        )[-1]
    )
    arm_to.set_self_collision_detection.side_effect = lambda _val: 0
    arm_to.motion_enable.reset_mock()
    t_now = [time.monotonic()]
    with (
        patch("ufactory_mujoco.dynamics.session.time.monotonic", side_effect=lambda: t_now[0]),
        patch(
            "ufactory_mujoco.dynamics.session.time.sleep",
            side_effect=lambda _dt: t_now.__setitem__(0, t_now[0] + 0.3),
        ),
    ):
        probs_to = s_to.finish_simulation_collision_check(
            before_to, simulation_timeout_s=0.0, settle_timeout_s=0.5
        )
    assert any("self_collision_detection" in p for p in probs_to)
    assert arm_to.state == 4
    arm_to.motion_enable.assert_not_called()
    assert s_to._sim_collision_sc_requested is True
    assert s_to._sim_collision_active is True


def _attach_sync_report_callbacks(target):
    cbs: list = []
    target._pool = None
    target._asyncio_loop_alive = False
    target._is_old_protocol = False
    target._report_type = "rich"
    target.register_report_callback = lambda cb, **_kw: (cbs.append(cb), True)[1]
    target.release_report_callback = lambda cb=None: (
        (cbs.clear() if cb is None else (cbs.remove(cb) if cb in cbs else None)),
        True,
    )[1]

    def _emit():
        for cb in list(cbs):
            cb({})

    return _emit


def test_uncertain_restore_rejects_torn_frame_and_missing_timestamp(monkeypatch):
    """04: Uncertain config restore rejects cross-packet torn reads and missing report timestamps."""
    import time

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    # 1) Late packet updating tcp_offset to 0 during secondary RPC must NOT falsely confirm 25 mm restore.
    arm_torn = make_mock_arm_api()
    arm_torn.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_torn._last_report_time = 1.0
    arm_torn.tcp_offset = [0.0, 0.0, 25.0, 0.0, 0.0, 0.0]
    arm_torn.motion_enable.return_value = 0
    arm_torn.set_mode.return_value = 0
    arm_torn.set_state.side_effect = lambda st=0: setattr(arm_torn, "state", 2 if st == 0 else st) or 0
    arm_torn.get_state.side_effect = lambda: (0, arm_torn.state)
    restore_req = {"sent": False}

    def _set_offset(val, **_kw):
        if not any(val):
            raise TimeoutError("clear offset acknowledgement lost")
        restore_req["sent"] = True
        arm_torn.tcp_offset = [0.0] * 6
        arm_torn._last_report_time = time.monotonic() + 1.0
        return 0

    arm_torn.set_tcp_offset.side_effect = _set_offset
    s_torn = _init_manual_session(arm_torn, unlock_dynamics=True)
    with pytest.raises(TimeoutError):
        s_torn.configure_for_dynamics(clear_tcp_offset=True)
    errs_torn = s_torn.restore_controller_config(preserve_stop=False)
    assert any("unconfirmed tcp_offset restore" in e for e in errs_torn)
    assert "tcp_offset" in s_torn._uncertain_config_fields

    # 2) Missing _last_report_time on an uncertain field fails closed and retains pending flag.
    arm_no_ts = make_mock_arm_api()
    arm_no_ts.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_no_ts.tcp_offset = [0.0, 0.0, 25.0, 0.0, 0.0, 0.0]
    arm_no_ts.motion_enable.return_value = 0
    arm_no_ts.set_mode.return_value = 0
    arm_no_ts.set_state.side_effect = lambda st=0: setattr(arm_no_ts, "state", 2 if st == 0 else st) or 0
    arm_no_ts.get_state.side_effect = lambda: (0, arm_no_ts.state)
    arm_no_ts.set_tcp_offset.side_effect = (
        lambda val, **_kw: (_ for _ in ()).throw(TimeoutError("lost")) if not any(val) else 0
    )
    s_no_ts = _init_manual_session(arm_no_ts, unlock_dynamics=True)
    with pytest.raises(TimeoutError):
        s_no_ts.configure_for_dynamics(clear_tcp_offset=True)
    errs_no_ts = s_no_ts.restore_controller_config(preserve_stop=False)
    assert any("no report timestamp" in e for e in errs_no_ts)
    assert "tcp_offset" in s_no_ts._uncertain_config_fields


def test_c3_uncertain_restore_requires_completed_sync_report_callback(monkeypatch):
    """C3: Frame-start timestamps alone, async callback pools, old protocol, and delayed SDK callbacks fail closed."""
    import io
    import struct
    import threading
    import time
    from contextlib import redirect_stdout
    from types import SimpleNamespace

    pytest.importorskip("xarm")
    from xarm.wrapper import XArmAPI

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)

    # 1) Advancing _last_report_time without completed-frame callback must stay unconfirmed.
    arm_ts_only = make_mock_arm_api()
    arm_ts_only.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_ts_only.tcp_offset = [0.0, 0.0, 25.0, 0.0, 0.0, 0.0]
    arm_ts_only._last_report_time = time.monotonic() - 1.0
    arm_ts_only.motion_enable.return_value = 0
    arm_ts_only.set_mode.return_value = 0
    arm_ts_only.set_state.side_effect = lambda st=0: setattr(arm_ts_only, "state", 2 if st == 0 else st) or 0
    arm_ts_only.get_state.side_effect = lambda: (0, arm_ts_only.state)
    arm_ts_only.set_tcp_offset.side_effect = lambda val, **_kw: (
        (_ for _ in ()).throw(TimeoutError("lost"))
        if not any(val)
        else (
            setattr(arm_ts_only, "tcp_offset", list(val)),
            setattr(arm_ts_only, "_last_report_time", time.monotonic() + 1.0),
            0,
        )[-1]
    )
    s_ts_only = _init_manual_session(arm_ts_only, unlock_dynamics=True)
    with pytest.raises(TimeoutError):
        s_ts_only.configure_for_dynamics(clear_tcp_offset=True)
    errs_ts_only = s_ts_only.restore_controller_config(preserve_stop=False)
    assert any("without completed-frame confirmation" in e for e in errs_ts_only)
    assert "tcp_offset" in s_ts_only._uncertain_config_fields

    # 2) Async callback pool and old protocol (tcp_load) refuse synchronous confirmation.
    arm_async = make_mock_arm_api()
    arm_async.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_async.tcp_offset = [0.0, 0.0, 25.0, 0.0, 0.0, 0.0]
    arm_async._last_report_time = time.monotonic() - 1.0
    emit_async = _attach_sync_report_callbacks(arm_async)
    arm_async._pool = object()
    arm_async.motion_enable.return_value = 0
    arm_async.set_mode.return_value = 0
    arm_async.set_state.side_effect = lambda st=0: setattr(arm_async, "state", 2 if st == 0 else st) or 0
    arm_async.get_state.side_effect = lambda: (0, arm_async.state)
    arm_async.set_tcp_offset.side_effect = lambda val, **_kw: (
        (_ for _ in ()).throw(TimeoutError("lost"))
        if not any(val)
        else (
            setattr(arm_async, "tcp_offset", list(val)),
            setattr(arm_async, "_last_report_time", time.monotonic() + 1.0),
            emit_async(),
            0,
        )[-1]
    )
    s_async = _init_manual_session(arm_async, unlock_dynamics=True)
    with pytest.raises(TimeoutError):
        s_async.configure_for_dynamics(clear_tcp_offset=True)
    errs_async = s_async.restore_controller_config(preserve_stop=False)
    assert any("async report callback pool" in e for e in errs_async)
    assert "tcp_offset" in s_async._uncertain_config_fields

    arm_old = make_mock_arm_api()
    arm_old.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_old.tcp_load = [0.8, [0.0, 0.0, 10.0]]
    arm_old.gravity_direction = [0.0, 0.0, -1.0]
    arm_old.get_report_tau_or_i.return_value = (0, 0)
    arm_old._last_report_time = time.monotonic() - 1.0
    emit_old = _attach_sync_report_callbacks(arm_old)
    arm_old._is_old_protocol = True
    arm_old.motion_enable.return_value = 0
    arm_old.set_mode.return_value = 0
    arm_old.set_state.side_effect = lambda st=0: setattr(arm_old, "state", 2 if st == 0 else st) or 0
    arm_old.get_state.side_effect = lambda: (0, arm_old.state)
    arm_old.set_gravity_direction.return_value = 0
    arm_old.set_tcp_load.side_effect = lambda mass, cog, **_kw: (
        (_ for _ in ()).throw(TimeoutError("lost"))
        if mass == 0
        else (
            setattr(arm_old, "tcp_load", [mass, list(cog)]),
            setattr(arm_old, "_last_report_time", time.monotonic() + 1.0),
            emit_old(),
            0,
        )[-1]
    )
    s_old = _init_manual_session(arm_old, unlock_dynamics=True)
    with pytest.raises(TimeoutError):
        s_old.configure_for_dynamics(clear_tcp_offset=False)
    errs_old = s_old.restore_controller_config(preserve_stop=False)
    assert any("old report protocol" in e for e in errs_old)
    assert "tcp_load" in s_old._uncertain_config_fields

    # 3) Real SDK PartialFrame with 100 ms cmdnum callback delay: z=0 stays unconfirmed, z=25 confirms.
    def _packet(cmd: int, z_mm: float) -> bytes:
        raw = bytearray(312)
        struct.pack_into(">IBH", raw, 0, len(raw), 2, cmd)
        struct.pack_into("<f", raw, 99, z_mm)
        struct.pack_into("<f", raw, 115, 0.0)
        return bytes(raw)

    for packet_z, expect_ok in ((0.0, False), (25.0, True)):
        with redirect_stdout(io.StringIO()):
            api = XArmAPI(do_not_open=True, report_type="rich", is_radian=True)
            inner = api._arm
            inner.arm_cmd = SimpleNamespace()
            inner._stream_report = SimpleNamespace(connected=True, close=lambda: None)
            inner._is_sync = True
            inner._version_number = [2, 8, 0]
            inner._is_old_protocol = False
            inner._handle_report_data(_packet(1, 25.0))
            in_cb = threading.Event()
            api.register_cmdnum_changed_callback(
                lambda _d, _ev=in_cb: (_ev.set(), time.sleep(0.10))
            )

            class _PartialSdkArm:
                axis = device_type = 6
                connected = True
                error_code = 0
                warn_code = 0
                state = 2
                motor_enable_states = [1] * 6
                motor_brake_states = [1] * 6
                _arm = inner
                _api = api
                _packet_z = packet_z
                _in_cb = in_cb

                def __init__(self):
                    self.requested = False
                    self.start_packet = False
                    self.thread = None

                @property
                def tcp_offset(self):
                    return self._api.tcp_offset

                def get_robot_sn(self):
                    return 0, SYNTHETIC_XARM6_SN

                def get_err_warn_code(self):
                    return 0, [0, 0]

                def motion_enable(self, enable=True):
                    return 0

                def set_mode(self, mode=0):
                    return 0

                def set_tcp_offset(self, vals):
                    if not any(vals):
                        raise TimeoutError("lost ACK")
                    self.requested = True
                    return 0

                def set_state(self, st=0):
                    if self.requested and st == 0:
                        self.start_packet = True
                    self.state = 2 if st == 0 else st
                    return 0

                def get_state(self):
                    if self.start_packet and self.thread is None:
                        self.thread = threading.Thread(
                            target=self._arm._handle_report_data,
                            args=(_packet(2, self._packet_z),),
                        )
                        self.thread.start()
                        assert self._in_cb.wait(1.0)
                    return 0, self.state

            arm_partial = _PartialSdkArm()
            s_partial = _init_manual_session(arm_partial, unlock_dynamics=True)
            with pytest.raises(TimeoutError):
                s_partial.configure_for_dynamics(clear_tcp_offset=True)
            errs_p = s_partial.restore_controller_config(preserve_stop=False)
            assert arm_partial.thread is not None
            arm_partial.thread.join()
        if expect_ok:
            assert errs_p == []
            assert "tcp_offset" not in s_partial._uncertain_config_fields
        else:
            assert any("unconfirmed tcp_offset restore" in e for e in errs_p)
            assert "tcp_offset" in s_partial._uncertain_config_fields


def test_c4_post_ready_change_stops_and_preserves_pending_flags(monkeypatch):
    """C4: Post-ready config drift, read failure, or STOP confirmation failure keeps arm stopped and flags pending."""
    from ufactory_mujoco.dynamics._session_helpers import read_controller_settings

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.safety.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    def _setup_arm(*, drop_sc_at_ready=False, fail_post_read=False, refuse_stop=False):
        arm = _make_sim_session_mock_arm()
        arm.is_simulation_robot = False
        arm.self_collision_params = [True, 0, [0] * 6]
        returned = {"real": False}
        read_sc_calls = {"n": 0}

        def _set_sim(on_off=False):
            arm.is_simulation_robot = bool(on_off)
            if not on_off:
                returned["real"] = True
            return 0

        def _set_state(st=0):
            if refuse_stop and returned["real"] and st == 4 and read_sc_calls["n"] > 0:
                arm.state = 2
                return 0
            arm.state = 2 if st == 0 else st
            if st == 0 and returned["real"] and drop_sc_at_ready:
                arm.self_collision_params = [False, 0, [0] * 6]
            return 0

        arm.set_simulation_robot.side_effect = _set_sim
        arm.set_self_collision_detection.side_effect = lambda _val: 0
        arm.set_state.side_effect = _set_state
        arm.get_state.side_effect = lambda: (0, arm.state)

        s = _init_manual_session(arm, unlock_sim=True)
        before = read_controller_settings(arm)
        s.configure_for_simulation_collision_check(simulation_timeout_s=0.0, self_collision_timeout_s=0.0)
        if fail_post_read:
            real_read = read_controller_settings
            count = {"n": 0}

            def _flaky_read(a):
                count["n"] += 1
                read_sc_calls["n"] = count["n"]
                if count["n"] >= 2:
                    raise OSError("readback dropped")
                return real_read(a)

            return arm, s, before, _flaky_read
        if refuse_stop:
            real_read = read_controller_settings
            count = {"n": 0}

            def _track_read(a):
                count["n"] += 1
                read_sc_calls["n"] = count["n"]
                return real_read(a)

            return arm, s, before, _track_read
        return arm, s, before, None

    # 1) SC turns False during post-cleanup set_state(0) -> requests & confirms STOP(4), keeps active & sc_requested.
    arm1, s1, before1, _ = _setup_arm(drop_sc_at_ready=True)
    errs1 = s1.finish_simulation_collision_check(before1, simulation_timeout_s=0.0, settle_timeout_s=0.0)
    assert any("self_collision_detection" in e for e in errs1)
    assert arm1.state == 4
    assert s1._stopped is True
    assert s1._sim_collision_active is True
    assert s1._sim_collision_sc_requested is True
    assert s1._sim_collision_sim_requested is False

    # 2) Post-ready read_controller_settings raises -> requests & confirms STOP(4), retains pending flags.
    arm2, s2, before2, flaky_read = _setup_arm(fail_post_read=True)
    with monkeypatch.context() as mp:
        mp.setattr("ufactory_mujoco.dynamics.session.read_controller_settings", flaky_read)
        errs2 = s2.finish_simulation_collision_check(before2, simulation_timeout_s=0.0, settle_timeout_s=0.0)
    assert any("after ready restore failed" in e for e in errs2)
    assert arm2.state == 4
    assert s2._stopped is True
    assert s2._sim_collision_active is True
    assert s2._sim_collision_sim_requested is True

    # 3) Post-ready STOP(4) cannot be confirmed -> records STOP failure in problems and retains pending flags.
    arm3, s3, before3, track_read = _setup_arm(drop_sc_at_ready=True, refuse_stop=True)
    with monkeypatch.context() as mp:
        mp.setattr("ufactory_mujoco.dynamics.session.read_controller_settings", track_read)
        errs3 = s3.finish_simulation_collision_check(before3, simulation_timeout_s=0.0, settle_timeout_s=0.0)
    assert any("STOP state (4) not confirmed" in e for e in errs3)
    assert s3._stopped is True
    assert s3._sim_collision_active is True
    assert s3._sim_collision_sc_requested is True


def test_c5_repeated_configure_and_retry_preserve_initial_baseline_snapshot(monkeypatch):
    """C5: Repeated configure_for_dynamics calls and retries keep the pre-session baseline snapshot intact."""
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    arm = make_mock_arm_api()
    arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm.tcp_offset = [0.0, 0.0, 25.0, 0.0, 0.0, 0.0]
    arm.tcp_load = [0.8, [0.0, 0.0, 10.0]]
    arm.gravity_direction = [0.0, 1.0, 0.0]
    arm.report_tau = 1
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.side_effect = lambda st=0: setattr(arm, "state", 2 if st == 0 else st) or 0
    arm.get_state.side_effect = lambda: (0, arm.state)
    arm.get_report_tau_or_i.side_effect = lambda: (0, arm.report_tau)
    arm.set_tcp_offset.side_effect = lambda v: setattr(arm, "tcp_offset", list(v)) or 0
    arm.set_gravity_direction.side_effect = lambda g: setattr(arm, "gravity_direction", list(g)) or 0
    arm.set_tcp_load.side_effect = lambda m, cog: setattr(arm, "tcp_load", [m, list(cog)]) or 0
    arm.set_report_tau_or_i.side_effect = lambda mode: setattr(arm, "report_tau", mode) or 0

    s = _init_manual_session(arm, unlock_dynamics=True)
    s.configure_for_dynamics(clear_tcp_offset=True)
    s.configure_for_dynamics(clear_tcp_offset=True)
    assert s.restore_controller_config(preserve_stop=False) == []
    assert arm.tcp_offset == [0.0, 0.0, 25.0, 0.0, 0.0, 0.0]
    assert arm.tcp_load == [0.8, [0.0, 0.0, 10.0]]
    assert arm.gravity_direction == [0.0, 1.0, 0.0]
    assert arm.report_tau == 1

    # Partial failure followed by retry also keeps original baseline.
    fail_once = {"done": False}
    orig_set_load = arm.set_tcp_load.side_effect

    def _fail_first_load(m, cog):
        if m == 0 and not fail_once["done"]:
            fail_once["done"] = True
            raise RuntimeError("transient load error")
        return orig_set_load(m, cog)

    arm.set_tcp_load.side_effect = _fail_first_load
    with pytest.raises(RuntimeError, match="transient load error"):
        s.configure_for_dynamics(clear_tcp_offset=True)
    arm.set_tcp_load.side_effect = orig_set_load
    s.configure_for_dynamics(clear_tcp_offset=True)
    assert s.restore_controller_config(preserve_stop=False) == []
    assert arm.tcp_offset == [0.0, 0.0, 25.0, 0.0, 0.0, 0.0]
    assert arm.tcp_load == [0.8, [0.0, 0.0, 10.0]]
    assert arm.gravity_direction == [0.0, 1.0, 0.0]
    assert arm.report_tau == 1


def test_p1_1_merge_baseline_refreshes_untouched_fields_on_retry(monkeypatch):
    """P1-1: Retrying configure_for_dynamics keeps touched baselines while refreshing untouched fields."""
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)

    def _make_arm():
        arm = make_mock_arm_api()
        arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
        arm.tcp_offset = [0.0, 0.0, 25.0, 0.0, 0.0, 0.0]
        arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
        arm.gravity_direction = [0.0, 1.0, 0.0]
        arm.report_tau = 1
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0
        arm.set_state.side_effect = lambda st=0: setattr(arm, "state", 2 if st == 0 else st) or 0
        arm.get_state.side_effect = lambda: (0, arm.state)
        arm.get_report_tau_or_i.side_effect = lambda: (0, arm.report_tau)
        arm.set_tcp_offset.side_effect = lambda v: setattr(arm, "tcp_offset", list(v)) or 0
        arm.set_gravity_direction.side_effect = lambda g: setattr(arm, "gravity_direction", list(g)) or 0
        arm.set_tcp_load.side_effect = lambda m, cog: setattr(arm, "tcp_load", [m, list(cog)]) or 0
        arm.set_report_tau_or_i.side_effect = lambda mode: setattr(arm, "report_tau", mode) or 0
        return arm

    # Subcase A: Call 1 writes gravity_direction, then late 0.8 kg load refuses before set_tcp_load.
    arm_a = _make_arm()
    s_a = _init_manual_session(arm_a, unlock_dynamics=True)
    s_a._preflight_checked = True
    s_a._preflight_allow_nonzero_load = False
    orig_grav = arm_a.set_gravity_direction.side_effect

    def _grav_then_late_load(g):
        orig_grav(g)
        arm_a.tcp_load = [0.8, [0.0, 0.0, 15.0]]
        return 0

    arm_a.set_gravity_direction.side_effect = _grav_then_late_load
    with pytest.raises(SafetyGateError, match="non-zero tcp_load"):
        s_a.configure_for_dynamics(clear_tcp_offset=False)
    s_a._preflight_allow_nonzero_load = True
    arm_a.set_gravity_direction.side_effect = orig_grav
    s_a.configure_for_dynamics(clear_tcp_offset=False)
    assert s_a.restore_controller_config(preserve_stop=False) == []
    assert arm_a.tcp_load == [0.8, [0.0, 0.0, 15.0]]
    assert arm_a.gravity_direction == [0.0, 1.0, 0.0]

    # Subcase B: Call 1 runs with clear_tcp_offset=False (25 mm untouched) and fails mid-way;
    # controller offset changes to 50 mm; Call 2 runs with clear_tcp_offset=True.
    arm_b = _make_arm()
    s_b = _init_manual_session(arm_b, unlock_dynamics=True)
    orig_load = arm_b.set_tcp_load.side_effect
    arm_b.set_tcp_load.side_effect = lambda _m, _cog: (_ for _ in ()).throw(RuntimeError("load boom"))
    with pytest.raises(RuntimeError, match="load boom"):
        s_b.configure_for_dynamics(clear_tcp_offset=False)
    arm_b.tcp_offset = [0.0, 0.0, 50.0, 0.0, 0.0, 0.0]
    arm_b.set_tcp_load.side_effect = orig_load
    s_b.configure_for_dynamics(clear_tcp_offset=True)
    assert s_b.restore_controller_config(preserve_stop=False) == []
    assert arm_b.tcp_offset == [0.0, 0.0, 50.0, 0.0, 0.0, 0.0]


def test_p1_2_verify_uncertain_restore_uses_latest_completed_frame(monkeypatch):
    """P1-2: Uncertain restore validates only the newest completed post-write frame."""
    import time

    from ufactory_mujoco.dynamics._session_helpers import ControllerConfigSnapshot

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    def _run_sequence(frames: list[tuple[float, list[float]]]):
        arm = make_mock_arm_api()
        arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
        arm.tcp_offset = [0.0, 0.0, 25.0, 0.0, 0.0, 0.0]
        arm._last_report_time = time.monotonic()
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0
        arm.set_state.side_effect = lambda st=0: setattr(arm, "state", 2 if st == 0 else st) or 0
        arm.get_state.side_effect = lambda: (0, arm.state)
        cbs: list = []
        arm.register_report_callback = lambda cb: (cbs.append(cb), True)[1]
        arm.release_report_callback = lambda cb: (cbs.remove(cb) if cb in cbs else None, True)[1]

        def _set_offset(_v):
            base = time.monotonic()
            for dt_s, val in frames:
                arm._last_report_time = base + dt_s
                arm.tcp_offset = list(val)
                for cb in list(cbs):
                    cb({})
            return 0

        arm.set_tcp_offset.side_effect = _set_offset
        s = _init_manual_session(arm, unlock_dynamics=True)
        s._config_snapshot = ControllerConfigSnapshot(
            (0.0, [0.0, 0.0, 0.0]),
            (0.0, 0.0, 25.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, -1.0),
            0,
            True,
        )
        s._modified_tcp_offset = True
        s._uncertain_config_fields = {"tcp_offset"}
        return s, s.restore_controller_config(preserve_stop=False)

    # First matches 25 mm, newer reverts to 0 mm -> must stay unconfirmed.
    s_bad, errs_bad = _run_sequence(
        [(0.01, [0.0, 0.0, 25.0, 0.0, 0.0, 0.0]), (0.05, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])]
    )
    assert any("unconfirmed tcp_offset restore" in e for e in errs_bad)
    assert "tcp_offset" in s_bad._uncertain_config_fields

    # First is 0 mm, newer updates to 25 mm -> confirms and clears pending field.
    s_ok, errs_ok = _run_sequence(
        [(0.01, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), (0.05, [0.0, 0.0, 25.0, 0.0, 0.0, 0.0])]
    )
    assert errs_ok == []
    assert "tcp_offset" not in s_ok._uncertain_config_fields


def test_p1_3_partial_restore_trims_restored_dyn_fields_and_filters_unrestored(monkeypatch):
    """P1-3: Partial restore drops succeeded dyn fields and filters abort reports to modified fields."""
    from ufactory_mujoco.dynamics._session_helpers import ControllerConfigSnapshot

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)

    # Subcase A: gravity and load restore OK, report_tau_or_i fails -> retry writes only report_tau_or_i.
    arm_a = make_mock_arm_api()
    arm_a.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_a.tcp_offset = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    arm_a.tcp_load = [0.8, [0.0, 0.0, 10.0]]
    arm_a.gravity_direction = [0.0, 1.0, 0.0]
    arm_a.report_tau = 1
    arm_a.motion_enable.return_value = 0
    arm_a.set_mode.return_value = 0
    arm_a.set_state.side_effect = lambda st=0: setattr(arm_a, "state", 2 if st == 0 else st) or 0
    arm_a.get_state.side_effect = lambda: (0, arm_a.state)
    arm_a.get_report_tau_or_i.side_effect = lambda: (0, arm_a.report_tau)
    arm_a.set_gravity_direction.side_effect = lambda g: setattr(arm_a, "gravity_direction", list(g)) or 0
    arm_a.set_tcp_load.side_effect = lambda m, cog: setattr(arm_a, "tcp_load", [m, list(cog)]) or 0
    arm_a.set_report_tau_or_i.side_effect = lambda mode: setattr(arm_a, "report_tau", mode) or 0

    s_a = _init_manual_session(arm_a, unlock_dynamics=True)
    s_a.configure_for_dynamics(clear_tcp_offset=False)
    arm_a.set_gravity_direction.reset_mock()
    arm_a.set_tcp_load.reset_mock()
    arm_a.set_report_tau_or_i.reset_mock()
    arm_a.set_report_tau_or_i.side_effect = lambda _mode: -1
    errs_a = s_a.restore_controller_config(preserve_stop=False)
    assert any("restore set_report_tau_or_i" in e for e in errs_a)
    assert s_a._modified_dyn_fields == {"report_tau_or_i"}
    assert arm_a.set_gravity_direction.call_count == 1
    assert arm_a.set_tcp_load.call_count == 1

    arm_a.set_gravity_direction.reset_mock()
    arm_a.set_tcp_load.reset_mock()
    arm_a.set_report_tau_or_i.side_effect = lambda mode: setattr(arm_a, "report_tau", mode) or 0
    assert s_a.restore_controller_config(preserve_stop=False) == []
    assert arm_a.set_gravity_direction.call_count == 0
    assert arm_a.set_tcp_load.call_count == 0
    assert arm_a.report_tau == 1

    # Subcase B: Only gravity_direction modified and ensure_ready fails -> no false unrestored reports.
    arm_b = make_mock_arm_api()
    arm_b.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_b.get_state.side_effect = lambda: (0, arm_b.state)
    arm_b.set_gravity_direction.return_value = 0
    s_b = _init_manual_session(arm_b, unlock_dynamics=True)
    s_b._config_snapshot = ControllerConfigSnapshot(
        (0.8, [0.0, 0.0, 10.0]),
        (0.0, 0.0, 25.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        1,
        True,
    )
    s_b._modified_dyn_fields = {"gravity_direction"}
    s_b._modified_dynamics = True
    s_b.ensure_ready = lambda *_a, **_kw: (_ for _ in ()).throw(SafetyGateError("ready fail"))
    errs_b = s_b.restore_controller_config(preserve_stop=False)
    assert any("ensure_ready after set_gravity_direction failed" in e for e in errs_b)
    assert not any("unrestored tcp_load" in e for e in errs_b)
    assert not any("unrestored report_tau_or_i" in e for e in errs_b)


def test_p1_4_finish_sim_collision_ready_failure_confirms_stop(monkeypatch):
    """P1-4: Post-sim ready restore failure stops the arm even when settings read back unchanged."""
    from ufactory_mujoco.dynamics._session_helpers import read_controller_settings

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.safety.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    arm = _make_sim_session_mock_arm()
    arm.is_simulation_robot = False
    arm.self_collision_params = [True, 0, [0] * 6]
    arm.set_simulation_robot.side_effect = lambda on_off=False: setattr(arm, "is_simulation_robot", bool(on_off)) or 0
    arm.set_self_collision_detection.side_effect = lambda _val: 0
    arm.set_state.side_effect = lambda st=0: setattr(arm, "state", 2 if st == 0 else st) or 0
    arm.get_state.side_effect = lambda: (0, arm.state)

    s = _init_manual_session(arm, unlock_sim=True)
    before = read_controller_settings(arm)
    s.configure_for_simulation_collision_check(simulation_timeout_s=0.0, self_collision_timeout_s=0.0)

    def _fail_ready(*_a, **_kw):
        arm.state = 5
        raise SafetyGateError("simulated ready fail")

    s._ensure_ready = _fail_ready
    errs = s.finish_simulation_collision_check(before, simulation_timeout_s=0.0, settle_timeout_s=0.0)
    assert any("post-sim ready restore failed" in e for e in errs)
    assert s._stopped is True
    assert arm.state == 4
