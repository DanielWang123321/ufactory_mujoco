"""Dynamics CLI safety gates, hold-current-only, Ctrl-C cleanup, and calibration flag tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _helpers import (
    SYNTHETIC_XARM6_SN,
    make_mock_arm_api,
    make_mock_real_session,
    write_synthetic_calibration_yaml,
)
from _helpers import (
    init_manual_real_session as _init_manual_session,
)
from _helpers import (
    load_jsonl_records as _load_jsonl,
)
from _helpers import (
    make_sim_session_mock_arm as _make_sim_session_mock_arm,
)
from _helpers import (
    wire_fake_sdk_session as _wire_fake_sdk_session,
)

from ufactory_mujoco.dynamics import (
    DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S,
    ValidationStatus,
)
from ufactory_mujoco.dynamics import cli as dyn_cli
from ufactory_mujoco.dynamics.session import RobotMotionError
from ufactory_mujoco.safety import (
    SafetyGateError,
    authorize_controller_sim,
    authorize_dynamics_hardware_check,
)

ROOT = Path(__file__).resolve().parent.parent
ALL_ROBOTS = ("xarm5", "xarm6", "xarm7", "lite6", "uf850")


def test_cli_hardware_check_aborts_before_motion_when_tcp_offset_fails_z_precheck(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
    fake_session.arm.get_forward_kinematics.return_value = (0, [207.0, 0.0, -60.0, 3.14, 0.0, 0.0])
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *args, **kwargs: fake_session)

    rc = dyn_cli.cli_hardware_check(
        [
            "--robot",
            "xarm6",
            "--ip",
            "192.168.1.60",
            "--confirm-real",
            "--nominal-model",
            "--poses",
            "0,9",
            "--report",
            str(tmp_path / "abort.csv"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "Controller has non-zero tcp_offset and failed EE z > 0 precheck" in out
    fake_session.configure_for_dynamics.assert_not_called()
    fake_session.sample_at_hold.assert_not_called()
    fake_session.return_home.assert_not_called()
    fake_session.disconnect.assert_called_once()



def test_cli_and_session_enforce_40deg_speed_ceiling():
    with pytest.raises(SystemExit) as exc_hw:
        dyn_cli.cli_hardware_check(["--robot", "xarm7", "--dry-run", "--speed", "0.70"])
    assert exc_hw.value.code == 2

    with pytest.raises(SystemExit) as exc_simcol:
        dyn_cli.cli_sim_collision_check(["--robot", "xarm7", "--ip", "192.0.2.1", "--speed", "0.70"])
    assert exc_simcol.value.code == 2

    arm = make_mock_arm_api()
    session = _init_manual_session(arm)
    with pytest.raises(ValueError, match="40.0 deg/s"):
        session.move_to(np.zeros(6), speed_rad_s=0.70)
    arm.set_servo_angle.assert_not_called()



def test_hold_current_only_is_strictly_read_only_and_rejects_conflicting_flags(monkeypatch):
    with pytest.raises(SystemExit) as exc_dry:
        dyn_cli.cli_hardware_check(["--robot", "xarm6", "--dry-run", "--hold-current-only"])
    assert exc_dry.value.code == 2

    with pytest.raises(SystemExit) as exc_clear:
        dyn_cli.cli_hardware_check(
            ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--clear-tcp-offset"]
        )
    assert exc_clear.value.code == 2

    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.82, [0.0, 0.0, 48.0]]
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.get_joints_torque.return_value = np.zeros(6)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *args, **kwargs: fake_session)

    rc = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--nominal-model", "--poses", "0"]
    )
    assert rc == 0
    fake_session.configure_for_dynamics.assert_not_called()
    fake_session.disconnect.assert_called_once()



def test_cli_hardware_check_blocks_nonzero_tcp_load_and_session_restores_config(monkeypatch, tmp_path):
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.calibration.time.sleep", lambda *_a: None)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.82, [0.0, 0.0, 48.0]]
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *args, **kwargs: fake_session)

    rc = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
            "--nominal-model", "--poses", "0", "--report", str(tmp_path / "load_block.csv"),
        ]
    )
    assert rc == 1
    fake_session.configure_for_dynamics.assert_not_called()
    fake_session.sample_at_hold.assert_not_called()

    # Verify RealRobotSession.restore_controller_config restores captured load/offset/gravity/tau
    arm = make_mock_arm_api()
    arm.tcp_load = [0.82, [0.0, 0.0, 48.0]]
    arm.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
    arm.gravity_direction = [0.0, 0.0, -1.0]
    arm.self_collision_params = [False, 0, [0] * 6]
    arm.get_report_tau_or_i.return_value = (0, 1)
    arm.get_joints_torque.return_value = (0, [0.0] * 7)
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.return_value = 0
    arm.set_tcp_offset.return_value = 0
    arm.set_gravity_direction.return_value = 0
    arm.set_tcp_load.return_value = 0
    arm.set_report_tau_or_i.return_value = 0
    arm.set_simulation_robot.return_value = 0
    arm.set_self_collision_detection.return_value = 0

    session = _init_manual_session(arm, unlock_dynamics=True)
    session.configure_for_dynamics(clear_tcp_offset=True)
    arm.set_tcp_load.reset_mock()
    arm.set_tcp_offset.reset_mock()
    arm.set_report_tau_or_i.reset_mock()

    # Idle/stop state=5 without active fault must NOT skip restore
    arm.state = 5
    errors = session.restore_controller_config()
    assert errors == []
    arm.set_tcp_load.assert_called_once_with(0.82, [0.0, 0.0, 48.0])
    arm.set_tcp_offset.assert_called_once_with([0.0, 0.0, 172.0, 0.0, 0.0, 0.0])
    arm.set_report_tau_or_i.assert_called_once_with(1)

    # Zero-config-write simulation collision setup never writes tool/dynamics settings
    from ufactory_mujoco.dynamics.session import read_controller_settings

    arm.set_tcp_load.reset_mock()
    arm.set_tcp_offset.reset_mock()
    arm.set_gravity_direction.reset_mock()
    arm.set_report_tau_or_i.reset_mock()
    arm.set_self_collision_detection.reset_mock()
    sim_approval, _ = authorize_controller_sim(
        arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    session.unlock_controller_sim(sim_approval)
    settings_before = read_controller_settings(arm)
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
    arm.set_tcp_load.assert_not_called()
    arm.set_tcp_offset.assert_not_called()
    arm.set_gravity_direction.assert_not_called()
    arm.set_report_tau_or_i.assert_not_called()
    arm.self_collision_params = [True, 0, [0] * 6]
    cleanup_problems = session.finish_simulation_collision_check(settings_before, settle_timeout_s=0.0)
    assert cleanup_problems == []
    assert arm.is_simulation_robot is False
    assert ("set_self_collision_detection", (False,), {}) in [
        (c[0], c[1], c[2]) for c in arm.mock_calls
    ]



def test_cli_hardware_check_authorizes_before_controller_writes(monkeypatch, tmp_path):
    calib_path = write_synthetic_calibration_yaml(tmp_path, "xarm6", serial_number=SYNTHETIC_XARM6_SN)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: SYNTHETIC_XARM6_SN)

    # Prepare both autospec sessions before monkeypatching RealRobotSession
    bad_session = make_mock_real_session()
    bad_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    bad_session.arm.tcp_offset = [0.0] * 6
    bad_session.arm.get_robot_sn.return_value = (0, "XI130505OTHER1")
    bad_session.restore_controller_config.return_value = []

    fault_session = make_mock_real_session()
    fault_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    fault_session.arm.tcp_offset = [0.0] * 6
    fault_session.arm.get_err_warn_code.return_value = (0, [19, 0])
    fault_session.restore_controller_config.return_value = []

    # Mismatched hardware SN fails before unlock_motion or configure_for_dynamics is ever called
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **k: bad_session)
    with pytest.raises(SafetyGateError, match="serial_number"):
        dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
                "--kinematics-yaml", str(calib_path), "--poses", "0",
                "--report", str(tmp_path / "sn_bad.csv"),
            ]
        )
    bad_session.unlock_motion.assert_not_called()
    bad_session.configure_for_dynamics.assert_not_called()
    bad_session.disconnect.assert_called_once()

    # Controller fault refuses before unlock_motion or configure_for_dynamics
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **k: fault_session)
    with pytest.raises(SafetyGateError, match="error_code=19"):
        dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
                "--nominal-model", "--poses", "0",
                "--report", str(tmp_path / "err_bad.csv"),
            ]
        )
    fault_session.unlock_motion.assert_not_called()
    fault_session.configure_for_dynamics.assert_not_called()
    fault_session.disconnect.assert_called_once()



def test_cli_hardware_check_ctrl_c_stops_without_return_home_and_writes_partial(monkeypatch, tmp_path):
    from ufactory_mujoco.dynamics.session import RealRobotSample

    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    fake_session.arm.tcp_offset = [0.0] * 6
    fake_session.arm.get_robot_sn.return_value = (0, "XI130505L56A01")
    fake_session.arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.restore_controller_config.return_value = []

    call_order: list[str] = []
    fake_session.unlock_motion.side_effect = lambda _app: call_order.append("unlock")
    fake_session.configure_for_dynamics.side_effect = lambda **_kw: call_order.append("configure")

    calls = {"n": 0}

    def sample_at_hold(*args, **kwargs):
        del args, kwargs
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return RealRobotSample(q=np.zeros(6), qvel=np.zeros(6), tau=np.zeros(6), settled=True, n_samples=5)

    fake_session.sample_at_hold.side_effect = sample_at_hold
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *args, **kwargs: fake_session)

    csv_path = tmp_path / "partial.csv"
    jsonl_path = tmp_path / "partial.jsonl"
    rc = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--nominal-model",
            "--poses", "0,1", "--report", str(csv_path), "--jsonl-report", str(jsonl_path),
        ]
    )
    assert rc == 130
    assert call_order == ["unlock", "configure"]
    fake_session.stop.assert_called()
    fake_session.return_home.assert_not_called()
    assert csv_path.is_file() and jsonl_path.is_file()



def test_sim_collision_check_decouples_confirm_real_checks_stillness_and_faults(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc_gate:
        dyn_cli.cli_sim_collision_check(["--robot", "xarm6", "--ip", "192.0.2.1"])
    assert exc_gate.value.code == 2

    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_legacy:
        dyn_cli.cli_sim_collision_check(["--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real"])
    assert exc_legacy.value.code == 2
    assert "--confirm-controller-sim" in capsys.readouterr().err

    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_clear:
        dyn_cli.cli_sim_collision_check(
            ["--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim", "--clear-tcp-offset"]
        )
    assert exc_clear.value.code == 2
    assert "never modifies tool or dynamics config" in capsys.readouterr().err

    # Prepare mock sessions before monkeypatching RealRobotSession
    moving_session = make_mock_real_session()
    moving_session.arm.get_state.return_value = (0, 1)
    moving_session.restore_controller_config.return_value = []

    ok_session = make_mock_real_session()
    ok_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    ok_session.finish_simulation_collision_check.return_value = []
    order: list[str] = []
    ok_session.unlock_controller_sim.side_effect = lambda _app: order.append("unlock_sim")
    ok_session.configure_for_simulation_collision_check.side_effect = lambda **_kw: order.append("configure_sim")

    drift_session = make_mock_real_session()
    drift_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    drift_session.finish_simulation_collision_check.return_value = [
        "tcp_offset: [0,0,0,0,0,0] -> [0,0,1,0,0,0]"
    ]

    # Moving arm refused before configuring controller simulation mode
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **k: moving_session)
    with pytest.raises(SafetyGateError, match="in motion"):
        dyn_cli.cli_sim_collision_check(
            ["--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim", "--poses", "0"]
        )
    moving_session.configure_for_simulation_collision_check.assert_not_called()
    moving_session.disconnect.assert_called_once()

    # Happy path runs unlock_controller_sim -> zero-write configure -> finish_simulation_collision_check
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **k: ok_session)
    monkeypatch.setattr("ufactory_mujoco.safety.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)
    rc_ok = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "sim_col.csv"),
        ]
    )
    assert rc_ok == 0
    assert order == ["unlock_sim", "configure_sim"]
    ok_session.finish_simulation_collision_check.assert_called_once()
    ok_session.disconnect.assert_called_once()

    # Exit readback drift fails closed with exit code 1
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **k: drift_session)
    rc_drift = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "sim_col_drift.csv"),
        ]
    )
    assert rc_drift == 1

    arm = make_mock_arm_api()
    arm.error_code = 0
    session = _init_manual_session(arm)

    def move_to(q, *, speed_rad_s, wait, move_strategy):
        del speed_rad_s, wait, move_strategy
        val = float(np.asarray(q)[0])
        if val == 0.2:
            arm.error_code = 22
            arm.get_err_warn_code.return_value = (0, [22, 0])
            raise RobotMotionError(
                "collision", code=22, waypoint_index=1, waypoint_count=1, target_q=q, waypoint_q=q
            )
        if arm.error_code != 0:
            raise RuntimeError("controller is not healthy (error_code=22)")
        return 0

    session.move_to = move_to
    poses = [
        ("0", np.zeros(6)),
        ("bad", np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])),
        ("after_fault", np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0])),
    ]
    results = dyn_cli.run_sim_collision_chain(
        session, poses, speed_rad_s=DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S, move_strategy="direct"
    )
    assert [r.passed for r in results] == [True, False, False]
    assert results[2].error_code == 22



def test_cli_hardware_check_blocks_enabled_ft_sensor_and_hold_only_reads_ft(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    fake_session.arm.tcp_offset = [0.0] * 6
    fake_session.arm.ft_sensor_is_enable = True
    fake_session.arm.get_err_warn_code.return_value = (0, (0, 0))
    fake_session.arm.get_ft_sensor_config.return_value = (
        0,
        [0, 1, 1, 1, 200, 0.17, 0.0, [0.0, 0.0, 0.0042], [0.0] * 6],
    )
    fake_session.arm.get_ft_sensor_data.side_effect = (
        lambda is_raw=False: (
            0,
            [1.0, 2.0, 3.0, 0.1, 0.2, 0.3] if is_raw else [0.01, -0.02, 0.03, 0.0, 0.0, 0.0],
        )
    )
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.get_joints_torque.return_value = np.zeros(6)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *args, **kwargs: fake_session)

    # Hold-current-only succeeds strictly read-only and prints F/T telemetry
    rc_hold = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--nominal-model", "--poses", "0"]
    )
    assert rc_hold == 0
    out_hold = capsys.readouterr().out
    assert "enabled F/T sensor" in out_hold
    assert "ft_raw (F/T)" in out_hold and "ft_ext (F/T)" in out_hold
    fake_session.configure_for_dynamics.assert_not_called()

    # Non-hold bare-arm check refuses motion with --gripper ft_sensor hint
    rc_block = dyn_cli.cli_hardware_check(
        [
            "--robot",
            "xarm6",
            "--ip",
            "192.0.2.1",
            "--confirm-real",
            "--nominal-model",
            "--poses",
            "0",
            "--report",
            str(tmp_path / "ft_block.csv"),
        ]
    )
    assert rc_block == 1
    out_block = capsys.readouterr().out
    assert "--gripper ft_sensor" in out_block
    fake_session.sample_at_hold.assert_not_called()
    fake_session.arm.get_ft_sensor_error.assert_not_called()



def test_cli_hardware_check_fails_when_return_home_fails(monkeypatch, tmp_path, capsys):
    from ufactory_mujoco.dynamics.session import RealRobotSample

    monkeypatch.setattr("ufactory_mujoco.calibration.time.sleep", lambda *_a: None)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    fake_session.arm.tcp_offset = [0.0] * 6
    fake_session.arm.get_robot_sn.return_value = (0, "XI130505L56A01")
    fake_session.arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.restore_controller_config.return_value = []
    fake_session.sample_at_hold.return_value = RealRobotSample(
        q=np.zeros(6), qvel=np.zeros(6), tau=np.zeros(6), settled=True, n_samples=5
    )
    fake_session.return_home.side_effect = RuntimeError("home return refused")
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **k: fake_session)

    capsys.readouterr()
    rc = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--nominal-model",
            "--poses", "0", "--report", str(tmp_path / "rh_fail.csv"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "RETURN_HOME: FAIL" in out



def test_ctrl_c_preserves_stop_and_reports_unrestored_config(monkeypatch, tmp_path, capsys):
    arm = make_mock_arm_api()
    arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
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

    def set_state_fn(state=0):
        arm.state = 2 if int(state) == 0 else int(state)
        return 0

    arm.set_state.side_effect = set_state_fn
    arm.get_state.side_effect = lambda: (0, arm.state)

    def interrupt_on_move(*_a, **_kw):
        raise KeyboardInterrupt

    arm.set_servo_angle.side_effect = interrupt_on_move
    _wire_fake_sdk_session(monkeypatch, arm)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")

    capsys.readouterr()
    rc = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
            "--nominal-model", "--clear-tcp-offset", "--poses", "0",
            "--report", str(tmp_path / "ctrl_c_real_session.csv"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 130
    assert arm.state == 4
    set_state_calls = [c.args[0] for c in arm.set_state.call_args_list]
    stop_idx = len(set_state_calls) - 1 - set_state_calls[::-1].index(4)
    assert set_state_calls[stop_idx:] == [4]
    # No re-enable or config restore or return_home after STOP
    post_stop_names = [c[0] for c in arm.mock_calls[
        max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,)) + 1 :
    ]]
    assert not any(
        n in post_stop_names
        for n in ("set_state", "motion_enable", "set_mode", "set_servo_angle",
                  "set_tcp_offset", "set_gravity_direction", "set_tcp_load", "set_report_tau_or_i")
    )
    assert "tcp_offset" in out
    assert "gravity_direction" in out
    assert "tcp_load" in out
    assert "report_tau_or_i" in out



def test_cli_hardware_check_aborts_immediately_when_first_pose_fails_pd_gate(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    fake_session.arm.tcp_offset = [0.0] * 6
    fake_session.arm.get_robot_sn.return_value = (0, "XI130505L56A01")
    fake_session.arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.restore_controller_config.return_value = []
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **k: fake_session)
    orig_run_sim = dyn_cli._run_sim_samples

    for settled_val, expected_status in ((False, "NOT_SETTLED"), (True, "SATURATED")):
        fake_session.sample_at_hold.reset_mock()
        fake_session.return_home.reset_mock()
        calls = {"n": 0}

        def fake_pd_gate(sim_sample, target_q, _calls=calls, _sv=settled_val, **_kw):
            del sim_sample, target_q
            _calls["n"] += 1
            if _calls["n"] == 1:
                from ufactory_mujoco.dynamics.analysis import PdHoldGateDecision

                return PdHoldGateDecision(block_hardware=True, reason="not_settled" if not _sv else "saturated")
            from ufactory_mujoco.dynamics.analysis import PdHoldGateDecision

            return PdHoldGateDecision(block_hardware=False, reason="ok")

        from dataclasses import replace

        def tweaked_sim(ctx, safe_poses, reference, runtime, _sv=settled_val):
            data = orig_run_sim(ctx, safe_poses, reference, runtime)
            first_name = safe_poses[0].name
            data[first_name] = replace(data[first_name], settled=_sv, saturated=True)
            return data

        monkeypatch.setattr(dyn_cli, "_run_sim_samples", tweaked_sim)
        monkeypatch.setattr(dyn_cli, "evaluate_pd_hold_gate", fake_pd_gate)

        jsonl_path = tmp_path / f"pd_abort_{expected_status}.jsonl"
        capsys.readouterr()
        rc = dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--nominal-model",
                "--poses", "0,1", "--report", str(tmp_path / f"pd_abort_{expected_status}.csv"),
                "--jsonl-report", str(jsonl_path),
            ]
        )
        out = capsys.readouterr().out
        assert rc == 1
        assert calls["n"] == 1  # aborted immediately after pose 1
        fake_session.sample_at_hold.assert_not_called()
        fake_session.return_home.assert_not_called()
        assert "Overall: FAIL" in out
        assert "Overall: PASS" not in out
        assert expected_status in out
        records = _load_jsonl(jsonl_path)
        samples = [r for r in records if not isinstance(r, tuple)]
        assert len(samples) == 1
        assert samples[0]["status"] == expected_status
        assert any("MuJoCo PD hold check failed" in n for n in samples[0]["notes"])

    # Pose 1 passes, Pose 2 fails PD gate -> still returns exit code 1 and Overall: FAIL
    from ufactory_mujoco.dynamics.analysis import PdHoldGateDecision
    from ufactory_mujoco.dynamics.session import RealRobotSample

    fake_session.sample_at_hold.reset_mock()
    fake_session.return_home.reset_mock()
    fake_session.sample_at_hold.return_value = RealRobotSample(
        q=np.zeros(6), qvel=np.zeros(6), tau=np.zeros(6), settled=True, n_samples=5
    )
    gate_seq = {"n": 0}

    def second_blocked(sim_sample, target_q, **_kw):
        del sim_sample, target_q
        gate_seq["n"] += 1
        if gate_seq["n"] == 1:
            return PdHoldGateDecision(block_hardware=False, reason="ok")
        return PdHoldGateDecision(block_hardware=True, reason="saturated")

    monkeypatch.setattr(dyn_cli, "_run_sim_samples", orig_run_sim)
    monkeypatch.setattr(dyn_cli, "evaluate_pd_hold_gate", second_blocked)
    capsys.readouterr()
    rc2 = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--nominal-model",
            "--poses", "0,1", "--report", str(tmp_path / "pd_second_blocked.csv"),
        ]
    )
    out2 = capsys.readouterr().out
    assert rc2 == 1
    assert "Overall: FAIL" in out2
    assert "Overall: PASS" not in out2



def test_cli_sim_collision_check_preserves_cleanup_errors_and_ctrl_c(monkeypatch, tmp_path, capsys):
    clock = {"t": 0.0}

    def fake_monotonic() -> float:
        return clock["t"]

    def fake_sleep(dt: float) -> None:
        clock["t"] += max(float(dt), 0.1)

    # Case A & B arm mocks must be created before patching sys.modules["xarm.wrapper"]
    arm = make_mock_arm_api()
    arm2 = make_mock_arm_api()

    # Case A: virtual homing fails with code 11 AND leaving sim fails with code 12 -> both visible + disconnect
    arm.get_report_tau_or_i.return_value = (0, 0)
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_self_collision_detection.side_effect = (
        lambda val: setattr(arm, "self_collision_params", [bool(val), 0, [0] * 6]) or 0
    )
    arm.set_state.side_effect = lambda s=0: setattr(arm, "state", 2 if int(s) == 0 else int(s)) or 0
    arm.get_state.side_effect = lambda: (0, arm.state)
    arm.get_joint_states.return_value = (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
    arm.set_simulation_robot.side_effect = (
        lambda on_off=False: (setattr(arm, "is_simulation_robot", True) or 0) if on_off else 12
    )
    arm.set_servo_angle.return_value = 11
    _wire_fake_sdk_session(monkeypatch, arm)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", fake_sleep)

    capsys.readouterr()
    with pytest.raises(RobotMotionError) as exc_info:
        dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / "err_preserve.csv"),
            ]
        )
    out = capsys.readouterr().out
    assert exc_info.value.code == 11
    assert "11" in str(exc_info.value) and "12" in str(exc_info.value)
    assert "[CLEANUP ERROR]" in out
    assert "12" in out
    assert "simulation_robot" in out
    arm.disconnect.assert_called_once()

    # Case B: Ctrl-C path stops controller without re-enabling, prints cleanup errors, disconnects, returns 130
    arm2.get_report_tau_or_i.return_value = (0, 0)
    arm2.motion_enable.return_value = 0
    arm2.set_mode.return_value = 0
    arm2.set_self_collision_detection.side_effect = (
        lambda val: setattr(arm2, "self_collision_params", [bool(val), 0, [0] * 6]) or 0
    )
    arm2.set_state.side_effect = lambda s=0: setattr(arm2, "state", 2 if int(s) == 0 else int(s)) or 0
    arm2.get_state.side_effect = lambda: (0, arm2.state)
    arm2.get_joint_states.return_value = (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
    arm2.set_simulation_robot.side_effect = (
        lambda on_off=False: (setattr(arm2, "is_simulation_robot", True) or 0) if on_off else 12
    )
    arm2.set_servo_angle.side_effect = KeyboardInterrupt
    _wire_fake_sdk_session(monkeypatch, arm2)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", fake_sleep)

    capsys.readouterr()
    rc = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "ctrl_c_simcol.csv"),
        ]
    )
    out2 = capsys.readouterr().out
    assert rc == 130
    assert "[ABORT]" in out2
    assert "[CLEANUP ERROR]" in out2
    assert "12" in out2
    assert "simulation_robot" in out2
    arm2.disconnect.assert_called_once()



def test_r02_cli_hardware_check_ctrl_c_during_return_home_preserves_stop(monkeypatch, tmp_path, capsys):
    arm = make_mock_arm_api()
    arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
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
    arm.set_state.side_effect = lambda s=0: setattr(arm, "state", 2 if int(s) == 0 else int(s)) or 0
    arm.get_state.side_effect = lambda: (0, arm.state)

    servo_calls = {"n": 0}

    def servo_move(*_a, **_kw):
        servo_calls["n"] += 1
        if servo_calls["n"] == 2:
            raise KeyboardInterrupt
        return 0

    arm.set_servo_angle.side_effect = servo_move
    _wire_fake_sdk_session(monkeypatch, arm)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")

    capsys.readouterr()
    rc = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
            "--nominal-model", "--clear-tcp-offset", "--sample-duration", "0.05",
            "--poses", "0", "--report", str(tmp_path / "r02_return_home_ctrl_c.csv"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 130
    assert "[ABORT]" in out
    assert arm.state == 4
    assert arm.set_servo_angle.call_count == 2
    stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
    post_stop_names = [c[0] for c in arm.mock_calls[stop_idx + 1 :]]
    assert not any(
        n in post_stop_names
        for n in (
            "set_state",
            "motion_enable",
            "set_mode",
            "set_servo_angle",
            "set_tcp_offset",
            "set_gravity_direction",
            "set_tcp_load",
            "set_report_tau_or_i",
        )
    )
    assert "tcp_offset" in out
    assert "gravity_direction" in out
    assert "tcp_load" in out
    assert "report_tau_or_i" in out
    arm.disconnect.assert_called_once()



def test_r05_cli_sim_collision_check_restores_self_collision_after_sim_exit(monkeypatch, tmp_path, capsys):
    clock = {"t": 0.0}

    def fake_monotonic() -> float:
        return clock["t"]

    def fake_sleep(dt: float) -> None:
        clock["t"] += max(float(dt), 0.6)

    arm_true = _make_sim_session_mock_arm()
    arm_false = _make_sim_session_mock_arm()
    arm_fail = _make_sim_session_mock_arm()

    for init_sc, arm in ((True, arm_true), (False, arm_false)):
        arm.self_collision_params = [init_sc, 0, [0] * 6]

        def sim_switch(on_off=False, _a=arm):
            _a.is_simulation_robot = bool(on_off)
            if not on_off:
                _a.self_collision_params = [False, 0, [0] * 6]
            return 0

        arm.set_simulation_robot.side_effect = sim_switch
        _wire_fake_sdk_session(monkeypatch, arm)
        rc = dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / f"r05_{init_sc}.csv"),
            ]
        )
        assert rc == 0
        assert arm.is_simulation_robot is False
        assert arm.self_collision_params[0] is init_sc
        arm.disconnect.assert_called_once()
    assert arm_true.set_self_collision_detection.call_args_list[-1].args == (True,)

    # Restore attempted on exit when init_sc=True -> if firmware refuses to re-enable, fails closed with rc=1
    arm_fail.self_collision_params = [True, 0, [0] * 6]

    def sim_switch_fail(on_off=False, _a=arm_fail):
        _a.is_simulation_robot = bool(on_off)
        if not on_off:
            _a.self_collision_params = [False, 0, [0] * 6]
        return 0

    arm_fail.set_simulation_robot.side_effect = sim_switch_fail
    arm_fail.set_self_collision_detection.side_effect = None
    arm_fail.set_self_collision_detection.return_value = 0
    _wire_fake_sdk_session(monkeypatch, arm_fail)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", fake_sleep)
    capsys.readouterr()
    rc_fail = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "r05_restore_fail.csv"),
        ]
    )
    out_fail = capsys.readouterr().out
    assert rc_fail == 1
    assert arm_fail.set_self_collision_detection.call_args_list[-1].args == (True,)
    assert "self_collision_detection" in out_fail
    arm_fail.disconnect.assert_called_once()



def test_r08_ctrl_c_disconnects_and_reports_snapshot_when_status_reads_raise(monkeypatch, tmp_path, capsys):
    arm_ew = make_mock_arm_api()
    arm_state = make_mock_arm_api()
    bad_ew_arm = make_mock_arm_api()
    bad_state_arm = make_mock_arm_api()

    for label, arm, break_target in (("ew", arm_ew, "get_err_warn_code"), ("state", arm_state, "get_state")):
        arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
        arm.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
        arm.gravity_direction = [0.0, 0.0, -1.0]
        arm.self_collision_params = [False, 0, [0] * 6]
        arm.get_report_tau_or_i.return_value = (0, 1)
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0
        arm.set_tcp_offset.return_value = 0
        arm.set_gravity_direction.return_value = 0
        arm.set_tcp_load.return_value = 0
        arm.set_report_tau_or_i.return_value = 0
        arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
        arm.get_joint_states.return_value = (0, [[0.0] * 7, [0.0] * 7, [0.0] * 7])
        arm.set_state.side_effect = lambda s=0, _a=arm: setattr(_a, "state", 2 if int(s) == 0 else int(s)) or 0
        broken = {"on": False}

        def read_ew(_b=broken):
            if _b["on"]:
                raise OSError("socket closed")
            return (0, [0, 0])

        def read_st(_a=arm, _b=broken):
            if _b["on"]:
                raise OSError("socket closed")
            return (0, _a.state)

        if break_target == "get_err_warn_code":
            arm.get_err_warn_code.side_effect = read_ew
            arm.get_state.side_effect = lambda _a=arm: (0, _a.state)
        else:
            arm.get_state.side_effect = read_st

        def interrupt_move(*_a, _b=broken, **_kw):
            _b["on"] = True
            raise KeyboardInterrupt

        arm.set_servo_angle.side_effect = interrupt_move
        _wire_fake_sdk_session(monkeypatch, arm)
        monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")

        capsys.readouterr()
        rc = dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
                "--nominal-model", "--clear-tcp-offset", "--poses", "0",
                "--report", str(tmp_path / f"r08_{label}.csv"),
            ]
        )
        out = capsys.readouterr().out
        assert rc == 130
        assert "[ABORT]" in out
        assert "tcp_offset" in out
        assert "gravity_direction" in out
        assert "tcp_load" in out
        assert "report_tau_or_i" in out
        arm.disconnect.assert_called_once()
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        post_stop_names = [c[0] for c in arm.mock_calls[stop_idx + 1 :]]
        assert not any(
            n in post_stop_names
            for n in (
                "set_state",
                "motion_enable",
                "set_mode",
                "set_tcp_offset",
                "set_gravity_direction",
                "set_tcp_load",
                "set_report_tau_or_i",
            )
        )

    # Also verify non-preserve_stop restore fails closed when status getters raise OSError
    from ufactory_mujoco.dynamics.session import ControllerConfigSnapshot

    for bad_arm, break_getter in ((bad_ew_arm, "get_err_warn_code"), (bad_state_arm, "get_state")):
        setattr(bad_arm, break_getter, lambda: (_ for _ in ()).throw(OSError("comm drop")))
        s = _init_manual_session(bad_arm)
        s._config_snapshot = ControllerConfigSnapshot(
            tcp_load=(0.8, [0.0, 0.0, 40.0]),
            tcp_offset=[0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
            gravity_direction=[0.0, 0.0, -1.0],
            report_tau_or_i=1,
        )
        s._modified_dynamics = True
        s._modified_tcp_offset = True
        errs = s.restore_controller_config(preserve_stop=False)
        assert errs
        assert any("unrestored" in e for e in errs)
        bad_arm.set_tcp_offset.assert_not_called()
        bad_arm.set_gravity_direction.assert_not_called()
        bad_arm.set_tcp_load.assert_not_called()
        bad_arm.set_report_tau_or_i.assert_not_called()



def test_p0_sim_collision_c22_mid_chain_writes_csv_and_preserves_stop(monkeypatch, tmp_path, capsys):
    import csv

    arm = _make_sim_session_mock_arm()
    arm.self_collision_params = [False, 0, [0] * 6]
    moves = {"n": 0}

    def on_move(*_a, **_kw):
        moves["n"] += 1
        # Move 1 = home, Move 2 = pose 0 (PASS), Move 3 = pose 1 (C22 self-collision)
        if moves["n"] == 3:
            arm.error_code = 22
            arm.state = 4
        return 0

    arm.set_servo_angle.side_effect = on_move
    _wire_fake_sdk_session(monkeypatch, arm)

    csv_path = tmp_path / "c22_mid_chain.csv"
    capsys.readouterr()
    rc = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0,1,2", "--report", str(csv_path),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "SUMMARY: 1/3 poses passed, 2 failed" in out
    assert "[CLEANUP ERROR]" not in out
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    assert rows[0]["passed"] == "True"
    assert rows[1]["passed"] == "False" and rows[1]["error_code"] == "22"
    assert rows[2]["passed"] == "False" and rows[2]["error_code"] == "22"
    assert "skipped after self-collision" in rows[2]["message"]
    assert arm.is_simulation_robot is False
    assert arm.state == 4
    assert arm.set_servo_angle.call_count == 3
    stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
    assert [c for c in arm.mock_calls[stop_idx + 1 :] if c[0] in ("motion_enable", "set_state")] == []
    arm.disconnect.assert_called_once()



def test_p0_hardware_pre_motion_error_restores_config_and_snapshot_checks(monkeypatch, tmp_path):
    from ufactory_mujoco.dynamics.session import (
        ControllerConfigSnapshot,
        _capture_controller_snapshot,
    )
    from ufactory_mujoco.safety import read_err_warn_code

    # 1) read_err_warn_code fails closed on non-zero SDK return code
    bad_ew_arm = make_mock_arm_api()
    bad_ew_arm.get_err_warn_code.return_value = (-1, [0, 0])
    with pytest.raises(SafetyGateError, match="failed with SDK code"):
        read_err_warn_code(bad_ew_arm)

    # 2) _capture_controller_snapshot drops non-finite fields to None
    nan_arm = make_mock_arm_api()
    nan_arm.tcp_load = [float("nan"), [0.0, 0.0, 0.0]]
    nan_arm.tcp_offset = [0.0, 0.0, float("inf"), 0.0, 0.0, 0.0]
    nan_arm.gravity_direction = [0.0, float("nan"), -1.0]
    snap_nan = _capture_controller_snapshot(nan_arm)
    assert snap_nan.tcp_load is None
    assert snap_nan.tcp_offset is None
    assert snap_nan.gravity_direction is None

    # 3) restore_controller_config reports missing snapshot fields instead of returning []
    arm_none = make_mock_arm_api()
    s_none = _init_manual_session(arm_none)
    s_none._config_snapshot = ControllerConfigSnapshot()
    s_none._modified_dynamics = True
    s_none._modified_tcp_offset = True
    errs_none = s_none.restore_controller_config(preserve_stop=False)
    assert len(errs_none) == 4
    assert all("unrestored" in e for e in errs_none)

    # 4) Pre-motion error after configure_for_dynamics() restores settings via preserve_stop=False
    arm_pre = make_mock_arm_api()
    arm_pre.tcp_load = [0.82, [0.0, 0.0, 48.0]]
    arm_pre.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
    arm_pre.gravity_direction = [0.0, 0.0, -1.0]
    arm_pre.get_report_tau_or_i.return_value = (0, 1)
    arm_pre.motion_enable.return_value = 0
    arm_pre.set_mode.return_value = 0
    arm_pre.set_state.side_effect = lambda s=0, _a=arm_pre: setattr(_a, "state", 2 if int(s) == 0 else int(s)) or 0
    arm_pre.get_state.side_effect = lambda _a=arm_pre: (0, _a.state)
    arm_pre.set_tcp_offset.return_value = 0
    arm_pre.set_gravity_direction.return_value = 0
    arm_pre.set_tcp_load.return_value = 0
    arm_pre.set_report_tau_or_i.return_value = 0
    arm_pre.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    _wire_fake_sdk_session(monkeypatch, arm_pre)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda _ip: "XI130505L56A01")
    def _boom(*_a, **_kw):
        raise RuntimeError("pre-motion boom")

    monkeypatch.setattr(dyn_cli, "parse_joint_limits", _boom)

    with pytest.raises(RuntimeError, match="pre-motion boom"):
        dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
                "--nominal-model", "--clear-tcp-offset", "--clear-tcp-load", "--poses", "0",
                "--report", str(tmp_path / "pre_motion_err.csv"),
            ]
        )
    arm_pre.set_tcp_offset.assert_any_call([0.0, 0.0, 172.0, 0.0, 0.0, 0.0])
    arm_pre.set_tcp_load.assert_any_call(0.82, [0.0, 0.0, 48.0])
    arm_pre.set_report_tau_or_i.assert_any_call(1)
    arm_pre.disconnect.assert_called_once()



def test_hold_current_only_respects_report_tau_or_i_units(monkeypatch, capsys):
    from ufactory_mujoco.dynamics import ArmDynamics

    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda _ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    fake_session.arm.get_report_tau_or_i.return_value = (0, 1)

    q = np.zeros(6)
    amps = np.full(6, 0.5)
    torques_nm = np.full(6, 8.0)
    fake_session.get_joint_states.return_value = (q, np.zeros(6), amps)
    fake_session.get_joints_torque.return_value = torques_nm

    g_cur = ArmDynamics("xarm6").gravity(q)
    expected_l2 = float(np.linalg.norm(g_cur - torques_nm))
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **kw: fake_session)

    rc = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--nominal-model", "--poses", "0"]
    )
    assert rc == 0
    out1 = capsys.readouterr().out
    assert "joint_states effort (A)" in out1
    assert f"L2(ref_G - torque) : {expected_l2:.4f} Nm" in out1

    fake_session.get_joints_torque.return_value = None
    rc2 = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--nominal-model", "--poses", "0"]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "L2(ref_G - tau)    : unavailable (report_tau_or_i=1 reports Amps" in out2


def test_m3_hold_current_only_skips_sim_samples(monkeypatch):
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    monkeypatch.setattr(
        dyn_cli,
        "_run_sim_samples",
        lambda *_a, **_kw: pytest.fail("--hold-current-only must not call _run_sim_samples"),
    )
    fake_session = make_mock_real_session()
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.get_joints_torque.return_value = np.zeros(6)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **kw: fake_session)

    rc = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--nominal-model", "--poses", "0"]
    )
    assert rc == 0
    fake_session.disconnect.assert_called_once()



def test_dynamics_cli_no_calibration_alias_and_mutual_exclusion(monkeypatch, tmp_path):
    """dynamics-hardware-check and dynamics-sim-check accept --no-calibration and reject conflicts."""
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda _ip: SYNTHETIC_XARM6_SN)
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    fake_session.arm.get_report_tau_or_i.return_value = (0, 0)
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.get_joints_torque.return_value = np.zeros(6)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **kw: fake_session)

    rc_hw = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--no-calibration", "--poses", "0"]
    )
    assert rc_hw == 0

    rc_sim = dyn_cli.cli_sim_check(
        ["--robot", "xarm6", "--no-calibration", "--random-count", "0"]
    )
    assert rc_sim == 0

    calib_yaml = write_synthetic_calibration_yaml(tmp_path, "xarm6", serial_number=SYNTHETIC_XARM6_SN)
    for bad_flag in ("--no-calibration", "--nominal-model"):
        for conflict_args in (["--kinematics-yaml", str(calib_yaml)], ["--kinematics-suffix", "TEST06"]):
            with pytest.raises(SystemExit) as exc_hw:
                dyn_cli.cli_hardware_check(
                    [
                        "--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only",
                        bad_flag, *conflict_args, "--poses", "0",
                    ]
                )
            assert exc_hw.value.code == 2

            with pytest.raises(SystemExit) as exc_sim:
                dyn_cli.cli_sim_check(["--robot", "xarm6", bad_flag, *conflict_args, "--random-count", "0"])
            assert exc_sim.value.code == 2

    # F1: removed --nominal-urdf alias fails with exit code 2.
    with pytest.raises(SystemExit) as exc_removed:
        dyn_cli.cli_sim_check(["--robot", "xarm6", "--nominal-urdf", "--random-count", "0"])
    assert exc_removed.value.code == 2

    # F2 / Z04: legacy report aliases removed from dynamics package and report module.
    import ufactory_mujoco.dynamics as dyn_pkg
    from ufactory_mujoco.dynamics import report as dyn_report

    for legacy_name in ("UrdfDynamicsIssue", "GenesisDynamicsSample"):
        assert not hasattr(dyn_pkg, legacy_name)
        assert not hasattr(dyn_report, legacy_name)



def test_m02_waypoint1_drift_stops_and_restore_failure_fails_cli(monkeypatch, tmp_path, capsys):
    """M02: waypoint-1 drift stops with preserve_stop=True, partial restore keeps _modified_*, CLI exits 1."""
    from ufactory_mujoco.dynamics.report import DynamicsSample
    from ufactory_mujoco.dynamics.report import make_run_config as _unused
    from ufactory_mujoco.dynamics.session import (
        ControllerConfigSnapshot,
        PreMotionCheckError,
        RealRobotSample,
        RealRobotSession,
    )

    del _unused
    arm = make_mock_arm_api()
    arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.side_effect = lambda s=0, _a=arm: setattr(_a, "state", 2 if int(s) == 0 else int(s)) or 0
    arm.get_state.side_effect = lambda _a=arm: (0, _a.state)
    q_reads = [
        (0, (np.zeros(6).tolist(), np.zeros(6).tolist(), np.zeros(6).tolist())),
        (0, ([0.2, 0.0, 0.0, 0.0, 0.0, 0.0], np.zeros(6).tolist(), np.zeros(6).tolist())),
    ]
    arm.get_joint_states.side_effect = lambda **kw: q_reads.pop(0) if len(q_reads) > 1 else q_reads[0]
    s = _init_manual_session(arm)
    s.unlock_motion(authorize_dynamics_hardware_check(arm, robot="xarm6", confirm_real=True))
    with pytest.raises(PreMotionCheckError) as exc_info:
        s.move_to(np.full(6, 0.3), speed_rad_s=0.1, expected_start_q=np.zeros(6))
    assert exc_info.value.step_index == 1
    assert s._stopped is True
    assert any(c.args == (4,) for c in arm.set_state.call_args_list)

    # _sample_hardware_poses + _finalize_hardware_session treat step_index=1 as stop/preserve_stop=True.
    fake_session = make_mock_real_session()
    ok_session = make_mock_real_session()
    fake_session._stopped = False
    fake_session.sample_at_hold.side_effect = PreMotionCheckError("drift wp1", step_index=1)
    fake_session.restore_controller_config.return_value = ["restore set_tcp_load returned 1"]
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **kw: fake_session)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda _ip: SYNTHETIC_XARM6_SN)
    monkeypatch.setattr(dyn_cli, "DEFAULT_REPORT_ROOT", tmp_path / "reports")
    monkeypatch.setattr(dyn_cli, "_hardware_path_reasons_by_waypoint", lambda **kw: [])
    monkeypatch.setattr(dyn_cli, "_validate_hardware_preconditions", lambda *a, **kw: True)
    monkeypatch.setattr(
        dyn_cli,
        "authorize_dynamics_hardware_check",
        lambda *a, **kw: authorize_dynamics_hardware_check(fake_session.arm, robot="xarm6", confirm_real=True),
    )
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    rc_drift = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--no-calibration",
            "--poses", "0", "--sample-duration", "0.05", "--sample-poll", "0.05",
            "--no-return-home",
        ]
    )
    assert rc_drift == 1
    fake_session.stop.assert_called()
    fake_session.restore_controller_config.assert_called_once_with(preserve_stop=True)
    assert "CONFIG_RESTORE: FAIL" in capsys.readouterr().out

    # Partial restore failure must NOT clear _modified_tcp_offset / _modified_dynamics.
    arm_r = make_mock_arm_api()
    arm_r.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_r.set_tcp_offset.return_value = 9
    arm_r.set_tcp_load.return_value = 9
    s_r = _init_manual_session(arm_r)
    s_r.unlock_motion(authorize_dynamics_hardware_check(arm_r, robot="xarm6", confirm_real=True))
    s_r._config_snapshot = ControllerConfigSnapshot(
        tcp_load=(0.5, [0.0, 0.0, 20.0]),
        tcp_offset=[0.0, 0.0, 50.0, 0.0, 0.0, 0.0],
        gravity_direction=[0.0, 0.0, -1.0],
        report_tau_or_i=0,
    )
    s_r._modified_tcp_offset = True
    s_r._modified_dynamics = True
    errs = s_r.restore_controller_config(preserve_stop=False)
    assert errs
    assert s_r._modified_tcp_offset is True
    assert s_r._modified_dynamics is True

    # RealRobotSession.restore_controller_config failure alone turns PASS run into exit code 1.
    ok_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    ok_session.sample_at_hold.return_value = RealRobotSample(
        q=np.zeros(6), qvel=np.zeros(6), tau=np.zeros(6), settled=True, n_samples=1
    )
    ok_session.restore_controller_config.return_value = ["restore set_report_tau_or_i(1) returned 5"]
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **kw: ok_session)
    monkeypatch.setattr(
        dyn_cli,
        "authorize_dynamics_hardware_check",
        lambda *a, **kw: authorize_dynamics_hardware_check(ok_session.arm, robot="xarm6", confirm_real=True),
    )
    monkeypatch.setattr(
        dyn_cli,
        "build_dynamics_sample",
        lambda pose, sim_sample, **kw: DynamicsSample(
            pose=pose.name, q=np.zeros(6), ee_z_mm=pose.ee_z_mm, settled=True,
            status=ValidationStatus.PASS, n_real_samples=1,
        ),
    )
    rc_restore = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--no-calibration",
            "--poses", "0", "--sample-duration", "0.05", "--sample-poll", "0.05",
            "--no-return-home",
        ]
    )
    assert rc_restore == 1
    assert "CONFIG_RESTORE: FAIL" in capsys.readouterr().out
    assert isinstance(RealRobotSession, type)



def test_m09_dry_run_skips_sn_and_monkeypatch_binds_and_l04_l05_session(monkeypatch, tmp_path):
    """M09-1/M09-4/L04/L05: dry-run skips SN fetch; monkeypatching cli globals works; init KI & print_config."""
    from ufactory_mujoco.dynamics.session import RealRobotSession

    # M09-1: --ip with --dry-run must NOT call fetch_robot_sn_from_ip.
    monkeypatch.setattr(
        dyn_cli,
        "fetch_robot_sn_from_ip",
        lambda _ip: (_ for _ in ()).throw(AssertionError("dry-run must not connect for SN")),
    )
    custom_root = tmp_path / "mp_reports"
    plot_calls: list[Path] = []
    monkeypatch.setattr(dyn_cli, "DEFAULT_REPORT_ROOT", custom_root)
    monkeypatch.setattr(dyn_cli, "write_torque_plot", lambda _res, p, **_kw: (plot_calls.append(Path(p)), True)[1])
    rc = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.99", "--dry-run", "--no-calibration", "--poses", "0"]
    )
    assert rc == 0
    assert plot_calls and custom_root in plot_calls[0].parents
    assert list(custom_root.rglob("*.csv"))
    assert list(custom_root.rglob("*.jsonl"))

    # L04: RealRobotSession.__init__ disconnects on KeyboardInterrupt.
    ki_arm = make_mock_arm_api()
    ki_arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.connect_xarm_sdk", lambda *a, **kw: ki_arm)
    monkeypatch.setattr(
        "ufactory_mujoco.safety.verify_controller_robot",
        lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    with pytest.raises(KeyboardInterrupt):
        RealRobotSession("192.0.2.1", dof=6, robot_key="xarm6")
    ki_arm.disconnect.assert_called_once()

    # L05: print_config safely formats None attributes without TypeError.
    none_arm = make_mock_arm_api()
    none_arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    none_arm.tcp_offset = None
    none_arm.gravity_direction = None
    none_arm.tcp_load = None
    s_none = _init_manual_session(none_arm)
    s_none.print_config()


def test_last_waypoint_c22_and_post_move_errors_fail_sim_collision_check(monkeypatch, tmp_path, capsys):
    """01: Last-waypoint C22, non-22 errors, warnings, and query failures fail closed and forbid ready restore."""
    import csv

    for replies in (
        [(0, [22, 0]), (3, [0, 0])],
        [(0, [22, 0]), (0, [0, 0])],
        [(3, [0, 0])],
        [(0, [14, 0])],
        [(0, [0, 3])],
    ):
        arm = _make_sim_session_mock_arm()
        moves = {"n": 0}
        scripted: list[tuple[int, list[int]]] = []

        def _on_move(*_a, _arm=arm, _m=moves, _s=scripted, _rep=replies, **_kw):
            _m["n"] += 1
            if _m["n"] == 2:
                _s[:] = list(_rep)
                if _s[0][1][0] == 22:
                    _arm.state = 4
            return 0

        arm.set_servo_angle.side_effect = _on_move
        arm.get_err_warn_code.side_effect = lambda _s=scripted: _s.pop(0) if _s else (0, [0, 0])

        with monkeypatch.context() as mp:
            _wire_fake_sdk_session(mp, arm)
            csv_path = tmp_path / f"col_{len(replies)}_{replies[0][0]}_{replies[0][1][0]}_{replies[0][1][1]}.csv"
            capsys.readouterr()
            rc = dyn_cli.cli_sim_collision_check(
                [
                    "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                    "--poses", "0,1", "--report", str(csv_path),
                ]
            )
        assert rc == 1
        assert arm.state == 4
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert rows and rows[0]["passed"] == "False"
        if replies[0][1][0] == 22:
            assert [r["error_code"] for r in rows] == ["22", "22"]
        else:
            assert len(rows) == 1  # subsequent pose aborted


def test_bare_arm_precheck_waits_for_initial_report_and_rechecks_load_before_write(monkeypatch):
    """03: Late initial tcp_load report is caught in both clear_tcp_offset branches and re-checked before writing."""
    from types import SimpleNamespace

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.calibration.time.sleep", lambda *_a: None)

    class _LateReportArm:
        axis = device_type = 6
        connected = True
        error_code = warn_code = 0
        state = 2
        ft_sensor_is_enable = False
        _first_report_over = False

        def __init__(self):
            self.tcp_load = [0.0, [0.0, 0.0, 0.0]]
            self.tcp_offset = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            self.writes: list[float] = []

        @property
        def reported(self):
            self._first_report_over = True
            self.tcp_load = [0.8, [0.0, 0.0, 0.0]]
            return True

        def get_robot_sn(self):
            return 0, SYNTHETIC_XARM6_SN

        def get_err_warn_code(self):
            return 0, [0, 0]

        def get_state(self):
            return 0, self.state

        def get_forward_kinematics(self, **_kw):
            return 0, [0.0, 0.0, 300.0, 0.0, 0.0, 0.0]

        def motion_enable(self, enable=True):
            del enable
            return 0

        def set_mode(self, mode=0):
            del mode
            return 0

        def set_state(self, state=0):
            self.state = 2 if state == 0 else state
            return 0

        def set_gravity_direction(self, _g):
            return 0

        def set_tcp_load(self, mass, _cog):
            self.writes.append(float(mass))
            return 0

        def set_report_tau_or_i(self, _v):
            return 0

    for clear_offset in (False, True):
        arm = _LateReportArm()
        sess = _init_manual_session(arm)
        args = SimpleNamespace(clear_tcp_load=False, clear_tcp_offset=clear_offset, robot="xarm6")
        assert dyn_cli._validate_hardware_preconditions(sess, args, [], np.zeros(6)) is False
        assert arm.writes == []

    # Even if tcp_load was 0 during precheck and updated to 0.8 kg before configure_for_dynamics, write is refused.
    args_ok = SimpleNamespace(clear_tcp_load=False, clear_tcp_offset=True, robot="xarm6")

    class _StaticReadyArm(_LateReportArm):
        _first_report_over = True
        reported = True

    arm_late2 = _StaticReadyArm()
    arm_late2.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    sess_late2 = _init_manual_session(arm_late2, unlock_dynamics=True)
    assert dyn_cli._validate_hardware_preconditions(sess_late2, args_ok, [], np.zeros(6)) is True
    assert sess_late2._config_snapshot is not None
    arm_late2.tcp_load = [0.8, [0.0, 0.0, 0.0]]
    with pytest.raises(SafetyGateError, match="non-zero tcp_load"):
        sess_late2.configure_for_dynamics(clear_tcp_offset=True)
    assert arm_late2.writes == []


def test_c2_load_update_during_rpc_gravity_ready_or_ft_check_refuses_zeroing(monkeypatch):
    """C2: Late tcp_load update during RPC, gravity write, ready wait, or F/T check refuses zeroing."""
    from types import SimpleNamespace

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    args_ok = SimpleNamespace(clear_tcp_load=False, clear_tcp_offset=True, robot="xarm6")

    for stage in ("report_rpc", "gravity_write", "post_gravity_ready", "ft_check"):

        class _MidRpcLoadArm:
            axis = device_type = 6
            connected = True
            error_code = 0
            warn_code = 0
            state = 2
            motor_enable_states = [1] * 6
            motor_brake_states = [1] * 6
            _first_report_over = True
            reported = True
            ft_sensor_is_enable = False
            gravity_direction = [0.0, 0.0, -1.0]

            def __init__(self, _stage=stage):
                self._stage = _stage
                self.tcp_load = [0.0, [0.0, 0.0, 0.0]]
                self.tcp_offset = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
                self.writes: list[float] = []
                self._armed = False
                self._after_gravity = False
                self._ready_calls = 0

            def get_robot_sn(self):
                return 0, SYNTHETIC_XARM6_SN

            def get_err_warn_code(self):
                return 0, [0, 0]

            def get_state(self):
                return 0, self.state

            def get_forward_kinematics(self, **_kw):
                return 0, [0.0, 0.0, 300.0, 0.0, 0.0, 0.0]

            def get_report_tau_or_i(self):
                if self._stage == "report_rpc" and self._armed:
                    self.tcp_load = [0.8, [0.0, 0.0, 5.0]]
                return 0, 1

            def motion_enable(self, enable=True):
                return 0

            def set_mode(self, mode=0):
                return 0

            def set_tcp_offset(self, vals):
                self.tcp_offset = list(vals)
                return 0

            def set_gravity_direction(self, g):
                self.gravity_direction = list(g)
                self._after_gravity = True
                if self._stage == "gravity_write":
                    self.tcp_load = [0.8, [0.0, 0.0, 5.0]]
                return 0

            def set_state(self, st=0):
                self.state = 2 if st == 0 else st
                if self._stage == "post_gravity_ready" and self._after_gravity and st == 0:
                    self._ready_calls += 1
                    self.tcp_load = [0.8, [0.0, 0.0, 5.0]]
                return 0

            def set_tcp_load(self, mass, _cog):
                self.writes.append(float(mass))
                return 0

            def set_report_tau_or_i(self, _v):
                return 0

        arm = _MidRpcLoadArm()
        sess = _init_manual_session(arm, unlock_dynamics=True)
        assert dyn_cli._validate_hardware_preconditions(sess, args_ok, [], np.zeros(6)) is True
        arm._armed = True
        if stage == "ft_check":
            orig_ft = dyn_cli.is_hardware_ft_sensor_enabled

            def _ft_mutates(a, _orig_ft=orig_ft):
                if a._after_gravity:
                    a.tcp_load = [0.8, [0.0, 0.0, 5.0]]
                return _orig_ft(a)

            monkeypatch.setattr("ufactory_mujoco.dynamics.session.is_hardware_ft_sensor_enabled", _ft_mutates)
        with pytest.raises(SafetyGateError, match="non-zero tcp_load"):
            sess.configure_for_dynamics(clear_tcp_offset=True)
        assert arm.writes == []
        assert sess._config_snapshot is not None
        assert sess._config_snapshot.tcp_load == (0.0, [0.0, 0.0, 0.0])


def test_restore_type_error_does_not_retry_without_preserve_stop(monkeypatch, tmp_path, capsys):
    """A TypeError from restore_controller_config must fail closed instead of dropping preserve_stop."""
    from ufactory_mujoco.dynamics.session import PreMotionCheckError

    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    fake_session.arm.tcp_offset = [0.0] * 6
    fake_session._stopped = False
    fake_session.sample_at_hold.side_effect = PreMotionCheckError("drift wp1", step_index=1)
    fake_session.restore_controller_config.side_effect = TypeError("boom inside restore")
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **kw: fake_session)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda _ip: SYNTHETIC_XARM6_SN)
    monkeypatch.setattr(dyn_cli, "DEFAULT_REPORT_ROOT", tmp_path / "reports")
    monkeypatch.setattr(dyn_cli, "_hardware_path_reasons_by_waypoint", lambda **kw: [])
    monkeypatch.setattr(dyn_cli, "_validate_hardware_preconditions", lambda *a, **kw: True)
    monkeypatch.setattr(
        dyn_cli,
        "authorize_dynamics_hardware_check",
        lambda *a, **kw: authorize_dynamics_hardware_check(fake_session.arm, robot="xarm6", confirm_real=True),
    )

    rc = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--no-calibration",
            "--poses", "0", "--sample-duration", "0.05", "--sample-poll", "0.05",
            "--no-return-home",
        ]
    )
    assert rc == 1
    fake_session.restore_controller_config.assert_called_once_with(preserve_stop=True)
    out = capsys.readouterr().out
    assert "CONFIG_RESTORE: FAIL" in out
    assert "boom inside restore" in out
