"""Dynamics CLI safety checks, hold-current-only, Ctrl-C cleanup, and calibration flag tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _helpers import (
    SYNTHETIC_XARM6_SN,
    init_manual_real_session as _init_manual_session,
    load_jsonl_records as _load_jsonl,
    make_mock_arm_api,
    make_mock_real_session,
    make_sim_session_mock_arm as _make_sim_session_mock_arm,
    wire_fake_sdk_session as _wire_fake_sdk_session,
    write_synthetic_calibration_yaml,
)

from ufactory_mujoco.dynamics import (
    DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S,
    ValidationStatus,
    cli as dyn_cli,
)
from ufactory_mujoco.dynamics.connection import RobotMotionError
from ufactory_mujoco.safety import (
    SafetyError,
    verify_controller_sim,
    verify_dynamics_hardware_check,
)

ROOT = Path(__file__).resolve().parent.parent
ALL_ROBOTS = ("xarm5", "xarm6", "xarm7", "lite6", "uf850")


def test_cli_hardware_check_rejects_retired_clear_flags_and_nonzero_tcp_offset(monkeypatch, tmp_path, capsys):
    for retired_args in (
        ["--clear-tcp-offset"],
        ["--clear-tcp-load"],
        ["--clear-tcp-offset", "--clear-tcp-load"],
        ["--hold-current-only", "--clear-tcp-offset"],
        ["--hold-current-only", "--clear-tcp-load"],
    ):
        capsys.readouterr()
        with pytest.raises(SystemExit) as exc_retired:
            dyn_cli.cli_hardware_check(["--robot", "xarm6", "--ip", "192.168.1.60", "--confirm-real", *retired_args])
        assert exc_retired.value.code == 2
        assert "never modifies controller settings" in capsys.readouterr().err

    # Even when SDK FK reports safe EE z > 0 (+300 mm), any non-zero tcp_offset is refused read-only.
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
    fake_session.arm.get_forward_kinematics.return_value = (0, [207.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *args, **kwargs: fake_session)

    capsys.readouterr()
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
    assert "non-zero tcp_offset" in out
    fake_session.unlock_motion.assert_not_called()
    fake_session.ensure_ready.assert_not_called()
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



def test_hold_current_only_is_strictly_read_only_and_prints_non_bare_notes(monkeypatch, capsys):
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
    fake_session.arm.is_simulation_robot = True
    fake_session.arm.tcp_load = [0.0, [0.0, 0.0, 48.0]]  # zero mass but non-zero CoM
    fake_session.arm.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
    fake_session.arm.world_offset = [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    fake_session.arm.gravity_direction = [0.0, -1.0, 0.0]
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.get_joints_torque.return_value = np.zeros(6)
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *args, **kwargs: fake_session)

    capsys.readouterr()
    rc = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--nominal-model", "--poses", "0"]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "is_simulation_robot=True" in out
    assert "non-zero tcp_load" in out
    assert "non-zero tcp_offset" in out
    assert "non-zero world_offset" in out
    assert "non-vertical gravity_direction" in out
    fake_session.ensure_ready.assert_not_called()
    fake_session.disconnect.assert_called_once()



def test_cli_hardware_check_precheck_matrix_and_zero_write_sim_collision(monkeypatch, tmp_path, capsys):
    from ufactory_mujoco.dynamics.connection import RealRobotSample, read_controller_settings

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.calibration.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.controller_fk.time.sleep", lambda *_a: None)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")

    def _run_rejected(configure_fn, expected_msg: str, extra_cli: list[str] | None = None) -> None:
        sess = make_mock_real_session()
        configure_fn(sess)
        with monkeypatch.context() as mp:
            mp.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, **kw: sess)
            capsys.readouterr()
            rc = dyn_cli.cli_hardware_check(
                [
                    "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
                    "--nominal-model", "--poses", "0",
                    "--report", str(tmp_path / "rejected.csv"),
                    *(extra_cli or []),
                ]
            )
            out = capsys.readouterr().out
        assert rc == 1, f"expected rc=1 for {expected_msg!r}, got {rc}; out={out}"
        assert expected_msg in out
        sess.unlock_motion.assert_not_called()
        sess.ensure_ready.assert_not_called()
        sess.sample_at_hold.assert_not_called()
        for setter in ("set_tcp_load", "set_tcp_offset", "set_gravity_direction", "set_report_tau_or_i"):
            getattr(sess.arm, setter).assert_not_called()
        sess.disconnect.assert_called_once()

    # 1) Simulation mode True or unreadable
    _run_rejected(lambda s: setattr(s.arm, "is_simulation_robot", True), "simulation mode")
    _run_rejected(lambda s: setattr(s.arm, "is_simulation_robot", None), "is_simulation_robot")
    # 2) Legacy report protocol
    _run_rejected(lambda s: setattr(s.arm, "_is_old_protocol", True), "legacy report protocol")
    # 3) tcp_load > 1 g (e.g. 2 g, previously allowed under <= 50 g) and zero mass with non-zero CoM
    _run_rejected(lambda s: setattr(s.arm, "tcp_load", [0.002, [0.0, 0.0, 0.0]]), "non-zero tcp_load")
    _run_rejected(lambda s: setattr(s.arm, "tcp_load", [0.0, [0.0, 0.0, 5.0]]), "non-zero tcp_load")
    # 4) tcp_offset non-zero translation or rotation
    _run_rejected(lambda s: setattr(s.arm, "tcp_offset", [0.0, 0.0, 0.0, 0.0, 0.0, 0.01]), "non-zero tcp_offset")
    # 5) world_offset non-zero or non-rich report stream or servo error 10..17
    _run_rejected(lambda s: setattr(s.arm, "world_offset", [5.0, 0.0, 0.0, 0.0, 0.0, 0.0]), "non-zero world_offset")
    _run_rejected(lambda s: setattr(s.arm, "_report_type", "normal"), "world_offset")
    _run_rejected(
        lambda s: (
            setattr(s.arm, "error_code", 14),
            setattr(s.arm.get_err_warn_code, "return_value", (0, [14, 0])),
        ),
        "world_offset",
    )
    # 6) Side-mounted / inverted / unnormalized / invalid gravity_direction
    _run_rejected(lambda s: setattr(s.arm, "gravity_direction", [0.0, -1.0, 0.0]), "non-vertical gravity_direction")
    _run_rejected(lambda s: setattr(s.arm, "gravity_direction", [0.0, 0.0, 1.0]), "non-vertical gravity_direction")
    _run_rejected(lambda s: setattr(s.arm, "gravity_direction", [0.0, 0.0, -9.81]), "non-vertical gravity_direction")
    _run_rejected(
        lambda s: setattr(s.arm, "gravity_direction", [0.0, float("nan"), -1.0]), "gravity_direction"
    )
    # 7) report_tau_or_i: rejected when != 0 or failed in estimated mode
    _run_rejected(
        lambda s: setattr(s.arm.get_report_tau_or_i, "return_value", (0, 1)),
        "report_tau_or_i=1",
    )
    _run_rejected(
        lambda s: setattr(s.arm.get_report_tau_or_i, "return_value", (1, 0)),
        "get_report_tau_or_i()",
    )
    # 8) --torque-source current rejects unreadable arm.currents in precheck,
    #    but ALLOWS report_tau_or_i=1 when arm.currents is readable!
    _run_rejected(
        lambda s: setattr(s.arm, "currents", [float("nan")] * 7),
        "arm.currents",
        extra_cli=["--torque-source", "current"],
    )

    cur_session = make_mock_real_session()
    cur_session.arm.get_report_tau_or_i.return_value = (0, 1)
    cur_session.arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    cur_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    cur_session.sample_at_hold.return_value = RealRobotSample(
        q=np.zeros(6),
        qvel=np.zeros(6),
        tau=np.zeros(6),
        settled=True,
        n_samples=3,
        current=np.zeros(6),
        current_std=np.zeros(6),
    )
    with monkeypatch.context() as mp:
        mp.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, **kw: cur_session)
        mp.setattr(dyn_cli, "RT30000Client", lambda _ip: (_ for _ in ()).throw(OSError("no rt30000")))
        rc_cur = dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
                "--nominal-model", "--torque-source", "current", "--poses", "0",
                "--no-return-home", "--report", str(tmp_path / "cur_tau1_ok.csv"),
            ]
        )
    assert rc_cur == 0
    cur_session.arm.set_report_tau_or_i.assert_not_called()

    # Zero-config-write simulation collision setup never writes tool/dynamics settings
    arm = make_mock_arm_api()
    arm.self_collision_params = [False, 0, [0] * 6]
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    session = _init_manual_session(arm, unlock_dynamics=True)
    verified_sim, _ = verify_controller_sim(
        arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    session.unlock_controller_sim(verified_sim)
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



def test_cli_hardware_check_verifies_before_enabling_motion(monkeypatch, tmp_path):
    calib_path = write_synthetic_calibration_yaml(tmp_path, "xarm6", serial_number=SYNTHETIC_XARM6_SN)
    monkeypatch.setattr("ufactory_mujoco.calibration.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.controller_fk.time.sleep", lambda *_a: None)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: SYNTHETIC_XARM6_SN)

    bad_session = make_mock_real_session()
    bad_session.arm.get_robot_sn.return_value = (0, "XI130505OTHER1")

    fault_session = make_mock_real_session()
    fault_session.arm.get_err_warn_code.return_value = (0, [19, 0])

    # Mismatched hardware SN fails before unlock_motion or ensure_ready is ever called
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, **k: bad_session)
    with pytest.raises(SafetyError, match="serial_number"):
        dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
                "--kinematics-yaml", str(calib_path), "--poses", "0",
                "--report", str(tmp_path / "sn_bad.csv"),
            ]
        )
    bad_session.unlock_motion.assert_not_called()
    bad_session.ensure_ready.assert_not_called()
    bad_session.disconnect.assert_called_once()

    # Controller fault refuses before unlock_motion or ensure_ready
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, **k: fault_session)
    with pytest.raises(SafetyError, match="error_code=19"):
        dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
                "--nominal-model", "--poses", "0",
                "--report", str(tmp_path / "err_bad.csv"),
            ]
        )
    fault_session.unlock_motion.assert_not_called()
    fault_session.ensure_ready.assert_not_called()
    fault_session.disconnect.assert_called_once()



def test_cli_hardware_check_ctrl_c_stops_without_return_home_and_writes_partial(monkeypatch, tmp_path):
    from ufactory_mujoco.dynamics.connection import RealRobotSample

    monkeypatch.setattr("ufactory_mujoco.calibration.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.controller_fk.time.sleep", lambda *_a: None)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.get_robot_sn.return_value = (0, "XI130505L56A01")
    fake_session.arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))

    call_order: list[str] = []
    fake_session.unlock_motion.side_effect = lambda _app, **_kw: call_order.append("unlock")
    fake_session.ensure_ready.side_effect = lambda *_a, **_kw: call_order.append("ensure_ready")

    calls = {"n": 0}

    def sample_at_hold(*args, **kwargs):
        del args, kwargs
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return RealRobotSample(q=np.zeros(6), qvel=np.zeros(6), tau=np.zeros(6), settled=True, n_samples=5)

    fake_session.sample_at_hold.side_effect = sample_at_hold
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *args, **kwargs: fake_session)

    csv_path = tmp_path / "partial.csv"
    jsonl_path = tmp_path / "partial.jsonl"
    rc = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--nominal-model",
            "--poses", "0,1", "--report", str(csv_path), "--jsonl-report", str(jsonl_path),
        ]
    )
    assert rc == 130
    assert call_order == ["unlock", "ensure_ready"]
    fake_session.unlock_motion.assert_called_once()
    unlock_args, unlock_kwargs = fake_session.unlock_motion.call_args
    assert unlock_kwargs == {}
    assert unlock_args[0].scope == "dynamics-hardware-check"
    fake_session.stop.assert_called()
    fake_session.return_home.assert_not_called()
    assert csv_path.is_file() and jsonl_path.is_file()



def test_sim_collision_check_decouples_confirm_real_checks_stillness_and_faults(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc_exit:
        dyn_cli.cli_sim_collision_check(["--robot", "xarm6", "--ip", "192.0.2.1"])
    assert exc_exit.value.code == 2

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

    # Prepare mock sessions before monkeypatching XArmConnection
    moving_session = make_mock_real_session()
    moving_session.arm.get_state.return_value = (0, 1)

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
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, **k: moving_session)
    with pytest.raises(SafetyError, match="in motion"):
        dyn_cli.cli_sim_collision_check(
            ["--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim", "--poses", "0"]
        )
    moving_session.configure_for_simulation_collision_check.assert_not_called()
    moving_session.disconnect.assert_called_once()

    # Happy path runs unlock_controller_sim -> zero-write configure -> finish_simulation_collision_check
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, **k: ok_session)
    monkeypatch.setattr("ufactory_mujoco.safety.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.time.sleep", lambda *_a: None)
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
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, **k: drift_session)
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

    def move_to(q, *, speed_rad_s, move_strategy):
        del speed_rad_s, move_strategy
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
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *args, **kwargs: fake_session)

    # Hold-current-only succeeds strictly read-only and prints F/T telemetry
    rc_hold = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--nominal-model", "--poses", "0"]
    )
    assert rc_hold == 0
    out_hold = capsys.readouterr().out
    assert "enabled F/T sensor" in out_hold
    assert "ft_raw (F/T)" in out_hold and "ft_ext (F/T)" in out_hold
    fake_session.ensure_ready.assert_not_called()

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
    from ufactory_mujoco.dynamics.connection import RealRobotSample

    monkeypatch.setattr("ufactory_mujoco.calibration.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.controller_fk.time.sleep", lambda *_a: None)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.get_robot_sn.return_value = (0, "XI130505L56A01")
    fake_session.arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.sample_at_hold.return_value = RealRobotSample(
        q=np.zeros(6), qvel=np.zeros(6), tau=np.zeros(6), settled=True, n_samples=5
    )
    fake_session.return_home.side_effect = RuntimeError("home return refused")
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, **k: fake_session)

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



def test_ctrl_c_preserves_stop_with_zero_config_writes(monkeypatch, tmp_path, capsys):
    arm = make_mock_arm_api()
    arm.self_collision_params = [False, 0, [0] * 6]
    arm.get_joints_torque.return_value = (0, [0.0] * 7)
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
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
    monkeypatch.setattr("ufactory_mujoco.controller_fk.time.sleep", lambda *_a: None)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")

    capsys.readouterr()
    rc = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
            "--nominal-model", "--poses", "0",
            "--report", str(tmp_path / "ctrl_c_real_session.csv"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 130
    assert "[ABORT]" in out
    assert arm.state == 4
    for setter in ("set_tcp_offset", "set_gravity_direction", "set_tcp_load", "set_report_tau_or_i"):
        getattr(arm, setter).assert_not_called()
    stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
    post_stop_names = [c[0] for c in arm.mock_calls[stop_idx + 1 :]]
    assert not any(
        n in post_stop_names
        for n in ("set_state", "motion_enable", "set_mode", "set_servo_angle")
    )



def test_cli_hardware_check_aborts_immediately_when_first_pose_fails_pd_check(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("ufactory_mujoco.calibration.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.controller_fk.time.sleep", lambda *_a: None)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.get_robot_sn.return_value = (0, "XI130505L56A01")
    fake_session.arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, **k: fake_session)
    orig_run_sim = dyn_cli._run_sim_samples

    for settled_val, expected_status in ((False, "NOT_SETTLED"), (True, "SATURATED")):
        fake_session.sample_at_hold.reset_mock()
        fake_session.return_home.reset_mock()
        calls = {"n": 0}

        def fake_pd_check(sim_sample, target_q, _calls=calls, _sv=settled_val, **_kw):
            del sim_sample, target_q
            _calls["n"] += 1
            if _calls["n"] == 1:
                from ufactory_mujoco.dynamics.analysis import PdHoldCheckResult

                return PdHoldCheckResult(block_hardware=True, reason="not_settled" if not _sv else "saturated")
            from ufactory_mujoco.dynamics.analysis import PdHoldCheckResult

            return PdHoldCheckResult(block_hardware=False, reason="ok")

        from dataclasses import replace

        def tweaked_sim(ctx, safe_poses, reference, runtime, _sv=settled_val):
            data = orig_run_sim(ctx, safe_poses, reference, runtime)
            first_name = safe_poses[0].name
            data[first_name] = replace(data[first_name], settled=_sv, saturated=True)
            return data

        monkeypatch.setattr(dyn_cli, "_run_sim_samples", tweaked_sim)
        monkeypatch.setattr(dyn_cli, "check_pd_hold_saturation", fake_pd_check)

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

    # Pose 1 passes, Pose 2 fails PD check -> still returns exit code 1 and Overall: FAIL
    from ufactory_mujoco.dynamics.analysis import PdHoldCheckResult
    from ufactory_mujoco.dynamics.connection import RealRobotSample

    fake_session.sample_at_hold.reset_mock()
    fake_session.return_home.reset_mock()
    fake_session.sample_at_hold.return_value = RealRobotSample(
        q=np.zeros(6), qvel=np.zeros(6), tau=np.zeros(6), settled=True, n_samples=5
    )
    check_seq = {"n": 0}

    def second_blocked(sim_sample, target_q, **_kw):
        del sim_sample, target_q
        check_seq["n"] += 1
        if check_seq["n"] == 1:
            return PdHoldCheckResult(block_hardware=False, reason="ok")
        return PdHoldCheckResult(block_hardware=True, reason="saturated")

    monkeypatch.setattr(dyn_cli, "_run_sim_samples", orig_run_sim)
    monkeypatch.setattr(dyn_cli, "check_pd_hold_saturation", second_blocked)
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
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.time.sleep", fake_sleep)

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
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.time.sleep", fake_sleep)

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
    arm.self_collision_params = [False, 0, [0] * 6]
    arm.get_joints_torque.return_value = (0, [0.0] * 7)
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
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
    monkeypatch.setattr("ufactory_mujoco.controller_fk.time.sleep", lambda *_a: None)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")

    capsys.readouterr()
    rc = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
            "--nominal-model", "--sample-duration", "0.05",
            "--poses", "0", "--report", str(tmp_path / "r02_return_home_ctrl_c.csv"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 130
    assert "[ABORT]" in out
    assert arm.state == 4
    assert arm.set_servo_angle.call_count == 2
    for setter in ("set_tcp_offset", "set_gravity_direction", "set_tcp_load", "set_report_tau_or_i"):
        getattr(arm, setter).assert_not_called()
    stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
    post_stop_names = [c[0] for c in arm.mock_calls[stop_idx + 1 :]]
    assert not any(
        n in post_stop_names
        for n in ("set_state", "motion_enable", "set_mode", "set_servo_angle")
    )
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
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.time.sleep", fake_sleep)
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



def test_r08_ctrl_c_disconnects_cleanly_when_status_reads_raise(monkeypatch, tmp_path, capsys):
    arm_ew = make_mock_arm_api()
    arm_state = make_mock_arm_api()

    for label, arm, break_target in (("ew", arm_ew, "get_err_warn_code"), ("state", arm_state, "get_state")):
        arm.self_collision_params = [False, 0, [0] * 6]
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0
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
        monkeypatch.setattr("ufactory_mujoco.controller_fk.time.sleep", lambda *_a: None)
        monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")

        capsys.readouterr()
        rc = dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
                "--nominal-model", "--poses", "0",
                "--report", str(tmp_path / f"r08_{label}.csv"),
            ]
        )
        out = capsys.readouterr().out
        assert rc == 130
        assert "[ABORT]" in out
        if break_target == "get_err_warn_code":
            assert "socket closed" in out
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



def test_p0_read_err_warn_and_settings_drop_non_finite_fields():
    from ufactory_mujoco.dynamics._connection_helpers import read_controller_settings
    from ufactory_mujoco.safety import read_err_warn_code

    # 1) read_err_warn_code fails closed on non-zero SDK return code
    bad_ew_arm = make_mock_arm_api()
    bad_ew_arm.get_err_warn_code.return_value = (-1, [0, 0])
    with pytest.raises(SafetyError, match="failed with SDK code"):
        read_err_warn_code(bad_ew_arm)

    # 2) read_controller_settings drops non-finite fields to None
    nan_arm = make_mock_arm_api()
    nan_arm.tcp_load = [float("nan"), [0.0, 0.0, 0.0]]
    nan_arm.tcp_offset = [0.0, 0.0, float("inf"), 0.0, 0.0, 0.0]
    nan_arm.world_offset = [float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0]
    nan_arm.gravity_direction = [0.0, float("nan"), -1.0]
    snap_nan = read_controller_settings(nan_arm)
    assert snap_nan.tcp_load is None
    assert snap_nan.tcp_offset is None
    assert snap_nan.world_offset is None
    assert snap_nan.gravity_direction is None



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
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, **kw: fake_session)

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
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, **kw: fake_session)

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
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, **kw: fake_session)

    rc_hw = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--no-calibration", "--poses", "0"]
    )
    assert rc_hw == 0

    rc_sim = dyn_cli.cli_sim_check(
        ["--robot", "xarm6", "--no-calibration", "--random-count", "0", "--report", str(tmp_path / "sim.csv")]
    )
    assert rc_sim == 0
    assert (tmp_path / "sim.csv").is_file()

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

    # Removed Pinocchio CLI flags and conflicting --require-reference + --reference-backend none fail with exit 2.
    for bad_args in (
        ["--robot", "xarm6", "--reference-backend", "pinocchio"],
        ["--robot", "xarm6", "--urdf-path", "xarm6.urdf"],
        ["--robot", "xarm6", "--reference-backend", "none", "--require-reference"],
    ):
        with pytest.raises(SystemExit) as exc_sim_ref:
            dyn_cli.cli_sim_check([*bad_args, "--random-count", "0"])
        assert exc_sim_ref.value.code == 2
        with pytest.raises(SystemExit) as exc_hw_ref:
            dyn_cli.cli_hardware_check([*bad_args, "--dry-run", "--poses", "0"])
        assert exc_hw_ref.value.code == 2

    # F2 / Z04: legacy report aliases removed from dynamics package and report module.
    import ufactory_mujoco.dynamics as dyn_pkg
    from ufactory_mujoco.dynamics import report as dyn_report

    for legacy_name in ("UrdfDynamicsIssue", "GenesisDynamicsSample"):
        assert not hasattr(dyn_pkg, legacy_name)
        assert not hasattr(dyn_report, legacy_name)



def test_m02_waypoint1_drift_stops_and_exit_config_drift_fails_cli(monkeypatch, tmp_path, capsys):
    """Waypoint-1 drift stops controller; exit config drift or readback failure turns PASS run into exit code 1."""
    from ufactory_mujoco.dynamics.connection import (
        PreMotionCheckError,
        RealRobotSample,
        XArmConnection,
    )
    from ufactory_mujoco.dynamics.report import DynamicsSample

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
    s.unlock_motion(verify_dynamics_hardware_check(arm, robot="xarm6", confirm_real=True))
    with pytest.raises(PreMotionCheckError) as exc_info:
        s.move_to(np.full(6, 0.3), speed_rad_s=0.1, expected_start_q=np.zeros(6))
    assert exc_info.value.step_index == 1
    assert s._stopped is True
    assert any(c.args == (4,) for c in arm.set_state.call_args_list)

    # _sample_hardware_poses + _close_hardware_connection treat step_index=1 as stop.
    fake_session = make_mock_real_session()
    fake_session._stopped = False
    fake_session.sample_at_hold.side_effect = PreMotionCheckError("drift wp1", step_index=1)
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, **kw: fake_session)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda _ip: SYNTHETIC_XARM6_SN)
    monkeypatch.setattr(dyn_cli, "DEFAULT_REPORT_ROOT", tmp_path / "reports")
    monkeypatch.setattr(dyn_cli, "_hardware_path_reasons_by_waypoint", lambda **kw: [])
    monkeypatch.setattr(dyn_cli, "_validate_hardware_preconditions", lambda *a, **kw: True)
    monkeypatch.setattr(
        dyn_cli,
        "verify_dynamics_hardware_check",
        lambda *a, **kw: verify_dynamics_hardware_check(fake_session.arm, robot="xarm6", confirm_real=True),
    )
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    capsys.readouterr()
    rc_drift = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--no-calibration",
            "--poses", "0", "--sample-duration", "0.05", "--sample-poll", "0.05",
            "--no-return-home",
        ]
    )
    assert rc_drift == 1
    fake_session.stop.assert_called()

    # External controller config drift during sampling turns an otherwise PASS run into exit code 1.
    for mutator, expected_field in (
        (lambda a: setattr(a, "tcp_load", [0.5, [0.0, 0.0, 10.0]]), "tcp_load"),
        (lambda a: setattr(a, "tcp_offset", [0.0, 0.0, 20.0, 0.0, 0.0, 0.0]), "tcp_offset"),
        (lambda a: setattr(a, "world_offset", [5.0, 0.0, 0.0, 0.0, 0.0, 0.0]), "world_offset"),
        (lambda a: setattr(a, "gravity_direction", [0.0, -1.0, 0.0]), "gravity_direction"),
        (lambda a: setattr(a, "is_simulation_robot", True), "simulation_robot"),
        (lambda a: setattr(a, "ft_sensor_is_enable", True), "ft_sensor_enabled"),
        (lambda a: setattr(a.get_report_tau_or_i, "return_value", (0, 1)), "report_tau_or_i"),
        (lambda a: setattr(a, "connected", False), "disconnected"),
    ):
        ok_session = make_mock_real_session()
        ok_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))

        def _sample_and_mutate(*_a, _s=ok_session, _mut=mutator, **_kw):
            _mut(_s.arm)
            return RealRobotSample(q=np.zeros(6), qvel=np.zeros(6), tau=np.zeros(6), settled=True, n_samples=1)

        ok_session.sample_at_hold.side_effect = _sample_and_mutate
        monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, _s=ok_session, **kw: _s)
        monkeypatch.setattr(
            dyn_cli,
            "verify_dynamics_hardware_check",
            lambda *a, _s=ok_session, **kw: verify_dynamics_hardware_check(
                _s.arm, robot="xarm6", confirm_real=True
            ),
        )
        monkeypatch.setattr(
            dyn_cli,
            "build_dynamics_sample",
            lambda pose, sim_sample, **kw: DynamicsSample(
                pose=pose.name, q=np.zeros(6), ee_z_mm=pose.ee_z_mm, settled=True,
                status=ValidationStatus.PASS, n_real_samples=1,
            ),
        )
        capsys.readouterr()
        rc_cfg = dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--no-calibration",
                "--poses", "0", "--sample-duration", "0.05", "--sample-poll", "0.05",
                "--no-return-home",
            ]
        )
        out_cfg = capsys.readouterr().out
        assert rc_cfg == 1
        assert expected_field in out_cfg
        assert "CONTROLLER_CONFIG: FAIL" in out_cfg
    assert isinstance(XArmConnection, type)



def test_m09_dry_run_skips_sn_and_monkeypatch_binds_and_l04_l05_session(monkeypatch, tmp_path):
    """M09-1/M09-4/L04/L05: dry-run skips SN fetch; monkeypatching cli globals works; init KI & print_config."""
    from ufactory_mujoco.dynamics.connection import XArmConnection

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

    # L04: XArmConnection.__init__ disconnects on KeyboardInterrupt.
    ki_arm = make_mock_arm_api()
    ki_arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.connect_xarm_sdk", lambda *a, **kw: ki_arm)
    monkeypatch.setattr(
        "ufactory_mujoco.safety.verify_controller_robot",
        lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    with pytest.raises(KeyboardInterrupt):
        XArmConnection("192.0.2.1", dof=6, robot_key="xarm6")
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


def test_bare_arm_precheck_waits_for_initial_report_and_blocks_late_changes(monkeypatch, tmp_path):
    """Late initial report during precheck or external config change during ensure_ready blocks motion read-only."""
    from types import SimpleNamespace

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.calibration.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.controller_fk.time.sleep", lambda *_a: None)

    class _LateReportArm:
        axis = device_type = 6
        connected = True
        error_code = warn_code = 0
        state = 2
        is_simulation_robot = False
        ft_sensor_is_enable = False
        _first_report_over = False

        def __init__(self, *, late_field: str):
            self._late_field = late_field
            self.tcp_load = [0.0, [0.0, 0.0, 0.0]]
            self.tcp_offset = [0.0] * 6
            self.world_offset = [0.0] * 6
            self.gravity_direction = [0.0, 0.0, -1.0]
            self.currents = [0.0] * 7

        @property
        def reported(self):
            self._first_report_over = True
            if self._late_field == "tcp_load":
                self.tcp_load = [0.8, [0.0, 0.0, 0.0]]
            elif self._late_field == "gravity_direction":
                self.gravity_direction = [0.0, 1.0, 0.0]
            elif self._late_field == "tcp_offset":
                self.tcp_offset = [0.0, 0.0, 25.0, 0.0, 0.0, 0.0]
            elif self._late_field == "world_offset":
                self.world_offset = [0.0, 0.0, 15.0, 0.0, 0.0, 0.0]
            return True

        def get_robot_sn(self):
            return 0, SYNTHETIC_XARM6_SN

        def get_err_warn_code(self):
            return 0, [0, 0]

        def get_state(self):
            return 0, self.state

        def get_report_tau_or_i(self):
            return 0, 0

    args = SimpleNamespace(robot="xarm6", torque_source="estimated")
    for field_name in ("tcp_load", "gravity_direction", "tcp_offset", "world_offset"):
        sess = _init_manual_session(_LateReportArm(late_field=field_name))
        assert dyn_cli._validate_hardware_preconditions(sess, args, [], np.zeros(6)) is False

    # Config change occurring during ensure_ready (after precheck passed) stops controller before any servo move.
    arm_mid = make_mock_arm_api()
    arm_mid.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_mid.motion_enable.return_value = 0
    arm_mid.set_mode.return_value = 0

    def _enable_then_external_change(st=0):
        arm_mid.state = 2 if int(st) == 0 else int(st)
        if int(st) == 0:
            arm_mid.gravity_direction = [0.0, -1.0, 0.0]
        return 0

    arm_mid.set_state.side_effect = _enable_then_external_change
    arm_mid.get_state.side_effect = lambda: (0, arm_mid.state)
    _wire_fake_sdk_session(monkeypatch, arm_mid)
    monkeypatch.setattr(dyn_cli, "fetch_robot_sn_from_ip", lambda _ip: SYNTHETIC_XARM6_SN)

    with pytest.raises(SafetyError, match="controller settings changed before motion start.*gravity_direction"):
        dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
                "--no-calibration", "--poses", "0", "--report", str(tmp_path / "mid_enable_drift.csv"),
            ]
        )
    arm_mid.set_servo_angle.assert_not_called()
    assert arm_mid.state == 4
    arm_mid.disconnect.assert_called_once()
