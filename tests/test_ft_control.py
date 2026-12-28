"""Offline tests of the AI1500 real-controller wrapper and ``ufactory-mujoco ft-sensor`` CLI."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from ufactory_mujoco.ft_control import (
    DEFAULT_ADMITTANCE,
    FT_MODE_ADMITTANCE,
    FT_MODE_FORCE,
    FTAdmittanceParams,
    FTForceControlParams,
    FTLoadOffset,
    XArmFTSensor,
    main,
    validate_collision_rebound_distance,
    validate_collision_thresholds,
)
from ufactory_mujoco.safety import SafetyGateError


class FakeFTArm:
    """Records every SDK call; F/T state follows the commands."""

    axis, device_type, connected = 6, 6, True

    def __init__(self, *, ft_error: int = 0, iden_code: int = 0):
        self.state, self.mode, self.error_code, self.warn_code = 2, 0, 0, 0
        self.ft_mode, self.ft_enabled, self.ft_error, self.iden_code = 0, False, ft_error, iden_code
        self.calls: list[tuple] = []

    def _log(self, name, *args):
        self.calls.append((name, *args))
        return 0

    def names(self):
        return [c[0] for c in self.calls]

    def get_err_warn_code(self):
        return 0, [self.error_code, self.warn_code]

    def get_state(self):
        return 0, self.state

    def motion_enable(self, enable=True):
        return self._log("motion_enable", enable)

    def set_mode(self, mode=0):
        self.mode = mode
        return self._log("set_mode", mode)

    def set_state(self, state=0):
        self.state = 2 if state == 0 else state
        return self._log("set_state", state)

    def get_ft_sensor_error(self):
        self._log("get_ft_sensor_error")
        return 0, self.ft_error

    def get_ft_sensor_mode(self):
        return 0, self.ft_mode

    def get_ft_sensor_config(self):
        return 0, [self.ft_mode, int(self.ft_enabled), 1, 1, 200, 0.6, 0.0, [0.0, 0.0, 0.022], [0.0] * 6]

    def get_ft_sensor_data(self, is_raw=False):
        return 0, [0.1, -0.2, -5.9, 0.01, 0.0, 0.0] if is_raw else [0.0] * 6

    def set_ft_sensor_enable(self, on):
        self.ft_enabled = bool(on)
        return self._log("set_ft_sensor_enable", bool(on))

    def set_ft_sensor_mode(self, mode):
        self.ft_mode = mode
        if mode:
            self.state = 5  # entering an F/T mode leaves the controller in state 5
        return self._log("set_ft_sensor_mode", mode)

    def set_ft_sensor_zero(self):
        return self._log("set_ft_sensor_zero")

    def iden_ft_sensor_load_offset(self):
        self._log("iden_ft_sensor_load_offset")
        return self.iden_code, [0.75, 0.0, 0.0, 48.0, 0.1, 0.2, 0.3, 0.01, 0.02, 0.03]

    def set_ft_sensor_load_offset(self, values, association_setting_tcp_load=False):
        return self._log("set_ft_sensor_load_offset", tuple(values), association_setting_tcp_load)

    def set_ft_sensor_admittance_parameters(self, **kwargs):
        return self._log("set_ft_sensor_admittance_parameters", kwargs)

    def set_ft_sensor_force_parameters(self, **kwargs):
        return self._log("set_ft_sensor_force_parameters", kwargs)

    def set_ft_collision_threshold(self, thresholds):
        return self._log("set_ft_collision_threshold", tuple(thresholds))

    def set_ft_collision_reb_distance(self, distances, is_radian=None):
        return self._log("set_ft_collision_reb_distance", tuple(distances), is_radian)

    def set_ft_collision_rebound(self, on_off):
        return self._log("set_ft_collision_rebound", on_off)

    def set_ft_collision_detection(self, on_off):
        return self._log("set_ft_collision_detection", on_off)

    def disconnect(self):
        self._log("disconnect")


def test_parameter_bounds_follow_sdk_1_18_4():
    FTAdmittanceParams(**{**DEFAULT_ADMITTANCE.__dict__})
    with pytest.raises(ValueError, match="M"):
        FTAdmittanceParams(coord=1, c_axis=(1,) * 6, M=(0.01,) * 6, K=(0.0,) * 6, B=(0.0,) * 6)
    with pytest.raises(ValueError, match="c_axis"):
        FTAdmittanceParams(coord=1, c_axis=(True,) * 6, M=(0.1,) * 3 + (0.002,) * 3, K=(0.0,) * 6, B=(0.0,) * 6)
    with pytest.raises(ValueError, match="kp"):
        FTForceControlParams(coord=1, c_axis=(0, 0, 1, 0, 0, 0), f_ref=(0.0,) * 6, limits=(0.0,) * 6,
                             kp=(0.06,) * 6, ki=(0.0,) * 6, kd=(0.0,) * 6, xe_limit=(10.0,) * 6)
    with pytest.raises(ValueError, match="f_ref"):
        FTForceControlParams(coord=1, c_axis=(0, 0, 1, 0, 0, 0), f_ref=(0.0, 0.0, -250.0, 0.0, 0.0, 0.0),
                             limits=(0.0,) * 6, kp=(0.001,) * 6, ki=(0.0,) * 6, kd=(0.0,) * 6, xe_limit=(10.0,) * 6)
    validate_collision_thresholds((5.0, 5.0, 5.0, 0.1, 0.1, 0.1))
    with pytest.raises(ValueError):
        validate_collision_thresholds((4.0, 5.0, 5.0, 0.1, 0.1, 0.1))
    with pytest.raises(ValueError):
        validate_collision_rebound_distance((2.0, 2.0, 2.0, 1.0, 1.0, 1.0))  # 1 rad > 50 deg
    assert FTLoadOffset.from_sdk_list([0.6, 0, 0, 22, *(0.0,) * 6]).to_sdk_list()[:4] == [0.6, 0.0, 0.0, 22.0]
    with pytest.raises(ValueError):
        XArmFTSensor(FakeFTArm(), robot="lite6")


def test_read_only_queries_never_touch_the_error_register_or_the_arm():
    arm = FakeFTArm()
    sensor = XArmFTSensor(arm, robot="xarm6")
    status = sensor.read_status()
    assert status["mode"] == 0 and status["enabled"] is False
    assert sensor.read_wrench()["source"] == "hardware"
    assert arm.calls == [] and arm.state == 2


def test_active_paths_need_confirmation_and_a_healthy_sensor():
    arm = FakeFTArm()
    sensor = XArmFTSensor(arm, robot="xarm6")
    for call in (lambda: sensor.identify_load_offset(),
                 lambda: sensor.set_mode(FT_MODE_FORCE),
                 lambda: sensor.admittance_session(DEFAULT_ADMITTANCE).__enter__()):
        with pytest.raises(SafetyGateError, match="confirm_real"):
            call()
    assert arm.calls == []
    faulty = FakeFTArm(ft_error=66)
    with pytest.raises(SafetyGateError, match="66"):
        XArmFTSensor(faulty).set_mode(FT_MODE_ADMITTANCE, confirm_real=True)
    assert "set_ft_sensor_mode" not in faulty.names()
    with pytest.raises(SafetyGateError, match="code 10"):
        XArmFTSensor(FakeFTArm(iden_code=10)).identify_load_offset(confirm_real=True)


def test_mode_switch_prepares_the_arm_and_restores_state():
    arm = FakeFTArm()
    XArmFTSensor(arm).set_mode(FT_MODE_ADMITTANCE, confirm_real=True)
    names = arm.names()
    assert names[names.index("get_ft_sensor_error"):] == [
        "get_ft_sensor_error", "motion_enable", "set_mode", "set_state", "set_ft_sensor_mode", "set_state"]
    assert arm.state == 2


def test_sessions_always_end_in_mode_zero():
    arm = FakeFTArm()
    sensor = XArmFTSensor(arm, robot="uf850")
    with pytest.raises(RuntimeError, match="operator"):
        with sensor.force_control_session(FTForceControlParams(
                coord=1, c_axis=(0, 0, 1, 0, 0, 0), f_ref=(0.0, 0.0, -2.0, 0.0, 0.0, 0.0), limits=(0.0,) * 6,
                kp=(0.001,) * 6, ki=(0.0,) * 6, kd=(0.0,) * 6, xe_limit=(10.0,) * 6),
                confirm_real=True, zero_on_enter=True, disable_on_exit=True):
            raise RuntimeError("operator abort")
    modes = [c[1] for c in arm.calls if c[0] == "set_ft_sensor_mode"]
    assert modes == [FT_MODE_FORCE, 0]
    assert arm.ft_mode == 0 and arm.ft_enabled is False
    assert "set_ft_sensor_zero" in arm.names()


def test_load_identification_applies_without_touching_tcp_load():
    arm = FakeFTArm()
    sensor = XArmFTSensor(arm)
    offset = sensor.identify_load_offset(confirm_real=True)
    assert offset.mass_kg == pytest.approx(0.75)
    sensor.set_load_offset(offset)
    assert arm.calls[-1][2] is False


def test_cli_refuses_before_connecting_and_reports_json(capsys):
    def never(_ip):
        raise AssertionError("connected")

    assert main(["identify-load", "--robot", "xarm6", "--ip", "192.0.2.1"], connect=never) == 2
    assert main(["status", "--robot", "xarm6"], connect=never) == 2  # no IP
    arm = FakeFTArm()
    with patch("ufactory_mujoco.ft_control.time.sleep", return_value=None):
        assert main(["status", "--robot", "xarm6", "--ip", "192.0.2.1", "--json"], connect=lambda _ip: arm) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"]["mode"] == 0 and len(out["samples"]) == 1
    assert arm.names()[-1] == "disconnect"
    wrong = FakeFTArm()
    wrong.device_type = 12  # a UF850 controller answering for --robot xarm6
    assert main(["status", "--robot", "xarm6", "--ip", "192.0.2.1"], connect=lambda _ip: wrong) == 1
    assert wrong.names() == ["disconnect"]


def test_p2_24_warning_policy_zero_health_and_cleanup_resilience():
    """P2-24: only read_mode/stop_force_mode allow warning code 2; zero skips F/T err; session preserves primary exc."""
    arm = FakeFTArm()
    arm.get_ft_sensor_mode = lambda: (2, 1)  # type: ignore[method-assign]
    sensor = XArmFTSensor(arm)
    assert sensor.read_mode() == 1

    # Mutating commands still fail closed on warning code 2.
    arm.set_ft_sensor_enable = lambda enable=True: 2  # type: ignore[method-assign]
    with pytest.raises(SafetyGateError, match="code 2"):
        sensor.set_enable(True)

    # zero() checks controller health without calling get_ft_sensor_error (which drops state 2 -> 5 on v2.8.0).
    arm2 = FakeFTArm()
    sensor2 = XArmFTSensor(arm2)
    with patch("ufactory_mujoco.ft_control.time.sleep", return_value=None):
        sensor2.zero(settle_s=0.0)
    assert "get_ft_sensor_error" not in arm2.names()
    assert "set_ft_sensor_zero" in arm2.names()

    # stop_force_mode still calls set_ft_sensor_enable(False) when set_ft_sensor_mode(0) fails.
    arm3 = FakeFTArm()
    arm3.set_ft_sensor_mode = lambda mode=0: (arm3._log("set_ft_sensor_mode", mode), 99)[1]  # type: ignore[method-assign]
    arm3.set_ft_sensor_enable = lambda enable=True: (arm3._log("set_ft_sensor_enable", enable), 0)[1]  # type: ignore[method-assign]
    with pytest.raises(SafetyGateError, match="code 99"):
        XArmFTSensor(arm3).stop_force_mode(disable_sensor=True)
    assert "set_ft_sensor_enable" in arm3.names()

    # _session preserves primary exception even when cleanup stop_force_mode also raises.
    arm4 = FakeFTArm()
    sensor4 = XArmFTSensor(arm4)

    def _boom_mode(mode=0):
        arm4._log("set_ft_sensor_mode", mode)
        return 0 if mode != 0 else 88

    arm4.set_ft_sensor_mode = _boom_mode  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="primary failure") as exc_info:
        with patch("ufactory_mujoco.ft_control.time.sleep", return_value=None):
            with sensor4.admittance_session(DEFAULT_ADMITTANCE, confirm_real=True):
                raise RuntimeError("primary failure")
    assert any("cleanup stop_force_mode failed" in n for n in getattr(exc_info.value, "__notes__", []))


def test_set_mode_allows_in_motion_state_1_and_rejects_paused_or_stopped():
    """Active F/T force/admittance modes can transition directly to state 1 (in motion) after set_state(0)."""
    arm_motion = FakeFTArm()

    def _set_state_motion(state=0):
        # First set_state(0) (from prepare_arm_for_motion) enters state 2; after set_ft_sensor_mode(2), enters 1.
        arm_motion.state = (1 if arm_motion.ft_mode != 0 else 2) if state == 0 else state
        return arm_motion._log("set_state", state)

    arm_motion.set_state = _set_state_motion  # type: ignore[method-assign]
    with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
        XArmFTSensor(arm_motion).set_mode(FT_MODE_FORCE, confirm_real=True)
    assert arm_motion.state == 1 and arm_motion.ft_mode == FT_MODE_FORCE

    for bad_state in (3, 4, 5):
        arm_bad = FakeFTArm()

        def _set_state_bad(state=0, _bad=bad_state, _arm=arm_bad):
            _arm.state = (_bad if _arm.ft_mode != 0 else 2) if state == 0 else state
            return _arm._log("set_state", state)

        arm_bad.set_state = _set_state_bad  # type: ignore[method-assign]
        with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
            with pytest.raises(SafetyGateError, match=f"state={bad_state}"):
                XArmFTSensor(arm_bad).set_mode(FT_MODE_FORCE, confirm_real=True)
        assert ("set_state", 4) in arm_bad.calls
        assert arm_bad.state == 4


def test_configure_collision_detection_validation_and_error_handling():
    """Z10: validate all args before first write, halt on partial write failure, and propagate errors."""
    valid_thresh = (5.0, 5.0, 5.0, 0.1, 0.1, 0.1)
    valid_dist = (2.0, 2.0, 2.0, 0.1, 0.1, 0.1)

    # 1. Valid full and partial calls write in the exact SDK order.
    arm_full = FakeFTArm()
    XArmFTSensor(arm_full).configure_collision_detection(
        enabled=True,
        thresholds=valid_thresh,
        rebound=True,
        rebound_distance=valid_dist,
        is_radian=True,
    )
    assert arm_full.names() == [
        "set_ft_collision_threshold",
        "set_ft_collision_reb_distance",
        "set_ft_collision_rebound",
        "set_ft_collision_detection",
    ]
    assert arm_full.calls[1] == ("set_ft_collision_reb_distance", valid_dist, True)

    arm_partial = FakeFTArm()
    XArmFTSensor(arm_partial).configure_collision_detection(enabled=False)
    assert arm_partial.calls == [("set_ft_collision_detection", False)]

    # 2. Invalid thresholds or invalid rebound_distance (even paired with valid thresholds) refuse before first write.
    for kwargs in (
        {"thresholds": (5.0, 5.0)},
        {"thresholds": (4.0, 5.0, 5.0, 0.1, 0.1, 0.1)},
        {"thresholds": (True, 5.0, 5.0, 0.1, 0.1, 0.1)},
        {"thresholds": (5.0, 5.0, float("nan"), 0.1, 0.1, 0.1)},
        {
            "thresholds": valid_thresh,
            "rebound_distance": (2.0, 2.0, 2.0, 1.0, 1.0, 1.0),
            "rebound": True,
            "enabled": True,
        },
        {"thresholds": valid_thresh, "rebound_distance": (2.0, 2.0, 2.0, float("nan"), 0.1, 0.1)},
    ):
        arm_invalid = FakeFTArm()
        with pytest.raises(ValueError):
            XArmFTSensor(arm_invalid).configure_collision_detection(**kwargs)
        assert arm_invalid.calls == [], f"kwargs={kwargs} wrote before validation failed"

    # 3. Non-zero SDK return code on intermediate call fails closed and stops remaining writes.
    arm_fail_code = FakeFTArm()
    arm_fail_code.set_ft_collision_rebound = (  # type: ignore[method-assign]
        lambda on_off: (arm_fail_code._log("set_ft_collision_rebound", on_off), 19)[1]
    )
    with pytest.raises(SafetyGateError, match="code 19"):
        XArmFTSensor(arm_fail_code).configure_collision_detection(
            enabled=True,
            thresholds=valid_thresh,
            rebound=True,
            rebound_distance=valid_dist,
        )
    assert arm_fail_code.names() == [
        "set_ft_collision_threshold",
        "set_ft_collision_reb_distance",
        "set_ft_collision_rebound",
    ]
    assert "set_ft_collision_detection" not in arm_fail_code.names()

    # 4. SDK exception propagates cleanly and halts later writes.
    arm_boom = FakeFTArm()

    def _boom_dist(distances, is_radian=None):
        arm_boom._log("set_ft_collision_reb_distance", tuple(distances), is_radian)
        raise RuntimeError("modbus link down")

    arm_boom.set_ft_collision_reb_distance = _boom_dist  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="modbus link down"):
        XArmFTSensor(arm_boom).configure_collision_detection(
            enabled=True,
            thresholds=valid_thresh,
            rebound=False,
            rebound_distance=valid_dist,
        )
    assert arm_boom.names() == ["set_ft_collision_threshold", "set_ft_collision_reb_distance"]


def test_m01_identify_load_strict_code_and_interrupt_stop():
    """M01: non-int SDK codes raise SafetyGateError and exceptions/interrupts stop the controller."""
    for bad_raw in ((None, []), (True, []), ("10", []), ()):
        arm = FakeFTArm()
        arm.iden_ft_sensor_load_offset = lambda _raw=bad_raw: _raw  # type: ignore[method-assign]
        with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
            with pytest.raises(SafetyGateError):
                XArmFTSensor(arm).identify_load_offset(confirm_real=True)

    for exc_cls in (RuntimeError, KeyboardInterrupt):
        arm = FakeFTArm()

        def _boom(_exc_cls=exc_cls):
            raise _exc_cls("aborted")

        arm.iden_ft_sensor_load_offset = _boom  # type: ignore[method-assign]
        with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
            with pytest.raises(exc_cls):
                XArmFTSensor(arm).identify_load_offset(confirm_real=True)
        assert ("set_state", 4) in arm.calls


def test_m01_set_mode_partial_failure_reverts_mode_and_stops():
    """M01: failing set_state(0)/verify_ready_state after set_ft_sensor_mode(1|2) stops and reverts to mode 0."""
    for mode in (FT_MODE_ADMITTANCE, FT_MODE_FORCE):
        arm = FakeFTArm()
        orig_set_state = arm.set_state

        def _fail_after_mode(state=0, _arm=arm, _orig=orig_set_state):
            if _arm.ft_mode != 0 and state == 0:
                _arm._log("set_state", state)
                raise RuntimeError("set_state failed")
            return _orig(state)

        arm.set_state = _fail_after_mode  # type: ignore[method-assign]
        with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
            with pytest.raises(RuntimeError, match="set_state failed"):
                XArmFTSensor(arm).set_mode(mode, confirm_real=True)
        assert ("set_state", 4) in arm.calls
        assert ("set_ft_sensor_mode", 0) in arm.calls
        assert arm.ft_mode == 0

    arm_ki = FakeFTArm()
    orig_ki_state = arm_ki.set_state

    def _ki_after_mode(state=0):
        if arm_ki.ft_mode != 0 and state == 0:
            arm_ki._log("set_state", state)
            raise KeyboardInterrupt
        return orig_ki_state(state)

    arm_ki.set_state = _ki_after_mode  # type: ignore[method-assign]
    with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
        with pytest.raises(KeyboardInterrupt):
            XArmFTSensor(arm_ki).set_mode(FT_MODE_FORCE, confirm_real=True)
    assert ("set_state", 4) in arm_ki.calls
    assert ("set_ft_sensor_mode", 0) in arm_ki.calls


def test_m01_session_and_cli_active_stop_guarantees():
    """M01: _session and CLI active commands send set_state(4) on failure/interrupt; status does not."""
    arm_sess = FakeFTArm()
    arm_sess.set_ft_sensor_mode = (  # type: ignore[method-assign]
        lambda mode: (
            arm_sess._log("set_ft_sensor_mode", mode),
            setattr(arm_sess, "ft_mode", mode),
            9 if mode == 0 else 0,
        )[2]
    )
    with patch("ufactory_mujoco.safety.time.sleep", return_value=None), patch(
        "ufactory_mujoco.ft_control.time.sleep", return_value=None
    ):
        with pytest.raises(SafetyGateError, match="code 9"):
            with XArmFTSensor(arm_sess).admittance_session(DEFAULT_ADMITTANCE, confirm_real=True):
                pass
    assert ("set_state", 4) in arm_sess.calls

    for cmd in ("identify-load", "admittance-test", "force-test"):
        for exc_cls, expect_raise in ((RuntimeError, False), (KeyboardInterrupt, True)):
            arm_cli = FakeFTArm()
            events: list[str] = []
            orig_set_state = arm_cli.set_state
            arm_cli.set_state = lambda state=0, _ev=events, _orig=orig_set_state: (  # type: ignore[method-assign]
                _ev.append(f"set_state:{state}"),
                _orig(state),
            )[1]
            arm_cli.disconnect = lambda _ev=events: _ev.append("disconnect")  # type: ignore[method-assign]

            def _boom_run(_args, _arm, _exc_cls=exc_cls):
                raise _exc_cls("cli boom")

            with patch("ufactory_mujoco.ft_control._run", _boom_run):
                argv = [cmd, "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real"]
                if expect_raise:
                    with pytest.raises(KeyboardInterrupt):
                        main(argv, connect=lambda _ip, _a=arm_cli: _a)
                else:
                    assert main(argv, connect=lambda _ip, _a=arm_cli: _a) == 1
            assert "set_state:4" in events
            assert events.index("set_state:4") < events.index("disconnect")

    arm_ro = FakeFTArm()
    ro_events: list[str] = []
    arm_ro.set_state = lambda state=0: ro_events.append(f"set_state:{state}") or 0  # type: ignore[method-assign]
    arm_ro.disconnect = lambda: ro_events.append("disconnect")  # type: ignore[method-assign]
    with patch("ufactory_mujoco.ft_control._run", side_effect=RuntimeError("read failed")):
        assert main(["status", "--robot", "xarm6", "--ip", "192.0.2.1"], connect=lambda _ip: arm_ro) == 1
    assert "set_state:4" not in ro_events
    assert "disconnect" in ro_events


def test_b01_wrong_controller_model_sends_zero_writes_including_stop():
    """B01: model/axis mismatch on a motion command must NOT send set_state(4) to the wrong controller."""
    wrong = FakeFTArm()
    wrong.axis = 7
    wrong.device_type = 7
    assert (
        main(
            ["force-test", "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real"],
            connect=lambda _ip: wrong,
        )
        == 1
    )
    assert wrong.names() == ["disconnect"]


def test_b02_identify_load_and_set_mode_timeout_exception_reject_and_stop_failure():
    """B02: distinguish timeout (3), exception, explicit rejection, and non-zero/raising _safe_stop."""
    # identify_load_offset: timeout (3) triggers _safe_stop and preserves original error + stop note.
    arm_tout = FakeFTArm()
    arm_tout.iden_ft_sensor_load_offset = lambda: (3, [])  # type: ignore[method-assign]
    arm_tout.set_state = lambda state=0: (arm_tout._log("set_state", state), -7 if state == 4 else 0)[1]  # type: ignore[method-assign]
    with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
        with pytest.raises(SafetyGateError, match="outcome unknown") as ei:
            XArmFTSensor(arm_tout).identify_load_offset(confirm_real=True)
    assert ("set_state", 4) in arm_tout.calls
    assert any("non-zero/invalid code: -7" in n for n in getattr(ei.value, "__notes__", []))

    # identify_load_offset: explicit rejection (code 10) raises without calling STOP.
    arm_rej = FakeFTArm(iden_code=10)
    with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
        with pytest.raises(SafetyGateError, match="code 10"):
            XArmFTSensor(arm_rej).identify_load_offset(confirm_real=True)
    assert ("set_state", 4) not in arm_rej.calls

    # identify_load_offset: exception triggers _safe_stop and preserves stop note if STOP raises.
    arm_exc = FakeFTArm()

    def _boom_iden():
        raise TimeoutError("link dropped")

    def _boom_stop(state=0):
        arm_exc._log("set_state", state)
        if state == 4:
            raise OSError("stop failed")
        return 0

    arm_exc.iden_ft_sensor_load_offset = _boom_iden  # type: ignore[method-assign]
    arm_exc.set_state = _boom_stop  # type: ignore[method-assign]
    with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
        with pytest.raises(TimeoutError, match="link dropped") as ei2:
            XArmFTSensor(arm_exc).identify_load_offset(confirm_real=True)
    assert ("set_state", 4) in arm_exc.calls
    assert any("stop failed" in n for n in getattr(ei2.value, "__notes__", []))

    # set_mode(2): timeout (3) stops and attempts revert to mode 0; explicit reject (code 9) does neither.
    arm_m_tout = FakeFTArm()
    arm_m_tout.set_ft_sensor_mode = lambda m: (arm_m_tout._log("set_ft_sensor_mode", m), 3 if m == 2 else 0)[1]  # type: ignore[method-assign]
    arm_m_tout.set_state = lambda state=0: (arm_m_tout._log("set_state", state), 5 if state == 4 else 0)[1]  # type: ignore[method-assign]
    with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
        with pytest.raises(SafetyGateError, match="set_ft_sensor_mode\\(2\\)") as ei3:
            XArmFTSensor(arm_m_tout).set_mode(FT_MODE_FORCE, confirm_real=True)
    assert ("set_state", 4) in arm_m_tout.calls
    assert ("set_ft_sensor_mode", 0) in arm_m_tout.calls
    assert any("non-zero/invalid code: 5" in n for n in getattr(ei3.value, "__notes__", []))

    arm_m_exc = FakeFTArm()

    def _exc_mode(m):
        arm_m_exc._log("set_ft_sensor_mode", m)
        if m == 2:
            raise RuntimeError("mode boom")
        return 0

    arm_m_exc.set_ft_sensor_mode = _exc_mode  # type: ignore[method-assign]
    with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
        with pytest.raises(RuntimeError, match="mode boom"):
            XArmFTSensor(arm_m_exc).set_mode(FT_MODE_FORCE, confirm_real=True)
    assert ("set_state", 4) in arm_m_exc.calls
    assert ("set_ft_sensor_mode", 0) in arm_m_exc.calls

    arm_m_rej = FakeFTArm()
    arm_m_rej.set_ft_sensor_mode = lambda m: (arm_m_rej._log("set_ft_sensor_mode", m), 9)[1]  # type: ignore[method-assign]
    with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
        with pytest.raises(SafetyGateError, match="set_ft_sensor_mode\\(2\\)"):
            XArmFTSensor(arm_m_rej).set_mode(FT_MODE_FORCE, confirm_real=True)
    assert ("set_state", 4) not in arm_m_rej.calls
    assert ("set_ft_sensor_mode", 0) not in arm_m_rej.calls


def test_a03_stream_respects_monotonic_deadline_for_low_rate_and_slow_reads():
    """A03: low sampling rate (0.01 Hz), slow first read, and duration=0 never exceed requested active duration."""
    from _helpers import FakeClock

    import ufactory_mujoco.ft_control as ft_mod

    for cmd in ("force-test", "admittance-test"):
        clock = FakeClock()
        arm = FakeFTArm()
        mode_times: list[tuple[int, float]] = []
        orig_mode = arm.set_ft_sensor_mode

        def _record_mode(mode, _orig=orig_mode, _mt=mode_times, _clk=clock):
            _mt.append((mode, _clk.now))
            return _orig(mode)

        arm.set_ft_sensor_mode = _record_mode  # type: ignore[method-assign]
        with patch.object(ft_mod, "time", clock), patch("ufactory_mujoco.safety.time.sleep", return_value=None):
            argv = [
                cmd, "--robot", "xarm6", "--ip", "192.0.2.1",
                "--duration", "2", "--rate-hz", "0.01", "--confirm-real",
            ]
            rc = main(argv, connect=lambda _ip, _a=arm: _a)
        assert rc == 0
        assert mode_times[-1][0] == 0
        assert mode_times[-1][1] - mode_times[0][1] == pytest.approx(2.0, abs=1e-6)

    # Slow first read exceeding duration exits immediately without extra reads or sleeps.
    clock_slow = FakeClock()
    arm_slow = FakeFTArm()
    read_count = {"n": 0}
    orig_get_ft = arm_slow.get_ft_sensor_data

    def _slow_read(*args, **kwargs):
        read_count["n"] += 1
        clock_slow.now += 2.5
        return orig_get_ft(*args, **kwargs)

    arm_slow.get_ft_sensor_data = _slow_read  # type: ignore[method-assign]
    with patch.object(ft_mod, "time", clock_slow):
        samples = ft_mod._stream(XArmFTSensor(arm_slow), duration_s=2.0, rate_hz=20.0)
    assert len(samples) == 1 and read_count["n"] == 2  # one read_wrench() = raw + ext query

    # Zero duration takes exactly one sample without sleeping.
    clock_zero = FakeClock()
    with patch.object(ft_mod, "time", clock_zero):
        samples0 = ft_mod._stream(XArmFTSensor(FakeFTArm()), duration_s=0.0, rate_hz=0.01)
    assert len(samples0) == 1 and clock_zero.now == 0.0


def test_a04_strict_identity_refuses_unmapped_or_unreadable_models_with_zero_writes():
    """A04: all ft-sensor commands refuse unmapped/unreadable device_type with zero writes (not even STOP)."""
    for unmapped in (None, 0, 8, 11, 13, 99):
        for argv in (
            ["force-test", "--robot", "xarm6", "--ip", "192.0.2.1", "--duration", "0", "--confirm-real"],
            ["status", "--robot", "xarm6", "--ip", "192.0.2.1"],
        ):
            arm = FakeFTArm()
            arm.device_type = unmapped
            assert main(argv, connect=lambda _ip, _a=arm: _a) == 1
            assert arm.names() == ["disconnect"]


def test_a05_protocol_and_func_mismatch_codes_trigger_stop_and_mode_revert():
    """A05: SDK codes 1-8 and 11 (including 6=ERR_PROT, 7=ERR_FUN) are uncertain and trigger STOP + mode 0."""
    for uncertain_code in (1, 2, 3, 4, 5, 6, 7, 8, 11, -1):
        arm_id = FakeFTArm(iden_code=uncertain_code)
        with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
            with pytest.raises(SafetyGateError):
                XArmFTSensor(arm_id).identify_load_offset(confirm_real=True)
        assert ("set_state", 4) in arm_id.calls

        arm_m = FakeFTArm()
        arm_m.set_ft_sensor_mode = (  # type: ignore[method-assign]
            lambda m, _c=uncertain_code, _a=arm_m: (_a._log("set_ft_sensor_mode", m), _c if m != 0 else 0)[1]
        )
        with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
            with pytest.raises(SafetyGateError):
                XArmFTSensor(arm_m).set_mode(FT_MODE_FORCE, confirm_real=True)
        assert ("set_state", 4) in arm_m.calls
        assert ("set_ft_sensor_mode", 0) in arm_m.calls

    for reject_code in (9, 10, 12):
        arm_id_r = FakeFTArm(iden_code=reject_code)
        with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
            with pytest.raises(SafetyGateError):
                XArmFTSensor(arm_id_r).identify_load_offset(confirm_real=True)
        assert ("set_state", 4) not in arm_id_r.calls

        arm_m_r = FakeFTArm()
        arm_m_r.set_ft_sensor_mode = (  # type: ignore[method-assign]
            lambda m, _c=reject_code, _a=arm_m_r: (_a._log("set_ft_sensor_mode", m), _c if m != 0 else 0)[1]
        )
        with patch("ufactory_mujoco.safety.time.sleep", return_value=None):
            with pytest.raises(SafetyGateError):
                XArmFTSensor(arm_m_r).set_mode(FT_MODE_FORCE, confirm_real=True)
        assert ("set_state", 4) not in arm_m_r.calls
        assert ("set_ft_sensor_mode", 0) not in arm_m_r.calls


def test_direct_sdk_handle_enforces_version_and_model_gates_before_writes():
    """08: Direct SDK handles (and user subclasses) check SDK >= 1.18.20 and controller model before writing."""
    from ufactory_mujoco import _sdk

    FakeSdkBase = type("FakeSdkBase", (FakeFTArm,), {"__module__": "xarm.wrapper.xarm_api"})

    class UserSdkArm(FakeSdkBase):
        pass

    # 1) Old SDK version is rejected before any F/T write (while read-only status stays read-only).
    old_arm = UserSdkArm()
    with patch.object(_sdk, "installed_xarm_sdk_version", return_value="1.18.19"):
        sensor_old = XArmFTSensor(old_arm, robot="xarm6")
        assert sensor_old.read_status()["mode"] == 0
        with pytest.raises(SafetyGateError, match="1.18.19 is unsupported"):
            sensor_old.set_enable(True)
    assert old_arm.calls == []

    # 2) Model mismatch (xArm7 or UF850 handle passed with robot='xarm6') is rejected with zero writes.
    mismatch_arm = UserSdkArm()
    mismatch_arm.axis = 7
    mismatch_arm.device_type = 7
    with patch.object(_sdk, "installed_xarm_sdk_version", return_value="1.18.20"):
        with pytest.raises(SafetyGateError, match="does not match xarm6"):
            XArmFTSensor(mismatch_arm, robot="xarm6").set_enable(True)
    assert mismatch_arm.calls == []

    uf850_arm = UserSdkArm()
    uf850_arm.axis = 6
    uf850_arm.device_type = 12
    with patch.object(_sdk, "installed_xarm_sdk_version", return_value="1.18.20"):
        with pytest.raises(SafetyGateError, match="controller reports uf850"):
            XArmFTSensor(uf850_arm, robot="xarm6").set_enable(True)
    assert uf850_arm.calls == []

    # 3) Omitting robot= on a real Lite 6 SDK handle still rejects F/T writes before touching the controller.
    lite_arm = UserSdkArm()
    lite_arm.axis = 6
    lite_arm.device_type = 9
    with patch.object(_sdk, "installed_xarm_sdk_version", return_value="1.18.20"):
        with pytest.raises(SafetyGateError, match="lite6 does not support"):
            XArmFTSensor(lite_arm).set_enable(True)
    assert lite_arm.calls == []
