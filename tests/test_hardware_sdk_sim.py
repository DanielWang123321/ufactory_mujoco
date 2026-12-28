"""Offline FK/IK validation, sdk-sim replay evidence v2, and simulation cleanup safety tests."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
from _helpers import (
    SYNTHETIC_XARM6_SN,
    FakeXArmAPI,
    synthetic_calibration_path,
)
from _helpers import (
    instant_tcp_offset_settled as _instant_tcp_offset_settled,
)
from _helpers import (
    write_nominal_calibration_yaml as _nominal_calibration_yaml,
)

from ufactory_mujoco import (
    CollisionChecker,
    JointTrajectory,
    SafetyGateError,
    XArmRobot,
    fk_pose,
)
from ufactory_mujoco.calibration import (
    read_tcp_offset,
)
from ufactory_mujoco.calibration import (
    read_tcp_offset_settled as _orig_read_tcp_offset_settled,
)
from ufactory_mujoco.kinematics_validation import validate_fk_ik_with_controller
from ufactory_mujoco.robots import model_dir
from ufactory_mujoco.safety import (
    READY_SETTLE_S,
    REPORT_STATE_DECEL_STOP,
    are_motors_enabled,
    authorize_controller_sim,
    authorize_real_motion,
    prepare_arm_for_motion,
    run_sdk_simulation,
    verify_ready_state,
)

ROOT = Path(__file__).resolve().parent.parent
SN = SYNTHETIC_XARM6_SN
CALIB_PATH = synthetic_calibration_path("xarm6", serial_number=SN)


def tearDownModule() -> None:
    FakeXArmAPI.clear_shared_model_cache()


class KinematicsAndSdkSimValidationTests(unittest.TestCase):
    def test_fk_ik_validation_with_controller_is_read_only_and_passes(self):
        fake = FakeXArmAPI()
        report = validate_fk_ik_with_controller(fake, robot="xarm6", calibration=CALIB_PATH)
        self.assertTrue(report["passed"], report["failures"])
        self.assertEqual(report["serial_number"], SN)
        self.assertLess(report["max_fk_pos_error_mm"], 1e-3)
        self.assertLess(report["max_ik_pos_error_mm"], 1.0)
        self.assertEqual(fake.motion_calls, [])

    def test_fk_ik_validation_settles_tcp_offset_and_uses_geodesic_rpy(self):
        from ufactory_mujoco.kinematics_validation import _rpy_geodesic_diff_deg

        # Equivalent extrinsic XYZ branches at pitch=+pi/2 gimbal lock must have zero geodesic error.
        self.assertLess(
            _rpy_geodesic_diff_deg(np.array([1.2, np.pi * 0.5, -0.5]), np.array([1.7, np.pi * 0.5, 0.0])),
            1e-9,
        )

        # Transient all-zero tcp_offset on initial connect waits for settled offset instead of failing FK.
        settled_fake = FakeXArmAPI()
        readings = iter([[0.0] * 6, [0.0, 0.0, 172.0, 0.0, 0.0, 0.0], [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]])
        orig_type = type(settled_fake)

        class _SettlingFake(orig_type):  # type: ignore[misc,valid-type]
            @property
            def tcp_offset(self):
                return next(readings, [0.0, 0.0, 172.0, 0.0, 0.0, 0.0])

            @tcp_offset.setter
            def tcp_offset(self, value):
                self._settled_val = value

        flaky = _SettlingFake()
        with patch("ufactory_mujoco.calibration.time.sleep", return_value=None):
            report = validate_fk_ik_with_controller(
                flaky, robot="xarm6", calibration=CALIB_PATH, settle_timeout_s=1.0
            )
        self.assertTrue(report["passed"], report["failures"])
        np.testing.assert_allclose(report["tcp_offset_mm_rad"], [0.0, 0.0, 172.0, 0.0, 0.0, 0.0])

    def test_sdk_simulation_replays_stream_restores_mode_and_checks_zero_physical_drift(self):
        fake = FakeXArmAPI()
        physical_before = fake.physical_q[:6].copy()
        checker = CollisionChecker(model_dir("xarm6") / "scene.xml", ignore_pairs=[("link_base", "world")])
        shadow = np.linspace(
            np.zeros(6),
            np.array([0.0, -0.8, -1.2, 1.0, 0.3, 0.0]),
            8,
        )
        evidence = run_sdk_simulation(
            fake,
            robot="xarm6",
            calibration=CALIB_PATH,
            shadow_joint_stream_rad=shadow,
            checker=checker,
            preflight_ok=True,
            cycles=1,
            step_dt_s=0.0,
        )
        self.assertTrue(evidence.passed, evidence.failures)
        self.assertFalse(fake.is_simulation_robot)
        self.assertEqual(evidence.samples, 8)
        self.assertEqual(evidence.physical_joint_drift_rad, 0.0)
        np.testing.assert_array_equal(fake.physical_q[:6], physical_before)

    def test_sdk_simulation_always_cleans_up_on_midstream_error(self):
        fake = FakeXArmAPI()

        def fail_servo_j(*args, **kwargs):
            del args, kwargs
            return 9

        fake.set_servo_angle_j = fail_servo_j
        checker = CollisionChecker(model_dir("xarm6") / "scene.xml", ignore_pairs=[("link_base", "world")])
        shadow = np.zeros((4, 6))
        with self.assertRaisesRegex(SafetyGateError, "set_servo_angle_j failed"):
            run_sdk_simulation(
                fake,
                robot="xarm6",
                calibration=CALIB_PATH,
                shadow_joint_stream_rad=shadow,
                checker=checker,
                preflight_ok=True,
                cycles=1,
                step_dt_s=0.0,
            )
        self.assertFalse(fake.is_simulation_robot)
        self.assertEqual(fake.state, 4)

    def test_servo_step_trajectory_guards_and_exception_stop(self):
        fake = FakeXArmAPI()
        approval = authorize_real_motion(
            fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
        )
        with XArmRobot(
            robot="xarm6",
            gripper="gripper_g2",
            calibration=CALIB_PATH,
            read_only=True,
            arm_api=fake,
        ) as ro_robot:
            _ = ro_robot.get_gripper_position()
            self.assertIn(("get_gripper_position", (("check_baud", False),)), fake.calls)

        with XArmRobot(
            robot="xarm6",
            gripper="gripper_g2",
            calibration=CALIB_PATH,
            read_only=False,
            approval=approval,
            arm_api=fake,
            max_joint_speed_rad_s=1.0,
        ) as robot:
            q_now = robot.get_joint_positions()
            # Large servo jump rejected
            with self.assertRaisesRegex(SafetyGateError, "step delta"):
                robot.set_joint_positions(q_now + np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0]))
            # Out-of-range joint rejected
            with self.assertRaisesRegex(ValueError, "joint limits"):
                robot.move_joints(np.full(6, 9.0), duration=1.0)
            # Small servo step allowed
            robot.set_joint_positions(q_now + np.array([0.02, 0.0, 0.0, 0.0, 0.0, 0.0]))

            q_cur = robot.get_joint_positions()
            # Trajectory starting far from q_cur rejected
            far_traj = JointTrajectory(
                np.array([0.0, 0.1]),
                np.vstack([q_cur + 0.3, q_cur + 0.32]),
                np.zeros((2, 6)),
                np.zeros((2, 6)),
            )
            with self.assertRaisesRegex(SafetyGateError, "start error"):
                robot.execute_trajectory(far_traj)

            # Discontinuous / overspeed trajectory rejected before servo_j
            jump_traj = JointTrajectory(
                np.array([0.0, 0.002]),
                np.vstack([q_cur, q_cur + np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])]),
                np.zeros((2, 6)),
                np.zeros((2, 6)),
            )
            with self.assertRaisesRegex(SafetyGateError, "peak joint speed"):
                robot.execute_trajectory(jump_traj)

        # Unhandled exception inside context manager sends STOP (state=4) before disconnect
        fake2 = FakeXArmAPI()
        approval2 = authorize_real_motion(
            fake2, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
        )
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with XArmRobot(
                robot="xarm6",
                calibration=CALIB_PATH,
                read_only=False,
                approval=approval2,
                arm_api=fake2,
            ):
                raise RuntimeError("boom")
        self.assertIn(("set_state", (4,)), fake2.calls)

    def test_prepare_mode_verifies_ready_state_via_get_state(self):
        # Pre-check accepts initial state=4/5; post-enable staying in state=4 or 5 fails closed and latches STOP
        for bad_post_state in (4, REPORT_STATE_DECEL_STOP):
            fake = FakeXArmAPI()
            approval = authorize_real_motion(
                fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
            )
            with XArmRobot(
                robot="xarm6",
                gripper="gripper_g2",
                calibration=CALIB_PATH,
                read_only=False,
                approval=approval,
                arm_api=fake,
            ) as robot:
                fake.calls.clear()
                fake.state = bad_post_state
                fake.set_state = lambda state=0, _f=fake, _bs=bad_post_state: (  # type: ignore[method-assign]
                    _f.calls.append(("set_state", (int(state),))),
                    setattr(_f, "state", _bs),
                ) and 0
                with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0):
                    with self.assertRaisesRegex(SafetyGateError, "did not enter ready state"):
                        robot.enter_position_mode()
                self.assertEqual(fake.calls[-1], ("set_state", (4,)))
                self.assertTrue(robot._stopped_mid_session)

        # state=5 is also treated as NOT ready by _check_stream_health and _prepare_mode cache hit
        fake5 = FakeXArmAPI()
        approval5 = authorize_real_motion(
            fake5, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
        )
        with XArmRobot(
            robot="xarm6",
            gripper="gripper_g2",
            calibration=CALIB_PATH,
            read_only=False,
            approval=approval5,
            arm_api=fake5,
        ) as robot5:
            with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0):
                robot5.enter_position_mode()
            fake5.state = REPORT_STATE_DECEL_STOP
            with self.assertRaisesRegex(SafetyGateError, "entered state 5"):
                robot5._check_stream_health(1)
            fake5.calls.clear()
            with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0):
                robot5.enter_position_mode()
            self.assertIn(("set_state", (0,)), fake5.calls)
            self.assertEqual(fake5.state, 2)

    def test_prepare_arm_for_motion_settle_skip_redundant_enable_and_legacy_sdk_tcp_guard(self):
        # verify_ready_state sleeps READY_SETTLE_S (0.5 s) by default before querying get_state() == (0, 2)
        self.assertEqual(READY_SETTLE_S, 0.5)
        fake = FakeXArmAPI()
        fake.state = 2
        with patch("ufactory_mujoco.safety.time.sleep") as sleep_mock:
            self.assertEqual(verify_ready_state(fake, label="unit"), 2)
            sleep_mock.assert_called_once_with(0.5)

        # are_motors_enabled skips motion_enable only when both enable & brake states are all 1
        fake.motor_enable_states = [1] * 6
        fake.motor_brake_states = [1] * 6
        self.assertTrue(are_motors_enabled(fake, dof=6))
        fake.state = 4
        fake.calls.clear()
        with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0):
            self.assertEqual(prepare_arm_for_motion(fake, mode=0, dof=6), 2)
        self.assertNotIn("motion_enable", [c[0] for c in fake.calls])
        self.assertEqual(fake.state, 2)

        # Partial brake/enable calls motion_enable(enable=True) and recovers initial state=5
        fake.motor_brake_states = [1, 1, 0, 1, 1, 1]
        self.assertFalse(are_motors_enabled(fake, dof=6))
        fake.state = 5
        fake.calls.clear()
        with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0):
            self.assertEqual(prepare_arm_for_motion(fake, mode=0, dof=6), 2)
        self.assertIn("motion_enable", [c[0] for c in fake.calls])

        # With xarm-python-sdk >= 1.18.20 enforced at connect time, tcp_offset reads directly even under error 1..17
        err_arm = FakeXArmAPI()
        err_arm.error_code = 14
        err_arm.tcp_offset = [0.0, 0.0, 75.0, 0.0, 0.0, 0.0]
        np.testing.assert_allclose(read_tcp_offset(err_arm), err_arm.tcp_offset)
        np.testing.assert_allclose(
            _orig_read_tcp_offset_settled(err_arm, timeout_s=0.05, poll_s=0.01),
            err_arm.tcp_offset,
        )



class SdkSimEvidenceV2Tests(unittest.TestCase):
    def _run(self, fake, shadow, robot="xarm6", calibration=CALIB_PATH, **kwargs):
        checker = CollisionChecker(model_dir(robot) / "scene.xml", ignore_pairs=[("link_base", "world")])
        with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0):
            return run_sdk_simulation(fake, robot=robot, calibration=calibration, shadow_joint_stream_rad=shadow,
                                      checker=checker, preflight_ok=True, cycles=1, step_dt_s=0.0, **kwargs)

    def test_schema_two_records_rotation_and_flags(self):
        fake = FakeXArmAPI()
        shadow = np.linspace(np.array([0.0, -0.5, -0.4, 0.0, 0.9, 0.0]),
                             np.array([0.2, -0.7, -0.9, 0.3, 0.8, -0.2]), 6)
        evidence = self._run(fake, shadow)
        self.assertTrue(evidence.passed, evidence.failures)
        self.assertEqual(evidence.schema_version, 2)
        # 2 * acos(1 - 1 ULP) ~= 2.98e-8 rad on float64 when identical quats dot to 1 - 1.11e-16
        self.assertLess(evidence.max_ee_rotation_error_rad, 1e-7)
        self.assertFalse(evidence.self_motion_allowed)
        self.assertEqual(evidence.as_dict()["joint_limit_margin_rad"], 0.02)

    def test_refuses_to_start_on_a_moving_arm(self):
        shadow = np.tile(np.array([0.0, -0.5, -0.4, 0.0, 0.9, 0.0]), (3, 1))
        moving = FakeXArmAPI()
        moving.physical_q[:6] = shadow[0]
        moving.state = 1  # another program is executing a move
        with self.assertRaisesRegex(SafetyGateError, "in motion"):
            self._run(moving, shadow)
        jogged = FakeXArmAPI()
        jogged.physical_q[:6] = shadow[0]
        read = jogged.get_servo_angle

        def slow_jog(is_radian=True, is_real=False):
            jogged.physical_q[0] += 0.001  # hand guiding or a slow jog between moves (state not 1)
            return read(is_radian=is_radian, is_real=is_real)

        jogged.get_servo_angle = slow_jog
        with self.assertRaisesRegex(SafetyGateError, "joints moved"):
            self._run(jogged, shadow)
        for fake in (moving, jogged):
            names = [call[0] for call in fake.calls]
            self.assertNotIn("motion_enable", names)
            self.assertNotIn("set_simulation_robot", names)

    def test_report_is_strict_json_when_nothing_comes_near(self):
        # A vacuum empty grasp keeps every geometry pair beyond the query margin: min_distance is inf.
        fake = FakeXArmAPI()
        shadow = np.linspace(np.array([0.0, -0.5, -0.4, 0.0, 0.9, 0.0]),
                             np.array([0.2, -0.7, -0.9, 0.3, 0.8, -0.2]), 3)
        checker = CollisionChecker(model_dir("xarm6") / "scene.xml", ignore_pairs=[("link_base", "world")],
                                   query_margin=1e-9)
        evidence = run_sdk_simulation(fake, robot="xarm6", calibration=CALIB_PATH, shadow_joint_stream_rad=shadow,
                                      checker=checker, preflight_ok=True, cycles=1, step_dt_s=0.0)
        self.assertTrue(evidence.passed, evidence.failures)
        self.assertEqual(evidence.min_distance_m, math.inf)
        payload = evidence.as_dict()
        self.assertIsNone(payload["min_distance_m"])
        self.assertEqual(json.loads(json.dumps(payload, allow_nan=False))["samples"], 3)

    def test_rotation_and_joint_limit_margin_are_enforced(self):
        fake = FakeXArmAPI()
        base = np.array([0.0, -0.5, -0.4, 0.0, 0.9, 0.0])
        shadow = np.linspace(base, base + np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]), 5)
        original = fake.set_servo_angle_j

        def twisted(angles=None, **kwargs):
            q = np.asarray(angles, dtype=float).copy()
            q[5] += 0.04  # rotate about the flange axis: TCP position unchanged
            return original(angles=q.tolist(), **kwargs)

        fake.set_servo_angle_j = twisted
        evidence = self._run(fake, shadow, max_ee_rotation_error_tol_rad=0.03)
        self.assertFalse(evidence.passed)
        self.assertTrue(any("rotation" in f for f in evidence.failures), evidence.failures)
        self.assertFalse(any("max joint error" in f for f in evidence.failures), evidence.failures)

        fake = FakeXArmAPI()
        fake.physical_q[:6] = [0.0, -0.5, 0.18, 0.0, 0.9, 0.0]
        near_limit = np.tile(np.array([0.0, -0.5, 0.18, 0.0, 0.9, 0.0]), (3, 1))  # J3 upper 0.19198
        evidence = self._run(fake, near_limit)
        self.assertFalse(evidence.passed)
        self.assertTrue(any("joint limits less" in f for f in evidence.failures), evidence.failures)
        self.assertTrue(self._run(fake, near_limit, joint_limit_margin_rad=0.0).passed)

    def test_redundant_xarm7_is_compared_by_end_effector_pose(self):
        from ufactory_mujoco.kinematics import solve_ik

        sn7 = "XS130502TEST01"
        model = mujoco.MjModel.from_xml_path(str(model_dir("xarm7") / "xarm7.xml"))
        data = mujoco.MjData(model)

        def elbow_shift(q):
            pos, quat = fk_pose(model, data, "attachment_site", q)
            seed = q + np.array([0.0, 0.0, 0.17, 0.0, 0.0, 0.0, 0.0])
            q_alt, ok = solve_ik(model, data, "attachment_site", pos, quat, q_init=seed, nullspace_ref=seed)
            self.assertTrue(ok)
            return q_alt

        ready = np.array([0.0, -0.612697406, 0.0, 0.831413847, 0.0, 1.444111253, 0.0])
        shadow = np.linspace(ready, ready + np.array([0.15, 0.05, 0.0, -0.05, 0.0, 0.05, 0.1]), 5)
        shifted = [elbow_shift(q) for q in shadow]
        self.assertGreater(max(float(np.max(np.abs(a - b))) for a, b in zip(shifted, shadow, strict=True)), 0.05)

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            calib7 = _nominal_calibration_yaml("xarm7", "xarm7_1305", sn7, Path(tmp) / "xarm7.yaml")
            for alter, expect_pass in ((elbow_shift, True), (lambda q: q + np.r_[0, 0, 0, 0, 0, 0.06, 0], False)):
                fake = FakeXArmAPI(dof=7, sn=sn7)
                fake.physical_q[:] = ready
                original = fake.set_servo_angle_j

                def firmware(angles=None, _orig=original, _alter=alter, **kwargs):
                    return _orig(angles=_alter(np.asarray(angles, dtype=float)).tolist(), **kwargs)

                fake.set_servo_angle_j = firmware
                evidence = self._run(fake, shadow, robot="xarm7", calibration=calib7)
                self.assertTrue(evidence.self_motion_allowed)
                self.assertEqual(evidence.passed, expect_pass, evidence.failures)



def test_sdk_simulation_aborts_if_simulation_exits_and_refuses_preexisting_sim():
    checker = CollisionChecker(model_dir("xarm6") / "scene.xml", ignore_pairs=[("link_base", "world")])
    shadow = np.tile(np.array([0.0, -0.5, -0.4, 0.0, 0.9, 0.0]), (4, 1))

    # Pre-existing simulation or unreadable flag refused before any writes (#05)
    for bad_flag in (True, None, "true"):
        fake = FakeXArmAPI()
        fake.is_simulation_robot = bad_flag  # type: ignore[assignment]
        with pytest.raises(SafetyGateError, match="already in simulation|unreadable"):
            authorize_controller_sim(fake, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0)
        with pytest.raises(SafetyGateError, match="already in simulation|unreadable"):
            run_sdk_simulation(
                fake,
                robot="xarm6",
                calibration=CALIB_PATH,
                shadow_joint_stream_rad=shadow,
                checker=checker,
                preflight_ok=True,
                cycles=1,
                step_dt_s=0.0,
            )
        assert fake.motion_calls == []
        assert not any(c[0] == "set_simulation_robot" for c in fake.calls)

    # Exiting simulation during ready-settle wait before preposition aborts before set_servo_angle (#03)
    for dropped_flag in (False, None, "false"):
        fake = FakeXArmAPI()
        orig_set_state = fake.set_state

        def drop_sim_on_preposition_ready(state=0, _orig=orig_set_state, _f=fake, _df=dropped_flag):
            rc = _orig(state)
            if int(state) == 0 and _f.is_simulation_robot is True:
                _f.is_simulation_robot = _df  # type: ignore[assignment]
            return rc

        fake.set_state = drop_sim_on_preposition_ready  # type: ignore[method-assign]
        with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0), patch("ufactory_mujoco.safety.time.sleep"):
            with pytest.raises(SafetyGateError, match="simulation mode|cleanup failed"):
                run_sdk_simulation(
                    fake,
                    robot="xarm6",
                    calibration=CALIB_PATH,
                    shadow_joint_stream_rad=shadow,
                    checker=checker,
                    preflight_ok=True,
                    cycles=1,
                    step_dt_s=0.0,
                )
        assert not any(c[0] in ("set_servo_angle", "set_servo_angle_j") for c in fake.calls)

    # Exiting simulation mid-stream between set_servo_angle_j steps aborts before next sample (#03)
    fake_mid = FakeXArmAPI()
    orig_servo_j = fake_mid.set_servo_angle_j
    sent_count = {"n": 0}

    def drop_mid_stream(angles, **kwargs):
        sent_count["n"] += 1
        rc = orig_servo_j(angles, **kwargs)
        if sent_count["n"] == 1:
            fake_mid.is_simulation_robot = False
        return rc

    fake_mid.set_servo_angle_j = drop_mid_stream  # type: ignore[method-assign]
    with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0), patch("ufactory_mujoco.safety.time.sleep"):
        with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
            run_sdk_simulation(
                fake_mid,
                robot="xarm6",
                calibration=CALIB_PATH,
                shadow_joint_stream_rad=shadow,
                checker=checker,
                preflight_ok=True,
                cycles=1,
                step_dt_s=0.0,
            )
    assert sent_count["n"] == 1

    # Primary failure + cleanup failure preserves both errors (#08)
    fake_err = FakeXArmAPI()
    fake_err.set_servo_angle = lambda **_kw: 11  # type: ignore[method-assign]
    fake_err.set_simulation_robot = lambda on_off: (  # type: ignore[method-assign]
        setattr(fake_err, "is_simulation_robot", True) or 0 if on_off else 12
    )
    with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0), patch("ufactory_mujoco.safety.time.sleep"):
        with pytest.raises(SafetyGateError, match=r"11.*12"):
            run_sdk_simulation(
                fake_err,
                robot="xarm6",
                calibration=CALIB_PATH,
                shadow_joint_stream_rad=shadow,
                checker=checker,
                preflight_ok=True,
                cycles=1,
                step_dt_s=0.0,
            )



def test_m1_connect_xarm_sdk_evaluate_replay_and_real_motion_prechecks(monkeypatch):
    """M1: unified SDK connector cleanup, pure replay verdict, and real-motion prechecks."""
    import builtins

    import mujoco

    from ufactory_mujoco._sdk import connect_xarm_sdk, open_xarm_sdk
    from ufactory_mujoco.calibration import apply_calibration_to_model, load_kinematics_calibration
    from ufactory_mujoco.planning import CollisionChecker
    from ufactory_mujoco.safety import (
        evaluate_sdk_sim_replay,
        prepare_verified_real_motion,
        stream_sha256,
    )

    # 1. _sdk.connect_xarm_sdk disconnects disconnected handles and raises configured error
    disconnected_calls = []

    class _DisconnectedArm:
        connected = False

        def __init__(self, ip, is_radian=True):
            self.ip = ip
            self.is_radian = is_radian

        def connect(self):
            disconnected_calls.append("connect")

        def disconnect(self):
            disconnected_calls.append("disconnect")

    with pytest.raises(SafetyGateError, match="cannot connect"):
        connect_xarm_sdk(
            "192.0.2.9",
            arm_factory=_DisconnectedArm,
            connect_error_cls=SafetyGateError,
            sleep_fn=lambda _s: None,
        )
    assert disconnected_calls == ["connect", "disconnect"]

    boom_calls = []

    class _RaisingConnectArm:
        connected = False

        def __init__(self, ip, is_radian=True):
            self.ip = ip

        def connect(self):
            boom_calls.append("connect")
            raise RuntimeError("connect boom")

        def disconnect(self):
            boom_calls.append("disconnect")

    with pytest.raises(RuntimeError, match="connect boom"):
        connect_xarm_sdk("192.0.2.9", arm_factory=_RaisingConnectArm, sleep_fn=lambda _s: None)
    assert boom_calls == ["connect", "disconnect"]

    class _ConnectedArm:
        connected = True

        def __init__(self, ip, is_radian=True):
            self.ip = ip
            self.closed = False

        def disconnect(self):
            self.closed = True

    with open_xarm_sdk("192.0.2.10", arm_factory=_ConnectedArm) as opened:
        assert opened.connected is True
    assert opened.closed is True

    # Missing xarm raises caller-requested import_error_cls
    orig_import = builtins.__import__

    def _no_xarm(name, *args, **kwargs):
        if name == "xarm" or name.startswith("xarm."):
            raise ImportError("no xarm")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_xarm)
    with pytest.raises(SafetyGateError, match="missing sdk"):
        connect_xarm_sdk("192.0.2.1", import_error_cls=SafetyGateError, import_error_msg="missing sdk")
    monkeypatch.undo()

    # Minimum xarm-python-sdk >= 1.18.20 runtime gate (fail-closed before constructing XArmAPI)
    import sys
    import types

    from ufactory_mujoco._sdk import ensure_xarm_sdk_version, parse_sdk_version

    assert parse_sdk_version("1.18.20") == (1, 18, 20)
    assert parse_sdk_version("v1.19.0.post1") == (1, 19, 0)
    assert parse_sdk_version("unknown") is None

    for ok_ver in ("1.18.20", "v1.18.20", "1.18.20.post1", "1.18.21", "1.18.21rc1", "1.19.0", "2.0.0"):
        assert ensure_xarm_sdk_version(sdk_version=ok_ver) == ok_ver

    for bad_ver in ("1.18.4", "1.18.15", "1.18.19", "1.17.99", "1.18", "1.18.20rc1", "1.18.20.dev0", "1.18.20a1", ""):
        with pytest.raises(RuntimeError, match="1.18.20"):
            ensure_xarm_sdk_version(sdk_version=bad_ver)
    with pytest.raises(SafetyGateError, match="1.18.20"):
        ensure_xarm_sdk_version(error_cls=SafetyGateError, sdk_version="not-a-version")

    constructed = []
    wrapper_mod = types.ModuleType("xarm.wrapper")

    def _recording_api(ip, is_radian=True):
        constructed.append((ip, is_radian))
        return _ConnectedArm(ip, is_radian=is_radian)

    wrapper_mod.XArmAPI = _recording_api  # type: ignore[attr-defined]
    xarm_mod = types.ModuleType("xarm")
    xarm_mod.wrapper = wrapper_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "xarm", xarm_mod)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", wrapper_mod)

    # Unreadable version (no __version__ on stub) fails closed before constructing XArmAPI
    with pytest.raises(SafetyGateError, match="unable to determine"):
        connect_xarm_sdk("192.0.2.1", import_error_cls=SafetyGateError)
    assert constructed == []

    # Old version fails closed with SafetyGateError / RuntimeError (never ImportError) before constructing XArmAPI
    xarm_mod.__version__ = "1.18.19"  # type: ignore[attr-defined]
    with pytest.raises(SafetyGateError, match="1.18.19"):
        connect_xarm_sdk("192.0.2.1", import_error_cls=SafetyGateError)
    with pytest.raises(RuntimeError, match="1.18.19"):
        connect_xarm_sdk("192.0.2.1", import_error_cls=ImportError)
    assert constructed == []

    # Supported version (>= 1.18.20) proceeds to connect
    xarm_mod.__version__ = "1.18.20"  # type: ignore[attr-defined]
    connected = connect_xarm_sdk("192.0.2.1", import_error_cls=SafetyGateError)
    assert connected.connected is True and constructed == [("192.0.2.1", True)]
    monkeypatch.undo()

    # 2. Pure evaluate_sdk_sim_replay evaluates extra_failures and passes clean replays
    calib = load_kinematics_calibration(CALIB_PATH, robot="xarm6", serial_number=SN)
    checker = CollisionChecker("xarm6")
    apply_calibration_to_model(checker.model, calib, checker.data)
    fk_data = mujoco.MjData(checker.model)
    safe_q = np.array([0.0, -0.5, -0.4, 0.0, 0.6, 0.0], dtype=np.float64)
    stream = np.vstack([safe_q, safe_q])
    cfg_sha = "c" * 64
    prog_sha = stream_sha256(stream)

    clean_ev = evaluate_sdk_sim_replay(
        shadow=stream,
        firmware=stream,
        checker=checker,
        fk_model=checker.model,
        fk_data=fk_data,
        site_name="attachment_site",
        dof=6,
        calib=calib,
        serial_number=SN,
        physical_drift=0.0,
        config_sha256=cfg_sha,
        program_sha256=prog_sha,
    )
    assert clean_ev.passed is True
    assert clean_ev.failures == ()

    extra_ev = evaluate_sdk_sim_replay(
        shadow=stream,
        firmware=stream,
        checker=checker,
        fk_model=checker.model,
        fk_data=fk_data,
        site_name="attachment_site",
        dof=6,
        calib=calib,
        serial_number=SN,
        physical_drift=0.0,
        config_sha256=cfg_sha,
        program_sha256=prog_sha,
        extra_failures=("cleanup failed",),
    )
    assert extra_ev.passed is False
    assert "cleanup failed" in extra_ev.failures

    nan_drift_ev = evaluate_sdk_sim_replay(
        shadow=stream,
        firmware=stream,
        checker=checker,
        fk_model=checker.model,
        fk_data=fk_data,
        site_name="attachment_site",
        dof=6,
        calib=calib,
        serial_number=SN,
        physical_drift=float("nan"),
        config_sha256=cfg_sha,
        program_sha256=prog_sha,
    )
    assert nan_drift_ev.passed is False

    # 3. prepare_verified_real_motion enforces sim flag, live drift, and hash parity
    fake_arm = FakeXArmAPI()
    fake_arm.is_simulation_robot = None
    with pytest.raises(SafetyGateError, match="unreadable or still active"):
        prepare_verified_real_motion(
            fake_arm,
            robot="xarm6",
            calibration=calib,
            preflight_ok=True,
            confirm_real=True,
            cycles=1,
            config_sha256=cfg_sha,
            program_sha256=prog_sha,
            sdk_evidence=clean_ev,
            expected_start_q=safe_q,
            live_q=safe_q,
        )

    fake_arm.is_simulation_robot = False
    with pytest.raises(SafetyGateError, match="drifted"):
        prepare_verified_real_motion(
            fake_arm,
            robot="xarm6",
            calibration=calib,
            preflight_ok=True,
            confirm_real=True,
            cycles=1,
            config_sha256=cfg_sha,
            program_sha256=prog_sha,
            sdk_evidence=clean_ev,
            expected_start_q=safe_q,
            live_q=safe_q + 0.05,
        )

    with pytest.raises(SafetyGateError, match="config_sha256 mismatch"):
        prepare_verified_real_motion(
            fake_arm,
            robot="xarm6",
            calibration=calib,
            preflight_ok=True,
            confirm_real=True,
            cycles=1,
            config_sha256="d" * 64,
            program_sha256=prog_sha,
            sdk_evidence=clean_ev,
            expected_start_q=safe_q,
            live_q=safe_q,
        )

    token = prepare_verified_real_motion(
        fake_arm,
        robot="xarm6",
        calibration=calib,
        preflight_ok=True,
        confirm_real=True,
        cycles=1,
        config_sha256=cfg_sha,
        program_sha256=prog_sha,
        sdk_evidence=clean_ev,
        expected_start_q=safe_q,
        live_q=safe_q,
    )
    assert token.robot == "xarm6"

    for bad_live in (np.full(6, np.nan), np.zeros(3)):
        with pytest.raises(SafetyGateError):
            prepare_verified_real_motion(
                fake_arm,
                robot="xarm6",
                calibration=calib,
                preflight_ok=True,
                confirm_real=True,
                cycles=1,
                config_sha256=cfg_sha,
                program_sha256=prog_sha,
                sdk_evidence=clean_ev,
                expected_start_q=safe_q,
                live_q=bad_live,
            )



def test_mid_session_external_stop_never_reenabled_in_sdk_sim_or_real_handoff():
    """Issue 1: external STOP (state=4) after sim entry or at real handoff is refused, never re-enabled."""
    from ufactory_mujoco.tasks.dynamics import PRESETS, run_hardware_dynamics_validation

    checker = CollisionChecker(model_dir("xarm6") / "scene.xml", ignore_pairs=[("link_base", "world")])
    q0 = np.array([0.0, -0.5, -0.4, 0.0, 0.9, 0.0])
    shadow = np.vstack([q0, q0 + 0.005, q0 + 0.01])

    # 1) run_sdk_simulation rejects external STOP injected after entering sim, after preposition, or mid-stream
    for inject_stage in ("after_enter_sim", "after_preposition", "mid_stream"):
        fake = FakeXArmAPI()
        fake.state = 2
        injected = {"done": False}
        orig_set_sim = fake.set_simulation_robot
        orig_set_servo_angle = fake.set_servo_angle
        orig_set_servo_angle_j = fake.set_servo_angle_j

        def hook_set_sim(on_off: bool, _f=fake, _o=orig_set_sim, _inj=injected, _st=inject_stage):
            rc = _o(on_off)
            if _st == "after_enter_sim" and on_off is True and not _inj["done"]:
                _f.state = 4
                _inj["done"] = True
            return rc

        def hook_servo_angle(*a, _f=fake, _o=orig_set_servo_angle, _inj=injected, _st=inject_stage, **kw):
            rc = _o(*a, **kw)
            if _st == "after_preposition" and _f.is_simulation_robot and not _inj["done"]:
                _f.state = 4
                _inj["done"] = True
            return rc

        def hook_servo_j(*a, _f=fake, _o=orig_set_servo_angle_j, _inj=injected, _st=inject_stage, **kw):
            rc = _o(*a, **kw)
            if _st == "mid_stream" and _f.is_simulation_robot and not _inj["done"]:
                _f.state = 4
                _inj["done"] = True
            return rc

        fake.set_simulation_robot = hook_set_sim  # type: ignore[method-assign]
        fake.set_servo_angle = hook_servo_angle  # type: ignore[method-assign]
        fake.set_servo_angle_j = hook_servo_j  # type: ignore[method-assign]

        with (
            patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0),
            patch("ufactory_mujoco.safety.time.sleep", return_value=None),
            patch("ufactory_mujoco.safety.read_tcp_offset_settled", side_effect=_instant_tcp_offset_settled),
        ):
            with pytest.raises(SafetyGateError, match="STOP state"):
                run_sdk_simulation(
                    fake,
                    robot="xarm6",
                    calibration=CALIB_PATH,
                    shadow_joint_stream_rad=shadow,
                    checker=checker,
                    preflight_ok=True,
                    cycles=1,
                    step_dt_s=0.0,
                )
        assert injected["done"] is True
        assert fake.is_simulation_robot is False
        sim_off_idx = fake.calls.index(("set_simulation_robot", (False,)))
        assert not any(c[0] in ("set_state", "motion_enable") for c in fake.calls[sim_off_idx:])

    # 2) run_hardware_dynamics_validation(mode="real") with initial state=4 passes when uninterrupted,
    #    but rejects mid-session STOP at every stage/handoff with 0 non-simulation servo commands.
    def _run_validation_case(inject_point: str | None) -> tuple[dict, int]:
        fake_hw = FakeXArmAPI(dof=6)
        fake_hw.state = 4
        fake_hw.physical_q[:6] = PRESETS["xarm6"][0]
        fake_hw.virtual_q = fake_hw.physical_q.copy()
        non_sim_servo_j = []
        injected_flag = {"done": False}

        orig_set_sim = fake_hw.set_simulation_robot
        orig_set_servo_angle = fake_hw.set_servo_angle
        orig_set_servo_angle_j = fake_hw.set_servo_angle_j
        orig_run_sdk = run_sdk_simulation
        orig_unlock = XArmRobot.unlock_motion

        def hook_sim(on_off: bool):
            rc = orig_set_sim(on_off)
            if inject_point == "after_enter_sim" and on_off is True and not injected_flag["done"]:
                fake_hw.state = 4
                injected_flag["done"] = True
            return rc

        def hook_prepos(*a, **kw):
            rc = orig_set_servo_angle(*a, **kw)
            if inject_point == "after_preposition" and fake_hw.is_simulation_robot and not injected_flag["done"]:
                fake_hw.state = 4
                injected_flag["done"] = True
            return rc

        def hook_servoj(*a, **kw):
            if not fake_hw.is_simulation_robot:
                non_sim_servo_j.append(a)
            return orig_set_servo_angle_j(*a, **kw)

        def hook_run_sdk(*a, **kw):
            ev = orig_run_sdk(*a, **kw)
            if inject_point == "before_handoff_approval" and not injected_flag["done"]:
                fake_hw.state = 4
                injected_flag["done"] = True
            return ev

        def hook_unlock(self_robot, approval):
            orig_unlock(self_robot, approval)
            if inject_point == "after_unlock_before_stream" and not injected_flag["done"]:
                fake_hw.state = 4
                injected_flag["done"] = True

        fake_hw.set_simulation_robot = hook_sim  # type: ignore[method-assign]
        fake_hw.set_servo_angle = hook_prepos  # type: ignore[method-assign]
        fake_hw.set_servo_angle_j = hook_servoj  # type: ignore[method-assign]

        with (
            patch("ufactory_mujoco.xarm_robot._connect_xarm_sdk", return_value=fake_hw),
            patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0),
            patch("ufactory_mujoco.safety.time.sleep", return_value=None),
            patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None),
            patch("ufactory_mujoco.safety.read_tcp_offset_settled", side_effect=_instant_tcp_offset_settled),
            patch("ufactory_mujoco.tasks.dynamics.run_sdk_simulation", side_effect=hook_run_sdk),
            patch.object(XArmRobot, "unlock_motion", hook_unlock),
        ):
            rep = run_hardware_dynamics_validation(
                robot="xarm6",
                mode="real",
                ip="192.0.2.1",
                calibration=CALIB_PATH,
                confirm_real=True,
                gripper="gripper_g2",
            )
        if inject_point is not None:
            assert injected_flag["done"] is True
        return rep, len(non_sim_servo_j)

    rep_ok, n_ok = _run_validation_case(None)
    assert rep_ok["success"] is True and rep_ok["failures"] == []
    assert n_ok == 166

    for pt in (
        "after_enter_sim",
        "after_preposition",
        "before_handoff_approval",
        "after_unlock_before_stream",
    ):
        rep_bad, n_bad = _run_validation_case(pt)
        assert rep_bad["success"] is False, f"{pt} unexpectedly succeeded: {rep_bad}"
        assert n_bad == 0, f"{pt} issued {n_bad} non-sim servo commands"
        if pt in ("after_enter_sim", "after_preposition"):
            assert rep_bad.get("sdk_sim", {}).get("passed") is not True



def test_sdk_sim_cleanup_attempts_stop_and_exit_when_get_state_raises_oserror():
    """Issue 4: get_state() OSError at cleanup entry still sends STOP and exits sim without ready restore."""
    checker = CollisionChecker(model_dir("xarm6") / "scene.xml", ignore_pairs=[("link_base", "world")])
    q0 = np.array([0.0, -0.5, -0.4, 0.0, 0.9, 0.0])
    shadow = np.vstack([q0, q0 + np.array([0.002, 0.0, 0.0, 0.0, 0.0, 0.0])])

    fake = FakeXArmAPI()
    fake.state = 2
    orig_get_state = fake.get_state
    orig_servo_j = fake.set_servo_angle_j
    servo_sent = {"done": False}
    boom_exc = OSError("simulated get_state transport failure")

    def hook_servo_j(*a, **kw):
        rc = orig_servo_j(*a, **kw)
        servo_sent["done"] = True
        return rc

    def hook_get_state():
        if servo_sent["done"]:
            raise boom_exc
        return orig_get_state()

    fake.set_servo_angle_j = hook_servo_j  # type: ignore[method-assign]
    fake.get_state = hook_get_state  # type: ignore[method-assign]

    with (
        patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0),
        patch("ufactory_mujoco.safety.time.sleep", return_value=None),
        patch("ufactory_mujoco.safety.read_tcp_offset_settled", side_effect=_instant_tcp_offset_settled),
    ):
        with pytest.raises(SafetyGateError, match="simulated get_state transport failure") as exc_info:
            run_sdk_simulation(
                fake,
                robot="xarm6",
                calibration=CALIB_PATH,
                shadow_joint_stream_rad=shadow,
                checker=checker,
                preflight_ok=True,
                cycles=1,
                step_dt_s=0.0,
            )

    assert exc_info.value.__cause__ is boom_exc
    # H01: get_state() raised OSError so STOP (4) could not be confirmed -> refuse to leave simulation.
    assert fake.is_simulation_robot is True
    assert fake.state == 4
    assert "STOP state (4) not confirmed" in str(exc_info.value)
    assert "unrestored simulation_robot" in str(exc_info.value)
    last_servo_idx = max(i for i, c in enumerate(fake.calls) if c[0] == "set_servo_angle_j")
    post_servo_calls = fake.calls[last_servo_idx + 1 :]
    assert ("set_state", (4,)) in post_servo_calls
    assert ("set_simulation_robot", (False,)) not in post_servo_calls
    assert not any(c[0] == "motion_enable" for c in post_servo_calls)
    assert not any(c == ("set_state", (0,)) for c in post_servo_calls)



def test_h01_sdk_sim_cleanup_refuses_exit_when_stop_unconfirmed() -> None:
    """H01: sdk-sim keeps simulation enabled on set_state(4) non-zero, exception, or non-4 readback."""
    shadow = np.tile(np.array([0.0, -0.5, -0.4, 0.0, 0.9, 0.0]), (3, 1))
    checker = CollisionChecker(model_dir("xarm6") / "scene.xml", ignore_pairs=[("link_base", "world")])

    for mode in ("nonzero", "exception", "readback_2"):
        fake = FakeXArmAPI()
        orig_set_state = fake.set_state

        def _hook_set_state(state=0, _mode=mode, _fake=fake, _orig=orig_set_state):
            if state == 4:
                _fake.calls.append(("set_state", (4,)))
                if _mode == "nonzero":
                    return -1
                if _mode == "exception":
                    raise RuntimeError("stop rpc down")
                # readback_2: SDK returns 0 but controller stays in state 2.
                _fake.state = 2
                return 0
            return _orig(state)

        fake.set_state = _hook_set_state  # type: ignore[method-assign]
        with (
            patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0),
            patch("ufactory_mujoco.safety.time.sleep", return_value=None),
            patch("ufactory_mujoco.safety.read_tcp_offset_settled", side_effect=_instant_tcp_offset_settled),
        ):
            with pytest.raises(SafetyGateError, match="unrestored simulation_robot"):
                run_sdk_simulation(
                    fake,
                    robot="xarm6",
                    calibration=CALIB_PATH,
                    shadow_joint_stream_rad=shadow,
                    checker=checker,
                    preflight_ok=True,
                    cycles=1,
                    step_dt_s=0.0,
                )
        assert fake.is_simulation_robot is True
        assert ("set_simulation_robot", (False,)) not in fake.calls
