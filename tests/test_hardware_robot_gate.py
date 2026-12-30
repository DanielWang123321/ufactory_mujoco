"""Offline XArmRobot, calibration SHA-256, controller identity, stream, and safety gate tests."""

from __future__ import annotations

import copy
import inspect
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
import yaml
from _helpers import (
    SYNTHETIC_XARM6_SN,
    FakeXArmAPI,
    synthetic_calibration_path,
    write_nominal_calibration_yaml as _nominal_calibration_yaml,
)

from ufactory_mujoco import (
    CalibrationError,
    CollisionChecker,
    JointTrajectory,
    KinematicsCalibration,
    MotionApproval,
    RobotInterface,
    SafetyGateError,
    XArmRobot,
    fk_pose,
    load_kinematics_calibration,
)
from ufactory_mujoco.calibration import (
    apply_calibration_to_model,
    flange_m_quat_to_tcp_mm_rpy,
    pose_flange_to_tcp,
    pose_tcp_to_flange,
    tcp_mm_rpy_to_flange_m_quat,
)
from ufactory_mujoco.cli import main as cli_main
from ufactory_mujoco.kinematics_validation import validate_fk_ik_with_controller
from ufactory_mujoco.robotiq import get_robotiq_spec
from ufactory_mujoco.robots import model_dir
from ufactory_mujoco.safety import (
    REPORT_STATE_DECEL_STOP,
    ControllerSimApproval,
    SdkSimEvidence,
    authorize_controller_sim,
    authorize_dynamics_hardware_check,
    authorize_real_motion,
    check_controller_tcp_offset,
    expected_tool_tcp_offset,
    robot_name_for_controller,
    run_sdk_simulation,
    tcp_offset_difference,
    tool_stack_for_gripper_key,
    verify_controller_robot,
    verify_hardware_identity_and_calibration,
    verify_ready_state,
)
from ufactory_mujoco.tasks import hardware
from ufactory_mujoco.tasks._common import TASK_START
from ufactory_mujoco.tasks.pick_place import _load as load_pick_place
from ufactory_mujoco.trajectory_check import check_pick_place_trajectory, make_checker

ROOT = Path(__file__).resolve().parent.parent
SN = SYNTHETIC_XARM6_SN
CALIB_PATH = synthetic_calibration_path("xarm6", serial_number=SN)


def tearDownModule() -> None:
    FakeXArmAPI.clear_shared_model_cache()


class CalibrationAndTransformTests(unittest.TestCase):
    def test_load_valid_calibration_and_patch_model(self):
        calib = load_kinematics_calibration(CALIB_PATH, robot="xarm6", serial_number=SN)
        self.assertIsInstance(calib, KinematicsCalibration)
        self.assertEqual(calib.robot_key, "xarm6")
        self.assertEqual(calib.serial_number, SN)
        self.assertEqual(len(calib.sha256), 64)

        model = mujoco.MjModel.from_xml_path(str(model_dir("xarm6") / "xarm6.xml"))
        data = mujoco.MjData(model)
        q_test = np.array([0.2, -0.6, -0.9, 0.4, 0.5, -0.1])
        pos_before, _ = fk_pose(model, data, "attachment_site", q_test)
        apply_calibration_to_model(model, calib, data)
        pos_after, _ = fk_pose(model, data, "attachment_site", q_test)
        # Per-unit calibration changes FK by a few millimeters
        diff_mm = float(np.linalg.norm(pos_after - pos_before) * 1000.0)
        self.assertGreater(diff_mm, 0.1)
        self.assertLess(diff_mm, 15.0)

    def test_calibration_rejects_mismatched_sn_robot_or_unknown_keys(self):
        with self.assertRaisesRegex(CalibrationError, "serial_number"):
            load_kinematics_calibration(CALIB_PATH, robot="xarm6", serial_number="XI130505WRONG99")
        with self.assertRaisesRegex(CalibrationError, "robot_key"):
            load_kinematics_calibration(CALIB_PATH, robot="lite6", serial_number=SN)

        raw = yaml.safe_load(CALIB_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            bad_path = Path(tmp) / "bad.yaml"
            for ver_key in ("schema_version", "format_version"):
                legacy = copy.deepcopy(raw)
                legacy[ver_key] = 1
                bad_path.write_text(yaml.safe_dump(legacy), encoding="utf-8")
                self.assertEqual(load_kinematics_calibration(bad_path, robot="xarm6").serial_number, SN)

            bad = copy.deepcopy(raw)
            bad["unknown_key"] = 1
            bad_path.write_text(yaml.safe_dump(bad), encoding="utf-8")
            with self.assertRaisesRegex(CalibrationError, "root fields"):
                load_kinematics_calibration(bad_path)

            bad = copy.deepcopy(raw)
            bad["units"]["position"] = "mm"
            bad_path.write_text(yaml.safe_dump(bad), encoding="utf-8")
            with self.assertRaisesRegex(CalibrationError, "units"):
                load_kinematics_calibration(bad_path)

            bad = copy.deepcopy(raw)
            del bad["joints"]["joint6"]
            bad_path.write_text(yaml.safe_dump(bad), encoding="utf-8")
            with self.assertRaisesRegex(CalibrationError, "joint set mismatch"):
                load_kinematics_calibration(bad_path)

    def test_flange_tcp_pose_round_trip(self):
        flange = np.array([310.5, -25.0, 280.2, -3.1, 0.05, -0.4])
        offset = np.array([0.0, 0.0, 172.0, 0.0, 0.0, 0.0])
        tcp = pose_flange_to_tcp(flange, offset)
        recovered = pose_tcp_to_flange(tcp, offset)
        np.testing.assert_allclose(recovered[:3], flange[:3], atol=1e-6)

        pos_m, quat = tcp_mm_rpy_to_flange_m_quat(tcp, offset)
        tcp_again = flange_m_quat_to_tcp_mm_rpy(pos_m, quat, offset)
        np.testing.assert_allclose(tcp_again[:3], tcp[:3], atol=1e-6)



class XArmRobotAndSafetyGateTests(unittest.TestCase):
    def test_read_only_observations_never_send_motion_commands(self):
        fake = FakeXArmAPI()
        with XArmRobot(
            robot="xarm6",
            gripper="gripper_g2",
            calibration=CALIB_PATH,
            read_only=True,
            arm_api=fake,
        ) as robot:
            self.assertIsInstance(robot, RobotInterface)
            self.assertEqual(robot.n_arm, 6)
            self.assertTrue(robot.read_only)
            self.assertFalse(robot.motion_unlocked)
            q = robot.get_joint_positions()
            self.assertEqual(q.shape, (6,))
            pos, quat = robot.get_tcp_pose()
            self.assertEqual(pos.shape, (3,))
            self.assertEqual(quat.shape, (4,))
            q2, qd, tau = robot.get_joint_states()
            np.testing.assert_allclose(q, q2)
            self.assertEqual(qd.shape, (6,))
            self.assertEqual(tau.shape, (6,))
            state = robot.read_state()
            self.assertEqual(state["serial_number"], SN)
            self.assertEqual(fake.motion_calls, [])

            # Unreadable telemetry fields must report None instead of silently coercing to 0.
            fake_get_ew = fake.get_err_warn_code
            fake_get_st = fake.get_state
            fake_st, fake_mode = fake.state, fake.mode
            try:
                fake.get_err_warn_code = lambda: (1, [0, 0])
                fake.get_state = lambda: (1, 2)
                fake.state = None
                fake.mode = None
                unreadable = robot.read_state()
                self.assertIsNone(unreadable["error_code"])
                self.assertIsNone(unreadable["warn_code"])
                self.assertIsNone(unreadable["state"])
                self.assertIsNone(unreadable["mode"])
            finally:
                fake.get_err_warn_code = fake_get_ew
                fake.get_state = fake_get_st
                fake.state, fake.mode = fake_st, fake_mode

            # Every write/motion method must raise SafetyGateError and emit zero motion SDK calls
            for call in (
                lambda: robot.set_joint_positions(np.zeros(6)),
                lambda: robot.move_joints(np.zeros(6), duration=1.0),
                lambda: robot.move_tcp(pos, quat, duration=1.0),
                lambda: robot.execute_trajectory(
                    JointTrajectory(np.array([0.0, 0.1]), np.zeros((2, 6)), np.zeros((2, 6)), np.zeros((2, 6)))
                ),
                lambda: robot.set_gripper(0.5),
                lambda: robot.set_gripper_gap(0.022),
                lambda: robot.open_gripper(),
                lambda: robot.close_gripper(),
            ):
                with self.assertRaises(SafetyGateError):
                    call()
            self.assertEqual(fake.motion_calls, [])

    def test_motion_approval_cannot_be_forged_and_enforces_all_gates(self):
        fake = FakeXArmAPI()
        with self.assertRaises(SafetyGateError):
            MotionApproval(
                robot="xarm6",
                serial_number=SN,
                calibration_sha256="abc",
                config_sha256="def",
                program_sha256="ghi",
                cycles=1,
                issued_at_unix_s=0.0,
            )

        # Missing calibration rejected
        with self.assertRaisesRegex(SafetyGateError, "calibration"):
            authorize_real_motion(
                fake, robot="xarm6", calibration=None, trajectory_ok=True, confirm_real=True, cycles=1
            )
        # Missing confirm_real rejected
        with self.assertRaisesRegex(SafetyGateError, "--confirm-real"):
            authorize_real_motion(
                fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=False, cycles=1
            )
        # Failed trajectory check rejected
        with self.assertRaisesRegex(SafetyGateError, "trajectory check"):
            authorize_real_motion(
                fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=False, confirm_real=True, cycles=1
            )
        # Multi-cycle cap rejected
        with self.assertRaisesRegex(SafetyGateError, "single-cycle"):
            authorize_real_motion(
                fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=2
            )

        # Active controller error rejected without auto-clearing; initial stop states (4/5) are switchable
        fake.error_code = 19
        with self.assertRaisesRegex(SafetyGateError, "error_code=19"):
            authorize_real_motion(
                fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
            )
        fake.error_code = 0
        for init_state in (4, 5):
            fake.state = init_state
            token = authorize_real_motion(
                fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
            )
            self.assertEqual(token.serial_number, SN)
        self.assertEqual(fake.motion_calls, [])

        with self.assertRaises(SafetyGateError):
            ControllerSimApproval(robot="xarm6", serial_number=SN, issued_at_unix_s=0.0)

        # require_sdk_evidence=True enforces presence and exact identity/hash binding
        with self.assertRaisesRegex(SafetyGateError, "required before real motion"):
            authorize_real_motion(
                fake,
                robot="xarm6",
                calibration=CALIB_PATH,
                trajectory_ok=True,
                confirm_real=True,
                cycles=1,
                require_sdk_evidence=True,
            )
        calib_obj = load_kinematics_calibration(CALIB_PATH, robot="xarm6", serial_number=SN)
        valid_ev = SdkSimEvidence(
            passed=True,
            robot="xarm6",
            serial_number=SN,
            calibration_sha256=calib_obj.sha256,
            config_sha256="cfg_ok",
            program_sha256="prog_ok",
            shadow_stream_sha256="s_sha",
            firmware_stream_sha256="f_sha",
            samples=2,
            max_joint_error_rad=0.0,
            max_ee_error_m=0.0,
            min_distance_m=0.1,
            physical_joint_drift_rad=0.0,
            created_at_unix_s=0.0,
        )
        for field_name, bad_val, err_pat in (
            ("passed", False, "sdk-sim validation failed"),
            ("robot", "xarm5", "evidence robot"),
            ("serial_number", "OTHER", "serial_number"),
            ("calibration_sha256", "bad_cal", "calibration_sha256"),
            ("config_sha256", "bad_cfg", "config_sha256"),
            ("program_sha256", "bad_prog", "program_sha256"),
        ):
            bad_ev = SdkSimEvidence(**{**valid_ev.__dict__, field_name: bad_val})
            with self.assertRaisesRegex(SafetyGateError, err_pat):
                authorize_real_motion(
                    fake,
                    robot="xarm6",
                    calibration=CALIB_PATH,
                    trajectory_ok=True,
                    confirm_real=True,
                    cycles=1,
                    config_sha256="cfg_ok",
                    program_sha256="prog_ok",
                    sdk_evidence=bad_ev,
                    require_sdk_evidence=True,
                )

        # Scope isolation: dynamics-hardware-check token & ControllerSimApproval cannot unlock XArmRobot
        dyn_approval = authorize_dynamics_hardware_check(
            fake, robot="xarm6", confirm_real=True, calibration=CALIB_PATH
        )
        self.assertEqual(dyn_approval.scope, "dynamics-hardware-check")
        sim_approval, _ = authorize_controller_sim(
            fake, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
        )
        with XArmRobot(
            robot="xarm6",
            gripper="gripper_g2",
            calibration=CALIB_PATH,
            read_only=True,
            arm_api=fake,
        ) as ro_scope_test:
            with self.assertRaisesRegex(SafetyGateError, "scope"):
                ro_scope_test.unlock_motion(dyn_approval)
            with self.assertRaisesRegex(SafetyGateError, "MotionApproval"):
                ro_scope_test.unlock_motion(sim_approval)  # type: ignore[arg-type]

        # Verified sdk-sim approval records digests and requires them on unlock_motion()
        sdk_approval = authorize_real_motion(
            fake,
            robot="xarm6",
            calibration=CALIB_PATH,
            trajectory_ok=True,
            confirm_real=True,
            cycles=1,
            config_sha256="cfg_ok",
            program_sha256="prog_ok",
            sdk_evidence=valid_ev,
            require_sdk_evidence=True,
        )
        self.assertTrue(sdk_approval.sdk_verified)
        self.assertEqual(sdk_approval.config_sha256, "cfg_ok")
        self.assertEqual(sdk_approval.program_sha256, "prog_ok")
        with XArmRobot(
            robot="xarm6",
            gripper="gripper_g2",
            calibration=CALIB_PATH,
            read_only=True,
            arm_api=fake,
        ) as ro_digest_test:
            with self.assertRaisesRegex(SafetyGateError, "config_sha256"):
                ro_digest_test.unlock_motion(sdk_approval)

        # Direct non-sdk-sim approval unlocks primitive robot motion and verifies get_state() after set_state(0)
        approval = authorize_real_motion(
            fake,
            robot="xarm6",
            calibration=CALIB_PATH,
            trajectory_ok=True,
            confirm_real=True,
            cycles=1,
        )
        with XArmRobot(
            robot="xarm6",
            gripper="gripper_g2",
            calibration=CALIB_PATH,
            read_only=False,
            approval=approval,
            arm_api=fake,
        ) as robot:
            self.assertTrue(robot.motion_unlocked)
            target_q = np.array([0.1, -0.6, -0.5, 0.1, 0.8, -0.1])
            robot.move_joints(target_q, duration=1.0, wait=True)
            np.testing.assert_allclose(robot.get_joint_positions(), target_q)
            robot.set_gripper_gap(0.022)
            self.assertAlmostEqual(robot.get_gripper_gap(), 0.022, places=3)

            # Plan and execute a Cartesian trajectory with rotation on gripper-equipped model (nq=12, n_arm=6)
            p0, quat0 = robot.get_tcp_pose()
            qz = np.empty(4)
            quat1 = np.empty(4)
            mujoco.mju_axisAngle2Quat(qz, np.array([0.0, 0.0, 1.0]), 0.25)
            mujoco.mju_mulQuat(quat1, qz, quat0)
            traj_c, ok_c = robot.plan_cartesian_trajectory(
                p0 + np.array([0.0, 0.03, 0.02]),
                quat1,
                max_lin_vel=0.20,
                max_lin_acc=1.0,
                max_rot_vel=0.8,
            )
            self.assertTrue(ok_c)
            self.assertEqual(traj_c.n_joints, 6)
            with patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None):
                robot.execute_trajectory(traj_c, wait=False)
            np.testing.assert_allclose(robot.get_joint_positions(), traj_c.q[-1], atol=1e-4)



class ControllerIdentityTests(unittest.TestCase):
    def test_device_type_table_tells_six_axis_arms_apart(self):
        self.assertEqual(robot_name_for_controller(5, 5), "xarm5")
        self.assertEqual(robot_name_for_controller(6, 6), "xarm6")
        self.assertEqual(robot_name_for_controller(7, 7), "xarm7")
        self.assertEqual(robot_name_for_controller(6, 9), "lite6")
        self.assertEqual(robot_name_for_controller(6, 12), "uf850")
        self.assertIsNone(robot_name_for_controller(6, 99))
        self.assertIsNone(robot_name_for_controller(7, 9))

    def test_verify_controller_robot_refuses_other_and_unknown_models(self):
        fake = FakeXArmAPI()
        self.assertEqual(verify_controller_robot(fake, "xarm6_1305"), "xarm6")
        fake.device_type = 9
        with self.assertRaisesRegex(SafetyGateError, "controller reports lite6"):
            verify_controller_robot(fake, "xarm6")
        with self.assertRaisesRegex(SafetyGateError, "controller reports lite6"):
            verify_hardware_identity_and_calibration(fake, robot="xarm6", calibration_path=CALIB_PATH)
        # Always refuses unreadable or unmapped device types outside CONTROLLER_DEVICE_TYPES.
        for unmapped in (None, 0, 8, 11, 13, 99):
            fake.device_type = unmapped
            with self.assertRaisesRegex(SafetyGateError, "unknown or unreadable"):
                verify_controller_robot(fake, "xarm6")
        fake.device_type, fake.axis = 7, 7
        with self.assertRaisesRegex(SafetyGateError, "DOF"):
            verify_controller_robot(fake, "xarm6")

    def test_read_only_session_without_calibration_checks_the_model(self):
        fake = FakeXArmAPI()
        fake.device_type = 12
        with self.assertRaisesRegex(SafetyGateError, "controller reports uf850"):
            XArmRobot(robot="xarm6", read_only=True, arm_api=fake)



class ToolTcpOffsetTests(unittest.TestCase):
    def test_reference_offsets_include_ft_sensor_and_stand_lifts(self):
        np.testing.assert_allclose(expected_tool_tcp_offset("gripper_g2"), [0, 0, 178.6, 0, 0, 0])
        np.testing.assert_allclose(expected_tool_tcp_offset(None, ft_sensor=True), [0, 0, 58.6, 0, 0, 0])
        np.testing.assert_allclose(
            expected_tool_tcp_offset("gripper_g2", ft_sensor=True, camera=True), [0, 0, 240.2, 0, 0, 0])
        np.testing.assert_allclose(expected_tool_tcp_offset("bio_gripper_g2"), [157.64, 0, 59.5, 0, 0, 0])
        with self.assertRaises(ValueError):
            expected_tool_tcp_offset("unknown_tool")
        self.assertEqual(tool_stack_for_gripper_key("ft_sensor_and_gripper"), ("gripper_g2", True))
        self.assertEqual(tool_stack_for_gripper_key("robotiq_2f_85"), ("robotiq_2f_85", False))
        self.assertEqual(tool_stack_for_gripper_key(None), (None, False))

    def test_difference_uses_mm_rad_controller_and_mm_deg_reference(self):
        pos, rot = tcp_offset_difference([0, 0, 180.46, 0, 0, 0], [0, 0, 178.6, 0, 0, 0])
        self.assertAlmostEqual(pos, 1.86, places=6)
        self.assertAlmostEqual(rot, 0.0, places=6)
        pos, rot = tcp_offset_difference([0, 0, 178.6, np.radians(3.0), 0, 0], [0, 0, 178.6, 0, 0, 0])
        self.assertAlmostEqual(rot, 3.0, places=6)

    def test_real_mode_refuses_mismatch_and_sdk_sim_only_warns(self):
        fake = FakeXArmAPI()
        fake.tcp_offset = [0.0, 0.0, 180.46, 0.0, 0.0, 0.0]
        self.assertTrue(check_controller_tcp_offset(fake, tool="gripper_g2", mode="real")["passed"])
        for offset in ([0.0, 0.0, 172.0, 0.0, 0.0, 0.0], [0.0, 0.0, 188.7, 0.0, 0.0, 0.0],
                       [0.0, 0.0, 178.6, float(np.radians(3.0)), 0.0, 0.0]):
            fake.tcp_offset = offset
            with self.assertRaisesRegex(SafetyGateError, "real motion refused"):
                check_controller_tcp_offset(fake, tool="vacuum_gripper" if offset[2] == 172.0 else "gripper_g2",
                                            mode="real")
        fake.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
        err = io.StringIO()
        with redirect_stderr(err):
            result = check_controller_tcp_offset(fake, tool="vacuum_gripper", mode="sdk-sim")
            relaxed = check_controller_tcp_offset(fake, tool="vacuum_gripper", mode="real", enforce=False)
        self.assertFalse(result["passed"])
        self.assertFalse(relaxed["passed"])
        self.assertIn("[WARN]", err.getvalue())

    def test_tool_load_comes_from_the_mounted_model(self):
        fake = FakeXArmAPI()
        with XArmRobot(robot="xarm6", gripper="gripper_g2", calibration=CALIB_PATH,
                       read_only=True, arm_api=fake) as robot:
            mass, com_mm = robot.tool_load()
            self.assertAlmostEqual(mass, 0.75142, places=4)
            self.assertGreater(com_mm[2], 30.0)
            self.assertLess(com_mm[2], 70.0)
            fake.tcp_load = [mass, com_mm.tolist()]
            result = check_controller_tcp_offset(fake, tool="gripper_g2", mode="real",
                                                 expected_load=robot.tool_load())
            self.assertTrue(result["tcp_load_matches"])
            fake.tcp_load = [1.5, [0.0, 0.0, 48.0]]
            err = io.StringIO()
            with redirect_stderr(err):
                result = check_controller_tcp_offset(fake, tool="gripper_g2", mode="real",
                                                     expected_load=robot.tool_load())
            self.assertTrue(result["passed"])
            self.assertFalse(result["tcp_load_matches"])
            self.assertIn("tcp_load", err.getvalue())



class HardwareStreamTests(unittest.TestCase):
    """sdk-sim and real task runs as TCP straight lines streamed with set_servo_angle_j (tasks.hardware)."""

    # xArm 6 (.60) joints before the 2026-12-01 Robotiq run: TCP above the pick point
    START_Q6 = [-0.006983, -0.553272, -0.448553, 0.00349, 1.001816, -0.003488]
    REAL_ROBOTIQ = ["pick-place", "--robot", "xarm6", "--gripper", "robotiq_2f_85", "--mode", "real",
                    "--confirm-real"]

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._calib_tmp = tempfile.TemporaryDirectory(dir=ROOT)
        cls.addClassCleanup(cls._calib_tmp.cleanup)
        tmp = Path(cls._calib_tmp.name)
        cls.CALIBS = {
            "xarm5": (
                "XF130505TEST01",
                _nominal_calibration_yaml("xarm5", "xarm5_1305", "XF130505TEST01", tmp / "xarm5.yaml"),
            ),
            "xarm6": (SN, CALIB_PATH),
            "xarm7": (
                "XS130510TEST01",
                _nominal_calibration_yaml("xarm7", "xarm7_1305", "XS130510TEST01", tmp / "xarm7.yaml"),
            ),
        }

    def _read_only(self, fake, arm, gripper, config_path=None):
        config = load_pick_place(arm, gripper, None, config_path)
        robot = XArmRobot(robot=arm, gripper=config.gripper, scene=config.scene, model_path=config.scene_spec(),
                          calibration=self.CALIBS[arm][1], read_only=True, arm_api=fake)
        return config, robot

    def _program(self, arm, gripper, start=None):
        sn, _ = self.CALIBS[arm]
        dof = {"xarm5": 5, "xarm6": 6, "xarm7": 7}[arm]
        fake = FakeXArmAPI(sn=sn, dof=dof)
        config, robot = self._read_only(fake, arm, gripper)
        if start is None:
            q, ok = robot.solve_tcp(np.array(TASK_START[0]), np.array(TASK_START[1]),
                                    q_init=robot.model.qpos0.copy())
            self.assertTrue(ok)
            start = q[:dof]
        fake.physical_q[:dof] = start
        report = check_pick_place_trajectory(robot, config)
        self.assertTrue(report.ok)
        program = hardware.compile_hardware_program(robot, report, config.pick_place, make_checker(config.scene_spec()))
        return robot, program

    def _robotiq_fake(self):
        fake = FakeXArmAPI()
        fake.tcp_offset = [0.0, 0.0, 173.8, 0.0, 0.0, 0.0]
        fake.tcp_load = [1.035, [0.0, 0.0, 52.3]]
        fake.physical_q[:6] = self.START_Q6
        return fake

    def _cli(self, fake, args):
        def connect_fake(_ip: str):
            fake.connected = True
            return fake

        with (
            patch("ufactory_mujoco.xarm_robot._connect_xarm_sdk", side_effect=connect_fake),
            patch("time.sleep"),  # the fake controller needs no real-time pacing
            tempfile.TemporaryDirectory(dir=ROOT) as tmp,
        ):
            report = Path(tmp) / "run.json"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                try:
                    rc = int(cli_main([*args, "--ip", "192.168.1.60", "--calibration", str(CALIB_PATH),
                                       "--report", str(report)]))
                except SystemExit as exc:
                    rc = int(exc.code)
            payload = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
        return rc, payload

    @pytest.mark.slow
    def test_programs_are_tcp_straight_lines_with_gripper_actions(self):
        for arm, gripper, start in (("xarm6", "robotiq_2f_85", self.START_Q6), ("xarm5", "vacuum_gripper", None),
                                    ("xarm7", "gripper_g2", None), ("xarm7", "bio_gripper_g2", None)):
            with self.subTest(arm=arm, gripper=gripper):
                robot, program = self._program(arm, gripper, start)
                by_name = {seg.name: seg for seg in program.segments}
                self.assertEqual(list(by_name), ["approach_pre", "approach_grasp", "抬起", "运送", "放置",
                                                 "return_up", "return_home"])
                for seg in program.segments:
                    self.assertEqual(seg.kind, "line")
                    self.assertLessEqual(seg.max_line_dev_m, hardware.LINE_POS_TOL_M)
                self.assertEqual([(a.action, a.index) for a in program.actions],
                                 [(hardware.GRASP, by_name["approach_grasp"].stop),
                                  (hardware.RELEASE, by_name["放置"].stop)])
                self.assertEqual([by_name[n].fingers for n in ("approach_grasp", "抬起", "放置", "return_up")],
                                 ["open", "closed", "closed", "open"])
                # Independent FK check: the transport keeps the TCP on its straight line.
                seg = by_name["运送"]
                data = mujoco.MjData(robot.model)
                full = robot.eval_data.qpos.copy()
                p0, p1 = np.asarray(seg.line_start_m), np.asarray(seg.line_end_m)
                u = (p1 - p0) / np.linalg.norm(p1 - p0)
                for q in program.stream[seg.start:seg.stop + 1]:
                    full[:robot.n_arm] = q
                    v = fk_pose(robot.model, data, robot._tcp_site_name(), full)[0] - p0
                    self.assertLess(float(np.linalg.norm(v - (v @ u) * u)), 5e-4)
                step = float(np.max(np.abs(np.diff(program.stream, axis=0)))) / program.dt
                acc = float(np.max(np.abs(np.diff(program.stream, n=2, axis=0)))) / program.dt**2
                self.assertLessEqual(step, robot.max_joint_speed_rad_s * 1.05)
                self.assertLessEqual(acc, hardware.MAX_JOINT_ACC_RAD_S2)
                self.assertEqual(program.finger_states_checked, gripper != "vacuum_gripper")
                self.assertGreater(program.min_floor_clearance_m, 0.0)
                chunks = program.chunks()
                self.assertEqual([c[2] for c in chunks], [hardware.GRASP, hardware.RELEASE, None])
                self.assertEqual((chunks[0][0], chunks[-1][1]), (0, len(program.stream) - 1))
                self.assertTrue(all(a[1] == b[0] for a, b in zip(chunks, chunks[1:], strict=False)))

    def test_closed_fingers_are_checked_against_the_floor(self):
        # 18.9 mm lower than the preset: the open 2F-85 fingers (12.9 mm above the TCP) still clear the
        # floor, so trajectory check passes, but the closed fingertips (0.5 mm below the TCP) go into it.
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            cfg_file = Path(tmp) / "low.yaml"
            cfg_file.write_text("pick_place:\n  flange_grasp_z_m: 0.1680\n", encoding="utf-8")
            fake = self._robotiq_fake()
            config, robot = self._read_only(fake, "xarm6", "robotiq_2f_85", str(cfg_file))
            report = check_pick_place_trajectory(robot, config)
            self.assertTrue(report.ok)
            with self.assertRaisesRegex(SafetyGateError, "closed fingers|collide where the arm stops"):
                hardware.compile_hardware_program(robot, report, config.pick_place, make_checker(config.scene_spec()))

    def test_real_run_replays_the_program_in_sdk_sim_then_streams_the_same_samples(self):
        fake = self._robotiq_fake()
        rc, payload = self._cli(fake, self.REAL_ROBOTIQ)
        self.assertEqual(rc, 0, payload)
        self.assertEqual((payload["executor"], payload["requested_executor"]), ("servo_j", "servo_cartesian"))
        self.assertTrue(payload["sdk_sim"]["passed"])
        self.assertEqual(payload["sdk_sim"]["program_sha256"], payload["program_sha256"])
        names = [c[0] for c in fake.calls]
        sim_on = fake.calls.index(("set_simulation_robot", (True,)))
        sim_off = fake.calls.index(("set_simulation_robot", (False,)))
        virtual = [c[1][0] for c in fake.calls[sim_on:sim_off] if c[0] == "set_servo_angle_j"]
        physical = [c[1][0] for c in fake.calls[sim_off:] if c[0] == "set_servo_angle_j"]
        samples = payload["hardware_program"]["samples"]
        self.assertEqual(len(physical), samples - 1)
        self.assertEqual(physical, virtual)  # the arm gets exactly the stream sdk-sim replayed
        self.assertEqual(names.count("set_servo_angle"), 2)  # virtual and physical deploy moves only
        mode = None
        for name, args in fake.calls:
            if name == "set_mode":
                mode = args[0]
            elif name == "robotiq_set_position":
                self.assertEqual(mode, 0)  # gripper commands only in position mode
        execution = payload["hardware_execution"]
        self.assertEqual(execution["sent_samples"], samples - 1)
        self.assertEqual([s["action"] for s in execution["streams"]], ["grasp", "release", None])
        self.assertTrue(all(row["max_line_dev_mm"] <= 0.5 for row in execution["tcp_line_deviation"]))
        self.assertFalse(payload["object_detected"])

    @pytest.mark.slow
    def test_base_plate_lowers_the_program_and_is_reported(self):
        """--base-plate: the compiled grasp ends one plate thickness lower in the base frame, the clearance
        to the (lowered) floor stays, and the sdk-sim/real report and start line record the table."""
        from ufactory_mujoco.tasks._common import table_line

        programs = {}
        for plate in (False, True):
            config = load_pick_place("xarm6", "robotiq_2f_85", None, None, base_plate=plate)
            robot = XArmRobot(robot="xarm6", gripper=config.gripper, scene=config.scene,
                              model_path=config.scene_spec(), calibration=self.CALIBS["xarm6"][1],
                              read_only=True, arm_api=self._robotiq_fake())
            report = check_pick_place_trajectory(robot, config)
            self.assertTrue(report.ok)
            programs[plate] = hardware.compile_hardware_program(robot, report, config.pick_place,
                                                                make_checker(config.scene_spec()))
        grasp = {plate: next(s for s in program.segments if s.name == "approach_grasp")
                 for plate, program in programs.items()}
        self.assertAlmostEqual(grasp[True].line_end_m[2], grasp[False].line_end_m[2] - 0.008, places=6)
        self.assertAlmostEqual(programs[True].min_floor_clearance_m, programs[False].min_floor_clearance_m,
                               delta=5e-4)

        rc, payload = self._cli(self._robotiq_fake(), [*self.REAL_ROBOTIQ, "--base-plate"])
        self.assertEqual(rc, 0, payload)
        self.assertIs(payload["base_plate"], True)
        self.assertEqual(payload["table_z_mm"], -8.0)
        rc, payload = self._cli(self._robotiq_fake(), self.REAL_ROBOTIQ)
        self.assertEqual(rc, 0, payload)
        self.assertIs(payload["base_plate"], False)
        self.assertEqual(payload["table_z_mm"], 0.0)
        on_line = table_line(True, -0.008)
        off_line = table_line(False, 0.0)
        self.assertIn("on", on_line)
        self.assertIn("-8.0 mm", on_line)
        self.assertIn("off", off_line)
        self.assertIn("0.0 mm", off_line)

    @pytest.mark.slow
    def test_robotiq_object_detection_and_drop_are_reported(self):
        spec = get_robotiq_spec("robotiq_2f_85")
        for drop_after, held in ((None, True), (2, False)):
            with self.subTest(drop_after=drop_after):
                fake = self._robotiq_fake()
                fake.robotiq_object_register = spec.gap_m_to_register(0.030)  # a 30 mm cube
                fake.robotiq_drop_after_reads = drop_after
                rc, payload = self._cli(fake, self.REAL_ROBOTIQ)
                self.assertEqual(rc, 0, payload)
                self.assertTrue(payload["object_detected"])
                self.assertTrue(payload["object_grasped_inferred"])
                self.assertEqual(payload["object_held_until_release"], held)
                after = payload["gripper_status"]["after_close"]
                self.assertEqual(after["object"], "contact_while_closing")
                self.assertAlmostEqual(after["gap_mm"], 30.0, delta=0.5)
                self.assertEqual(after["current_ma"], 300)
                self.assertEqual(payload["gripper_status"]["after_release"]["object"], "at_requested_position")

    def test_compile_failure_refuses_before_any_motion(self):
        fake = self._robotiq_fake()
        planner = hardware.plan_cartesian_line

        def no_converge(*args, **kwargs):
            return planner(*args, **kwargs)[0], False

        with patch("ufactory_mujoco.tasks.hardware.plan_cartesian_line", side_effect=no_converge):
            rc, payload = self._cli(fake, self.REAL_ROBOTIQ)
        self.assertEqual(rc, 1)
        self.assertIn("did not converge", payload.get("error", ""))
        self.assertEqual(fake.motion_calls, [])
        self.assertNotIn("set_simulation_robot", [c[0] for c in fake.calls])

    @pytest.mark.slow
    def test_stream_monitor_stops_the_arm(self):
        dt = 0.02

        class Clock:
            def __init__(self, oversleep: float):
                self.t, self.oversleep = 0.0, oversleep

            def now(self) -> float:
                return self.t

            def sleep(self, seconds: float) -> None:
                self.t += seconds + self.oversleep

        def offset_joint1(fake, n):
            if n == 3:
                fake.physical_q[0] += 0.06

        def controller_error(fake, n):
            if n == 2:
                fake.error_code = 31

        cases = (
            ("tracking", offset_joint1, 0.0, "tracking error"),
            ("controller error", controller_error, 0.0, "error_code=31"),
            ("minor lateness", None, 0.3 * dt, "late samples within one second"),
            ("missed period", None, 1.5 * dt, "missed a full control period"),
            ("start", None, 0.0, "stream start error"),
        )
        for label, hook, oversleep, message in cases:
            with self.subTest(label), patch("time.sleep"):
                fake = FakeXArmAPI()
                fake.servo_j_hook = hook
                approval = authorize_real_motion(fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True,
                                                 confirm_real=True, cycles=1)
                with XArmRobot(robot="xarm6", gripper="gripper_g2", calibration=CALIB_PATH, read_only=False,
                               approval=approval, arm_api=fake) as robot:
                    q0 = robot.get_joint_positions() + (0.01 if label == "start" else 0.0)
                    q = q0 + np.outer(np.linspace(0.0, 0.05, 11), [1.0, 0, 0, 0, 0, 0])
                    with self.assertRaisesRegex(SafetyGateError, message):
                        robot.stream_joint_positions(q, dt, clock=Clock(oversleep))
                    if label != "start":
                        self.assertIn(("set_state", (4,)), fake.calls)
                    self.assertEqual(fake.physical_servo_j > 0, label != "start")



def test_fake_xarm_api_matches_real_sdk_signatures():
    xarm_wrapper = pytest.importorskip("xarm.wrapper")
    XArmAPI = xarm_wrapper.XArmAPI

    required_kinds = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )

    for name, fake_fn in inspect.getmembers(FakeXArmAPI, predicate=inspect.isfunction):
        if name.startswith("_"):
            continue
        real_fn = getattr(XArmAPI, name, None)
        assert callable(real_fn), f"FakeXArmAPI.{name} missing from xarm.wrapper.XArmAPI"

        fake_params = {k: p for k, p in inspect.signature(fake_fn).parameters.items() if k != "self"}
        real_params = {k: p for k, p in inspect.signature(real_fn).parameters.items() if k != "self"}

        for p_name, p in fake_params.items():
            if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            assert p_name in real_params, (
                f"FakeXArmAPI.{name} has invented parameter {p_name!r} not in XArmAPI.{name}"
            )

        fake_has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in fake_params.values())
        real_has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in real_params.values())
        if fake_has_varkw:
            assert real_has_varkw, (
                f"FakeXArmAPI.{name} accepts **kwargs but XArmAPI.{name} does not"
            )

        for p_name, p in real_params.items():
            if p.kind in required_kinds and p.default is inspect.Parameter.empty:
                assert p_name in fake_params, (
                    f"FakeXArmAPI.{name} omits required XArmAPI parameter {p_name!r}"
                )
                assert fake_params[p_name].default is inspect.Parameter.empty, (
                    f"FakeXArmAPI.{name}.{p_name} must be required like XArmAPI.{name}"
                )



def test_verify_ready_state_rejects_non_integer_and_boolean_states():
    bad_responses = (
        (0, 2.9),
        (0, 2.0),
        (0, "2"),
        (0, True),
        (0, False),
        (0, np.bool_(True)),
        (0.0, 2),
        (False, 2),
        ("0", 2),
        (0, None),
        [0, 2],
    )
    for bad_res in bad_responses:
        fake = FakeXArmAPI()
        fake.state = 2
        fake.get_state = lambda _r=bad_res, _f=fake: (_f.calls.append(("get_state", ())) or _r)  # type: ignore[method-assign]
        with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0):
            with pytest.raises(SafetyGateError, match="invalid response"):
                verify_ready_state(fake, label="strict-int-check")
        assert fake.calls[-1] == ("set_state", (4,))

    for good_res in ((0, 2), (np.int64(0), np.int64(2))):
        fake_ok = FakeXArmAPI()
        fake_ok.get_state = lambda _r=good_res: _r  # type: ignore[method-assign]
        with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0):
            assert verify_ready_state(fake_ok, label="strict-int-ok") == 2



def test_xarm_robot_allows_initial_stop_but_blocks_mid_session_stop():
    # First-time ready allows fault-free initial state 4 and 5
    for init_state in (4, 5):
        fake = FakeXArmAPI()
        fake.state = init_state
        approval = authorize_real_motion(
            fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
        )
        with XArmRobot(
            robot="xarm6",
            gripper="gripper_g2",
            calibration=CALIB_PATH,
            read_only=False,
            approval=approval,
            arm_api=fake,
        ) as robot:
            q0 = robot.get_joint_positions()
            with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0):
                robot.move_joints(q0 + np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0]), duration=0.5)
            assert fake.state == 2

    # Mid-session STOP (state=4) between segments aborts and refuses to resume
    fake = FakeXArmAPI()
    fake.state = 5
    approval = authorize_real_motion(
        fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(
        robot="xarm6",
        gripper="gripper_g2",
        calibration=CALIB_PATH,
        read_only=False,
        approval=approval,
        arm_api=fake,
    ) as robot:
        q0 = robot.get_joint_positions()
        with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0):
            robot.move_joints(q0 + np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0]), duration=0.5)
            fake.calls.clear()
            fake.state = 4
            for action in (
                lambda: robot.move_joints(q0 + np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]), duration=0.5),
                lambda: robot.set_joint_positions(q0 + np.array([0.06, 0.0, 0.0, 0.0, 0.0, 0.0])),
                lambda: robot.stream_joint_positions(
                    np.vstack([q0 + np.array([0.05, 0, 0, 0, 0, 0]), q0 + np.array([0.06, 0, 0, 0, 0, 0])]),
                    0.02,
                ),
                lambda: robot.set_gripper(0.5),
            ):
                with pytest.raises(SafetyGateError, match="STOP"):
                    action()
            assert [c for c in fake.calls if c[0] in ("set_state", "set_servo_angle", "set_servo_angle_j",
                                                        "set_gripper_position", "motion_enable")] == []

    # Calling robot.stop() mid-session also prevents subsequent moves
    fake_stop = FakeXArmAPI()
    approval_stop = authorize_real_motion(
        fake_stop, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(
        robot="xarm6",
        gripper="gripper_g2",
        calibration=CALIB_PATH,
        read_only=False,
        approval=approval_stop,
        arm_api=fake_stop,
    ) as robot:
        q0 = robot.get_joint_positions()
        with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0):
            robot.move_joints(q0 + np.array([0.03, 0.0, 0.0, 0.0, 0.0, 0.0]), duration=0.5)
            robot.stop()
            fake_stop.state = 2
            fake_stop.calls.clear()
            with pytest.raises(SafetyGateError, match="STOP"):
                robot.move_joints(q0, duration=0.5)
            assert [c for c in fake_stop.calls if c[0] in ("set_state", "set_servo_angle")] == []

    # Mid-session state 5 (firmware mode/param transition) can still re-ready when error_code == 0
    fake5 = FakeXArmAPI()
    approval5 = authorize_real_motion(
        fake5, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(
        robot="xarm6",
        gripper="gripper_g2",
        calibration=CALIB_PATH,
        read_only=False,
        approval=approval5,
        arm_api=fake5,
    ) as robot:
        q0 = robot.get_joint_positions()
        with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0):
            robot.move_joints(q0 + np.array([0.03, 0.0, 0.0, 0.0, 0.0, 0.0]), duration=0.5)
            fake5.state = REPORT_STATE_DECEL_STOP
            robot.move_joints(q0, duration=0.5)
            assert fake5.state == 2



def test_p0_assert_controller_healthy_ready_interrupt_and_sdk_sim_external_stop():
    from ufactory_mujoco.safety import assert_controller_healthy

    # 1) assert_controller_healthy fails closed on non-zero/malformed get_err_warn_code()
    for bad_res in ((-1, [0, 0]), (0, [0]), None, ("0", [0, 0])):
        fake_ew = FakeXArmAPI()
        fake_ew.error_code = 0
        fake_ew.warn_code = 0
        fake_ew.get_err_warn_code = lambda _r=bad_res: _r  # type: ignore[method-assign]
        with pytest.raises(SafetyGateError, match="get_err_warn_code"):
            assert_controller_healthy(fake_ew)

    # 2) verify_ready_state calls set_state(4) on KeyboardInterrupt during wait sleep
    fake_irq = FakeXArmAPI()
    with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.05), patch(
        "ufactory_mujoco.safety.time.sleep", side_effect=KeyboardInterrupt
    ):
        with pytest.raises(KeyboardInterrupt):
            verify_ready_state(fake_irq, label="ctrl-c-ready")
    assert ("set_state", (4,)) in fake_irq.calls

    # 3) run_sdk_simulation refuses to re-enable if external STOP arrives before cleanup
    checker = CollisionChecker(model_dir("xarm6") / "scene.xml", ignore_pairs=[("link_base", "world")])
    shadow = np.tile(np.array([0.0, -0.5, -0.4, 0.0, 0.9, 0.0]), (3, 1))
    fake_stop = FakeXArmAPI()
    orig_servo_j = fake_stop.set_servo_angle_j
    last_n = {"n": 0}

    def stop_on_last(angles, **kwargs):
        last_n["n"] += 1
        rc = orig_servo_j(angles, **kwargs)
        if last_n["n"] == len(shadow) - 1:
            fake_stop.state = 4
        return rc

    fake_stop.set_servo_angle_j = stop_on_last  # type: ignore[method-assign]
    with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0), patch("ufactory_mujoco.safety.time.sleep"):
        with pytest.raises(SafetyGateError, match="STOP state"):
            run_sdk_simulation(
                fake_stop,
                robot="xarm6",
                calibration=CALIB_PATH,
                shadow_joint_stream_rad=shadow,
                checker=checker,
                trajectory_ok=True,
                cycles=1,
                step_dt_s=0.0,
            )
    assert fake_stop.is_simulation_robot is False
    sim_off_idx = fake_stop.calls.index(("set_simulation_robot", (False,)))
    assert not any(c[0] in ("set_state", "motion_enable") for c in fake_stop.calls[sim_off_idx:])

    # 4) check_controller_tcp_offset writes None (not NaN) when tcp_load is unreadable/NaN
    fake_load = FakeXArmAPI()
    fake_load.tcp_load = [float("nan"), [0.0, 0.0, 0.0]]
    res = check_controller_tcp_offset(
        fake_load,
        tool="gripper_g2",
        mode="sdk-sim",
        expected_load=(0.82, [0.0, 0.0, 48.0]),
        settle_timeout_s=0.0,
    )
    assert res["controller_tcp_load_kg"] is None
    assert res["controller_tcp_load_com_mm"] is None
    assert res["tcp_load_matches"] is False
    json.dumps(res, allow_nan=False)



def test_p2_batch1_xarm_robot_and_safety_hardening() -> None:
    """P2-2..P2-6: mode timeout, stop latching, measured stream start, check_baud, fail-closed close & hash."""
    # P2-2: _prepare_mode timeout triggers stop() + SafetyGateError without caching mode
    fake_mode_fail = FakeXArmAPI()
    approval_mode = authorize_real_motion(
        fake_mode_fail, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
    )
    fake_mode_fail.set_mode = lambda mode=0: 0  # type: ignore[method-assign]
    with XArmRobot(
        robot="xarm6", calibration=CALIB_PATH, read_only=False, approval=approval_mode, arm_api=fake_mode_fail
    ) as r_mode:
        with patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None):
            with patch(
                "ufactory_mujoco.xarm_robot.time.monotonic",
                side_effect=[0.0, 0.0, 0.6],
            ):
                with pytest.raises(SafetyGateError, match="did not switch to 1"):
                    r_mode.set_joint_positions(r_mode.get_joint_positions() + 0.01)
        assert r_mode._motion_prepared_mode is None
        assert r_mode._stopped_mid_session is True
        with pytest.raises(SafetyGateError, match="entered STOP"):
            r_mode.move_joints(np.zeros(6), duration=1.0)

    # P2-3: non-zero return in set_joint_positions / move_joints routes via self.stop() and latches STOP
    for action_name in ("set_joint_positions", "move_joints"):
        fake_stop = FakeXArmAPI()
        appr_stop = authorize_real_motion(
            fake_stop, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
        )
        with XArmRobot(
            robot="xarm6", calibration=CALIB_PATH, read_only=False, approval=appr_stop, arm_api=fake_stop
        ) as r_stop:
            q0 = r_stop.get_joint_positions()
            if action_name == "set_joint_positions":
                fake_stop.set_servo_angle_j = lambda *a, **kw: 9  # type: ignore[method-assign]
                with pytest.raises(SafetyGateError, match="set_servo_angle_j failed"):
                    r_stop.set_joint_positions(q0 + 0.01)
            else:
                fake_stop.set_servo_angle = lambda *a, **kw: 9  # type: ignore[method-assign]
                with pytest.raises(SafetyGateError, match="set_servo_angle failed"):
                    r_stop.move_joints(q0 + 0.01, duration=1.0)
            assert r_stop._stopped_mid_session is True
            assert r_stop._motion_prepared_mode is None
            assert fake_stop.state == 4

    # P2-4: move_tcp syncs qpos, stream checks measured joints, execute_trajectory hits endpoint & mode 0
    fake_exec = FakeXArmAPI()
    appr_exec = authorize_real_motion(
        fake_exec, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(
        robot="xarm6", calibration=CALIB_PATH, read_only=False, approval=appr_exec, arm_api=fake_exec
    ) as r_exec:
        # Stale target vs different encoder angle (is_real=True) must trigger stream start error
        q_target = np.zeros(6)
        q_encoder = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])

        def _split_servo_angle(is_radian: bool = True, is_real: bool = False):
            del is_radian
            return 0, (q_encoder if is_real else q_target).tolist()

        orig_get_angle = fake_exec.get_servo_angle
        fake_exec.get_servo_angle = _split_servo_angle  # type: ignore[method-assign]
        with pytest.raises(SafetyGateError, match="start error"):
            r_exec.stream_joint_positions(np.vstack([q_target, q_target]), dt=0.02)
        fake_exec.get_servo_angle = orig_get_angle  # type: ignore[method-assign]

        # move_tcp calls _sync_qpos() before solving IK (not stale data.qpos)
        fake_exec.physical_q[:6] = np.array([0.1, -0.5, -0.4, 0.0, 0.9, 0.0])
        r_exec.data.qpos[:6] = np.full(6, 2.5)
        with patch.object(r_exec, "_sync_qpos", wraps=r_exec._sync_qpos) as sync_spy:
            p_cur, q_cur_rot = fk_pose(r_exec.model, r_exec.eval_data, r_exec._site, fake_exec.physical_q[:6])
            r_exec.move_tcp(p_cur, q_cur_rot, duration=0.5, wait=True)
            assert sync_spy.call_count >= 1

        # execute_trajectory hits final sample even when total_duration is not a multiple of dt & returns to mode 0
        q_start = r_exec.get_joint_positions()
        q_end = q_start + np.array([0.03, 0.0, 0.0, 0.0, 0.0, 0.0])
        traj = JointTrajectory(
            times=np.array([0.0, 0.015, 0.030, 0.045]),
            q=np.linspace(q_start, q_end, 4),
            qd=np.zeros((4, 6)),
            qdd=np.zeros((4, 6)),
        )
        with patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None):
            r_exec.execute_trajectory(traj, wait=False)
        np.testing.assert_allclose(r_exec.get_joint_positions(), q_end, atol=1e-9)
        assert fake_exec.mode == 0

    # P2-5: read_only=True passes check_baud=False for Robotiq & Bio G2 (+ set_baud_checkset_enable(False));
    # close() stops controller if get_state() fails.
    fake_rq = FakeXArmAPI()
    with XArmRobot(
        robot="xarm6", gripper="robotiq_2f_85", calibration=CALIB_PATH, read_only=True, arm_api=fake_rq
    ) as rq_ro:
        _ = rq_ro.get_gripper_position()
        _ = rq_ro.gripper_status()
        rq_calls = [c for c in fake_rq.calls if c[0] == "robotiq_get_status"]
        assert rq_calls and all(("check_baud", False) in c[1][1] for c in rq_calls)

    fake_bio = FakeXArmAPI()
    with XArmRobot(
        robot="xarm6", gripper="bio_gripper_g2", calibration=CALIB_PATH, read_only=True, arm_api=fake_bio
    ) as bio_ro:
        _ = bio_ro.get_gripper_position()
        assert ("set_baud_checkset_enable", (False,)) in fake_bio.calls
        assert ("get_bio_gripper_g2_position", (("check_baud", False),)) in fake_bio.calls
        baud_calls = [c[1][0] for c in fake_bio.calls if c[0] == "set_baud_checkset_enable"]
        assert baud_calls == [False, True]
        assert fake_bio._baud_checkset is True

    # Restores baud checkset even when get_bio_gripper_g2_position raises
    fake_bio_err = FakeXArmAPI()
    fake_bio_err.get_bio_gripper_g2_position = lambda **_kw: (_ for _ in ()).throw(RuntimeError("io err"))  # type: ignore[method-assign]
    with XArmRobot(
        robot="xarm6", gripper="bio_gripper_g2", calibration=CALIB_PATH, read_only=True, arm_api=fake_bio_err
    ) as bio_err_ro:
        with pytest.raises(RuntimeError, match="io err"):
            bio_err_ro.get_gripper_position()
        baud_err_calls = [c[1][0] for c in fake_bio_err.calls if c[0] == "set_baud_checkset_enable"]
        assert baud_err_calls == [False, True]
        assert fake_bio_err._baud_checkset is True

    # Does not touch baud checkset if already disabled beforehand
    fake_bio_off = FakeXArmAPI()
    fake_bio_off._baud_checkset = False
    with XArmRobot(
        robot="xarm6", gripper="bio_gripper_g2", calibration=CALIB_PATH, read_only=True, arm_api=fake_bio_off
    ) as bio_off_ro:
        _ = bio_off_ro.get_gripper_position()
        assert not any(c[0] == "set_baud_checkset_enable" for c in fake_bio_off.calls)
        assert fake_bio_off._baud_checkset is False

    # _prepare_mode stays fail-closed when arm.mode drops to None during polling
    fake_mode_none = FakeXArmAPI()
    approval_mode_none = authorize_real_motion(
        fake_mode_none, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
    )

    def _drop_mode_to_none(mode: int = 0):
        fake_mode_none.calls.append(("set_mode", (int(mode),)))
        fake_mode_none.mode = None  # type: ignore[assignment]
        return 0

    fake_mode_none.set_mode = _drop_mode_to_none  # type: ignore[method-assign]
    with XArmRobot(
        robot="xarm6", calibration=CALIB_PATH, read_only=False, approval=approval_mode_none, arm_api=fake_mode_none
    ) as r_mode_none:
        with patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None):
            with patch(
                "ufactory_mujoco.xarm_robot.time.monotonic",
                side_effect=[0.0, 0.0, 0.6],
            ):
                with pytest.raises(SafetyGateError, match="did not switch to 1"):
                    r_mode_none.set_joint_positions(r_mode_none.get_joint_positions() + 0.01)
        assert r_mode_none._motion_prepared_mode is None
        assert r_mode_none._stopped_mid_session is True
        assert fake_mode_none.state == 4

    fake_close = FakeXArmAPI()
    appr_close = authorize_real_motion(
        fake_close, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
    )
    r_close = XArmRobot(
        robot="xarm6", calibration=CALIB_PATH, read_only=False, approval=appr_close, arm_api=fake_close
    )
    fake_close.state = 2
    fake_close.get_state = lambda: (_ for _ in ()).throw(RuntimeError("state lost"))  # type: ignore[method-assign]
    r_close.close()
    assert ("set_state", (4,)) in fake_close.calls
    assert fake_close.state == 4

    # P2-6: authorize_real_motion rejects omitted/blank config_sha256 or program_sha256 when sdk_evidence is present
    fake_auth = FakeXArmAPI()
    calib_obj = load_kinematics_calibration(CALIB_PATH, robot="xarm6", serial_number=SN)
    valid_ev = SdkSimEvidence(
        passed=True,
        robot="xarm6",
        serial_number=SN,
        calibration_sha256=calib_obj.sha256,
        config_sha256="cfg_ok",
        program_sha256="prog_ok",
        shadow_stream_sha256="s_sha",
        firmware_stream_sha256="f_sha",
        samples=2,
        max_joint_error_rad=0.0,
        max_ee_error_m=0.0,
        min_distance_m=0.1,
        physical_joint_drift_rad=0.0,
        created_at_unix_s=0.0,
    )
    with pytest.raises(SafetyGateError, match="non-empty config_sha256"):
        authorize_real_motion(
            fake_auth,
            robot="xarm6",
            calibration=CALIB_PATH,
            trajectory_ok=True,
            confirm_real=True,
            cycles=1,
            program_sha256="prog_ok",
            sdk_evidence=valid_ev,
            require_sdk_evidence=True,
        )
    with pytest.raises(SafetyGateError, match="non-empty program_sha256"):
        authorize_real_motion(
            fake_auth,
            robot="xarm6",
            calibration=CALIB_PATH,
            trajectory_ok=True,
            confirm_real=True,
            cycles=1,
            config_sha256="cfg_ok",
            program_sha256="   ",
            sdk_evidence=valid_ev,
            require_sdk_evidence=True,
        )



def test_h3_measured_vs_target_feedback_split_and_fail_closed(monkeypatch, tmp_path):
    """H3-1: real-joint callers must use is_real=True encoder angles and never fall back on TypeError."""
    from ufactory_mujoco.safety import assert_arm_still, read_measured_arm_joint_positions
    from ufactory_mujoco.tasks import _common as tasks_common, dynamics as tasks_dyn

    # 1) Legacy SDK without is_real kwarg must fail closed (never fall back to target angles)
    class LegacyNoIsRealAPI(FakeXArmAPI):
        def get_servo_angle(self, is_radian: bool = True):  # type: ignore[override]
            del is_radian
            return 0, self.physical_q.tolist()

    legacy = LegacyNoIsRealAPI()
    with pytest.raises(SafetyGateError, match="is_real=True"):
        read_measured_arm_joint_positions(legacy, 6)
    with pytest.raises(SafetyGateError, match="is_real=True"):
        assert_arm_still(legacy, 6, window_s=0.0)
    with pytest.raises(SafetyGateError, match="is_real=True"):
        validate_fk_ik_with_controller(legacy, robot="xarm6", calibration=CALIB_PATH)
    with pytest.raises(SafetyGateError, match="is_real=True"):
        XArmRobot(robot="xarm6", calibration=CALIB_PATH, read_only=True, arm_api=legacy)

    # 2) Target (is_real=False) != Encoder (is_real=True) routing across XArmRobot & safety checks
    class SplitFeedbackAPI(FakeXArmAPI):
        def __init__(self):
            super().__init__()
            self.target_q = np.zeros(7, dtype=float)
            self.physical_q[:6] = np.array([0.25, -0.5, -0.4, 0.0, 0.9, 0.0])
            self.servo_calls: list[bool] = []

        def get_servo_angle(self, is_radian: bool = True, is_real: bool = False):
            del is_radian
            self.servo_calls.append(bool(is_real))
            self.calls.append(("get_servo_angle", (bool(is_real),)))
            if self.is_simulation_robot:
                return 0, (self.physical_q if is_real else self.virtual_q).tolist()
            return 0, (self.physical_q if is_real else self.target_q).tolist()

    split = SplitFeedbackAPI()
    appr = authorize_real_motion(
        split, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(robot="xarm6", calibration=CALIB_PATH, read_only=False, approval=appr, arm_api=split) as robot:
        np.testing.assert_allclose(robot.get_joint_positions(), split.physical_q[:6])
        np.testing.assert_allclose(robot.get_joint_positions(measured=False), split.target_q[:6])
        assert split.servo_calls[-2:] == [True, False]

        # move_tcp solves IK from measured encoder q (not stale target_q) even with stale data.qpos
        robot.data.qpos[:6] = np.zeros(6)
        p_enc, q_enc = fk_pose(robot.model, robot.eval_data, robot._site, split.physical_q[:6])
        seen_q_init: list[np.ndarray] = []
        orig_solve_tcp = robot.solve_tcp

        def spy_solve_tcp(pos, quat=None, q_init=None):
            seed = robot._eval_qpos(q_init, "q_init")
            seen_q_init.append(seed[:6].copy())
            return orig_solve_tcp(pos, quat, q_init=seed)

        with patch.object(robot, "solve_tcp", side_effect=spy_solve_tcp):
            robot.move_tcp(p_enc, q_enc, duration=0.5, wait=True)
        np.testing.assert_allclose(seen_q_init[0], split.physical_q[:6], atol=1e-9)

        # set_joint_positions step limit uses encoder q (target is 0, encoder is 0.25)
        with pytest.raises(SafetyGateError, match="servo step cap"):
            robot.set_joint_positions(np.zeros(6))

    # run_sdk_simulation reads target angles inside sim replay, and encoder angles for stationary/drift
    split_sim = SplitFeedbackAPI()
    split_sim.physical_q[:6] = np.array([0.0, -0.5, -0.4, 0.0, 0.9, 0.0])
    split_sim.target_q[:6] = np.full(6, 0.8)  # target differs wildly from stationary physical encoder
    checker = CollisionChecker(
        model_dir("xarm6") / "scene.xml", ignore_pairs=[("link_base", "world")], query_margin=1e-9
    )
    shadow = np.linspace(split_sim.physical_q[:6], split_sim.physical_q[:6] + np.array([0.1, 0, 0, 0, 0, 0]), 3)
    ev = run_sdk_simulation(
        split_sim,
        robot="xarm6",
        calibration=CALIB_PATH,
        shadow_joint_stream_rad=shadow,
        checker=checker,
        trajectory_ok=True,
        cycles=1,
        step_dt_s=0.0,
    )
    assert ev.passed, ev.failures
    assert ev.physical_joint_drift_rad == pytest.approx(0.0)

    # tasks/_common.py live drift check before real motion must detect encoder drift even when target matches start
    split_drift = SplitFeedbackAPI()
    split_drift.physical_q[:6] = np.array(HardwareStreamTests.START_Q6, dtype=float)
    split_drift.target_q[:6] = split_drift.physical_q[:6].copy()
    split_drift.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]

    def _inject_drift_during_sdk_sim(arm, **kw):
        res = run_sdk_simulation(arm, **kw)
        # Physical arm moved after sdk-sim, while target stays stale at start pose
        split_drift.physical_q[0] += 0.05
        return res

    err_buf = io.StringIO()
    with (
        patch("ufactory_mujoco.xarm_robot._connect_xarm_sdk", return_value=split_drift),
        patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None),
        patch.object(tasks_common, "run_sdk_simulation", side_effect=_inject_drift_during_sdk_sim),
        redirect_stderr(err_buf),
    ):
        rc = tasks_common.manipulation_main(
            "pick-place",
            ["--robot", "xarm6", "--ip", "192.0.2.1", "--calibration", str(CALIB_PATH), "--mode", "real",
             "--confirm-real", "--headless", "--report", str(tmp_path / "pp_drift.json")],
        )
    assert rc == 1
    assert "drifted" in err_buf.getvalue()

    # tasks/dynamics.py live drift check before real motion must detect encoder drift when target stays stale
    split_dyn = SplitFeedbackAPI()
    split_dyn.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    split_dyn.tcp_offset = [0.0] * 6
    split_dyn.physical_q[:6] = np.array(tasks_dyn.PRESETS["xarm6"][0], dtype=float)
    split_dyn.target_q[:6] = split_dyn.physical_q[:6].copy()

    def _inject_dyn_drift(arm, **kw):
        res = run_sdk_simulation(arm, **kw)
        split_dyn.physical_q[0] += 0.05
        return res

    with (
        patch("ufactory_mujoco.xarm_robot._connect_xarm_sdk", return_value=split_dyn),
        patch("time.sleep", return_value=None),
        patch.object(tasks_dyn, "run_sdk_simulation", side_effect=_inject_dyn_drift),
    ):
        report = tasks_dyn.run_hardware_dynamics_validation(
            robot="xarm6",
            mode="real",
            ip="192.0.2.1",
            calibration=CALIB_PATH,
            confirm_real=True,
        )
    assert report["success"] is False
    assert any("drifted" in f for f in report["failures"]), report["failures"]



def test_h3_execute_trajectory_frequency_cap_and_clock():
    """H3-2: execute_trajectory guarantees dt in [0.02, 0.04] s (<= 50 Hz) and hits endpoints."""

    class FakeClock:
        def __init__(self):
            self.t = 0.0
            self.sleeps: list[float] = []

        def now(self) -> float:
            return self.t

        def sleep(self, seconds: float) -> None:
            self.sleeps.append(seconds)
            self.t += seconds

    cases = [
        ("1ms", np.array([0.0, 0.001]), 0.02, 1, 0.02),
        ("19ms", np.array([0.0, 0.019]), 0.02, 1, 0.02),
        ("20ms", np.array([0.0, 0.020]), 0.02, 1, 0.02),
        ("21ms", np.array([0.0, 0.021]), 0.021, 1, 0.021),
        ("40ms", np.array([0.0, 0.020, 0.040]), 0.02, 2, 0.04),
        ("45ms", np.array([0.0, 0.015, 0.030, 0.045]), 0.0225, 2, 0.045),
        ("nonuniform_60ms", np.array([0.0, 0.005, 0.025, 0.060]), 0.02, 3, 0.06),
    ]
    for label, times, exp_dt, exp_sent, exp_dur in cases:
        fake = FakeXArmAPI()
        appr = authorize_real_motion(
            fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
        )
        with XArmRobot(
            robot="xarm6", calibration=CALIB_PATH, read_only=False, approval=appr, arm_api=fake
        ) as robot:
            q0 = robot.get_joint_positions()
            delta = np.array([0.0005, 0.0, 0.0, 0.0, 0.0, 0.0])
            q_end = q0 + delta
            q_mat = np.linspace(q0, q_end, len(times))
            traj = JointTrajectory(
                times=times,
                q=q_mat,
                qd=np.zeros_like(q_mat),
                qdd=np.zeros_like(q_mat),
            )
            clk = FakeClock()
            with patch.object(robot, "stream_joint_positions", wraps=robot.stream_joint_positions) as spy:
                with patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None):
                    robot.execute_trajectory(traj, wait=False, clock=clk)
            sent_waypoints = spy.call_args.args[0]
            sent_dt = spy.call_args.kwargs["dt"]
            assert 0.02 <= sent_dt <= 0.04, f"{label}: dt={sent_dt}"
            assert sent_dt == pytest.approx(exp_dt), f"{label}"
            assert len(sent_waypoints) - 1 == exp_sent, f"{label}"
            assert (len(sent_waypoints) - 1) * sent_dt == pytest.approx(exp_dur), f"{label}"
            np.testing.assert_allclose(sent_waypoints[0], q0, atol=1e-12)
            np.testing.assert_allclose(sent_waypoints[-1], q_end, atol=1e-12)
            np.testing.assert_allclose(robot.get_joint_positions(), q_end, atol=1e-9)
            assert fake.mode == 0



def test_adjacent_gaps_strict_int_and_initial_mode_none():
    """Adjacent gaps: _strict_int rejects bool/float/None SDK codes; initial arm.mode=None polls & fails closed."""
    from ufactory_mujoco.safety import read_arm_joint_positions, read_measured_arm_joint_positions

    for bad_code in (False, True, 0.5, None, "0"):
        bad_arm = FakeXArmAPI()
        bad_arm.get_servo_angle = lambda is_radian=True, is_real=False, _bc=bad_code: (_bc, [0.0] * 6)  # type: ignore[method-assign]
        with pytest.raises(SafetyGateError):
            read_arm_joint_positions(bad_arm, 6)
        with pytest.raises(SafetyGateError):
            read_measured_arm_joint_positions(bad_arm, 6)

    for bad_code in (False, 0.5, None):
        fake = FakeXArmAPI()
        appr = authorize_real_motion(
            fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
        )
        with XArmRobot(robot="xarm6", calibration=CALIB_PATH, read_only=False, approval=appr, arm_api=fake) as robot:
            q0 = robot.get_joint_positions()
            fake.set_servo_angle_j = lambda *a, _bc=bad_code, **kw: _bc  # type: ignore[method-assign]
            with pytest.raises(SafetyGateError, match="set_servo_angle_j failed"):
                robot.stream_joint_positions(np.vstack([q0, q0]), dt=0.02)
            assert fake.state == 4

    # Initial arm.mode=None must still poll mode after prepare_arm_for_motion and fail closed if still None
    fake_init_none = FakeXArmAPI()
    fake_init_none.mode = None  # type: ignore[assignment]
    fake_init_none.set_mode = lambda mode=0: 0  # type: ignore[method-assign]
    appr_none = authorize_real_motion(
        fake_init_none, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(
        robot="xarm6", calibration=CALIB_PATH, read_only=False, approval=appr_none, arm_api=fake_init_none
    ) as robot_none:
        with patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None):
            with patch("ufactory_mujoco.xarm_robot.time.monotonic", side_effect=[0.0, 0.0, 0.6]):
                with pytest.raises(SafetyGateError, match="did not switch to 1"):
                    robot_none.set_joint_positions(robot_none.get_joint_positions() + 0.01)
        assert fake_init_none.state == 4



def test_stream_and_set_joint_positions_recheck_measured_joints_after_servo_ready():
    """Issue 2: drift during servo-ready wait is caught before any set_servo_angle_j is sent."""
    q_base = np.array([0.0, -0.5, -0.4, 0.0, 0.9, 0.0])
    q_stream = np.vstack([q_base, q_base + np.array([0.001, 0, 0, 0, 0, 0])])

    class _FakeClock:
        def __init__(self):
            self.t = 0.0

        def now(self) -> float:
            return self.t

        def sleep(self, s: float) -> None:
            self.t += s

    # 1) stream_joint_positions: drift before wait vs drift during _wait_for_servo_ready both fail with 0 servo cmds
    for when in ("before_wait", "during_wait"):
        fake = FakeXArmAPI()
        fake.state = 2
        fake.physical_q[:6] = q_base
        approval = authorize_real_motion(
            fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
        )
        with XArmRobot(
            robot="xarm6",
            gripper="gripper_g2",
            calibration=CALIB_PATH,
            read_only=False,
            approval=approval,
            arm_api=fake,
        ) as robot:
            if when == "before_wait":
                fake.physical_q[0] += 0.12

            def hook_wait(_arm, *_a, _f=fake, _w=when, **_kw):
                if _w == "during_wait":
                    _f.physical_q[0] += 0.12

            with (
                patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0),
                patch("ufactory_mujoco.safety.time.sleep", return_value=None),
                patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None),
                patch("ufactory_mujoco.xarm_robot._wait_for_servo_ready", side_effect=hook_wait),
            ):
                with pytest.raises(SafetyGateError, match="start error"):
                    robot.stream_joint_positions(q_stream, dt=0.02, clock=_FakeClock())

        servo_cmds = [c for c in fake.calls if c[0] == "set_servo_angle_j"]
        assert servo_cmds == []
        if when == "during_wait":
            assert fake.state == 4

    # 2) set_joint_positions: drift injected during mode-1 prepare_arm_for_motion is caught before servo_j
    fake_single = FakeXArmAPI()
    fake_single.state = 2
    fake_single.physical_q[:6] = q_base
    approval_single = authorize_real_motion(
        fake_single, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(
        robot="xarm6",
        gripper="gripper_g2",
        calibration=CALIB_PATH,
        read_only=False,
        approval=approval_single,
        arm_api=fake_single,
    ) as robot_single:
        def hook_prepare(arm, *, mode=0, **_kw):
            arm.mode = mode
            arm.state = 2
            if mode == 1:
                arm.physical_q[0] += 0.25
            return 2

        with (
            patch("ufactory_mujoco.xarm_robot.prepare_arm_for_motion", side_effect=hook_prepare),
            patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None),
        ):
            with pytest.raises(SafetyGateError, match="after servo ready"):
                robot_single.set_joint_positions(q_base + np.array([0.01, 0, 0, 0, 0, 0]))
        assert [c for c in fake_single.calls if c[0] == "set_servo_angle_j"] == []
        assert fake_single.state == 4



def test_h04_xarm_robot_latches_stop_on_initial_prepare_mode_failure() -> None:
    """H04: initial _prepare_mode STOP/timeout failure latches _stopped_mid_session and blocks retry."""
    fake = FakeXArmAPI()
    fake.state = 4
    approval = authorize_real_motion(
        fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
    )
    fake.set_state = lambda state=0: (  # type: ignore[method-assign]
        fake.calls.append(("set_state", (int(state),))),
        setattr(fake, "state", 4),
    ) and 0
    with XArmRobot(
        robot="xarm6",
        gripper="gripper_g2",
        calibration=CALIB_PATH,
        read_only=False,
        approval=approval,
        arm_api=fake,
    ) as robot:
        assert not robot._has_prepared_motion
        with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0):
            with pytest.raises(SafetyGateError, match="did not enter ready state"):
                robot.enter_position_mode()
        assert robot._stopped_mid_session is True
        assert robot._motion_prepared_mode is None
        fake.calls.clear()
        with pytest.raises(SafetyGateError, match="entered STOP"):
            robot.enter_position_mode()
        assert not any(c == ("set_state", (0,)) for c in fake.calls)



def test_m04_get_robot_sn_validation_and_xarm_sdk_min_version_gate(monkeypatch) -> None:
    """M04: get_robot_sn rejects malformed/non-int responses; XArmRobot rejects SDK < 1.18.20."""
    from ufactory_mujoco.calibration import CalibrationError, get_robot_sn

    for bad_res in (
        ["XI130505L56A01"],
        "XI130505L56A01",
        [-1, "XI130505L56A01"],
        (False, "XI130505L56A01"),
        (None, "XI130505L56A01"),
        (0, ["XI130505L56A01"]),
    ):
        arm = FakeXArmAPI()
        arm.get_robot_sn = lambda _r=bad_res: _r  # type: ignore[method-assign]
        with pytest.raises(CalibrationError):
            get_robot_sn(arm)

    # Externally constructed xarm.* handle is also gated by xarm-python-sdk >= 1.18.20.
    class _FakeRealSdkHandle(FakeXArmAPI):
        pass

    _FakeRealSdkHandle.__module__ = "xarm.wrapper"
    monkeypatch.setattr("ufactory_mujoco._sdk.installed_xarm_sdk_version", lambda: "1.18.19")
    with pytest.raises(SafetyGateError, match="1.18.20"):
        XArmRobot(robot="xarm6", calibration=CALIB_PATH, read_only=True, arm_api=_FakeRealSdkHandle())



def test_l04_xarm_robot_joint_state_validation_stream_health_and_init_interrupt() -> None:
    """L04: validate get_joint_states before mutating qpos, use _strict_int in stream health, disconnect on KI."""
    arm = FakeXArmAPI()
    robot = XArmRobot(robot="xarm6", calibration=CALIB_PATH, read_only=True, arm_api=arm)
    saved_qpos = robot.data.qpos.copy()

    for bad_states, bad_torque in (
        ((0, ([0.0] * 3, [0.0] * 6, [0.0] * 6)), (0, [0.0] * 6)),
        ((0, ([float("nan")] * 6, [0.0] * 6, [0.0] * 6)), (0, [0.0] * 6)),
        ((0, ([0.0] * 6, [float("inf")] * 6, [0.0] * 6)), (0, [0.0] * 6)),
        ((0, ([0.0] * 6, [0.0] * 6, [0.0] * 6)), (0, [float("nan")] * 6)),
        ((0, ([0.0] * 6, [0.0] * 6, [0.0] * 6)), (0, [0.0] * 2)),
        ((0, "bad"), (0, [0.0] * 6)),
    ):
        arm.get_joint_states = lambda is_radian=True, num=3, _r=bad_states: _r  # type: ignore[method-assign]
        arm.get_joints_torque = lambda _r=bad_torque: _r  # type: ignore[method-assign]
        with pytest.raises(SafetyGateError):
            robot.get_joint_states()
        np.testing.assert_array_equal(robot.data.qpos, saved_qpos)

    for attr, bad_val in (("state", True), ("error_code", False), ("warn_code", True), ("state", None)):
        arm_h = FakeXArmAPI()
        bot_h = XArmRobot(robot="xarm6", calibration=CALIB_PATH, read_only=True, arm_api=arm_h)
        setattr(arm_h, attr, bad_val)
        with pytest.raises(SafetyGateError, match="unreadable"):
            bot_h._check_stream_health(1)

    ki_arm = FakeXArmAPI()
    ki_arm.disconnect = lambda: ki_arm.calls.append(("disconnect", ()))  # type: ignore[method-assign]
    with patch("ufactory_mujoco.xarm_robot._connect_xarm_sdk", return_value=ki_arm), patch(
        "ufactory_mujoco.xarm_robot.verify_controller_identity",
        side_effect=KeyboardInterrupt,
    ):
        with pytest.raises(KeyboardInterrupt):
            XArmRobot("192.0.2.1", robot="xarm6", read_only=True)
    assert ("disconnect", ()) in ki_arm.calls


def test_a18_read_tcp_offset_settled_accepts_sdk_normal_and_rich_and_rejects_real():
    """A18: xArm SDK >= 1.18.20 normal & rich packets settle tcp_offset (even on error 1-17); real is rejected."""
    import contextlib
    import struct
    from types import SimpleNamespace

    from ufactory_mujoco.calibration import CalibrationError, read_tcp_offset_settled

    with contextlib.redirect_stdout(io.StringIO()):
        xarm_wrapper = pytest.importorskip("xarm.wrapper")
        XArmAPI = xarm_wrapper.XArmAPI

    for report_type, pkt_len in (("normal", 145), ("rich", 245)):
        arm = XArmAPI(do_not_open=True, report_type=report_type, is_radian=True)
        inner = arm._arm
        inner.arm_cmd = SimpleNamespace()
        inner._stream_report = SimpleNamespace(connected=True, close=lambda: None)
        inner._is_sync = True
        inner._version_number = [2, 8, 0]
        inner._is_old_protocol = False
        arm.get_err_warn_code = lambda: (0, [0, 0])

        # Before any packet arrives, both normal and rich must fail closed on timeout=0.
        with pytest.raises(CalibrationError, match="initial report"):
            read_tcp_offset_settled(arm, timeout_s=0.0)

        # SDK >= 1.18.20 updates tcp_offset even while controller error 1-17 (e.g. 14) is active.
        packet = bytearray(pkt_len)
        struct.pack_into(">IB", packet, 0, pkt_len, 2)
        packet[89] = 14
        struct.pack_into("<f", packet, 99, 75.0)
        struct.pack_into("<f", packet, 115, 1.0)
        inner._handle_report_data(bytes(packet))
        assert arm.error_code == 14
        offset = read_tcp_offset_settled(arm, timeout_s=0.0)
        np.testing.assert_allclose(offset, [0.0, 0.0, 75.0, 0.0, 0.0, 0.0], atol=1e-5)

    # Real report stream does not carry tcp_offset and must be refused immediately.
    arm_real = XArmAPI(do_not_open=True, report_type="real", is_radian=True)
    arm_real._arm._stream_report = SimpleNamespace(connected=True, close=lambda: None)
    arm_real.get_err_warn_code = lambda: (0, [0, 0])
    with pytest.raises(CalibrationError, match="report stream type 'real'"):
        read_tcp_offset_settled(arm_real, timeout_s=0.0)


def test_prepare_arm_for_motion_preserves_mid_sequence_external_stop_and_allows_state_5():
    """05: External STOP(4) during motion_enable/set_mode must not be overwritten by set_state(0); state 5 passes."""
    from ufactory_mujoco.safety import prepare_arm_for_motion

    # 1) Normal transition state 5 after set_mode proceeds to set_state(0) and reaches ready state 2.
    arm_ok = FakeXArmAPI()
    arm_ok.state = 4
    orig_set_mode = arm_ok.set_mode

    def _mode_to_5(mode=0):
        rc = orig_set_mode(mode)
        arm_ok.state = 5
        return rc

    arm_ok.set_mode = _mode_to_5  # type: ignore[method-assign]
    assert prepare_arm_for_motion(arm_ok, mode=0, settle_s=0.0, allow_initial_stop=True) == 2
    assert ("set_state", (0,)) in arm_ok.calls

    # 2) Starting from ready state 2 (allow_initial_stop=False): external STOP(4) during set_mode refuses set_state(0).
    arm_stop = FakeXArmAPI()
    arm_stop.state = 2

    def _mode_external_stop(mode=0):
        arm_stop.calls.append(("set_mode", (mode,)))
        arm_stop.state = 4
        return 0

    arm_stop.set_mode = _mode_external_stop  # type: ignore[method-assign]
    with pytest.raises(SafetyGateError, match="STOP state \\(4\\)"):
        prepare_arm_for_motion(arm_stop, mode=0, settle_s=0.0, allow_initial_stop=False)
    assert ("set_state", (0,)) not in arm_stop.calls
    assert arm_stop.state == 4

    # 3) Starting from initial STOP(4) with allow_initial_stop=True: once motion_enable moves to 5,
    # a new external STOP(4) during set_mode is still treated as mid-sequence STOP and preserved.
    arm_re = FakeXArmAPI()
    arm_re.state = 4

    def _enable_to_5(enable=True):
        arm_re.calls.append(("motion_enable", (enable,)))
        arm_re.state = 5
        return 0

    def _mode_new_stop(mode=0):
        arm_re.calls.append(("set_mode", (mode,)))
        arm_re.state = 4
        return 0

    arm_re.motion_enable = _enable_to_5  # type: ignore[method-assign]
    arm_re.set_mode = _mode_new_stop  # type: ignore[method-assign]
    with pytest.raises(SafetyGateError, match="STOP state \\(4\\)"):
        prepare_arm_for_motion(arm_re, mode=0, settle_s=0.0, allow_initial_stop=True)
    assert ("set_state", (0,)) not in arm_re.calls
    assert arm_re.state == 4


def test_prepare_arm_for_motion_rejects_disallowed_stop_before_any_write():
    """C1: When allow_initial_stop=False, STOP(4) on initial read or _ensure_ready second read issues zero writes."""
    from ufactory_mujoco.dynamics.connection import XArmConnection
    from ufactory_mujoco.safety import prepare_arm_for_motion

    # 1) Direct prepare_arm_for_motion with STOP(4) on initial read issues zero writes.
    arm_init_stop = FakeXArmAPI()
    arm_init_stop.state = 4
    arm_init_stop.motor_enable_states = [1] * 6
    arm_init_stop.motor_brake_states = [1] * 6
    write_cmds = ("motion_enable", "set_mode", "set_state")
    with pytest.raises(SafetyGateError, match="STOP state \\(4\\)"):
        prepare_arm_for_motion(arm_init_stop, mode=0, settle_s=0.0, allow_initial_stop=False)
    assert [c[0] for c in arm_init_stop.calls if c[0] in write_cmds] == []

    # 2) Via XArmConnection._ensure_ready: first read=2, second read=4 -> zero writes and _stopped=True.
    arm_between = FakeXArmAPI()
    arm_between.state = 2
    arm_between.motor_enable_states = [1] * 6
    arm_between.motor_brake_states = [1] * 6
    reads = {"n": 0}

    def _state_seq():
        reads["n"] += 1
        if reads["n"] == 2:
            arm_between.state = 4
        return (0, arm_between.state)

    arm_between.get_state = _state_seq  # type: ignore[method-assign]
    sess = XArmConnection.__new__(XArmConnection)
    sess.arm = arm_between
    sess.dof = 6
    sess.read_only = False
    sess._motion_mode = 0
    sess._stopped = False
    sess._ready_established = True
    sess._sim_collision_active = False
    sess._motion_approval = object()
    sess._sim_approval = None
    with pytest.raises(SafetyGateError, match="STOP state \\(4\\)"):
        sess._ensure_ready(mode=0, allow_stop=False)
    assert [c[0] for c in arm_between.calls if c[0] in write_cmds] == []
    assert sess._stopped is True

    # 3) StopBetweenReads: state 2 before set_mode, set_mode -> 5, state read becomes 4 -> never sends set_state(0).
    arm_mode_stop = FakeXArmAPI()
    arm_mode_stop.state = 2
    arm_mode_stop.motor_enable_states = [1] * 6
    arm_mode_stop.motor_brake_states = [1] * 6
    mreads = {"n": 0}

    def _mode_state_seq():
        mreads["n"] += 1
        if mreads["n"] == 2:
            arm_mode_stop.state = 4
        return (0, arm_mode_stop.state)

    def _mode_to_5_stop(mode=0):
        arm_mode_stop.calls.append(("set_mode", (mode,)))
        arm_mode_stop.state = 5
        return 0

    arm_mode_stop.get_state = _mode_state_seq  # type: ignore[method-assign]
    arm_mode_stop.set_mode = _mode_to_5_stop  # type: ignore[method-assign]
    with pytest.raises(SafetyGateError, match="STOP state \\(4\\)"):
        prepare_arm_for_motion(arm_mode_stop, mode=0, settle_s=0.0, allow_initial_stop=False)
    assert ("set_state", (0,)) not in arm_mode_stop.calls
    assert arm_mode_stop.state == 4


def test_user_subclass_of_xarm_sdk_enforces_version_gate_in_robot_and_fk_export(tmp_path: Path):
    """08: User-module subclasses of an xarm SDK class still trigger minimum SDK version checks."""
    from ufactory_mujoco import _sdk
    from ufactory_mujoco.controller_fk import export_controller_fk_calibration

    FakeSdkBase = type("FakeSdkBase", (FakeXArmAPI,), {"__module__": "xarm.wrapper.xarm_api"})

    class UserSdkSubclass(FakeSdkBase):
        pass

    assert UserSdkSubclass.__module__ != "xarm.wrapper.xarm_api"
    assert _sdk.is_xarm_sdk_instance(UserSdkSubclass()) is True

    sub_arm = UserSdkSubclass()
    with patch.object(_sdk, "installed_xarm_sdk_version", return_value="1.18.19"):
        with pytest.raises(SafetyGateError, match="1.18.19 is unsupported"):
            XArmRobot("192.0.2.1", robot="xarm6", read_only=True, arm_api=sub_arm)
        rc = export_controller_fk_calibration(None, tmp_path, arm=sub_arm)
        assert rc == 1


def test_motion_approval_binds_digests_program_session_and_single_use():
    """Verified MotionApproval enforces digests, session binding, exact program execution, and one-time use."""
    from ufactory_mujoco.safety import (
        is_motion_approval_consumed,
        prepare_verified_real_motion,
        stream_sha256,
    )
    from ufactory_mujoco.tasks import hardware
    from ufactory_mujoco.trajectory import plan_ptp_quintic

    calib_obj = load_kinematics_calibration(CALIB_PATH, robot="xarm6", serial_number=SN)
    q0 = np.array([0.0, -0.5, -0.4, 0.0, 0.9, 0.0], dtype=np.float64)
    q_mid = q0 + np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0])
    q_end = q0 + np.array([0.02, 0.0, 0.0, 0.0, 0.0, 0.0])
    stream_a = np.vstack([q0, q_mid, q_end])
    stream_b = np.vstack([q0, q_mid + np.array([0.0, 0.005, 0.0, 0.0, 0.0, 0.0]), q_end])

    def _make_ev(cfg: str, prog: str, stream: np.ndarray, *, step_dt_s: float | None = 0.02) -> SdkSimEvidence:
        sh = stream_sha256(stream)
        return SdkSimEvidence(
            passed=True,
            robot="xarm6",
            serial_number=SN,
            calibration_sha256=calib_obj.sha256,
            config_sha256=cfg,
            program_sha256=prog,
            shadow_stream_sha256=sh,
            firmware_stream_sha256=sh,
            samples=int(len(stream)),
            max_joint_error_rad=0.0,
            max_ee_error_m=0.0,
            min_distance_m=0.1,
            physical_joint_drift_rad=0.0,
            created_at_unix_s=0.0,
            step_dt_s=step_dt_s,
        )

    def _make_program(
        pre: np.ndarray,
        stream: np.ndarray,
        actions: tuple[hardware.ProgramAction, ...],
        dt: float = 0.02,
    ) -> hardware.HardwareProgram:
        return hardware.HardwareProgram(
            dt=dt,
            preposition=pre,
            stream=stream,
            segments=(),
            actions=actions,
            min_distance_m=0.1,
            min_floor_clearance_m=0.1,
            finger_states_checked=False,
            sha256=hardware.program_sha256(dt, pre, stream, actions),
        )

    # 1) HardwareProgram arrays are read-only and verify_digest() detects forged sha256
    prog_ro = _make_program(q0[None, :], stream_a, ())
    assert prog_ro.preposition.flags.writeable is False
    assert prog_ro.stream.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        prog_ro.stream[0, 0] = 0.5
    forged_prog = hardware.HardwareProgram(
        dt=0.02,
        preposition=q0[None, :],
        stream=stream_a,
        segments=(),
        actions=(),
        min_distance_m=0.1,
        min_floor_clearance_m=0.1,
        finger_states_checked=False,
        sha256="f" * 64,
    )
    with pytest.raises(SafetyGateError, match="digest mismatch"):
        forged_prog.verify_digest()

    # 2) Single-stream verified approval: enforces digests/binding, blocks free primitives, relocks after 1 run
    fake1 = FakeXArmAPI()
    fake1.physical_q[:6] = q0
    fake1.virtual_q = fake1.physical_q.copy()
    fake_other_conn = FakeXArmAPI()  # same robot, same SN, same calibration, different connection
    fake_other_conn.physical_q[:6] = q0
    fake_other_conn.virtual_q = fake_other_conn.physical_q.copy()

    cfg_a = "a" * 64
    cfg_b = "b" * 64
    prog_stream_a = stream_sha256(stream_a)
    ev_stream = _make_ev(cfg_a, prog_stream_a, stream_a, step_dt_s=0.02)

    with (
        XArmRobot(
            robot="xarm6",
            gripper="gripper_g2",
            calibration=CALIB_PATH,
            read_only=True,
            config_sha256=cfg_a,
            arm_api=fake1,
        ) as robot1,
        XArmRobot(
            robot="xarm6",
            gripper="gripper_g2",
            calibration=CALIB_PATH,
            read_only=True,
            config_sha256=cfg_a,
            arm_api=fake_other_conn,
        ) as robot_other_conn,
        XArmRobot(
            robot="xarm6",
            gripper="robotiq_2f_85",
            calibration=CALIB_PATH,
            read_only=True,
            config_sha256=cfg_a,
            arm_api=fake1,
        ) as robot_other_shell,
    ):
        appr_stream = prepare_verified_real_motion(
            fake1,
            robot="xarm6",
            calibration=calib_obj,
            trajectory_ok=True,
            confirm_real=True,
            cycles=1,
            config_sha256=cfg_a,
            program_sha256=prog_stream_a,
            sdk_evidence=ev_stream,
            expected_start_q=q0,
            live_q=q0,
            bound_connection=robot1,
        )

        # Missing / blank / mismatched digests refused without consuming token
        with pytest.raises(SafetyGateError, match="config_sha256"):
            robot1.unlock_motion(appr_stream)
        with pytest.raises(SafetyGateError, match="program_sha256"):
            robot1.unlock_motion(appr_stream, config_sha256=cfg_a)
        with pytest.raises(SafetyGateError, match="config_sha256"):
            robot1.unlock_motion(appr_stream, config_sha256=cfg_b, program_sha256=prog_stream_a)
        with pytest.raises(SafetyGateError, match="program_sha256"):
            robot1.unlock_motion(appr_stream, config_sha256=cfg_a, program_sha256="c" * 64)

        # Same robot/SN/calibration on another connection or another XArmRobot connection refused
        with pytest.raises(SafetyGateError, match="different controller connection"):
            robot_other_conn.unlock_motion(appr_stream, config_sha256=cfg_a, program_sha256=prog_stream_a)
        with pytest.raises(SafetyGateError, match="different robot connection"):
            robot_other_shell.unlock_motion(appr_stream, config_sha256=cfg_a, program_sha256=prog_stream_a)
        assert not is_motion_approval_consumed(appr_stream)
        assert fake1.motion_calls == []

        # Valid unlock consumes token immediately
        robot1.unlock_motion(appr_stream, config_sha256=cfg_a, program_sha256=prog_stream_a)
        assert is_motion_approval_consumed(appr_stream)
        assert robot1.motion_unlocked is True

        # Reusing the consumed token on the same or any connection fails immediately
        with pytest.raises(SafetyGateError, match="already been used"):
            robot1.unlock_motion(appr_stream, config_sha256=cfg_a, program_sha256=prog_stream_a)

        # Free primitives, swapped stream, modified dt, and mismatched HardwareProgram are all refused with 0 commands
        traj = plan_ptp_quintic(q0, q_mid, duration=0.2, dt=0.02)
        p_now, quat_now = robot1.get_tcp_pose()
        for illegal in (
            lambda: robot1.enter_position_mode(),
            lambda: robot1.move_joints(q_mid, duration=0.5),
            lambda: robot1.move_tcp(p_now, quat_now, duration=0.5),
            lambda: robot1.set_joint_positions(q_mid),
            lambda: robot1.execute_trajectory(traj),
            lambda: robot1.set_gripper(0.5),
            lambda: robot1.set_gripper_gap(0.03),
            lambda: robot1.set_collision_sensitivity(3),
            lambda: robot1.set_collision_rebound(True),
            lambda: robot1.stream_joint_positions(stream_b, dt=0.02),
            lambda: robot1.stream_joint_positions(stream_a, dt=0.01),
            lambda: hardware.execute_hardware_program(robot1, prog_ro, grasp_gap_m=0.022),
        ):
            with pytest.raises(SafetyGateError):
                illegal()
        assert fake1.motion_calls == []

        # Executing the exact verified stream once succeeds and automatically relocks the session
        with (
            patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0),
            patch("ufactory_mujoco.safety.time.sleep", return_value=None),
            patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None),
        ):
            stats = robot1.stream_joint_positions(stream_a, dt=0.02)
        assert stats.sent_samples == 2
        assert robot1.motion_unlocked is False
        assert robot1.read_only is True

        # Second execution on the now-relocked session is refused, and old token cannot re-unlock
        with pytest.raises(SafetyGateError, match="read-only|MotionApproval"):
            robot1.stream_joint_positions(stream_a, dt=0.02)
        with pytest.raises(SafetyGateError, match="already been used"):
            robot1.unlock_motion(appr_stream, config_sha256=cfg_a, program_sha256=prog_stream_a)

    # 3) Multi-step HardwareProgram verified approval: blocks swapped program & free calls, relocks after 1 run
    fake_prog = FakeXArmAPI()
    q_pre = q0 - np.array([0.02, 0.0, 0.0, 0.0, 0.0, 0.0])
    fake_prog.physical_q[:6] = q_pre
    fake_prog.virtual_q = fake_prog.physical_q.copy()
    pre_a = np.vstack([q_pre, q0])
    actions_a = (
        hardware.ProgramAction(1, hardware.GRASP),
        hardware.ProgramAction(2, hardware.RELEASE),
    )
    prog_a = _make_program(pre_a, stream_a, actions_a, dt=0.02)
    prog_b = _make_program(pre_a, stream_b, actions_a, dt=0.02)
    ev_prog = _make_ev(cfg_a, prog_a.sha256, prog_a.stream, step_dt_s=0.02)

    with XArmRobot(
        robot="xarm6",
        gripper="gripper_g2",
        calibration=CALIB_PATH,
        read_only=True,
        config_sha256=cfg_a,
        arm_api=fake_prog,
    ) as robot_prog:
        appr_prog = prepare_verified_real_motion(
            fake_prog,
            robot="xarm6",
            calibration=calib_obj,
            trajectory_ok=True,
            confirm_real=True,
            cycles=1,
            config_sha256=cfg_a,
            program_sha256=prog_a.sha256,
            sdk_evidence=ev_prog,
            expected_start_q=q_pre,
            live_q=q_pre,
            bound_connection=robot_prog,
        )
        robot_prog.unlock_motion(appr_prog, config_sha256=cfg_a, program_sha256=prog_a.sha256)

        # Direct stream_joint_positions (bypassing preposition/actions) and swapped program are refused
        with pytest.raises(SafetyGateError, match="program_sha256"):
            robot_prog.stream_joint_positions(prog_a.stream, dt=prog_a.dt)
        with pytest.raises(SafetyGateError, match="program_sha256"):
            hardware.execute_hardware_program(robot_prog, prog_b, grasp_gap_m=0.022)
        with pytest.raises(SafetyGateError, match="digest mismatch"):
            hardware.execute_hardware_program(robot_prog, forged_prog, grasp_gap_m=0.022)
        assert fake_prog.motion_calls == []

        # Executing the exact verified HardwareProgram succeeds once and relocks
        with (
            patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0),
            patch("ufactory_mujoco.safety.time.sleep", return_value=None),
            patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None),
        ):
            rec, fb = hardware.execute_hardware_program(robot_prog, prog_a, grasp_gap_m=0.022)
        assert rec["gripper_actuated"] is True
        assert len(rec["streams"]) == 2
        assert fb.shape == prog_a.stream.shape
        assert robot_prog.motion_unlocked is False
        assert robot_prog.read_only is True

        # Re-running the same program a second time is refused
        with pytest.raises(SafetyGateError, match="read-only|MotionApproval"):
            hardware.execute_hardware_program(robot_prog, prog_a, grasp_gap_m=0.022)

    # 4) Execution failure mid-program stops arm and relocks session
    fake_err = FakeXArmAPI()
    fake_err.physical_q[:6] = q_pre
    fake_err.virtual_q = fake_err.physical_q.copy()
    fake_err.set_servo_angle_j = lambda *a, **kw: 1  # type: ignore[method-assign]
    with XArmRobot(
        robot="xarm6",
        gripper="gripper_g2",
        calibration=CALIB_PATH,
        read_only=True,
        config_sha256=cfg_a,
        arm_api=fake_err,
    ) as robot_err:
        appr_err = prepare_verified_real_motion(
            fake_err,
            robot="xarm6",
            calibration=calib_obj,
            trajectory_ok=True,
            confirm_real=True,
            cycles=1,
            config_sha256=cfg_a,
            program_sha256=prog_a.sha256,
            sdk_evidence=ev_prog,
            expected_start_q=q_pre,
            live_q=q_pre,
            bound_connection=robot_err,
        )
        robot_err.unlock_motion(appr_err, config_sha256=cfg_a, program_sha256=prog_a.sha256)
        with (
            patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0),
            patch("ufactory_mujoco.safety.time.sleep", return_value=None),
            patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None),
        ):
            with pytest.raises(SafetyGateError, match="set_servo_angle_j failed"):
                hardware.execute_hardware_program(robot_err, prog_a, grasp_gap_m=0.022)
        assert robot_err.motion_unlocked is False
        assert robot_err.read_only is True
        assert ("set_state", (4,)) in fake_err.calls

    # 4b) Tampered waypoint or out-of-order step inside verified execution window is refused and relocks
    fake_step = FakeXArmAPI()
    fake_step.physical_q[:6] = q_pre
    fake_step.virtual_q = fake_step.physical_q.copy()
    with XArmRobot(
        robot="xarm6",
        gripper="gripper_g2",
        calibration=CALIB_PATH,
        read_only=True,
        config_sha256=cfg_a,
        arm_api=fake_step,
    ) as robot_step:
        appr_step = prepare_verified_real_motion(
            fake_step,
            robot="xarm6",
            calibration=calib_obj,
            trajectory_ok=True,
            confirm_real=True,
            cycles=1,
            config_sha256=cfg_a,
            program_sha256=prog_a.sha256,
            sdk_evidence=ev_prog,
            expected_start_q=q_pre,
            live_q=q_pre,
            bound_connection=robot_step,
        )
        robot_step.unlock_motion(appr_step, config_sha256=cfg_a, program_sha256=prog_a.sha256)
        with robot_step._verified_program_execution(
            dt=prog_a.dt,
            preposition=prog_a.preposition,
            stream=prog_a.stream,
            actions=tuple((a.index, a.action) for a in prog_a.actions),
        ):
            with pytest.raises(SafetyGateError, match="does not match verified preposition"):
                robot_step.move_joints(q_mid, duration=0.5)
            with pytest.raises(SafetyGateError, match="preposition waypoints have not completed"):
                robot_step.stream_joint_positions(prog_a.stream[:2], dt=prog_a.dt)
        assert robot_step.motion_unlocked is False
        assert robot_step.read_only is True
        assert fake_step.motion_calls == []

    # 5) Non-sdk-sim token is still single-use, connection-bound, and relocked on close()
    fake_ns1 = FakeXArmAPI()
    fake_ns2 = FakeXArmAPI()
    tok_ns = authorize_real_motion(
        fake_ns1,
        robot="xarm6",
        calibration=CALIB_PATH,
        trajectory_ok=True,
        confirm_real=True,
        cycles=1,
        config_sha256=cfg_a,
        program_sha256=prog_stream_a,
    )
    with (
        XArmRobot(robot="xarm6", calibration=CALIB_PATH, read_only=True, arm_api=fake_ns1) as r_ns1,
        XArmRobot(robot="xarm6", calibration=CALIB_PATH, read_only=True, arm_api=fake_ns2) as r_ns2,
        XArmRobot(robot="xarm6", calibration=CALIB_PATH, read_only=True, arm_api=fake_ns1) as r_ns1_dup,
    ):
        with pytest.raises(SafetyGateError, match="different controller connection"):
            r_ns2.unlock_motion(tok_ns)
        with pytest.raises(SafetyGateError, match="config_sha256"):
            r_ns1.unlock_motion(tok_ns, config_sha256=cfg_b)
        r_ns1.unlock_motion(tok_ns, config_sha256=cfg_a, program_sha256=prog_stream_a)
        assert is_motion_approval_consumed(tok_ns)
        with pytest.raises(SafetyGateError, match="already been used"):
            r_ns1_dup.unlock_motion(tok_ns)
        r_ns1.close()
        assert r_ns1.motion_unlocked is False
        assert r_ns1.read_only is True
