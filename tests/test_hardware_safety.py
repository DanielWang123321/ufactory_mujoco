"""Offline hardware-safety tests: XArmRobot, calibration SHA-256, FK/IK check, sdk-sim, and safety gate."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import copy
import inspect
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
import yaml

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
    read_tcp_offset,
    read_tcp_offset_settled as _orig_read_tcp_offset_settled,
    tcp_mm_rpy_to_flange_m_quat,
)
from ufactory_mujoco.cli import main as cli_main
from ufactory_mujoco.kinematics_validation import validate_fk_ik_with_controller
from ufactory_mujoco.preflight import make_checker, preflight_pick_place
from ufactory_mujoco.robotiq import get_robotiq_spec
from ufactory_mujoco.robots import model_dir
from ufactory_mujoco.tasks import hardware
from ufactory_mujoco.tasks._common import TASK_START
from ufactory_mujoco.tasks.pick_place import _load as load_pick_place
from ufactory_mujoco.safety import (
    READY_SETTLE_S,
    REPORT_STATE_DECEL_STOP,
    ControllerSimApproval,
    SdkSimEvidence,
    are_motors_enabled,
    authorize_controller_sim,
    authorize_dynamics_hardware_check,
    authorize_real_motion,
    check_controller_tcp_offset,
    expected_tool_tcp_offset,
    prepare_arm_for_motion,
    robot_name_for_controller,
    run_sdk_simulation,
    tcp_offset_difference,
    tool_stack_for_gripper_key,
    verify_controller_robot,
    verify_hardware_identity_and_calibration,
    verify_ready_state,
)

from _helpers import (
    SYNTHETIC_LITE6_SN,
    SYNTHETIC_XARM6_SN,
    synthetic_calibration_path,
)

ROOT = Path(__file__).resolve().parent.parent
SN = SYNTHETIC_XARM6_SN
CALIB_PATH = synthetic_calibration_path("xarm6", serial_number=SN)


def _instant_tcp_offset_settled(arm, **_kw):
    return _orig_read_tcp_offset_settled(arm, timeout_s=0.0)


def tearDownModule() -> None:
    FakeXArmAPI._CACHED_MODEL = None


class FakeXArmAPI:
    """Deterministic fake xArm SDK controller for offline safety and sdk-sim tests."""

    _CACHED_MODEL: mujoco.MjModel | None = None

    @classmethod
    def _shared_model(cls) -> mujoco.MjModel:
        if cls._CACHED_MODEL is None:
            model = mujoco.MjModel.from_xml_path(str(model_dir("xarm6") / "xarm6.xml"))
            if CALIB_PATH.is_file():
                calib = load_kinematics_calibration(CALIB_PATH, robot="xarm6", serial_number=SN)
                apply_calibration_to_model(model, calib, mujoco.MjData(model))
            cls._CACHED_MODEL = model
        return cls._CACHED_MODEL

    def __init__(self, ip: str = "192.168.1.60", *, dof: int = 6, sn: str = SN):
        self.ip = ip
        self.axis = dof
        self.device_type = {5: 5, 6: 6, 7: 7}.get(dof)
        self.sn = sn
        self.connected = True
        self.state = 5
        self.mode = 0
        self.error_code = 0
        self.warn_code = 0
        self.is_simulation_robot = False
        self.tcp_load = [0.82, [0.0, 0.0, 48.0]]
        self.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
        self.ft_sensor_is_enable = False
        self.ft_sensor_config = [0, 0, 1, 1, 200, 0.17, 0.0, [0.0, 0.0, 0.0042], [0.0] * 6]
        self.ft_raw = [0.0, 0.0, 1.4715, 0.0, 0.0, 0.0]
        self.ft_ext = [0.0] * 6

        self.physical_q = np.array([0.0, -0.5, -0.4, 0.0, 0.9, 0.0, 0.0], dtype=float)
        self.virtual_q = self.physical_q.copy()
        self.tau = np.array([0.0, -8.1, -15.6, -0.15, -1.59, 0.0, 0.0], dtype=float)
        self.gripper_pos = 850.0
        self.calls: list[tuple[str, tuple]] = []

        # Read-only shared calibrated model + private MjData for fast FK responses
        self._model = self._shared_model()
        self._data = mujoco.MjData(self._model)

    @property
    def motion_calls(self) -> list[tuple[str, tuple]]:
        motion_names = {
            "motion_enable",
            "set_mode",
            "set_state",
            "set_servo_angle",
            "set_servo_angle_j",
            "set_servo_cartesian",
            "set_position",
            "set_gripper_enable",
            "set_gripper_position",
            "clean_error",
            "clean_warn",
            "set_vacuum_gripper",
            "tgpio_set_digital",
            "robotiq_set_position",
            "robotiq_set_activate",
            "robotiq_reset",
            "set_bio_gripper_enable",
            "set_bio_gripper_g2_position",
        }
        return [c for c in self.calls if c[0] in motion_names]

    def get_robot_sn(self):
        self.calls.append(("get_robot_sn", ()))
        return 0, self.sn

    def get_err_warn_code(self):
        self.calls.append(("get_err_warn_code", ()))
        return 0, (self.error_code, self.warn_code)

    def get_state(self):
        self.calls.append(("get_state", ()))
        return 0, self.state

    def get_servo_angle(self, is_radian: bool = True, is_real: bool = False):
        del is_radian
        self.calls.append(("get_servo_angle", ()))
        q = self.physical_q if (is_real or not self.is_simulation_robot) else self.virtual_q
        return 0, q.tolist()

    def get_joint_states(self, is_radian: bool = True, num: int = 3):
        del is_radian, num
        self.calls.append(("get_joint_states", ()))
        return 0, (self.physical_q.tolist(), [0.0] * 7, self.tau.tolist())

    def get_joints_torque(self):
        self.calls.append(("get_joints_torque", ()))
        return 0, self.tau.tolist()

    def get_forward_kinematics(self, angles, input_is_radian: bool = True, return_is_radian: bool = True):
        del input_is_radian, return_is_radian
        self.calls.append(("get_forward_kinematics", (tuple(angles),)))
        q = np.asarray(angles[:6], dtype=float)
        pos_m, quat = fk_pose(self._model, self._data, "attachment_site", q)
        tcp_pose = flange_m_quat_to_tcp_mm_rpy(pos_m, quat, self.tcp_offset)
        return 0, tcp_pose.tolist()

    def get_inverse_kinematics(self, pose, input_is_radian: bool = True, return_is_radian: bool = True):
        del input_is_radian, return_is_radian
        self.calls.append(("get_inverse_kinematics", (tuple(pose),)))
        return 0, self.physical_q.tolist()

    def get_position(self, is_radian: bool = True):
        del is_radian
        self.calls.append(("get_position", ()))
        q = (self.virtual_q if self.is_simulation_robot else self.physical_q)[:6]
        _, tcp_pose = self.get_forward_kinematics(q)
        return 0, tcp_pose

    def motion_enable(self, enable: bool = True):
        self.calls.append(("motion_enable", (bool(enable),)))
        return 0

    def set_mode(self, mode: int = 0):
        self.calls.append(("set_mode", (int(mode),)))
        self.mode = int(mode)
        return 0

    def set_state(self, state: int = 0):
        self.calls.append(("set_state", (int(state),)))
        self.state = 2 if int(state) == 0 else int(state)
        return 0

    def set_simulation_robot(self, on_off: bool):
        self.calls.append(("set_simulation_robot", (bool(on_off),)))
        self.is_simulation_robot = bool(on_off)
        if on_off:
            self.virtual_q = self.physical_q.copy()
        return 0

    def set_servo_angle(
        self,
        servo_id=None,
        angle=None,
        speed=None,
        mvacc=None,
        mvtime=None,
        is_radian=True,
        wait=True,
        radius=None,
        **kwargs,
    ):
        del servo_id, speed, mvacc, mvtime, is_radian, wait, radius, kwargs
        q = np.asarray(angle, dtype=float)
        self.calls.append(("set_servo_angle", (tuple(q.tolist()),)))
        if self.is_simulation_robot:
            self.virtual_q[: len(q)] = q
        else:
            self.physical_q[: len(q)] = q
        return 0

    # Called as hook(fake, n) after the n-th physical set_servo_angle_j, to inject faults mid-stream.
    servo_j_hook = None
    physical_servo_j = 0

    def set_servo_angle_j(self, angles, speed=0, mvacc=0, mvtime=0, is_radian=True):
        del speed, mvacc, mvtime, is_radian
        q = np.asarray(angles, dtype=float)
        self.calls.append(("set_servo_angle_j", (tuple(q.tolist()),)))
        if self.is_simulation_robot:
            self.virtual_q[: len(q)] = q
        else:
            self.physical_q[: len(q)] = q
            self.physical_servo_j += 1
            if self.servo_j_hook is not None:
                self.servo_j_hook(self, self.physical_servo_j)
        return 0

    def get_gripper_position(self, **kwargs):
        self.calls.append(("get_gripper_position", tuple(sorted(kwargs.items()))))
        return 0, self.gripper_pos

    def set_gripper_enable(self, enable: bool):
        self.calls.append(("set_gripper_enable", (bool(enable),)))
        return 0

    def set_gripper_position(self, pos: float, wait: bool = True):
        del wait
        self.calls.append(("set_gripper_position", (float(pos),)))
        self.gripper_pos = float(pos)
        return 0

    def get_ft_sensor_config(self):
        self.calls.append(("get_ft_sensor_config", ()))
        return 0, list(self.ft_sensor_config)

    def get_ft_sensor_data(self, is_raw: bool = False):
        self.calls.append(("get_ft_sensor_data", (bool(is_raw),)))
        return 0, list(self.ft_raw if is_raw else self.ft_ext)

    def get_ft_sensor_error(self):
        self.calls.append(("get_ft_sensor_error", ()))
        # Emulate v2.8.0 SERVO_R16B quirk: drops ready controller state to 5.
        self.state = 5
        return 0, 0

    # -- vacuum gripper (TGPIO) -------------------------------------------------
    tgpio_outputs = [0, 1, 0, 0, 1]

    def set_vacuum_gripper(self, on, wait=False, timeout=3, delay_sec=None, sync=True, hardware_version=1):
        del wait, timeout, delay_sec
        self.calls.append(("set_vacuum_gripper", (bool(on), int(hardware_version), bool(sync))))
        suction, release = {1: (0, 1), 2: (3, 4)}[hardware_version]
        self.tgpio_outputs = list(self.tgpio_outputs)
        self.tgpio_outputs[suction], self.tgpio_outputs[release] = (1, 0) if on else (0, 1)
        return 0

    def get_tgpio_output_digital(self):
        self.calls.append(("get_tgpio_output_digital", ()))
        return 0, list(self.tgpio_outputs)

    # -- Robotiq over RS-485 -------------------------------------------------------
    robotiq_faults: list[int] = []
    robotiq_is_activated = True
    # An object between the fingers stops a close at this register (gOBJ 2); None: no object.
    robotiq_object_register: int | None = None
    # After this many status reads with the object held, it slips out (fingers close, gOBJ 3).
    robotiq_drop_after_reads: int | None = None

    def robotiq_get_status(self, number_of_registers=3, **kwargs):
        self.calls.append(("robotiq_get_status", (int(number_of_registers), tuple(sorted(kwargs.items())))))
        fault = self.robotiq_faults.pop(0) if self.robotiq_faults else 0
        obj = getattr(self, "_robotiq_obj", 3)
        if obj == 2 and self.robotiq_drop_after_reads is not None:
            self._robotiq_held_reads = getattr(self, "_robotiq_held_reads", 0) + 1
            if self._robotiq_held_reads > self.robotiq_drop_after_reads:
                obj = self._robotiq_obj = 3
                self._robotiq_pos = getattr(self, "_robotiq_req", 0)
        self.robotiq_status = {
            "gACT": 1, "gGTO": 1, "gFLT": fault, "gSTA": 3 if self.robotiq_is_activated else 0,
            "gOBJ": obj, "gPR": getattr(self, "_robotiq_req", 0), "gPO": getattr(self, "_robotiq_pos", 0),
            "gCU": 30 if obj == 2 else 0,
        }
        return 0, [0, 0, 0]

    def robotiq_set_position(self, pos, speed=255, force=255, wait=True, **kwargs):
        self.calls.append(("robotiq_set_position", (int(pos), int(speed), int(force), bool(wait))))
        self._robotiq_req = int(pos)
        if self.robotiq_object_register is not None and int(pos) > self.robotiq_object_register:
            self._robotiq_pos, self._robotiq_obj = self.robotiq_object_register, 2
        else:
            self._robotiq_pos, self._robotiq_obj = int(pos), 3
        return 0, [0]

    def robotiq_set_activate(self, wait=True):
        self.calls.append(("robotiq_set_activate", (bool(wait),)))
        self.robotiq_is_activated = True
        return 0, [0]

    def robotiq_reset(self):
        self.calls.append(("robotiq_reset", ()))
        return 0

    # -- Bio Gripper G2 --------------------------------------------------------------
    def get_bio_gripper_error(self):
        self.calls.append(("get_bio_gripper_error", ()))
        return 0, 0

    def set_bio_gripper_enable(self, enable=True):
        self.calls.append(("set_bio_gripper_enable", (bool(enable),)))
        return 0

    def set_baud_checkset_enable(self, enable: bool):
        self._baud_checkset = bool(enable)
        self.calls.append(("set_baud_checkset_enable", (bool(enable),)))
        return 0

    def get_bio_gripper_g2_position(self, **kwargs):
        self.calls.append(("get_bio_gripper_g2_position", tuple(sorted(kwargs.items()))))
        return 0, getattr(self, "_bio_pos_mm", 150.0)

    def set_bio_gripper_g2_position(self, pos, speed=2000, force=50, wait=True, **kwargs):
        self.calls.append(("set_bio_gripper_g2_position", (int(pos), int(speed), int(force))))
        self._bio_pos_mm = float(pos)
        return 0

    def disconnect(self):
        self.calls.append(("disconnect", ()))
        self.connected = False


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

    def test_calibration_rejects_mismatched_sn_robot_or_schema(self):
        with self.assertRaisesRegex(CalibrationError, "serial_number"):
            load_kinematics_calibration(CALIB_PATH, robot="xarm6", serial_number="XI130505WRONG99")
        with self.assertRaisesRegex(CalibrationError, "robot_key"):
            load_kinematics_calibration(CALIB_PATH, robot="lite6", serial_number=SN)

        raw = yaml.safe_load(CALIB_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            bad_path = Path(tmp) / "bad.yaml"
            bad = copy.deepcopy(raw)
            bad["schema_version"] = 2
            bad_path.write_text(yaml.safe_dump(bad), encoding="utf-8")
            with self.assertRaisesRegex(CalibrationError, "schema_version"):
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
                fake, robot="xarm6", calibration=None, preflight_ok=True, confirm_real=True, cycles=1
            )
        # Missing confirm_real rejected
        with self.assertRaisesRegex(SafetyGateError, "--confirm-real"):
            authorize_real_motion(
                fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=False, cycles=1
            )
        # Failed preflight rejected
        with self.assertRaisesRegex(SafetyGateError, "preflight"):
            authorize_real_motion(
                fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=False, confirm_real=True, cycles=1
            )
        # Multi-cycle cap rejected
        with self.assertRaisesRegex(SafetyGateError, "single-cycle"):
            authorize_real_motion(
                fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=2
            )

        # Active controller error rejected without auto-clearing; initial stop states (4/5) are switchable
        fake.error_code = 19
        with self.assertRaisesRegex(SafetyGateError, "error_code=19"):
            authorize_real_motion(
                fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
            )
        fake.error_code = 0
        for init_state in (4, 5):
            fake.state = init_state
            token = authorize_real_motion(
                fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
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
                preflight_ok=True,
                confirm_real=True,
                cycles=1,
                require_sdk_evidence=True,
            )
        calib_obj = load_kinematics_calibration(CALIB_PATH, robot="xarm6", serial_number=SN)
        valid_ev = SdkSimEvidence(
            schema_version=2,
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
                    preflight_ok=True,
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

        # Valid approval unlocks motion and verifies get_state() after set_state(0)
        approval = authorize_real_motion(
            fake,
            robot="xarm6",
            calibration=CALIB_PATH,
            preflight_ok=True,
            confirm_real=True,
            cycles=1,
            config_sha256="cfg_ok",
            program_sha256="prog_ok",
            sdk_evidence=valid_ev,
            require_sdk_evidence=True,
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

        # Legacy xarm-python-sdk < 1.18.15 raises CalibrationError when error 1..17 freezes tcp_offset
        err_arm = FakeXArmAPI()
        err_arm.error_code = 14
        err_arm.tcp_offset = [0.0] * 6
        with self.assertRaisesRegex(CalibrationError, "1.18.15"):
            read_tcp_offset(err_arm, sdk_version="1.18.4")
        with self.assertRaisesRegex(CalibrationError, "error code 14"):
            _orig_read_tcp_offset_settled(err_arm, timeout_s=0.05, poll_s=0.01, sdk_version="1.18.14")
        # Synchronous RPC check catches connect-time error 1..17 even when cached error_code is 0
        race_arm = FakeXArmAPI()
        race_arm.error_code = 0
        race_arm.get_err_warn_code = lambda: (0, (3, 0))  # type: ignore[method-assign]
        with self.assertRaisesRegex(CalibrationError, "error code 3"):
            read_tcp_offset(race_arm, sdk_version="1.18.4")
        # Fixed in >= 1.18.15 and outside 1..17
        np.testing.assert_allclose(read_tcp_offset(err_arm, sdk_version="1.18.15"), np.zeros(6))
        err_arm.error_code = 19
        np.testing.assert_allclose(read_tcp_offset(err_arm, sdk_version="1.18.4"), np.zeros(6))


class CliAndDynamicsGateTests(unittest.TestCase):
    def _run_cli(self, args: list[str]) -> int:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            try:
                return int(cli_main(args))
            except SystemExit as exc:
                return int(exc.code)

    def test_cli_rejects_missing_calibration_unconfirmed_real_and_multicycle(self):
        fake = FakeXArmAPI()

        def connect_fake(_ip: str):
            fake.connected = True
            return fake

        with (
            patch("ufactory_mujoco.xarm_robot._connect_xarm_sdk", side_effect=connect_fake),
            patch("time.sleep"),
            patch("ufactory_mujoco.safety.read_tcp_offset_settled", _instant_tcp_offset_settled),
            patch("ufactory_mujoco.calibration.read_tcp_offset_settled", _instant_tcp_offset_settled),
        ):
            # Missing calibration
            self.assertEqual(
                self._run_cli(["pick-place", "--mode", "sdk-sim", "--ip", "192.168.1.60"]),
                1,
            )
            # Multi-cycle cap (cycles=2) rejected in sdk-sim and real
            self.assertEqual(
                self._run_cli([
                    "pick-place", "--mode", "sdk-sim", "--ip", "192.168.1.60",
                    "--calibration", str(CALIB_PATH), "--cycles", "2",
                ]),
                1,
            )
            # Real mode without --confirm-real rejected without moving physical joints
            self.assertEqual(
                self._run_cli([
                    "pick-place", "--mode", "real", "--ip", "192.168.1.60",
                    "--calibration", str(CALIB_PATH),
                ]),
                1,
            )
            self.assertEqual(fake.motion_calls, [])

    def test_real_pick_place_actuates_gripper_and_records_grasp_telemetry(self):
        import json
        fake = FakeXArmAPI()

        def connect_fake(_ip: str):
            fake.connected = True
            return fake

        with (
            patch("ufactory_mujoco.xarm_robot._connect_xarm_sdk", side_effect=connect_fake),
            patch("time.sleep"),  # the fake controller needs no real-time pacing
            tempfile.TemporaryDirectory(dir=ROOT) as tmp,
        ):
            report_path = Path(tmp) / "real_pp.json"
            rc = self._run_cli([
                "pick-place", "--robot", "xarm6", "--mode", "real", "--confirm-real",
                "--ip", "192.168.1.60", "--calibration", str(CALIB_PATH),
                "--report", str(report_path),
            ])
            self.assertEqual(rc, 0)
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["gripper_actuated"])
            self.assertAlmostEqual(payload["commanded_grasp_gap_m"], 0.022, places=4)
            self.assertAlmostEqual(payload["measured_grasp_gap_m"], 0.022, places=3)
            self.assertFalse(payload["object_grasped_inferred"])
            gripper_calls = [c for c in fake.calls if c[0] == "set_gripper_position"]
            # Open (850) -> Close (~209 nonlinear 4-bar pulse for 22 mm) -> Open (850)
            self.assertGreaterEqual(len(gripper_calls), 3)
            self.assertAlmostEqual(gripper_calls[0][1][0], 850.0, places=1)
            self.assertLess(gripper_calls[1][1][0], 300.0)
            self.assertAlmostEqual(gripper_calls[-1][1][0], 850.0, places=1)

    def test_gripper_g2_nonlinear_pulse_roundtrip_without_speed_arg(self):
        from ufactory_mujoco.g2 import sdk_position_counts
        from ufactory_mujoco.grippers import gap_to_position, position_to_gap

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
            spec = robot._gripper_spec
            assert spec is not None
            for gap_mm in (0.0, 22.0, 42.0, 60.0, 84.0):
                pos = gap_to_position(spec, gap_mm / 1000.0)
                robot.set_gripper(pos)
                sent_pulse = fake.calls[-1][1][0]
                self.assertAlmostEqual(sent_pulse, float(sdk_position_counts(gap_mm)), places=6)
                read_gap_mm = position_to_gap(spec, robot.get_gripper_position()) * 1000.0
                self.assertLess(abs(read_gap_mm - gap_mm), 0.15)
            # Endpoint sensor overshoot/undershoot pulses must clamp cleanly without ValueError.
            fake.gripper_pos = 852.0
            self.assertAlmostEqual(robot.get_gripper_position(), 0.0, places=6)
            fake.gripper_pos = -2.0
            self.assertAlmostEqual(robot.get_gripper_position(), 1.0, places=6)

    @pytest.mark.slow
    def test_hardware_dynamics_validation_checks_measured_q_now_and_gripper_guard(self):
        from ufactory_mujoco.tasks.dynamics import run_hardware_dynamics_validation

        fake = FakeXArmAPI()

        def connect_fake(_ip: str):
            fake.connected = True
            fake.state = 5
            return fake

        with (
            patch("ufactory_mujoco.xarm_robot._connect_xarm_sdk", side_effect=connect_fake) as mock_conn,
            patch("time.sleep"),
        ):
            # Missing --confirm-real refuses before connecting or calling sdk-sim
            rep_unconfirmed = run_hardware_dynamics_validation(
                "xarm6", mode="real", ip="192.168.1.60", calibration=CALIB_PATH, confirm_real=False
            )
            self.assertFalse(rep_unconfirmed["success"])
            self.assertTrue(any("--confirm-real" in f for f in rep_unconfirmed["failures"]))
            self.assertEqual(mock_conn.call_count, 0)

            # Attached tool (tcp_load=0.82 kg) without --gripper is blocked in real mode
            rep_no_grip = run_hardware_dynamics_validation(
                "xarm6", mode="real", ip="192.168.1.60", calibration=CALIB_PATH, confirm_real=True
            )
            self.assertFalse(rep_no_grip["success"])
            self.assertTrue(any("--gripper" in f for f in rep_no_grip["failures"]))
            self.assertEqual(fake.motion_calls, [])

            # At q=zeros with Gripper G2 mounted, preflight catches floor collision (-61.5 mm)
            fake.physical_q[:] = 0.0
            rep_zero = run_hardware_dynamics_validation(
                "xarm6",
                mode="real",
                ip="192.168.1.60",
                calibration=CALIB_PATH,
                confirm_real=True,
                gripper="gripper_g2",
            )
            self.assertFalse(rep_zero["success"])
            self.assertFalse(rep_zero["preflight"]["success"])
            self.assertEqual(fake.motion_calls, [])

            # At a safe elevated pose with --gripper gripper_g2, real mode replays sdk-sim and streams identical q
            fake.calls.clear()
            fake.physical_q[:] = [0.0, -0.5, -0.4, 0.0, 0.9, 0.0, 0.0]
            rep_ok = run_hardware_dynamics_validation(
                "xarm6",
                mode="real",
                ip="192.168.1.60",
                calibration=CALIB_PATH,
                confirm_real=True,
                gripper="gripper_g2",
            )
            self.assertTrue(rep_ok["success"], rep_ok["failures"])
            self.assertEqual(rep_ok["preflight"]["start_q_rad"], [0.0, -0.5, -0.4, 0.0, 0.9, 0.0])
            self.assertTrue(rep_ok["sdk_sim"]["passed"])
            self.assertEqual(rep_ok["real_motion"]["program_sha256"], rep_ok["sdk_sim"]["program_sha256"])
            self.assertGreater(rep_ok["real_motion"]["stream"]["sent_samples"], 0)
            sim_on = fake.calls.index(("set_simulation_robot", (True,)))
            sim_off = fake.calls.index(("set_simulation_robot", (False,)))
            virtual_stream = [c[1][0] for c in fake.calls[sim_on:sim_off] if c[0] == "set_servo_angle_j"]
            physical_stream = [c[1][0] for c in fake.calls[sim_off:] if c[0] == "set_servo_angle_j"]
            self.assertTrue(virtual_stream)
            self.assertEqual(physical_stream, virtual_stream)

        # Failed sdk-sim replay blocks physical motion in mode="real"
        bad_fake = FakeXArmAPI()
        bad_fake.physical_q[:] = [0.0, -0.5, -0.4, 0.0, 0.9, 0.0, 0.0]
        orig_servo_j = bad_fake.set_servo_angle_j

        def drift_virtual(angles, speed=0, mvacc=0, mvtime=0, is_radian=True):
            rc = orig_servo_j(angles, speed=speed, mvacc=mvacc, mvtime=mvtime, is_radian=is_radian)
            if bad_fake.is_simulation_robot:
                bad_fake.virtual_q[0] += 0.25
            return rc

        bad_fake.set_servo_angle_j = drift_virtual  # type: ignore[method-assign]
        with (
            patch(
                "ufactory_mujoco.xarm_robot._connect_xarm_sdk",
                side_effect=lambda _ip: setattr(bad_fake, "connected", True) or bad_fake,
            ),
            patch("time.sleep"),
        ):
            rep_bad_sim = run_hardware_dynamics_validation(
                "xarm6",
                mode="real",
                ip="192.168.1.60",
                calibration=CALIB_PATH,
                confirm_real=True,
                gripper="gripper_g2",
            )
        self.assertFalse(rep_bad_sim["success"])
        self.assertFalse(rep_bad_sim["completed"])
        self.assertFalse(rep_bad_sim["sdk_sim"]["passed"])
        self.assertEqual(bad_fake.physical_servo_j, 0)

    @pytest.mark.slow
    def test_ft_sensor_read_only_and_safety_gates(self):
        from ufactory_mujoco.tasks.dynamics import run_hardware_dynamics_validation

        fake = FakeXArmAPI()
        fake.state = 2
        fake.tcp_load = [0.0, [0.0, 0.0, 0.0]]
        fake.tcp_offset = [0.0] * 6
        fake.ft_sensor_is_enable = True
        fake.ft_sensor_config[1] = 1
        fake.ft_raw = [-20.0, 70.0, 65.0, 1.5, 0.9, -1.7]
        fake.ft_ext = [0.02, -0.01, 0.03, 0.001, -0.002, 0.0]

        def connect_fake(_ip: str):
            fake.connected = True
            return fake

        with (
            patch("ufactory_mujoco.xarm_robot._connect_xarm_sdk", side_effect=connect_fake),
            patch("time.sleep"),
            patch("ufactory_mujoco.safety.read_tcp_offset_settled", _instant_tcp_offset_settled),
            patch("ufactory_mujoco.calibration.read_tcp_offset_settled", _instant_tcp_offset_settled),
        ):
            # 1. Read-only FT read succeeds with zero motion calls and without calling get_ft_sensor_error
            with XArmRobot(
                "192.168.1.60", robot="xarm6", gripper="ft_sensor", calibration=CALIB_PATH, read_only=True
            ) as ro_robot:
                self.assertTrue(ro_robot.has_ft_sensor)
                cfg = ro_robot.get_ft_sensor_config()
                self.assertTrue(cfg["ft_is_started"])
                self.assertEqual(cfg["ft_freq_hz"], 200)
                rd = ro_robot.get_ft_sensor_reading()
                self.assertEqual(rd.source, "hardware")
                np.testing.assert_allclose(rd.raw, fake.ft_raw, atol=1e-5)
                np.testing.assert_allclose(rd.ext, fake.ft_ext, atol=1e-5)
                state = ro_robot.read_state()
                self.assertTrue(state["ft_sensor_enabled"])
            self.assertEqual(fake.motion_calls, [])

            # 2. Bare-arm motion unlock & sdk-sim/real dynamics refuse enabled FT sensor even with tcp_load=0
            with XArmRobot(
                "192.168.1.60", robot="xarm6", gripper=None, calibration=CALIB_PATH, read_only=True
            ) as bare_ro:
                approval = authorize_real_motion(
                    fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
                )
                with self.assertRaisesRegex(SafetyGateError, "ft_sensor"):
                    bare_ro.unlock_motion(approval)
            for blocked_mode in ("sdk-sim", "real"):
                rep_blocked = run_hardware_dynamics_validation(
                    "xarm6",
                    mode=blocked_mode,
                    ip="192.168.1.60",
                    calibration=CALIB_PATH,
                    confirm_real=(blocked_mode == "real"),
                )
                self.assertFalse(rep_blocked["success"])
                self.assertTrue(any("ft_sensor" in f for f in rep_blocked["failures"]))
            self.assertEqual(fake.motion_calls, [])

            # 3. With --gripper ft_sensor, sdk-sim passes using 0.6 kg sensor gravity and preserves state=2
            rep_ft = run_hardware_dynamics_validation(
                "xarm6",
                mode="sdk-sim",
                ip="192.168.1.60",
                calibration=CALIB_PATH,
                gripper="ft_sensor",
            )
            self.assertTrue(rep_ft["success"], rep_ft["failures"])
            self.assertTrue(rep_ft["ft_sensor_enabled"])
            self.assertTrue(rep_ft["tcp_load"]["controller_tcp_load_unconfigured_for_sensor"])
            self.assertIn("ft_sensor_observation", rep_ft)
            # Gravity norm with 0.6 kg sensor (~2.37 Nm) is substantially above bare arm (~0.70 Nm)
            grav_l2 = float(np.linalg.norm(rep_ft["static_observation"]["tau_mujoco_gravity_nm"]))
            self.assertGreater(grav_l2, 2.0)
            self.assertEqual([c for c in fake.calls if c[0] == "get_ft_sensor_error"], [])
            self.assertEqual(fake.state, 2)


def _nominal_calibration_yaml(robot: str, robot_key: str, sn: str, path: Path) -> Path:
    """Write a schema-v1 calibration YAML holding the nominal joint origins of ``robot``."""
    from ufactory_mujoco.calibration import quat_wxyz_to_rpy
    from ufactory_mujoco.robots import ARMS

    model = mujoco.MjModel.from_xml_path(str(model_dir(robot) / f"{robot}.xml"))
    joints = {}
    for idx in range(1, ARMS[robot].dof + 1):
        body = int(model.jnt_bodyid[model.joint(f"joint{idx}").id])
        roll, pitch, yaw = (float(v) for v in quat_wxyz_to_rpy(model.body_quat[body]))
        x, y, z = (float(v) for v in model.body_pos[body])
        joints[f"joint{idx}"] = {"x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw}
    payload = {"schema_version": 1, "robot_key": robot_key, "serial_number": sn,
               "units": {"position": "m", "angle": "rad"}, "joints": joints}
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


class ControllerIdentityTests(unittest.TestCase):
    def test_device_type_table_tells_six_axis_arms_apart(self):
        self.assertEqual(robot_name_for_controller(5, 5), "xarm5")
        self.assertEqual(robot_name_for_controller(6, 6), "xarm6")
        self.assertEqual(robot_name_for_controller(7, 7), "xarm7")
        self.assertEqual(robot_name_for_controller(6, 9), "lite6")
        self.assertEqual(robot_name_for_controller(6, 12), "uf850")
        self.assertIsNone(robot_name_for_controller(6, 99))
        self.assertIsNone(robot_name_for_controller(7, 9))

    def test_verify_controller_robot_refuses_other_models_and_warns_on_unknown(self):
        fake = FakeXArmAPI()
        self.assertEqual(verify_controller_robot(fake, "xarm6_1305"), "xarm6")
        fake.device_type = 9
        with self.assertRaisesRegex(SafetyGateError, "controller reports lite6"):
            verify_controller_robot(fake, "xarm6")
        with self.assertRaisesRegex(SafetyGateError, "controller reports lite6"):
            verify_hardware_identity_and_calibration(fake, robot="xarm6", calibration_path=CALIB_PATH)
        fake.device_type = None
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertIsNone(verify_controller_robot(fake, "xarm6"))
        self.assertIn("[WARN]", err.getvalue())
        with self.assertRaisesRegex(SafetyGateError, "unknown or unreadable"):
            verify_controller_robot(fake, "xarm6", strict=True)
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
        self.assertGreater(max(float(np.max(np.abs(a - b))) for a, b in zip(shifted, shadow)), 0.05)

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


class TaskGripperHardwareTests(unittest.TestCase):
    """Robotiq, Bio Gripper G2 and vacuum gripper on (fake) real controllers (ufactory_genesis 0.3.11)."""

    def _run_cli(self, args: list[str]) -> int:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            try:
                return int(cli_main(args))
            except SystemExit as exc:
                return int(exc.code)

    def _real_pick_place(self, fake, gripper: str, extra=()):
        import json

        def connect_fake(_ip: str):
            fake.connected = True
            return fake

        with (
            patch("ufactory_mujoco.xarm_robot._connect_xarm_sdk", side_effect=connect_fake),
            patch("time.sleep"),  # the fake controller needs no real-time pacing
            tempfile.TemporaryDirectory(dir=ROOT) as tmp,
        ):
            report_path = Path(tmp) / "real.json"
            rc = self._run_cli([
                "pick-place", "--robot", "xarm6", "--gripper", gripper, "--mode", "real", "--confirm-real",
                "--ip", "192.168.1.60", "--calibration", str(CALIB_PATH), "--report", str(report_path), *extra,
            ])
            payload = json.loads(report_path.read_text(encoding="utf-8"))
        return rc, payload

    def test_mode_gate_refuses_unsupported_runs_before_connecting(self):
        with patch("ufactory_mujoco.xarm_robot._connect_xarm_sdk", side_effect=AssertionError("connected")):
            for args in (
                ["pick-place", "--robot", "xarm6", "--gripper", "vacuum_gripper", "--headless"],  # no suction sim
                ["pick-place", "--robot", "xarm6", "--gripper", "bio_gripper_g2", "--headless"],
                # Bio G2 (71 mm minimum opening) and suction have no box-pack scene.
                ["box-pack", "--robot", "xarm7", "--gripper", "bio_gripper_g2", "--mode", "sdk-sim",
                 "--ip", "192.168.1.60", "--calibration", str(CALIB_PATH)],
                ["box-pack", "--robot", "xarm5", "--gripper", "vacuum_gripper", "--mode", "real",
                 "--ip", "192.168.1.60", "--calibration", str(CALIB_PATH), "--confirm-real"],
                ["pick-place", "--robot", "lite6", "--gripper", "robotiq_2f_85", "--dry-run"],
            ):
                with self.subTest(args=args):
                    self.assertEqual(self._run_cli(args), 2)

    @pytest.mark.slow
    def test_real_vacuum_pick_place_switches_suction_once_per_edge(self):
        fake = FakeXArmAPI()
        fake.tcp_offset = [0.0, 0.0, 126.0, 0.0, 0.0, 0.0]
        fake.tcp_load = [0.61, [0.0, 0.0, 53.0]]
        rc, payload = self._real_pick_place(fake, "vacuum_gripper", ["--vacuum-hardware-version", "2"])
        self.assertEqual(rc, 0, payload)
        self.assertTrue(payload["tcp_offset_check"]["passed"])
        self.assertTrue(payload["tcp_offset_check"]["tcp_load_matches"])
        self.assertEqual(payload["vacuum_hardware_version"], 2)
        suction = [c[1][:2] for c in fake.calls if c[0] == "set_vacuum_gripper"]
        self.assertEqual(suction, [(False, 2), (True, 2), (False, 2)])
        self.assertTrue(all(c[1][2] is True for c in fake.calls if c[0] == "set_vacuum_gripper"))  # sync stays default
        self.assertEqual(fake.tgpio_outputs[3:5], [0, 1])

    def test_vacuum_shutdown_writes_outputs_directly_when_paused(self):
        fake = FakeXArmAPI()
        tgpio = []

        class _Cmd:
            @staticmethod
            def tgpio_set_digital(pin, value, sync=True):
                tgpio.append((pin, value, sync))
                fake.tgpio_outputs = list(fake.tgpio_outputs)
                fake.tgpio_outputs[pin - 1] = value  # the SDK numbers outputs from 1
                return [0]

        fake._arm = type("Inner", (), {"arm_cmd": _Cmd()})()
        approval = authorize_real_motion(
            fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1)
        with XArmRobot(robot="xarm6", gripper="vacuum_gripper", calibration=CALIB_PATH, read_only=True,
                       arm_api=fake) as robot:
            robot.unlock_motion(approval)
            robot.set_suction(True)
            robot.set_suction(True)  # repeated edge is not resent
            self.assertEqual(len([c for c in fake.calls if c[0] == "set_vacuum_gripper"]), 1)
            for state_val in (3, REPORT_STATE_DECEL_STOP):
                tgpio.clear()
                fake.tgpio_outputs = [1, 0]
                robot._suction_on = None
                robot.set_suction(True)
                fake.state = state_val  # paused / decel_stop: set_vacuum_gripper would block
                self.assertEqual(robot.shutdown_suction(), 0)
                self.assertFalse(robot._suction_on)
                self.assertEqual(tgpio, [(1, 0, True), (2, 1, True)])
        with self.assertRaises(ValueError):
            XArmRobot(robot="xarm6", gripper="vacuum_gripper", read_only=True, arm_api=FakeXArmAPI(),
                      vacuum_hardware_version=3)

    @pytest.mark.slow
    def test_real_robotiq_pick_place_rereads_comm_timeout_and_never_resets(self):
        fake = FakeXArmAPI()
        fake.tcp_offset = [0.0, 0.0, 173.8, 0.0, 0.0, 0.0]
        fake.robotiq_faults = [0x09, 0]
        rc, payload = self._real_pick_place(fake, "robotiq_2f_85")
        self.assertEqual(rc, 0, payload)
        positions = [c[1][0] for c in fake.calls if c[0] == "robotiq_set_position"]
        self.assertEqual(positions[0], 0)  # open
        self.assertEqual(positions[1], round((1.0 - 0.022 / 0.085) * 255))  # grasp gap 22 mm
        self.assertEqual(positions[-1], 0)
        self.assertEqual([c for c in fake.calls if c[0] in ("robotiq_reset", "robotiq_set_activate")], [])
        self.assertAlmostEqual(payload["measured_grasp_gap_m"], 0.022, places=3)

    def test_robotiq_faults_are_refused_and_inactive_grippers_activated(self):
        approval_fake = FakeXArmAPI()
        for faults, reads, message in (([0x09] * 4, 4, "0x09"), ([0x05], 1, "0x05")):
            fake = FakeXArmAPI()
            fake.robotiq_faults = list(faults)
            approval = authorize_real_motion(
                fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1)
            with XArmRobot(robot="xarm6", gripper="robotiq_2f_85", calibration=CALIB_PATH, read_only=True,
                           arm_api=fake) as robot:
                robot.unlock_motion(approval)
                with patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None):
                    with self.assertRaisesRegex(SafetyGateError, message):
                        robot.open_gripper()
            self.assertEqual(len([c for c in fake.calls if c[0] == "robotiq_get_status"]), reads)
            self.assertEqual([c for c in fake.calls if c[0] in ("robotiq_reset", "robotiq_set_position")], [])
        approval_fake.robotiq_is_activated = False
        approval = authorize_real_motion(
            approval_fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1)
        with XArmRobot(robot="xarm6", gripper="robotiq_2f_140", calibration=CALIB_PATH, read_only=True,
                       arm_api=approval_fake) as robot:
            robot.unlock_motion(approval)
            with patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None):
                robot.close_gripper()
                robot.close_gripper()
        names = [c[0] for c in approval_fake.calls]
        self.assertEqual(names.count("robotiq_set_activate"), 1)
        self.assertNotIn("robotiq_reset", names)

    @pytest.mark.slow
    def test_real_bio_g2_pick_place_dedups_and_caches_position(self):
        fake = FakeXArmAPI()
        fake.tcp_offset = [157.64, 0.0, 59.5, 0.0, 0.0, 0.0]
        rc, payload = self._real_pick_place(fake, "bio_gripper_g2")
        self.assertEqual(rc, 0, payload)
        commands = [c[1] for c in fake.calls if c[0] == "set_bio_gripper_g2_position"]
        self.assertEqual([c[0] for c in commands], [150, 71, 150])
        self.assertTrue(all(500 <= c[1] <= 4000 and 1 <= c[2] <= 100 for c in commands))
        self.assertEqual(len([c for c in fake.calls if c[0] == "get_bio_gripper_g2_position"]) >= 1, True)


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

    def _read_only(self, fake, arm, gripper, overlay=None):
        config = load_pick_place(arm, gripper, None, overlay)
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
        report = preflight_pick_place(robot, config)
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
                self.assertTrue(all(a[1] == b[0] for a, b in zip(chunks, chunks[1:])))

    def test_closed_fingers_are_checked_against_the_floor(self):
        # 18.9 mm lower than the preset: the open 2F-85 fingers (12.9 mm above the TCP) still clear the
        # floor, so preflight passes, but the closed fingertips (0.5 mm below the TCP) go into it.
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            overlay = Path(tmp) / "low.yaml"
            overlay.write_text("pick_place:\n  flange_grasp_z_m: 0.1680\n", encoding="utf-8")
            fake = self._robotiq_fake()
            config, robot = self._read_only(fake, "xarm6", "robotiq_2f_85", str(overlay))
            report = preflight_pick_place(robot, config)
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
            report = preflight_pick_place(robot, config)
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
                approval = authorize_real_motion(fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True,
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
    from _helpers import _XArmAPISpec
    from test_robotiq import _StubXArmAPI

    required_kinds = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )

    for cls in (FakeXArmAPI, _StubXArmAPI, _XArmAPISpec):
        for name, fake_fn in inspect.getmembers(cls, predicate=inspect.isfunction):
            if name.startswith("_"):
                continue
            real_fn = getattr(XArmAPI, name, None)
            assert callable(real_fn), f"{cls.__name__}.{name} missing from xarm.wrapper.XArmAPI"

            fake_params = {k: p for k, p in inspect.signature(fake_fn).parameters.items() if k != "self"}
            real_params = {k: p for k, p in inspect.signature(real_fn).parameters.items() if k != "self"}

            for p_name, p in fake_params.items():
                if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                    continue
                assert p_name in real_params, (
                    f"{cls.__name__}.{name} has invented parameter {p_name!r} not in XArmAPI.{name}"
                )

            fake_has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in fake_params.values())
            real_has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in real_params.values())
            if fake_has_varkw:
                assert real_has_varkw, (
                    f"{cls.__name__}.{name} accepts **kwargs but XArmAPI.{name} does not"
                )

            for p_name, p in real_params.items():
                if p.kind in required_kinds and p.default is inspect.Parameter.empty:
                    assert p_name in fake_params, (
                        f"{cls.__name__}.{name} omits required XArmAPI parameter {p_name!r}"
                    )
                    assert fake_params[p_name].default is inspect.Parameter.empty, (
                        f"{cls.__name__}.{name}.{p_name} must be required like XArmAPI.{name}"
                    )

            if cls is _XArmAPISpec:
                assert list(fake_params) == list(real_params), (
                    f"_XArmAPISpec.{name} params {list(fake_params)} != XArmAPI params {list(real_params)}"
                )
                assert fake_has_varkw == real_has_varkw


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
        fake.get_state = lambda _r=bad_res: (fake.calls.append(("get_state", ())) or _r)  # type: ignore[method-assign]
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
            q0 = robot.get_joint_positions()
            with patch("ufactory_mujoco.safety.READY_SETTLE_S", 0.0):
                robot.move_joints(q0 + np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0]), duration=0.5)
            assert fake.state == 2

    # Mid-session STOP (state=4) between segments aborts and refuses to resume
    fake = FakeXArmAPI()
    fake.state = 5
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
        fake_stop, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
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
        fake5, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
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
                preflight_ok=True,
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


def test_p0_hardware_program_preposition_detour_json_and_suction_cleanup():
    # 1) ProgramSegment with detour NaN rotation serializes as None cleanly
    seg = hardware.ProgramSegment(
        name="detour",
        kind="joint",
        start=0,
        stop=1,
        fingers="open",
        line_start_m=(0.0, 0.0, 0.2),
        line_end_m=(0.1, 0.0, 0.2),
        max_line_dev_m=0.01,
        max_rot_err_rad=math.nan,
    )
    seg_dict = seg.as_dict()
    assert seg_dict["max_rot_err_rad"] is None
    json.dumps(seg_dict, allow_nan=False)

    # 2) compile_hardware_program checks preposition joint-limit margin and finger-open collision
    fake = FakeXArmAPI()
    fake.tcp_offset = [0.0, 0.0, 173.8, 0.0, 0.0, 0.0]
    fake.tcp_load = [1.035, [0.0, 0.0, 52.3]]
    fake.physical_q[:6] = HardwareStreamTests.START_Q6
    config = load_pick_place("xarm6", "robotiq_2f_85", None, None)
    robot = XArmRobot(
        robot="xarm6",
        gripper="robotiq_2f_85",
        scene=config.scene,
        model_path=config.scene_spec(),
        calibration=CALIB_PATH,
        read_only=True,
        arm_api=fake,
    )
    report = preflight_pick_place(robot, config)
    assert report.ok
    checker = make_checker(config.scene_spec())

    bad_limit_report = copy.deepcopy(report)
    bad_limit_report.segments["approach_deploy"].waypoints[0, 0] = checker.q_lo[0] + 0.005
    with pytest.raises(SafetyGateError, match="preposition comes within"):
        hardware.compile_hardware_program(robot, bad_limit_report, config.pick_place, checker)

    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        overlay = Path(tmp) / "low_pre.yaml"
        overlay.write_text("pick_place:\n  flange_grasp_z_m: 0.1680\n", encoding="utf-8")
        low_cfg = load_pick_place("xarm6", "robotiq_2f_85", None, str(overlay))
        low_robot = XArmRobot(
            robot="xarm6",
            gripper="robotiq_2f_85",
            scene=low_cfg.scene,
            model_path=low_cfg.scene_spec(),
            calibration=CALIB_PATH,
            read_only=True,
            arm_api=fake,
        )
        low_rep = preflight_pick_place(low_robot, low_cfg)
        assert low_rep.ok
        low_rep.segments["approach_deploy"].waypoints[0, :6] = low_rep.segments["approach_grasp"].waypoints[-1, :6]
        with pytest.raises(SafetyGateError, match="preposition start collides while opening fingers"):
            hardware.compile_hardware_program(
                low_robot, low_rep, low_cfg.pick_place, make_checker(low_cfg.scene_spec())
            )

    # 3) execute_hardware_program preserves primary exception & partial record when shutdown_suction raises
    class _FakeVacuumRobot:
        gripper_kind = "vacuum"

        def enter_position_mode(self):
            pass

        def set_suction(self, _on):
            raise SafetyGateError("primary suction failure")

        def stop(self):
            pass

        def shutdown_suction(self):
            raise RuntimeError("tgpio shutdown failed")

    prog = hardware.HardwareProgram(
        dt=0.02,
        preposition=np.zeros((1, 6)),
        stream=np.zeros((2, 6)),
        segments=(),
        actions=(),
        min_distance_m=0.1,
        min_floor_clearance_m=0.1,
        finger_states_checked=False,
        sha256="0" * 64,
    )
    with pytest.raises(SafetyGateError, match="primary suction failure") as exc_info:
        hardware.execute_hardware_program(_FakeVacuumRobot(), prog, grasp_gap_m=0.0)
    assert exc_info.value.hardware_record["suction_shutdown_error"] == "tgpio shutdown failed"
    assert exc_info.value.hardware_feedback.shape == (2, 6)


def test_p2_batch1_xarm_robot_and_safety_hardening() -> None:
    """P2-2..P2-6: mode timeout, stop latching, measured stream start, check_baud, fail-closed close & hash."""
    # P2-2: _prepare_mode timeout triggers stop() + SafetyGateError without caching mode
    fake_mode_fail = FakeXArmAPI()
    approval_mode = authorize_real_motion(
        fake_mode_fail, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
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
            fake_stop, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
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
        fake_exec, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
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
        fake_mode_none, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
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
        fake_close, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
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
        schema_version=2,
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
            preflight_ok=True,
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
            preflight_ok=True,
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
    from ufactory_mujoco.tasks import _common as tasks_common
    from ufactory_mujoco.tasks import dynamics as tasks_dyn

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
        split, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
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
        preflight_ok=True,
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
            fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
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
            fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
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
        fake_init_none, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(
        robot="xarm6", calibration=CALIB_PATH, read_only=False, approval=appr_none, arm_api=fake_init_none
    ) as robot_none:
        with patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None):
            with patch("ufactory_mujoco.xarm_robot.time.monotonic", side_effect=[0.0, 0.0, 0.6]):
                with pytest.raises(SafetyGateError, match="did not switch to 1"):
                    robot_none.set_joint_positions(robot_none.get_joint_positions() + 0.01)
        assert fake_init_none.state == 4


def test_h4_z13_hardware_gripper_zero_speed_and_bio_dedup():
    """H4 + Z13: validate before dedup, dedup only when all command params match, and reject speed=0 on real."""
    import ufactory_mujoco.xarm_robot as xr_mod

    assert not hasattr(xr_mod, "BIO_G2_DEDUP_TOL_MM")

    # 1) Bio G2: validate before dedup; same gap with new speed/force is sent; identical params deduped
    fake_bio = FakeXArmAPI()
    appr_bio = authorize_real_motion(
        fake_bio, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(
        robot="xarm6", gripper="bio_gripper_g2", calibration=CALIB_PATH, read_only=False, approval=appr_bio,
        arm_api=fake_bio,
    ) as bio_robot:
        bio_robot.set_gripper(0.0, speed_percent=50.0, force_percent=50.0)
        # Same gap & same speed & same force -> deduplicated
        bio_robot.set_gripper(0.0, speed_percent=50.0, force_percent=50.0)
        cmds = [c[1] for c in fake_bio.calls if c[0] == "set_bio_gripper_g2_position"]
        assert len(cmds) == 1
        # Same gap with changed force -> MUST NOT be skipped by dedup
        bio_robot.set_gripper(0.0, speed_percent=50.0, force_percent=80.0)
        # Same gap with changed speed -> MUST NOT be skipped by dedup
        bio_robot.set_gripper(0.0, speed_percent=90.0, force_percent=80.0)
        cmds = [c[1] for c in fake_bio.calls if c[0] == "set_bio_gripper_g2_position"]
        assert len(cmds) == 3
        assert cmds[1][2] == 80 and cmds[2][1] > cmds[1][1]
        # Same gap with invalid speed/force/bool -> MUST fail validation (not skipped by dedup!)
        for bad_kw in (
            {"speed_percent": -1.0},
            {"speed_percent": 0.0},
            {"force_percent": 0.0},
            {"force_percent": 150.0},
            {"speed_percent": True},
            {"force_percent": False},
        ):
            with pytest.raises(ValueError):
                bio_robot.set_gripper(0.0, **bad_kw)

    # 2) All hardware jaw backends reject speed_percent=0 with 0 SDK commands sent
    for gripper_name in ("gripper_g2", "bio_gripper_g2", "robotiq_2f_85", "robotiq_2f_140"):
        fake_hw = FakeXArmAPI()
        appr_hw = authorize_real_motion(
            fake_hw, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
        )
        with XArmRobot(
            robot="xarm6", gripper=gripper_name, calibration=CALIB_PATH, read_only=False, approval=appr_hw,
            arm_api=fake_hw,
        ) as hw_robot:
            before_n = len(fake_hw.calls)
            with pytest.raises(ValueError, match="speed_percent=0"):
                hw_robot.set_gripper(0.5, speed_percent=0.0)
            new_cmds = [c[0] for c in fake_hw.calls[before_n:]]
            assert not any(
                cmd.startswith(("set_", "open_", "close_", "robotiq_", "motion_")) for cmd in new_cmds
            ), new_cmds

    # Lite 6 hardware gripper also rejects speed_percent=0 without issuing open/close commands
    fake_l6 = FakeXArmAPI()
    fake_l6.axis = 6
    fake_l6.device_type = 9
    fake_l6.get_robot_sn = lambda: (0, SYNTHETIC_LITE6_SN)  # type: ignore[method-assign]
    l6_calib = synthetic_calibration_path("lite6", serial_number=SYNTHETIC_LITE6_SN)
    appr_l6 = authorize_real_motion(
        fake_l6, robot="lite6", calibration=l6_calib, preflight_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(
        robot="lite6", gripper="lite6_gripper", calibration=l6_calib, read_only=False, approval=appr_l6,
        arm_api=fake_l6,
    ) as l6_robot:
        before_n = len(fake_l6.calls)
        with pytest.raises(ValueError, match="speed_percent=0"):
            l6_robot.set_gripper(0.5, speed_percent=0.0)
        new_cmds = [c[0] for c in fake_l6.calls[before_n:]]
        assert not any(
            cmd.startswith(("set_", "open_", "close_", "robotiq_", "motion_")) for cmd in new_cmds
        ), new_cmds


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
        fake_single, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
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


if __name__ == "__main__":
    unittest.main()


def test_h03_shutdown_suction_live_state_list_codes_and_program_check() -> None:
    """H03: shutdown_suction parses list[int] codes, queries live get_state(), and fails closed in tasks."""
    fake = FakeXArmAPI()
    tgpio: list[tuple[int, int, bool]] = []
    tgpio_ret: dict[str, object] = {"val": [0]}
    live_state = {"val": 2}
    mutate_outputs = {"on": True}

    class _Cmd:
        @staticmethod
        def tgpio_set_digital(pin, value, sync=True):
            tgpio.append((pin, value, sync))
            if mutate_outputs["on"]:
                fake.tgpio_outputs = list(fake.tgpio_outputs)
                fake.tgpio_outputs[pin - 1] = value
            return tgpio_ret["val"]

    fake._arm = type("Inner", (), {"arm_cmd": _Cmd()})()
    fake.get_state = lambda: (0, live_state["val"])  # type: ignore[method-assign]
    approval = authorize_real_motion(
        fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(
        robot="xarm6", gripper="vacuum_gripper", calibration=CALIB_PATH, read_only=True, arm_api=fake
    ) as robot:
        robot.unlock_motion(approval)
        robot.set_suction(True)

        # Cached fake.state stays 2 while live get_state() reports PAUSED(3) -> uses direct TGPIO
        fake.state = 2
        live_state["val"] = 3
        tgpio_ret["val"] = [0]
        mutate_outputs["on"] = True
        pre_vac_calls = len([c for c in fake.calls if c[0] == "set_vacuum_gripper"])
        assert robot.shutdown_suction() == 0
        assert robot._suction_on is False
        assert tgpio == [(1, 0, True), (2, 1, True)]
        assert len([c for c in fake.calls if c[0] == "set_vacuum_gripper"]) == pre_vac_calls

        # Error/None return from tgpio_set_digital stays non-zero and does NOT clear _suction_on
        for bad_ret, expected_rc in (([3], 3), (None, -1), ([], -1)):
            tgpio.clear()
            live_state["val"] = 2
            robot._suction_on = None
            robot.set_suction(True)
            live_state["val"] = 4
            mutate_outputs["on"] = False
            tgpio_ret["val"] = bad_ret
            assert robot.shutdown_suction() == expected_rc
            assert robot._suction_on is True

        # ERR_CODE(1) header with outputs actually released confirms release -> 0; unreleased -> 1
        tgpio.clear()
        live_state["val"] = 2
        robot._suction_on = None
        robot.set_suction(True)
        live_state["val"] = 4
        tgpio_ret["val"] = [1]
        mutate_outputs["on"] = True
        assert robot.shutdown_suction() == 0
        assert robot._suction_on is False

        live_state["val"] = 2
        robot._suction_on = None
        robot.set_suction(True)
        live_state["val"] = 4
        mutate_outputs["on"] = False
        assert robot.shutdown_suction() == 1
        assert robot._suction_on is True

    # execute_hardware_program rejects non-zero shutdown_suction() when no primary exception occurred
    prog = hardware.HardwareProgram(
        dt=0.02,
        preposition=np.zeros((1, 6)),
        stream=np.zeros((2, 6)),
        segments=(),
        actions=(),
        min_distance_m=0.1,
        min_floor_clearance_m=0.1,
        finger_states_checked=False,
        sha256="0" * 64,
    )

    class _FakeVacuumFail:
        gripper_kind = "vacuum"
        raise_primary = False

        def enter_position_mode(self):
            pass

        def set_suction(self, _on):
            if self.raise_primary:
                raise SafetyGateError("primary failure")

        def get_joint_positions(self):
            return np.zeros(6)

        def stream_joint_positions(self, stream, dt, clock=None):
            del dt, clock
            return type(
                "Stats",
                (),
                {"feedback": stream[1:], "as_dict": lambda s: {}},
            )()

        def stop(self):
            pass

        def shutdown_suction(self):
            return -1

    with pytest.raises(SafetyGateError, match="shutdown_suction\\(\\) failed"):
        hardware.execute_hardware_program(_FakeVacuumFail(), prog, grasp_gap_m=0.0)

    bot_primary = _FakeVacuumFail()
    bot_primary.raise_primary = True
    with pytest.raises(SafetyGateError, match="primary failure") as exc_info:
        hardware.execute_hardware_program(bot_primary, prog, grasp_gap_m=0.0)
    assert "shutdown_suction() failed" in exc_info.value.hardware_record["suction_shutdown_error"]


def test_h04_xarm_robot_latches_stop_on_initial_prepare_mode_failure() -> None:
    """H04: initial _prepare_mode STOP/timeout failure latches _stopped_mid_session and blocks retry."""
    fake = FakeXArmAPI()
    fake.state = 4
    approval = authorize_real_motion(
        fake, robot="xarm6", calibration=CALIB_PATH, preflight_ok=True, confirm_real=True, cycles=1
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


def test_no_calibration_readonly_checks_and_cli_gates(monkeypatch, tmp_path, capsys) -> None:
    """kinematics-check and dynamics real-read-only support --no-calibration; sdk-sim/real refuse it."""
    from ufactory_mujoco import kinematics_validation
    from ufactory_mujoco.tasks import dynamics as tasks_dyn

    # 1. validate_fk_ik_with_controller(calibration=None) passes on nominal controller (older SN)
    nominal_fake = FakeXArmAPI(sn="XI130300TEST01")
    nominal_fake._model = mujoco.MjModel.from_xml_path(str(model_dir("xarm6") / "xarm6.xml"))
    nominal_fake._data = mujoco.MjData(nominal_fake._model)
    capsys.readouterr()
    rep_nominal = validate_fk_ik_with_controller(nominal_fake, robot="xarm6", calibration=None)
    err_nominal = capsys.readouterr().err
    assert rep_nominal["passed"] is True, rep_nominal["failures"]
    assert rep_nominal["calibration_sha256"] is None
    assert rep_nominal["calibration_mode"] == "default"
    assert nominal_fake.motion_calls == []
    assert "[WARN]" not in err_nominal

    # 2. Factory-calibrated SN warns on stderr and catches >1 mm mismatch against uncalibrated model
    calibrated_fake = FakeXArmAPI(sn=SN)
    capsys.readouterr()
    rep_warn = validate_fk_ik_with_controller(calibrated_fake, robot="xarm6", calibration=None)
    err_warn = capsys.readouterr().err
    assert "[WARN]" in err_warn
    assert rep_warn["calibration_sha256"] is None
    assert rep_warn["calibration_mode"] == "default"
    assert rep_warn["passed"] is False
    assert rep_warn["max_fk_pos_error_mm"] > 1.0

    # 3. kinematics_validation.main() supports --no-calibration and --nominal-model, rejects conflicts
    def _connect_nominal(_ip):
        nominal_fake.connected = True
        return nominal_fake

    monkeypatch.setattr(kinematics_validation, "_connect_xarm_sdk", _connect_nominal)
    assert kinematics_validation.main(["--robot", "xarm6", "--ip", "192.0.2.1", "--no-calibration"]) == 0
    assert kinematics_validation.main(["--robot", "xarm6", "--ip", "192.0.2.1", "--nominal-model"]) == 0

    capsys.readouterr()
    assert (
        kinematics_validation.main(
            [
                "--robot",
                "xarm6",
                "--ip",
                "192.0.2.1",
                "--calibration",
                str(CALIB_PATH),
                "--no-calibration",
            ]
        )
        == 2
    )
    assert "mutually exclusive" in capsys.readouterr().err

    capsys.readouterr()
    assert kinematics_validation.main(["--robot", "xarm6", "--ip", "192.0.2.1"]) == 2
    assert "--no-calibration" in capsys.readouterr().err

    # 4. tasks.dynamics supports --no-calibration/--nominal-model in real-read-only and refuses elsewhere
    def _connect_calibrated(_ip):
        calibrated_fake.connected = True
        return calibrated_fake

    monkeypatch.setattr("ufactory_mujoco.xarm_robot._connect_xarm_sdk", _connect_calibrated)
    monkeypatch.setattr("time.sleep", lambda _s: None)

    ro_report = tmp_path / "dyn_ro_nocalib.json"
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_ro:
        tasks_dyn.main(
            [
                "--robot",
                "xarm6",
                "--mode",
                "real-read-only",
                "--ip",
                "192.0.2.1",
                "--no-calibration",
                "--report",
                str(ro_report),
            ]
        )
    assert exc_ro.value.code == 0
    assert "[WARN]" in capsys.readouterr().err
    ro_payload = json.loads(ro_report.read_text(encoding="utf-8"))
    assert ro_payload["calibration_sha256"] is None
    assert ro_payload["calibration_mode"] == "default"
    assert ro_payload["success"] is True

    with pytest.raises(SystemExit) as exc_alias:
        tasks_dyn.main(
            [
                "--robot",
                "xarm6",
                "--mode",
                "real-read-only",
                "--ip",
                "192.0.2.1",
                "--nominal-model",
            ]
        )
    assert exc_alias.value.code == 0

    for bad_argv in (
        ["--robot", "xarm6", "--mode", "sdk-sim", "--ip", "192.0.2.1", "--no-calibration"],
        ["--robot", "xarm6", "--mode", "real", "--ip", "192.0.2.1", "--confirm-real", "--no-calibration"],
        ["--robot", "xarm6", "--mode", "sim", "--no-calibration"],
        [
            "--robot",
            "xarm6",
            "--mode",
            "real-read-only",
            "--ip",
            "192.0.2.1",
            "--calibration",
            str(CALIB_PATH),
            "--no-calibration",
        ],
    ):
        with pytest.raises(SystemExit) as exc_bad:
            tasks_dyn.main(bad_argv)
        assert exc_bad.value.code == 2

    rep_sdk_sim = tasks_dyn.run_hardware_dynamics_validation(
        "xarm6", mode="sdk-sim", ip="192.0.2.1", no_calibration=True
    )
    assert rep_sdk_sim["success"] is False
    assert any("--calibration" in f for f in rep_sdk_sim["failures"])

    rep_conflict = tasks_dyn.run_hardware_dynamics_validation(
        "xarm6", mode="real-read-only", ip="192.0.2.1", calibration=CALIB_PATH, no_calibration=True
    )
    assert rep_conflict["success"] is False
    assert any("mutually exclusive" in f for f in rep_conflict["failures"])


def test_m04_get_robot_sn_and_old_sdk_error_rpc_fail_closed() -> None:
    """M04: get_robot_sn rejects malformed/non-int responses; old SDK error RPC failures fail closed."""
    from ufactory_mujoco.calibration import CalibrationError, get_robot_sn, read_tcp_offset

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

    for bad_err_rpc in (
        lambda: (_ for _ in ()).throw(RuntimeError("rpc timeout")),
        lambda: (9, [0, 0]),
        lambda: (0, None),
        lambda: (0, [True, 0]),
        lambda: "malformed",
    ):
        arm = FakeXArmAPI()
        arm.error_code = 0
        arm.get_err_warn_code = bad_err_rpc  # type: ignore[method-assign]
        with pytest.raises(CalibrationError):
            read_tcp_offset(arm, sdk_version="1.18.4")
        with pytest.raises(CalibrationError):
            _orig_read_tcp_offset_settled(arm, timeout_s=0.0, sdk_version="1.18.4")

    # SDK >= 1.18.15 skips the old-SDK freeze guard.
    arm_new = FakeXArmAPI()
    arm_new.error_code = 12
    arm_new.get_err_warn_code = lambda: (_ for _ in ()).throw(RuntimeError("not called"))  # type: ignore[method-assign]
    np.testing.assert_allclose(read_tcp_offset(arm_new, sdk_version="1.18.15"), arm_new.tcp_offset)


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
        "ufactory_mujoco.xarm_robot.verify_controller_robot",
        side_effect=KeyboardInterrupt,
    ):
        with pytest.raises(KeyboardInterrupt):
            XArmRobot("192.0.2.1", robot="xarm6", read_only=True)
    assert ("disconnect", ()) in ki_arm.calls

