"""Offline hardware CLI checks, task gripper hardware adapters, and program safety tests."""

from __future__ import annotations

import copy
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
from _helpers import (
    HARDWARE_START_Q6,
    SYNTHETIC_LITE6_SN,
    SYNTHETIC_XARM6_SN,
    FakeXArmAPI,
    instant_tcp_offset_settled as _instant_tcp_offset_settled,
    synthetic_calibration_path,
)

from ufactory_mujoco import (
    SafetyError,
    XArmRobot,
)
from ufactory_mujoco.cli import main as cli_main
from ufactory_mujoco.kinematics_validation import validate_fk_ik_with_controller
from ufactory_mujoco.robots import model_dir
from ufactory_mujoco.safety import (
    REPORT_STATE_DECEL_STOP,
    verify_real_motion,
)
from ufactory_mujoco.tasks import hardware
from ufactory_mujoco.tasks.pick_place import _load as load_pick_place
from ufactory_mujoco.trajectory_check import check_pick_place_trajectory, make_checker

ROOT = Path(__file__).resolve().parent.parent
SN = SYNTHETIC_XARM6_SN
CALIB_PATH = synthetic_calibration_path("xarm6", serial_number=SN)


def tearDownModule() -> None:
    FakeXArmAPI.clear_shared_model_cache()


class CliAndDynamicsSafetyTests(unittest.TestCase):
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
        motion = verify_real_motion(
            fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
        )
        with XArmRobot(
            robot="xarm6",
            gripper="gripper_g2",
            calibration=CALIB_PATH,
            read_only=False,
            verified_motion=motion,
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

            # At q=zeros with Gripper G2 mounted, trajectory check catches floor collision (-61.5 mm)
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
            self.assertFalse(rep_zero["trajectory_check"]["success"])
            self.assertEqual(fake.motion_calls, [])

            # Mismatched controller tcp_offset warns in sdk-sim and refuses real motion
            fake.calls.clear()
            fake.physical_q[:] = [0.0, -0.5, -0.4, 0.0, 0.9, 0.0, 0.0]
            rep_sdk_mismatch = run_hardware_dynamics_validation(
                "xarm6",
                mode="sdk-sim",
                ip="192.168.1.60",
                calibration=CALIB_PATH,
                gripper="vacuum_gripper",
            )
            self.assertTrue(rep_sdk_mismatch["success"], rep_sdk_mismatch["failures"])
            self.assertFalse(rep_sdk_mismatch["tcp_offset_check"]["passed"])
            fake.calls.clear()
            rep_real_mismatch = run_hardware_dynamics_validation(
                "xarm6",
                mode="real",
                ip="192.168.1.60",
                calibration=CALIB_PATH,
                confirm_real=True,
                gripper="vacuum_gripper",
            )
            self.assertFalse(rep_real_mismatch["success"])
            self.assertTrue(any("real motion refused" in f for f in rep_real_mismatch["failures"]))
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
            self.assertEqual(rep_ok["trajectory_check"]["start_q_rad"], [0.0, -0.5, -0.4, 0.0, 0.9, 0.0])
            self.assertTrue(rep_ok["sdk_sim"]["passed"])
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
    def test_ft_sensor_read_only_and_safety_checks(self):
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
                motion = verify_real_motion(
                    fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
                )
                with self.assertRaisesRegex(SafetyError, "ft_sensor"):
                    bare_ro.unlock_motion(motion)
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

    def test_mode_check_refuses_unsupported_runs_before_connecting(self):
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
        motion = verify_real_motion(
            fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1)
        with XArmRobot(robot="xarm6", gripper="vacuum_gripper", calibration=CALIB_PATH, read_only=True,
                       arm_api=fake) as robot:
            robot.unlock_motion(motion)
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
        activate_fake = FakeXArmAPI()
        for faults, reads, message in (([0x09] * 4, 4, "0x09"), ([0x05], 1, "0x05")):
            fake = FakeXArmAPI()
            fake.robotiq_faults = list(faults)
            motion = verify_real_motion(
                fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1)
            with XArmRobot(robot="xarm6", gripper="robotiq_2f_85", calibration=CALIB_PATH, read_only=True,
                           arm_api=fake) as robot:
                robot.unlock_motion(motion)
                with patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None):
                    with self.assertRaisesRegex(SafetyError, message):
                        robot.open_gripper()
            self.assertEqual(len([c for c in fake.calls if c[0] == "robotiq_get_status"]), reads)
            self.assertEqual([c for c in fake.calls if c[0] in ("robotiq_reset", "robotiq_set_position")], [])
        activate_fake.robotiq_is_activated = False
        motion = verify_real_motion(
            activate_fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1)
        with XArmRobot(robot="xarm6", gripper="robotiq_2f_140", calibration=CALIB_PATH, read_only=True,
                       arm_api=activate_fake) as robot:
            robot.unlock_motion(motion)
            with patch("ufactory_mujoco.xarm_robot.time.sleep", return_value=None):
                robot.close_gripper()
                robot.close_gripper()
        names = [c[0] for c in activate_fake.calls]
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
    fake.physical_q[:6] = HARDWARE_START_Q6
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
    report = check_pick_place_trajectory(robot, config)
    assert report.ok
    checker = make_checker(config.scene_spec())

    bad_limit_report = copy.deepcopy(report)
    bad_limit_report.segments["approach_deploy"].waypoints[0, 0] = checker.q_lo[0] + 0.005
    with pytest.raises(SafetyError, match="preposition comes within"):
        hardware.compile_hardware_program(robot, bad_limit_report, config.pick_place, checker)

    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        cfg_file = Path(tmp) / "low_pre.yaml"
        cfg_file.write_text("pick_place:\n  flange_grasp_z_m: 0.1680\n", encoding="utf-8")
        low_cfg = load_pick_place("xarm6", "robotiq_2f_85", None, str(cfg_file))
        low_robot = XArmRobot(
            robot="xarm6",
            gripper="robotiq_2f_85",
            scene=low_cfg.scene,
            model_path=low_cfg.scene_spec(),
            calibration=CALIB_PATH,
            read_only=True,
            arm_api=fake,
        )
        low_rep = check_pick_place_trajectory(low_robot, low_cfg)
        assert low_rep.ok
        low_rep.segments["approach_deploy"].waypoints[0, :6] = low_rep.segments["approach_grasp"].waypoints[-1, :6]
        with pytest.raises(SafetyError, match="preposition start collides while opening fingers"):
            hardware.compile_hardware_program(
                low_robot, low_rep, low_cfg.pick_place, make_checker(low_cfg.scene_spec())
            )

    # 3) execute_hardware_program preserves primary exception & partial record when shutdown_suction raises
    with pytest.raises(SafetyError, match="primary suction failure") as exc_info:
        hardware.execute_hardware_program(
            _FakeVacuumProgramRobot(
                primary_error="primary suction failure",
                shutdown_result=RuntimeError("tgpio shutdown failed"),
            ),
            _empty_hardware_program(),
            grasp_gap_m=0.0,
        )
    assert exc_info.value.hardware_record["suction_shutdown_error"] == "tgpio shutdown failed"
    assert exc_info.value.hardware_feedback.shape == (2, 6)



def test_h4_z13_hardware_gripper_zero_speed_and_bio_dedup():
    """H4 + Z13: validate before dedup, dedup only when all command params match, and reject speed=0 on real."""
    import ufactory_mujoco.xarm_robot as xr_mod

    assert not hasattr(xr_mod, "BIO_G2_DEDUP_TOL_MM")

    # 1) Bio G2: validate before dedup; same gap with new speed/force is sent; identical params deduped
    fake_bio = FakeXArmAPI()
    appr_bio = verify_real_motion(
        fake_bio, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(
        robot="xarm6", gripper="bio_gripper_g2", calibration=CALIB_PATH, read_only=False, verified_motion=appr_bio,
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
        appr_hw = verify_real_motion(
            fake_hw, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
        )
        with XArmRobot(
            robot="xarm6", gripper=gripper_name, calibration=CALIB_PATH, read_only=False, verified_motion=appr_hw,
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
    appr_l6 = verify_real_motion(
        fake_l6, robot="lite6", calibration=l6_calib, trajectory_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(
        robot="lite6", gripper="lite6_gripper", calibration=l6_calib, read_only=False, verified_motion=appr_l6,
        arm_api=fake_l6,
    ) as l6_robot:
        before_n = len(fake_l6.calls)
        with pytest.raises(ValueError, match="speed_percent=0"):
            l6_robot.set_gripper(0.5, speed_percent=0.0)
        new_cmds = [c[0] for c in fake_l6.calls[before_n:]]
        assert not any(
            cmd.startswith(("set_", "open_", "close_", "robotiq_", "motion_")) for cmd in new_cmds
        ), new_cmds



def _empty_hardware_program() -> hardware.HardwareProgram:
    pre = np.zeros((1, 6))
    stream = np.zeros((2, 6))
    return hardware.HardwareProgram(
        dt=0.02,
        preposition=pre,
        stream=stream,
        segments=(),
        actions=(),
        min_distance_m=0.1,
        min_floor_clearance_m=0.1,
        finger_states_checked=False,
    )


class _FakeVacuumProgramRobot:
    gripper_kind = "vacuum"

    def __init__(self, *, primary_error: str | None = None, shutdown_result: int | Exception = -1) -> None:
        self._primary_error = primary_error
        self._shutdown_result = shutdown_result

    def enter_position_mode(self):
        pass

    def set_suction(self, _on):
        if self._primary_error is not None:
            raise SafetyError(self._primary_error)

    def get_joint_positions(self):
        return np.zeros(6)

    def stream_joint_positions(self, stream, dt, clock=None):
        del dt, clock
        return type("Stats", (), {"feedback": stream[1:], "as_dict": lambda _s: {}})()

    def stop(self):
        pass

    def shutdown_suction(self):
        if isinstance(self._shutdown_result, Exception):
            raise self._shutdown_result
        return self._shutdown_result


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
    motion = verify_real_motion(
        fake, robot="xarm6", calibration=CALIB_PATH, trajectory_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(
        robot="xarm6", gripper="vacuum_gripper", calibration=CALIB_PATH, read_only=True, arm_api=fake
    ) as robot:
        robot.unlock_motion(motion)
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
    prog = _empty_hardware_program()
    with pytest.raises(SafetyError, match="shutdown_suction\\(\\) failed"):
        hardware.execute_hardware_program(_FakeVacuumProgramRobot(shutdown_result=-1), prog, grasp_gap_m=0.0)

    bot_primary = _FakeVacuumProgramRobot(primary_error="primary failure", shutdown_result=-1)
    with pytest.raises(SafetyError, match="primary failure") as exc_info:
        hardware.execute_hardware_program(bot_primary, prog, grasp_gap_m=0.0)
    assert "shutdown_suction() failed" in exc_info.value.hardware_record["suction_shutdown_error"]



def test_no_calibration_readonly_checks_and_cli_validation(monkeypatch, tmp_path, capsys) -> None:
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


def test_hardware_detour_falls_back_to_stop_on_spline_margin_or_collision_and_fails_closed():
    """compile_hardware_program falls back from spline to stop when spline violates margin or collides,
    and still fails closed when stop cannot satisfy the safety checks."""
    from ufactory_mujoco.trajectory import plan_joint_waypoints

    fake = FakeXArmAPI()
    fake.tcp_offset = [0.0, 0.0, 173.8, 0.0, 0.0, 0.0]
    fake.tcp_load = [1.035, [0.0, 0.0, 52.3]]
    fake.physical_q[:6] = HARDWARE_START_Q6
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
    report = check_pick_place_trajectory(robot, config)
    assert report.ok
    checker = make_checker(config.scene_spec())
    n = robot.n_arm
    lo = checker.q_lo[:n] + hardware.JOINT_LIMIT_MARGIN_RAD
    hi = checker.q_hi[:n] - hardware.JOINT_LIMIT_MARGIN_RAD

    # 1) Joint-limit margin overshoot under spline -> falls back to stop and compiles cleanly.
    margin_report = copy.deepcopy(report)
    tr_seg = margin_report.segments["运送"]
    q0 = tr_seg.waypoints[0].copy()
    q1 = tr_seg.waypoints[-1].copy()
    # Joint 6 is wrist roll (collision-free across its range); swing near hi[5] so spline overshoots margin.
    w_a = q0.copy()
    w_a[5] = float(hi[5]) - 0.002
    w_b = q1.copy()
    w_b[5] = float(hi[5]) - 0.001
    margin_way = np.vstack([q0, w_a, w_b, q1])
    raw_spline = plan_joint_waypoints(
        margin_way,
        max_vel=0.8 * robot.max_joint_speed_rad_s,
        max_acc=hardware.DETOUR_MAX_ACC_RAD_S2,
        dt=hardware.HARDWARE_DT_S,
        method="spline",
    ).q
    assert float(raw_spline[:, 5].max()) > float(hi[5])
    tr_seg.waypoints = margin_way
    tr_seg.detour = True

    program = hardware.compile_hardware_program(
        robot, margin_report, config.pick_place, make_checker(config.scene_spec())
    )
    compiled_tr = next(s for s in program.segments if s.name == "运送")
    assert compiled_tr.kind == "joint"
    seg_stream = program.stream[compiled_tr.start:compiled_tr.stop + 1]
    assert np.all((seg_stream >= lo) & (seg_stream <= hi))
    expected_stop = plan_joint_waypoints(
        np.vstack([seg_stream[0], w_a, w_b, q1]),
        max_vel=0.8 * robot.max_joint_speed_rad_s,
        max_acc=hardware.DETOUR_MAX_ACC_RAD_S2,
        dt=hardware.HARDWARE_DT_S,
        method="stop",
    ).q
    np.testing.assert_allclose(seg_stream, expected_stop, atol=1e-12)

    # 2) Fail closed when even stop violates the joint-limit margin.
    bad_report = copy.deepcopy(margin_report)
    bad_way = margin_way.copy()
    bad_way[1, 5] = float(hi[5]) + 0.005
    bad_report.segments["运送"].waypoints = bad_way
    with pytest.raises(SafetyError, match="comes within"):
        hardware.compile_hardware_program(
            robot, bad_report, config.pick_place, make_checker(config.scene_spec())
        )

    # 3) Collision under spline -> falls back to stop and compiles cleanly.
    spec_obs = config.scene_spec()
    blocker = spec_obs.worldbody.add_body(name="blocker", pos=[0.32, 0.15, 0.18])
    blocker.add_geom(name="blocker_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.02, 0.18, 0.0])
    obs_model = spec_obs.compile()
    obs_robot = XArmRobot(
        robot="xarm6",
        gripper="robotiq_2f_85",
        scene=config.scene,
        model_path=obs_model,
        calibration=CALIB_PATH,
        read_only=True,
        arm_api=fake,
    )
    obs_checker = make_checker(obs_model)
    obs_report = check_pick_place_trajectory(obs_robot, config, checker=obs_checker)
    assert obs_report.ok
    assert any(s.detour and len(s.waypoints) >= 3 for s in obs_report.segments.values())
    obs_prog = hardware.compile_hardware_program(obs_robot, obs_report, config.pick_place, make_checker(obs_model))
    assert any(s.kind == "joint" for s in obs_prog.segments)
    assert obs_prog.min_distance_m >= 0.0


def test_hardware_program_checks_held_cube_against_transport_obstacles():
    """compile_hardware_program rejects a straight line whose held cube hits a low bar, and compiles the detour."""
    fake = FakeXArmAPI()
    fake.tcp_offset = [0.0, 0.0, 178.6, 0.0, 0.0, 0.0]
    fake.tcp_load = [0.75, [0.0, 0.0, 65.0]]
    fake.physical_q[:6] = HARDWARE_START_Q6
    config = load_pick_place("xarm6", "gripper_g2", None, None)

    clean_robot = XArmRobot(
        robot="xarm6",
        gripper="gripper_g2",
        scene=config.scene,
        model_path=config.scene_spec(),
        calibration=CALIB_PATH,
        read_only=True,
        arm_api=fake,
    )
    clean_report = check_pick_place_trajectory(clean_robot, config)
    assert clean_report.ok and not clean_report.segments["运送"].detour

    bar_spec = config.scene_spec()
    bar = bar_spec.worldbody.add_body(name="low_bar", pos=[0.30, 0.15, 0.10])
    bar.add_geom(name="low_bar_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.01, 0.03])
    bar_robot = XArmRobot(
        robot="xarm6",
        gripper="gripper_g2",
        scene=config.scene,
        model_path=bar_spec,
        calibration=CALIB_PATH,
        read_only=True,
        arm_api=fake,
    )
    with pytest.raises(SafetyError, match="collides"):
        hardware.compile_hardware_program(bar_robot, clean_report, config.pick_place, make_checker(bar_spec))

    detour_report = check_pick_place_trajectory(bar_robot, config, checker=make_checker(bar_spec))
    assert detour_report.ok and detour_report.segments["运送"].detour
    prog = hardware.compile_hardware_program(bar_robot, detour_report, config.pick_place, make_checker(bar_spec))
    assert prog.min_distance_m >= 0.0
