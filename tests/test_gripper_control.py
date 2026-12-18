"""Unit tests verifying Gripper G2 and Bio Gripper G2 control on SimRobot."""

import importlib
import unittest
from unittest.mock import patch
import numpy as np

from ufactory_mujoco.sim_robot import SimRobot

from ufactory_mujoco import resolve_model_path
from ufactory_mujoco import model_dir

gripper_demo = importlib.import_module("examples.simulation.04_gripper_control")


class GripperControlTest(unittest.TestCase):
    def test_bare_arm_has_no_gripper_kind(self):
        robot = SimRobot(model_dir("xarm6") / "scene.xml")
        self.assertEqual(robot.gripper_kind, "none")
        with self.assertRaises(NotImplementedError):
            robot.set_gripper_gap(0.02)

    def test_commanded_gap_matches_normalized_position(self):
        scenes = {
            "xarm6_with_gripper": (0.0, 0.022, 0.084),
            "xarm6_with_bio_gripper": (0.071, 0.1105, 0.150),
            "xarm6_with_robotiq_2f_85": (0.0, 0.0425, 0.085),
            "xarm6_with_robotiq_2f_140": (0.0, 0.070, 0.140),
            "lite6_with_gripper": (0.020, 0.029, 0.038),
        }
        for name, (closed_gap, mid_gap, open_gap) in scenes.items():
            with self.subTest(model=name):
                robot = SimRobot(resolve_model_path(name))
                self.assertEqual(robot.gripper_kind, "jaw")
                robot.set_gripper_gap(open_gap)
                self.assertAlmostEqual(robot.get_gripper_gap(), open_gap, places=6)
                self.assertAlmostEqual(robot.get_gripper_position(), 0.0, places=6)
                robot.set_gripper_gap(mid_gap)
                pos = robot.get_gripper_position()
                self.assertAlmostEqual(robot.get_gripper_gap(), mid_gap, places=6)
                self.assertAlmostEqual(
                    pos,
                    (open_gap - mid_gap) / (open_gap - closed_gap),
                    places=6,
                )
                with self.assertRaises(ValueError):
                    robot.set_gripper_gap(open_gap + 0.001)
                with self.assertRaises(ValueError):
                    robot.set_gripper_gap(closed_gap - 0.001)

    def test_vacuum_has_no_gap(self):
        for name, last_link in (
            ("lite6_with_vacuum_gripper", "link6"),
            ("xarm5_with_vacuum_gripper", "link5"),
            ("xarm6_with_vacuum_gripper", "link6"),
            ("xarm7_with_vacuum_gripper", "link7"),
            ("uf850_with_vacuum_gripper", "link6"),
        ):
            with self.subTest(model=name):
                robot = SimRobot(resolve_model_path(name))
                self.assertEqual(robot.gripper_kind, "vacuum")
                self.assertFalse(robot.has_gripper)
                with self.assertRaises(NotImplementedError):
                    robot.set_gripper_gap(0.01)
                self.assertFalse(robot.cup_contact(last_link))

    def test_robot_without_gripper(self):
        """Standard xarm6 has no gripper; gripper methods raise NotImplementedError."""
        scene = model_dir("xarm6") / "scene.xml"
        robot = SimRobot(scene)
        self.assertFalse(robot.has_gripper)
        self.assertEqual(len(robot.get_joint_positions()), 6)

        with self.assertRaises(NotImplementedError):
            robot.get_gripper_position()

        with self.assertRaises(NotImplementedError):
            robot.set_gripper(0.5)

        with self.assertRaises(NotImplementedError):
            robot.open_gripper(wait=False)

        with self.assertRaises(NotImplementedError):
            robot.close_gripper(wait=False)

    def test_xarm6_with_gripper_g2_properties(self):
        """xarm6_with_gripper detects gripper, isolates arm and gripper channels."""
        scene = "xarm6_with_gripper"
        robot = SimRobot(scene)
        self.assertTrue(robot.has_gripper)

        # Arm joints should be exactly 6
        q_arm = robot.get_joint_positions()
        self.assertEqual(len(q_arm), 6)

        # Initial gripper position at keyframe 0 (home: 0 ctrl -> 0.0 normalized)
        pos = robot.get_gripper_position()
        self.assertAlmostEqual(pos, 0.0, places=3)

    def test_xarm6_with_gripper_g2_open_close(self):
        """Test open and close for Gripper G2."""
        scene = "xarm6_with_gripper"
        robot = SimRobot(scene)

        # Close gripper
        robot.close_gripper(wait=True)
        self.assertAlmostEqual(robot.get_gripper_position(), 1.0, places=3)
        # Gripper joints should be contracted (> 0.5 rad)
        gripper_qpos = robot.data.qpos[6:]
        self.assertTrue(np.all(gripper_qpos > 0.5), f"Fingers not closed: {gripper_qpos}")

        # Open gripper
        robot.open_gripper(wait=True)
        self.assertAlmostEqual(robot.get_gripper_position(), 0.0, places=3)
        gripper_qpos = robot.data.qpos[6:]
        self.assertTrue(np.all(gripper_qpos < 0.15), f"Fingers not open: {gripper_qpos}")

    def test_xarm6_with_bio_gripper_properties(self):
        """xarm6_with_bio_gripper detects gripper and isolates channels."""
        scene = resolve_model_path("xarm6_with_bio_gripper")
        robot = SimRobot(scene)
        self.assertTrue(robot.has_gripper)

        # Arm joints should be exactly 6
        q_arm = robot.get_joint_positions()
        self.assertEqual(len(q_arm), 6)

        # Keyframe home has 0 ctrl -> normalized 0.0
        pos = robot.get_gripper_position()
        self.assertAlmostEqual(pos, 0.0, places=3)

    def test_xarm6_with_bio_gripper_open_close(self):
        """Test calibrated 71..150 mm open and close stroke across Bio Gripper G2 combos."""
        for name, n_arm in (
            ("xarm6_with_bio_gripper", 6),
            ("xarm7_with_bio_gripper", 7),
        ):
            with self.subTest(model=name):
                scene = resolve_model_path(name)
                robot = SimRobot(scene)
                self.assertEqual(len(robot.get_joint_positions()), n_arm)
                self.assertAlmostEqual(robot.get_gripper_position(), 0.0, places=3)
                self.assertAlmostEqual(robot.get_gripper_gap(measured=True), 0.150, places=3)

                # Close bio gripper (q -> 0, physical gap -> 71 mm)
                robot.close_gripper(wait=True)
                self.assertAlmostEqual(robot.get_gripper_position(), 1.0, places=3)
                left_finger_pos = robot.data.qpos[n_arm]
                right_finger_pos = robot.data.qpos[n_arm + 1]
                self.assertGreater(left_finger_pos, -0.002, f"Left finger not closed: {left_finger_pos}")
                self.assertLess(right_finger_pos, 0.002, f"Right finger not closed: {right_finger_pos}")
                self.assertAlmostEqual(robot.get_gripper_gap(measured=True), 0.071, places=3)

                # Open bio gripper (q_left -> -0.0395, q_right -> +0.0395, physical gap -> 150 mm)
                robot.open_gripper(wait=True)
                self.assertAlmostEqual(robot.get_gripper_position(), 0.0, places=3)
                left_finger_pos = robot.data.qpos[n_arm]
                right_finger_pos = robot.data.qpos[n_arm + 1]
                self.assertLess(left_finger_pos, -0.035, f"Left finger not open: {left_finger_pos}")
                self.assertGreater(right_finger_pos, 0.035, f"Right finger not open: {right_finger_pos}")
                self.assertAlmostEqual(robot.get_gripper_gap(measured=True), 0.150, places=3)

    def test_arm_gripper_motion_isolation(self):
        """Arm motion does not alter gripper state, gripper motion does not move arm."""
        scene = "xarm6_with_gripper"
        robot = SimRobot(scene)

        # Close gripper
        robot.close_gripper(wait=True)
        gripper_closed_pos = robot.get_gripper_position()
        self.assertAlmostEqual(gripper_closed_pos, 1.0, places=3)

        # Move arm to a ready-like goal
        q_arm_goal = np.array([0.2, -0.5, -0.8, 0.5, 0.2, 0.1])
        robot.move_joints(q_arm_goal, duration=1.0, wait=True)  # larger move from the IK home pose

        # Arm should reach goal
        q_arm_final = robot.get_joint_positions()
        np.testing.assert_allclose(q_arm_final, q_arm_goal, atol=0.01)

        # Gripper should remain closed
        self.assertAlmostEqual(robot.get_gripper_position(), 1.0, places=3)

        # Open gripper: arm should stay at q_arm_goal
        robot.open_gripper(wait=True)
        np.testing.assert_allclose(robot.get_joint_positions(), q_arm_goal, atol=0.01)
        self.assertAlmostEqual(robot.get_gripper_position(), 0.0, places=3)

    def test_lite6_with_gripper(self):
        """The Lite 6 example moves to the factory pose and grips without collisions."""
        scene = "lite6_with_gripper"
        factory_q = np.deg2rad([0, 9.9, 31.8, 0, 21.9, 0])
        with SimRobot(scene) as robot:
            self.assertTrue(robot.has_gripper)
            self.assertEqual(len(robot.get_joint_positions()), 6)

            penetrating_contacts = set()
            original_step = robot._step

            def check_step():
                original_step()
                for contact in robot.data.contact:
                    if contact.dist < -1e-6:  # Ignore numerical contact noise below 1 micrometre.
                        bodies = tuple(sorted(
                            robot.model.body(int(robot.model.geom_bodyid[g])).name
                            for g in (contact.geom1, contact.geom2)
                        ))
                        penetrating_contacts.add(bodies)

            with patch.object(robot, "_step", side_effect=check_step):
                gripper_demo.move_arm_to_ready(robot)
                np.testing.assert_allclose(robot.get_joint_positions(), factory_q, atol=0.01)

                robot.close_gripper(wait=True)
                self.assertAlmostEqual(robot.get_gripper_position(), 1.0, places=2)
                self.assertAlmostEqual(robot.get_gripper_gap(measured=True), 0.020, places=3)
                gripper_qpos = robot.data.qpos[6:8]
                self.assertTrue(np.all(gripper_qpos < 0.002), f"Fingers not closed: {gripper_qpos}")

                robot.open_gripper(wait=True)
                self.assertAlmostEqual(robot.get_gripper_position(), 0.0, places=2)
                self.assertAlmostEqual(robot.get_gripper_gap(measured=True), 0.038, places=3)
                gripper_qpos = robot.data.qpos[6:8]
                self.assertTrue(np.all(gripper_qpos > 0.007), f"Fingers not open: {gripper_qpos}")

                robot.set_gripper(0.5)
                robot.settle(0.5)
                np.testing.assert_allclose(robot.data.qpos[6:8], [0.00445, 0.00445], atol=0.0002)
                robot.open_gripper(wait=True)
                np.testing.assert_allclose(robot.get_joint_positions(), factory_q, atol=0.001)

            self.assertFalse(penetrating_contacts, f"Unexpected contacts: {penetrating_contacts}")

    def test_speed_zero_pause_resumes_on_subsequent_default_commands(self):
        """A2: speed_percent=0 pauses jaw motion, and a subsequent open/close without speed_percent resumes."""
        for model_name, closed_gap_m, open_gap_m in (
            ("xarm6_with_gripper", 0.0, 0.084),
            ("xarm6_with_bio_gripper", 0.071, 0.150),
            ("xarm6_with_robotiq_2f_85", 0.0, 0.085),
            ("xarm6_with_robotiq_2f_140", 0.0, 0.140),
        ):
            with self.subTest(model=model_name):
                with SimRobot(resolve_model_path(model_name), viewer=False) as robot:
                    robot.open_gripper(wait=True, speed_percent=100.0)
                    gap_before = robot.get_gripper_gap(measured=True)
                    self.assertAlmostEqual(gap_before, open_gap_m, delta=0.004)

                    # Command close with speed_percent=0 -> paused, physical gap stays open
                    robot.close_gripper(wait=True, speed_percent=0.0)
                    self.assertAlmostEqual(robot.get_gripper_gap(measured=True), gap_before, delta=0.002)

                    # Subsequent close_gripper() omitting speed_percent must resume and actually close
                    robot.close_gripper(wait=True)
                    self.assertAlmostEqual(robot.get_gripper_gap(measured=True), closed_gap_m, delta=0.004)

                    # Pause again on open, then resume on default open_gripper()
                    robot.open_gripper(wait=True, speed_percent=0.0)
                    self.assertAlmostEqual(robot.get_gripper_gap(measured=True), closed_gap_m, delta=0.004)
                    robot.open_gripper(wait=True)
                    self.assertAlmostEqual(robot.get_gripper_gap(measured=True), open_gap_m, delta=0.004)

    def test_set_gripper_rejects_nan_without_corrupting_arm_state(self):
        """A3: NaN gripper inputs raise ValueError and never reset arm ctrl/qpos to zero."""
        with SimRobot("lite6_with_gripper", viewer=False) as robot:
            q_safe = np.array([0.4, 0.2, 0.6, 0.0, 0.4, -0.2])
            robot.move_joints(q_safe, duration=0.8, wait=True)
            q_before = robot.get_joint_positions()
            ctrl_before = robot.data.ctrl.copy()
            for bad in (float("nan"), float("inf"), -float("inf")):
                with self.assertRaises(ValueError):
                    robot.set_gripper(bad)
                with self.assertRaises(ValueError):
                    robot.set_gripper_gap(bad)
            robot.settle(0.1)
            np.testing.assert_allclose(robot.get_joint_positions(), q_before, atol=1e-3)
            np.testing.assert_allclose(robot.data.ctrl[:6], ctrl_before[:6], atol=1e-12)

    def test_p2_27_bodies_in_contact_force_gate_and_speed_zero_ctrl(self):
        import mujoco
        from ufactory_mujoco.grippers import bodies_in_contact

        xml = """<mujoco>
          <worldbody>
            <body name="a" pos="0 0 0"><geom name="ga" type="box" size="0.05 0.05 0.05"/></body>
            <body name="b" pos="0 0 0.10005"><geom name="gb" type="box" size="0.05 0.05 0.05"/></body>
          </worldbody>
        </mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        # Near-touching (dist > 0) with zero normal force must be False under strict default gate.
        self.assertFalse(bodies_in_contact(m, d, "a", "b"))

        # Resting gravity contact on floor produces penetration <= 0 and positive normal force.
        xml2 = """<mujoco>
          <worldbody>
            <body name="floor_b"><geom type="plane" size="1 1 0.1"/></body>
            <body name="box_b" pos="0 0 0.05"><freejoint/><geom type="box" size="0.05 0.05 0.05" mass="1.0"/></body>
          </worldbody>
        </mujoco>"""
        m2 = mujoco.MjModel.from_xml_string(xml2)
        d2 = mujoco.MjData(m2)
        for _ in range(50):
            mujoco.mj_step(m2, d2)
        self.assertTrue(bodies_in_contact(m2, d2, "floor_b", "box_b"))
        self.assertFalse(bodies_in_contact(m2, d2, "floor_b", "box_b", min_normal_force_n=500.0))
        with self.assertRaises(ValueError):
            bodies_in_contact(m2, d2, "floor_b", "box_b", max_dist=float("nan"))
        with self.assertRaises(ValueError):
            bodies_in_contact(m2, d2, "floor_b", "box_b", min_normal_force_n=-1.0)

        with SimRobot(resolve_model_path("xarm6_with_gripper"), viewer=False) as robot:
            robot.open_gripper(wait=True, speed_percent=100.0)
            aid = robot._gripper_actuator_id
            ctrl_open = float(robot.data.ctrl[aid])
            robot.set_gripper_gap(0.0, speed_percent=0.0)
            self.assertEqual(float(robot.data.ctrl[aid]), ctrl_open)

    def test_h4_uncalibrated_sim_gripper_rejects_zero_speed_and_bool_inputs(self):
        with SimRobot("lite6_with_gripper", viewer=False) as robot:
            aid = robot._gripper_actuator_id
            ctrl_before = float(robot.data.ctrl[aid])
            for call in (
                lambda: robot.set_gripper(0.5, speed_percent=0.0),
                lambda: robot.set_gripper_gap(0.025, speed_percent=0.0),
                lambda: robot.open_gripper(wait=True, speed_percent=0.0),
                lambda: robot.close_gripper(wait=True, speed_percent=0.0),
                lambda: robot.set_gripper(True),
                lambda: robot.set_gripper(0.5, speed_percent=True),
                lambda: robot.set_gripper(0.5, force_percent=False),
            ):
                with self.assertRaises(ValueError):
                    call()
                self.assertEqual(float(robot.data.ctrl[aid]), ctrl_before)
        with SimRobot(resolve_model_path("xarm6_with_gripper"), viewer=False) as g2_robot:
            for call in (
                lambda: g2_robot.set_gripper(True),
                lambda: g2_robot.set_gripper_gap(True),
                lambda: g2_robot.set_gripper(0.5, speed_percent=False),
                lambda: g2_robot.set_gripper(0.5, force_percent=True),
            ):
                with self.assertRaises(ValueError):
                    call()


if __name__ == "__main__":
    unittest.main()


