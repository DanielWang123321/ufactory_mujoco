"""Joint and Cartesian control regressions for SimRobot."""

import unittest
from unittest.mock import patch
import mujoco
import numpy as np
import pytest
from ufactory_mujoco import SimRobot
import importlib
from types import SimpleNamespace
from ufactory_mujoco import resolve_model_path
from ufactory_mujoco.robots import ARMS
from ufactory_mujoco.viewer import configure_low_power_rendering

# ==========================================================================
# Cartesian control
# ==========================================================================

class CartesianControlTests(unittest.TestCase):
    START = np.array([0.2, -0.8, -1.2, 0.5, 0.3, -0.2])

    def _set_start(self, robot):
        robot.data.qpos[:] = self.START
        robot.data.ctrl[:] = self.START
        mujoco.mj_forward(robot.model, robot.data)

    def _pose_at(self, robot, joints):
        robot.eval_data.qpos[:] = joints
        mujoco.mj_forward(robot.model, robot.eval_data)
        pos = robot.eval_data.site_xpos[robot._site].copy()
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, robot.eval_data.site_xmat[robot._site])
        return pos, quat

    def _rotation(self, quat):
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, quat)
        return matrix.reshape(3, 3)

    def _reference_poses(self, robot, pos, quat):
        """Inspect the Cartesian references before IK or servo tracking."""
        joint_path = np.tile(self.START, (50, 1))
        with patch("ufactory_mujoco.sim_robot.solve_ik_trajectory",
                   return_value=(joint_path, True)) as solve_path, patch.object(
                       robot, "move_joints"
                   ):
            robot.move_tcp(pos, quat, duration=2.5, wait=False)
        args = solve_path.call_args.args
        return args[3], args[4]

    def test_tool_axis_rotation_waypoints_match_fk(self):
        """A J6-only rotation follows the tool Z axis at every reference point."""
        with SimRobot(viewer=False) as robot:
            self._set_start(robot)
            for delta in (0.2, -0.2):
                goal = self.START.copy()
                goal[5] += delta
                pos, quat = self._pose_at(robot, goal)
                for sign in (1.0, -1.0):
                    with self.subTest(delta=delta, quaternion_sign=sign):
                        positions, orientations = self._reference_poses(
                            robot, pos, sign * quat
                        )
                        self.assertEqual(orientations.shape, (50, 4))
                        for i, orientation in enumerate(orientations):
                            joints = self.START.copy()
                            joints[5] += delta * (i + 1) / len(orientations)
                            expected_pos, expected_quat = self._pose_at(robot, joints)
                            np.testing.assert_allclose(
                                positions[i], expected_pos, rtol=0, atol=1e-12,
                            )
                            np.testing.assert_allclose(
                                self._rotation(orientation), self._rotation(expected_quat),
                                rtol=0, atol=1e-12,
                            )

    def test_interpolation_endpoint_matches_general_pose_goal(self):
        """A noncommuting pose change still ends at the commanded orientation."""
        with SimRobot(viewer=False) as robot:
            self._set_start(robot)
            goal = self.START + np.array([0.1, -0.05, 0.03, 0.07, -0.06, 0.2])
            pos, quat = self._pose_at(robot, goal)
            positions, orientations = self._reference_poses(robot, pos, quat)
            np.testing.assert_allclose(positions[-1], pos, rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                self._rotation(orientations[-1]), self._rotation(quat),
                rtol=0, atol=1e-12,
            )

    def test_tcp_rotation_tracks_goal_headless(self):
        """The reported J6 rotation reaches its Cartesian goal after simulation."""
        with SimRobot(viewer=False) as robot:
            self._set_start(robot)
            goal = self.START.copy()
            goal[5] = 0.0
            pos, quat = self._pose_at(robot, goal)
            robot.move_tcp(pos, quat, duration=2.5)
            mujoco.mj_forward(robot.model, robot.data)
            actual_pos, actual_quat = robot.get_tcp_pose()
            orientation_error = np.empty(3)
            mujoco.mju_subQuat(orientation_error, quat, actual_quat)
            self.assertLess(np.linalg.norm(actual_pos - pos) * 1000.0, 1.0)
            self.assertLess(np.rad2deg(np.linalg.norm(orientation_error)), 0.5)

# ==========================================================================
# Joint control
# ==========================================================================

joint_control = importlib.import_module("examples.simulation.02_joint_control")

class JointControlTests(unittest.TestCase):
    def test_dynamics_pose_sequence_tracks_without_penetration(self):
        home, targets = joint_control.get_dynamics_targets()
        self.assertEqual(len(targets), 20)
        np.testing.assert_allclose(targets[4][1], np.deg2rad([90, -90, -60, 170, 160, -179]))
        np.testing.assert_allclose(targets[14][1], np.deg2rad([-90, -90, -60, -170, -20, 179]))
        for index in (9, 19):
            np.testing.assert_array_equal(targets[index][1], home)

        for speed in (90, 120):
            with self.subTest(speed=speed):
                self._check_dynamics_motion(targets, speed)

    def _check_dynamics_motion(self, targets, speed_deg_s):
        with SimRobot() as robot:
            original_step = robot._step
            last_ctrl = robot.data.ctrl.copy()

            def checked_step():
                nonlocal last_ctrl
                ctrl = robot.data.ctrl.copy()
                speed = np.max(np.abs(ctrl - last_ctrl)) / robot.model.opt.timestep
                self.assertLessEqual(speed, np.deg2rad(speed_deg_s) + 1e-8)
                last_ctrl = ctrl
                original_step()
                self.assertTrue(np.isfinite(robot.data.qpos).all())
                for contact in robot.data.contact:
                    self.assertGreaterEqual(contact.dist, -1e-6)

            robot._step = checked_step
            for name, q in targets:
                with self.subTest(pose=name):
                    duration = joint_control.move_duration(
                        robot.data.ctrl[:robot._n_arm_actuators], q, speed_deg_s,
                        robot.model.opt.timestep,
                    )
                    robot.move_joints(q, duration)
                    self.assertLess(np.max(np.abs(robot.get_joint_positions() - q)), 0.01)

    @pytest.mark.slow
    def test_demo_presets_keep_every_arm_and_combination_above_the_floor(self):
        """ready -> demo of example 02 must not push a link or a mounted tool into the floor."""
        from ufactory_mujoco import available_models
        names = sorted(n for n in available_models() if n.split("_with_")[0] in ARMS and "_with_al0700" not in n)
        self.assertGreaterEqual(len(names), 23)
        for name in names:
            with self.subTest(model=name):
                model = mujoco.MjModel.from_xml_path(str(resolve_model_path(name)))
                data = mujoco.MjData(model)
                n = ARMS[name.split("_with_")[0]].dof
                ready, demo = joint_control.get_arm_targets(SimpleNamespace(model=model, n_arm=n), name)
                key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "ready")
                np.testing.assert_allclose(ready, model.key(key).qpos[:n], atol=1e-9)
                for q in (ready, demo):
                    self.assertTrue(np.all(q >= model.jnt_range[:n, 0]) and np.all(q <= model.jnt_range[:n, 1]))
                floors = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
                moving = [g for g in range(model.ngeom)
                          if model.body_weldid[model.geom_bodyid[g]] != 0
                          and (model.geom_contype[g] or model.geom_conaffinity[g])]
                self.assertTrue(floors and moving)
                for s in np.linspace(0.0, 1.0, 11):
                    mujoco.mj_resetDataKeyframe(model, data, key)
                    data.qpos[:n] = (1.0 - s) * ready + s * demo
                    mujoco.mj_forward(model, data)
                    clearance = min(mujoco.mj_geomDistance(model, data, g, f, 1.0, None)
                                    for g in moving for f in floors)
                    self.assertGreater(clearance, 0.001, f"path fraction {s:.1f}")
                    for contact in data.contact[: data.ncon]:
                        self.assertGreaterEqual(contact.dist, -1e-4, f"penetration at path fraction {s:.1f}")

    def test_fractional_duration_reaches_exact_command(self):
        with SimRobot() as robot:
            q = robot.get_joint_positions()
            q[0] += 0.05
            dt = robot.model.opt.timestep
            t0 = robot.data.time
            robot.move_joints(q, duration=2.5 * dt, wait=False)
            np.testing.assert_allclose(robot.data.ctrl, q, atol=1e-12)
            self.assertAlmostEqual(robot.data.time - t0, 3 * dt)

    def test_viewer_sync_rate_preserves_physics_rate(self):
        now = [0.0]
        sync_times = []

        def sleep(duration):
            now[0] += duration

        viewer = SimpleNamespace(
            sync=lambda: sync_times.append(now[0]), is_running=lambda: True,
            close=lambda: None,
        )
        with patch("ufactory_mujoco.sim_robot.PassiveViewer", return_value=viewer), patch(
            "ufactory_mujoco.sim_robot.time.monotonic", side_effect=lambda: now[0]
        ), patch("ufactory_mujoco.sim_robot.time.sleep", side_effect=sleep):
            with SimRobot(viewer=True, viewer_hz=30) as robot:
                robot.settle(0.1)
                self.assertAlmostEqual(robot.data.time, 0.1)
                self.assertAlmostEqual(now[0], 0.1)
                # Two periodic updates plus a forced update at the final state.
                self.assertEqual(len(sync_times), 3)
                self.assertAlmostEqual(sync_times[-1], robot.data.time)

    def test_closed_viewer_stops_settling(self):
        viewer = SimpleNamespace(is_running=lambda: False, close=lambda: None)
        with patch("ufactory_mujoco.sim_robot.PassiveViewer", return_value=viewer):
            with SimRobot(viewer=True) as robot:
                robot.settle(0.5)
                self.assertEqual(robot.data.time, 0.0)

    def test_render_quality_preserves_physics(self):
        xml = """<mujoco><asset><material name="floor" reflectance="0.2"/></asset>
          <worldbody><light castshadow="true"/><body pos="0 0 1">
            <joint type="hinge"/><geom type="box" size="0.1 0.1 0.1"/>
          </body></worldbody></mujoco>"""
        full = mujoco.MjModel.from_xml_string(xml)
        fast = mujoco.MjModel.from_xml_string(xml)
        configure_low_power_rendering(fast)
        self.assertFalse(np.any(fast.light_castshadow))
        self.assertFalse(np.any(fast.mat_reflectance))
        full_data, fast_data = mujoco.MjData(full), mujoco.MjData(fast)
        for data in (full_data, fast_data):
            data.qpos[:] = 0.3
            data.qfrc_applied[:] = 0.2
        mujoco.mj_step(full, full_data, nstep=100)
        mujoco.mj_step(fast, fast_data, nstep=100)
        np.testing.assert_array_equal(fast_data.qpos, full_data.qpos)
        np.testing.assert_array_equal(fast_data.qvel, full_data.qvel)

    def test_n_arm_follows_the_loaded_model(self):
        for name, n in (("xarm5", 5), ("xarm6", 6), ("xarm7", 7)):
            with self.subTest(model=name):
                with SimRobot(resolve_model_path(name)) as robot:
                    self.assertEqual(robot.n_arm, n)
                    self.assertEqual(robot.get_joint_positions().shape, (n,))

    def test_move_joints_rejects_wrong_length(self):
        with SimRobot() as robot:
            ctrl = robot.data.ctrl.copy()
            with self.assertRaises(ValueError):
                robot.move_joints(np.zeros(robot.n_arm - 1), duration=0.1)
            np.testing.assert_array_equal(robot.data.ctrl, ctrl)

    def test_arm_commands_reject_nan_and_out_of_limits(self):
        with SimRobot() as robot:
            ctrl = robot.data.ctrl.copy()
            q_nan = np.zeros(robot.n_arm)
            q_nan[0] = np.nan
            for bad_q in (q_nan, np.full(robot.n_arm, 10.0), np.full(robot.n_arm, -10.0)):
                with self.assertRaises(ValueError):
                    robot.set_joint_positions(bad_q)
                with self.assertRaises(ValueError):
                    robot.move_joints(bad_q, duration=0.2)
            np.testing.assert_array_equal(robot.data.ctrl, ctrl)


class StartPoseTests(unittest.TestCase):
    """Where SimRobot starts: the model's initial keyframe, or ``start``."""

    def test_default_start_is_zero_unless_the_model_has_init(self):
        for name, zero in (("xarm6", True), ("xarm6_with_gripper", False), ("xarm5_with_vacuum_gripper", False),
                           ("uf850_with_gripper", True), ("lite6_with_gripper", True)):
            with self.subTest(model=name), SimRobot(name) as robot:
                q = robot.get_joint_positions()
                np.testing.assert_array_equal(robot.data.ctrl[:robot.n_arm], q)
                if zero:
                    np.testing.assert_array_equal(q, np.zeros(robot.n_arm))
                else:
                    np.testing.assert_array_equal(q, robot.model.key("init").qpos[:robot.n_arm])
                    self.assertEqual(robot.data.ncon, 0)

    def test_start_joints_and_tcp_pose(self):
        q_start = np.array([0.1, -0.5, -0.5, 0.0, 1.0, 0.0])
        with SimRobot("xarm6_with_gripper", start=q_start) as robot:
            np.testing.assert_array_equal(robot.get_joint_positions(), q_start)
            np.testing.assert_array_equal(robot.data.ctrl[:6], q_start)
            np.testing.assert_array_equal(robot.data.qvel, 0.0)
        down = (0.0, 1.0, 0.0, 0.0)
        with SimRobot("lite6_with_gripper", start=((0.25, 0.05, 0.25), down)) as robot:
            pos, quat = robot.get_tcp_pose()
            np.testing.assert_allclose(pos, [0.25, 0.05, 0.25], atol=5e-4)
            self.assertAlmostEqual(abs(float(np.dot(quat, down))), 1.0, places=6)

    def test_bad_start_is_rejected(self):
        for start in (np.zeros(5), np.full(6, 10.0), ((2.0, 0.0, 0.3), (0.0, 1.0, 0.0, 0.0))):
            with self.subTest(start=start), self.assertRaises(ValueError):
                SimRobot("xarm6_with_gripper", start=start)

    def test_p2_22_model_isolation_hook_ft_sync_and_move_tcp_guards(self):
        from ufactory_mujoco import load_model

        # 1) Passed MjModel is deep-copied and never mutated in place by SimRobot options/gripper setup
        raw = load_model("xarm6_with_gripper")
        orig_ts = float(raw.opt.timestep)
        orig_clim = raw.actuator_ctrllimited.copy()
        orig_fr = raw.actuator_forcerange.copy()
        with SimRobot(raw, timestep=0.005, low_power_rendering=True) as robot:
            self.assertIsNot(robot.model, raw)
            self.assertAlmostEqual(float(raw.opt.timestep), orig_ts)
            np.testing.assert_array_equal(raw.actuator_ctrllimited, orig_clim)
            np.testing.assert_allclose(raw.actuator_forcerange, orig_fr)
            # Non-arm qfrc_applied is preserved across _step()
            cube_dof = robot._n_arm_dof
            robot.data.qfrc_applied[cube_dof] = 0.25
            robot.step()
            self.assertAlmostEqual(float(robot.data.qfrc_applied[cube_dof]), 0.25)

        # 2) step_hook reads current step's updated ft_sensor_reading rather than 1-step stale reading
        with SimRobot("xarm6_with_ft_sensor") as ft_bot:
            mismatches: list[tuple[float, float]] = []
            seen_times: list[float] = []
            with ft_bot.step_hook(
                lambda: seen_times.append(float(ft_bot.ft_sensor_reading.sample_time_s))
            ):
                for _ in range(10):
                    ft_bot.step()
                    post_t = float(ft_bot.ft_sensor_reading.sample_time_s)
                    if seen_times[-1] != post_t:
                        mismatches.append((seen_times[-1], post_t))
            self.assertEqual(mismatches, [])
            self.assertGreater(max(seen_times), 0.0)

        # 3) move_tcp validates steps and does not inflate duration with 4*dt minimum
        with SimRobot("xarm6") as arm_bot:
            p0, q0 = arm_bot.get_tcp_pose()
            for bad_steps in (0, -5, True):
                with self.subTest(steps=bad_steps), self.assertRaises(ValueError):
                    arm_bot.move_tcp(p0, q0, 0.1, steps=bad_steps)
            recorded_durs: list[float] = []
            with patch.object(
                arm_bot,
                "move_joints",
                side_effect=lambda _q, dur, wait=False: recorded_durs.append(dur),
            ):
                arm_bot.move_tcp(p0, q0, duration=0.1, wait=False, steps=50)
            self.assertEqual(len(recorded_durs), 50)
            self.assertAlmostEqual(recorded_durs[0], 0.002, places=9)

    def test_m06_non_prefix_freejoint_and_actuatorless_scene(self):
        import mujoco

        # Build custom MjSpec with a floating prop BEFORE xarm6 (arm qpos starts at 7, dof at 6).
        prop_spec = mujoco.MjSpec()
        prop_spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        prop_body = prop_spec.worldbody.add_body(name="leading_prop", pos=[1.0, 1.0, 0.5])
        prop_body.add_freejoint(name="leading_prop_free")
        prop_body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, 0.02], mass=0.1)
        arm_xml = str(resolve_model_path("xarm6", scene=False))
        arm_spec = mujoco.MjSpec.from_file(arm_xml)
        frame = prop_spec.worldbody.add_frame()
        prop_spec.attach(arm_spec, frame=frame, prefix="")
        model = prop_spec.compile()

        with SimRobot(model, collision_sensitivity=3, joint_dynamics=None) as robot:
            self.assertEqual(robot.n_arm, 6)
            self.assertEqual(robot.n_arm_actuators, 6)
            self.assertGreaterEqual(int(robot._arm_qpos_ids[0]), 7)
            prop_jid = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_JOINT, "leading_prop_free")
            prop_adr = int(robot.model.jnt_qposadr[prop_jid])
            prop_start = robot.data.qpos[prop_adr : prop_adr + 7].copy()

            q_start = robot.get_joint_positions()
            robot.set_joint_positions(q_start)
            q_cmd = np.array([0.1, -0.2, -0.3, 0.0, 0.2, 0.1])
            robot.move_joints(q_cmd, duration=0.4, wait=True)
            # Arm commands must not corrupt the prop's horizontal coordinates (prop falls freely in z).
            np.testing.assert_allclose(robot.data.qpos[prop_adr : prop_adr + 2], prop_start[:2], atol=1e-6)
            pos, quat = robot.get_tcp_pose()
            q_ik, ok = robot.solve_tcp(pos, quat)
            self.assertTrue(ok)
            self.assertEqual(len(robot.fk_positions(np.array([q_ik[robot._arm_qpos_ids]]))), 1)
            qd = robot.solve_tcp_velocity(np.zeros(6))
            self.assertEqual(qd.shape, (6,))
            traj, ok_cart = robot.plan_cartesian_trajectory(pos, quat)
            self.assertTrue(ok_cart)
            # B06: verify Cartesian velocity/acceleration columns align with arm qpos after a leading freejoint.
            pos_y = pos + np.array([0.0, 0.02, 0.0])
            traj_y, ok_y = robot.plan_cartesian_trajectory(pos_y, quat)
            self.assertTrue(ok_y)
            dt = float(robot.model.opt.timestep)
            expected_qd = np.gradient(traj_y.q, dt, axis=0)
            expected_qd[0] = 0.0
            expected_qd[-1] = 0.0
            expected_qdd = np.gradient(expected_qd, dt, axis=0)
            expected_qdd[0] = 0.0
            expected_qdd[-1] = 0.0
            np.testing.assert_allclose(traj_y.qd, expected_qd, atol=1e-12)
            np.testing.assert_allclose(traj_y.qdd, expected_qdd, atol=1e-12)
            self.assertGreater(float(np.max(np.abs(traj_y.qd[:, 0]))), 0.1)
            robot.execute_trajectory(traj, wait=False)
            robot.move_tcp(pos, quat, duration=0.1, wait=False, steps=2)
            self.assertIsNone(robot.last_collision_event)
            self.assertEqual(robot.torque_overload_summary().overload_steps, 0)

        # Actuator-less model with a freejoint initializes cleanly with n_arm == 0.
        bare_spec = mujoco.MjSpec()
        b = bare_spec.worldbody.add_body(name="free_box", pos=[0.0, 0.0, 0.5])
        b.add_freejoint(name="free_box_j")
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.05], mass=1.0)
        with SimRobot(bare_spec.compile(), joint_dynamics=None) as empty_bot:
            self.assertEqual(empty_bot.n_arm, 0)
            self.assertEqual(empty_bot.n_arm_actuators, 0)
            self.assertEqual(empty_bot.get_joint_positions().shape, (0,))

    def test_m09_02_joint_control_rejects_no_arm_model(self):
        from pathlib import Path
        import subprocess
        import sys

        root = Path(__file__).resolve().parent.parent
        res = subprocess.run(
            [
                sys.executable,
                str(root / "examples" / "simulation" / "02_joint_control.py"),
                "--model",
                "gripper_g2",
                "--headless",
            ],
            cwd=root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
        self.assertIn("no arm", res.stderr.lower())

    def test_l06_move_tcp_rejects_invalid_quaternion(self):
        with SimRobot("xarm6") as robot:
            pos, _quat = robot.get_tcp_pose()
            for bad_quat in ([0.0, 0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0, 0.0], [1.0, 0.0, 0.0]):
                with self.subTest(bad_quat=bad_quat), self.assertRaises(ValueError):
                    robot.move_tcp(pos, np.array(bad_quat, dtype=float), duration=0.1, wait=False)


if __name__ == "__main__":
    unittest.main()
