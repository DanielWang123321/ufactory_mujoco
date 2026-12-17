"""FK / geometric Jacobian / velocity-level IK regressions."""

import importlib
import sys
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from ufactory_mujoco import SimRobot, model_dir
from ufactory_mujoco.config import arm_scene_spec
from ufactory_mujoco.kinematics import solve_ik
from ufactory_mujoco.kinematics import (
    fk_pose,
    manipulability,
    pose_jacobian,
    quat_error,
    site_jacobian,
    solve_joint_velocity,
)

_Q0 = np.array([0.2, -0.8, -1.2, 0.5, 0.3, -0.2])
_PERTURB = 1e-5


class KinematicsTests(unittest.TestCase):
    def setUp(self):
        self.robot = SimRobot(viewer=False)
        self.model, self.data = self.robot.model, self.robot.eval_data
        self.site = self.model.site(self.robot._site).name

    def tearDown(self):
        self.robot.close()

    # -- helpers ---------------------------------------------------------
    def _fk(self, q):
        return fk_pose(self.model, self.data, self.site, q)

    def _fd_jacobian(self, q, h=_PERTURB):
        """Central-difference Jacobian via mj_integratePos (quaternion-joint safe)."""
        cols_p, cols_r = [], []
        for i in range(self.model.nv):
            dv = np.zeros(self.model.nv)
            dv[i] = h
            qp, qm = q.copy(), q.copy()
            mujoco.mj_integratePos(self.model, qp, dv, 1.0)
            mujoco.mj_integratePos(self.model, qm, dv, -1.0)
            pos_p, quat_p = self._fk(qp)
            pos_m, quat_m = self._fk(qm)
            cols_p.append((pos_p - pos_m) / (2 * h))
            cols_r.append(quat_error(quat_m, quat_p) / (2 * h))
        return np.column_stack(cols_p), np.column_stack(cols_r)

    # -- FK --------------------------------------------------------------
    def test_fk_pose_matches_forward_kinematics(self):
        pos, quat = self._fk(_Q0)
        quat2 = np.empty(4)
        mujoco.mju_mat2Quat(quat2, self.data.site_xmat[self.robot._site])
        np.testing.assert_allclose(pos, self.data.site_xpos[self.robot._site], atol=1e-12)
        np.testing.assert_allclose(quat, quat2, atol=1e-12)
        # same result as SimRobot.get_tcp_pose when fed the live qpos
        live_pos, live_quat = self.robot.get_tcp_pose()
        pos3, quat3 = self._fk(self.robot.data.qpos.copy())
        np.testing.assert_allclose(pos3, live_pos, atol=1e-12)
        np.testing.assert_allclose(quat3, live_quat, atol=1e-12)

    def test_fk_pose_rejects_wrong_q_shape(self):
        with self.assertRaises(ValueError):
            self._fk(_Q0[:-1])

    # -- Jacobian --------------------------------------------------------
    def test_jacobians_match_finite_difference(self):
        jacp, jacr = site_jacobian(self.model, self.data, self.site, _Q0)
        fd_p, fd_r = self._fd_jacobian(_Q0)
        np.testing.assert_allclose(jacp, fd_p, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(jacr, fd_r, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(
            pose_jacobian(self.model, self.data, self.site, _Q0), np.vstack([jacp, jacr]), atol=0
        )

    # -- orientation error ----------------------------------------------
    def test_quat_error_is_sign_invariant(self):
        _, quat = self._fk(_Q0)
        np.testing.assert_allclose(quat_error(quat, quat), np.zeros(3), atol=1e-12)
        # q and -q are the same orientation -> zero rotation error
        np.testing.assert_allclose(quat_error(quat, -quat), np.zeros(3), atol=1e-12)

    # -- velocity-level IK -----------------------------------------------
    def test_solve_joint_velocity_reproduces_twist(self):
        twist = np.array([0.1, -0.05, 0.08, 0.3, -0.2, 0.1])
        qd = solve_joint_velocity(self.model, self.data, self.site, twist,
                                  _Q0, damping=1e-9)
        J = pose_jacobian(self.model, self.data, self.site, _Q0)
        np.testing.assert_allclose(J @ qd, twist, atol=1e-6)

    def test_solve_joint_velocity_is_minimum_norm(self):
        twist = np.array([0.1, -0.05, 0.08, 0.3, -0.2, 0.1])
        qd = solve_joint_velocity(self.model, self.data, self.site, twist,
                                  _Q0, damping=0.0)
        J = pose_jacobian(self.model, self.data, self.site, _Q0)
        qd_lstsq = np.linalg.lstsq(J, twist, rcond=None)[0]
        np.testing.assert_allclose(qd, qd_lstsq, rtol=1e-8, atol=1e-10)

    def test_solve_joint_velocity_validates_inputs(self):
        with self.assertRaises(ValueError):
            solve_joint_velocity(self.model, self.data, self.site,
                                 np.zeros(5), _Q0)
        with self.assertRaises(ValueError):
            solve_joint_velocity(self.model, self.data, self.site,
                                 np.zeros(6), _Q0, damping=-1.0)

    def test_simrobot_velocity_ik_wrapper(self):
        twist = np.array([0.05, 0.02, -0.03, 0.1, 0.0, -0.1])
        qd = self.robot.solve_tcp_velocity(twist, _Q0, damping=1e-9)
        J = pose_jacobian(self.model, self.data, self.site, _Q0)
        np.testing.assert_allclose(J @ qd, twist, atol=1e-6)

    # -- singularity metrics ---------------------------------------------
    def test_manipulability_matches_analytic_and_detects_singularity(self):
        J = pose_jacobian(self.model, self.data, self.site, _Q0)
        w = manipulability(self.model, self.data, self.site, _Q0)
        np.testing.assert_allclose(
            w, np.sqrt(np.linalg.det(J @ J.T)), rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(
            self.robot.tcp_manipulability(_Q0), w, atol=0)

        q_sing = np.zeros(6)  # fully stretched: axes align -> true singularity
        w_sing = manipulability(self.model, self.data, self.site, q_sing)
        self.assertLess(w_sing, 1e-9 * w)

    def test_simrobot_q_none_tracks_live_state_not_stale_eval_data(self):
        # Populate eval_data at initial keyframe state
        w_init = self.robot.tcp_manipulability()

        # Move physical simulation state without passing q explicitly to eval helpers
        self.robot.move_joints(_Q0, duration=0.8)
        q_live = self.robot.get_joint_positions()

        w_live = self.robot.tcp_manipulability()
        w_explicit = self.robot.tcp_manipulability(q_live)
        np.testing.assert_allclose(w_live, w_explicit, rtol=1e-9, atol=1e-12)
        self.assertGreater(abs(w_live - w_init), 1e-3)
        self.assertGreater(w_live, 5e-3)

        twist = np.array([0.04, -0.02, 0.03, 0.1, -0.05, 0.08])
        qd_live = self.robot.solve_tcp_velocity(twist)
        qd_explicit = self.robot.solve_tcp_velocity(twist, q_live)
        np.testing.assert_allclose(qd_live, qd_explicit, rtol=1e-9, atol=1e-12)

        p_live, quat_live = self.robot.get_tcp_pose()
        q_ik, ok = self.robot.solve_tcp(p_live + np.array([0.01, 0.0, 0.0]), quat_live)
        self.assertTrue(ok)
        self.assertLess(np.max(np.abs(q_ik - q_live)), 0.15)

    def test_xarm5_with_gripper_manipulability_excludes_finger_dofs(self):
        q5 = np.array([0.2, -0.7, -1.0, 0.8, -0.2])
        with SimRobot(model_dir("xarm5") / "scene.xml", viewer=False) as bare:
            w_bare = bare.tcp_manipulability(q5)
        with SimRobot("xarm5_with_gripper", viewer=False) as grip:
            self.assertEqual(grip.n_arm, 5)
            self.assertGreater(grip.model.nv, 5)
            w_grip = grip.tcp_manipulability(q5)
            qd_grip = grip.solve_tcp_velocity(np.array([0.02, 0.0, -0.02, 0.0, 0.0, 0.1]), q5)
        self.assertGreater(w_bare, 1e-3)
        self.assertGreater(w_grip, 1e-3)
        self.assertEqual(qd_grip.shape, (5,))


class FreeJointModelTests(unittest.TestCase):
    """nq != nv (free-joint scene): full-q FK/Jacobian must still work."""

    @classmethod
    def setUpClass(cls):
        cls.model = arm_scene_spec("xarm6", "gripper_g2", "pick_place").compile()
        cls.data = mujoco.MjData(cls.model)

    @classmethod
    def tearDownClass(cls):
        cls.model = None
        cls.data = None

    def test_fk_and_jacobian_with_full_qpos(self):
        self.assertGreater(self.model.nq, self.model.nv)
        q = self.model.qpos0.copy()
        pos, quat = fk_pose(self.model, self.data, "attachment_site", q)
        self.assertEqual(pos.shape, (3,))
        self.assertEqual(quat.shape, (4,))
        J = pose_jacobian(self.model, self.data, "attachment_site", q)
        self.assertEqual(J.shape, (6, self.model.nv))
        with self.assertRaises(ValueError):
            fk_pose(self.model, self.data, "attachment_site", q[:-1])

    def test_manipulability_and_arm_q_on_free_joint_scene(self):
        with SimRobot(arm_scene_spec("xarm6", "gripper_g2", "pick_place"), viewer=False) as robot:
            self.assertEqual(robot.n_arm, 6)
            self.assertGreater(robot.model.nq, 6)
            w = robot.tcp_manipulability(_Q0)
            self.assertGreater(w, 5e-3)
            qd = robot.solve_tcp_velocity(np.array([0.03, 0.01, -0.02, 0.0, 0.1, 0.0]), _Q0)
            self.assertEqual(qd.shape, (6,))
            q_sol, ok = robot.solve_tcp(np.array([0.3, 0.0, 0.25]), None, q_init=_Q0)
            self.assertTrue(ok)
            self.assertEqual(q_sol.shape, (robot.model.nq,))

    def test_solve_ik_kinematics_fast_path_matches_mj_forward(self):
        rng = np.random.default_rng(42)
        q_seed = self.model.qpos0.copy()
        q_seed[:6] = np.array([0.0, -0.45, -0.75, 0.0, 1.20, 0.0])
        pos0, quat0 = fk_pose(self.model, self.data, "attachment_site", q_seed)
        for _ in range(10):
            target_pos = pos0 + rng.uniform(-0.04, 0.04, size=3)
            q_sol, ok = solve_ik(
                self.model,
                self.data,
                "attachment_site",
                target_pos,
                quat0,
                q_init=q_seed,
                pos_tol=1e-4,
                rot_tol=1e-3,
                max_iter=30,
            )
            self.assertTrue(ok)
            # Re-evaluate with full mj_forward to confirm exact pose agreement
            ref_data = mujoco.MjData(self.model)
            ref_data.qpos[:] = q_sol
            mujoco.mj_forward(self.model, ref_data)
            site_id = self.model.site("attachment_site").id
            np.testing.assert_allclose(
                self.data.site_xpos[site_id], ref_data.site_xpos[site_id], atol=1e-12
            )
            np.testing.assert_allclose(
                self.data.site_xmat[site_id], ref_data.site_xmat[site_id], atol=1e-12
            )
            np.testing.assert_allclose(
                ref_data.site_xpos[site_id], target_pos, atol=1e-4
            )

    def test_kinematics_demo_headless_passes(self):
        kinematics_demo = importlib.import_module("examples.simulation.07_kinematics")
        with patch.object(sys, "argv", ["07_kinematics.py", "--headless"]):
            with self.assertRaises(SystemExit) as ctx:
                kinematics_demo.main()
        self.assertEqual(ctx.exception.code, 0, "kinematics demo reported FAIL")


class UnderactuatedIkTests(unittest.TestCase):
    """A calibrated xArm5 cannot point exactly down; IK keeps the position exact and accepts the tilt."""

    def test_tilted_xarm5_converges_with_position_priority(self):
        model = mujoco.MjModel.from_xml_path(str(model_dir("xarm5") / "xarm5.xml"))
        data = mujoco.MjData(model)
        target, down = np.array([0.3, 0.0, 0.25]), np.array([0.0, 1.0, 0.0, 0.0])
        q_nominal, ok = solve_ik(model, data, "attachment_site", target, down, q_init=model.qpos0.copy())
        self.assertTrue(ok)
        # Tilt joint 1 by 2.6 mrad about x, the size of a per-unit compensation (genesis b501765).
        link1 = model.body("link1").id
        tilt, tilted = np.empty(4), np.empty(4)
        mujoco.mju_axisAngle2Quat(tilt, np.array([1.0, 0.0, 0.0]), 0.0026)
        mujoco.mju_mulQuat(tilted, tilt, model.body_quat[link1].copy())
        model.body_quat[link1] = tilted
        _, strict_ok = solve_ik(model, data, "attachment_site", target, down, q_init=model.qpos0.copy(),
                                underactuated_rot_tol=0.0)
        self.assertFalse(strict_ok)
        q, ok = solve_ik(model, data, "attachment_site", target, down, q_init=model.qpos0.copy())
        self.assertTrue(ok)
        pos, quat = fk_pose(model, data, "attachment_site", q)
        self.assertLess(float(np.max(np.abs(pos - target))), 1e-6)
        residual = float(np.linalg.norm(quat_error(quat, down)))
        self.assertGreater(residual, 1e-3)
        self.assertLess(residual, 5e-3)
        self.assertLess(float(np.max(np.abs(q - q_nominal))), 0.05)


class NullspaceAndLimitRegressionTests(unittest.TestCase):
    def test_nullspace_ref_handles_free_body_and_ignores_gripper(self):
        from ufactory_mujoco.config import load_task_config

        spec = load_task_config(preset=("pick_place", "xarm7")).scene_spec()
        model = spec.compile()
        data = mujoco.MjData(model)
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "ready")
        mujoco.mj_resetDataKeyframe(model, data, key_id)
        mujoco.mj_forward(model, data)
        q_base = data.qpos.copy()
        self.assertNotEqual(model.nq, model.nv)

        target_pos, target_quat = fk_pose(model, data, "attachment_site", q_base)
        q_init = q_base.copy()
        q_init[2] += 0.25
        nullspace_ref = q_base.copy()
        nullspace_ref[2] += 0.25
        nullspace_ref[7:] = q_base[7:] + 0.15  # perturb gripper + free cube entries in ref

        q_sol, ok = solve_ik(
            model, data, "attachment_site", target_pos, target_quat,
            q_init=q_init, nullspace_ref=nullspace_ref,
        )
        self.assertTrue(ok)
        np.testing.assert_allclose(q_sol[7:], q_init[7:], atol=1e-12)
        pos_sol, _ = fk_pose(model, data, "attachment_site", q_sol)
        np.testing.assert_allclose(pos_sol, target_pos, atol=1e-4)

    def test_unlimited_hinge_joint_not_clamped_to_zero(self):
        xml = """<mujoco>
          <worldbody>
            <body pos="0 0 0.5">
              <joint name="j1" type="hinge" axis="0 1 0" limited="false"/>
              <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02"/>
              <body pos="0.3 0 0">
                <joint name="j2" type="hinge" axis="0 1 0" limited="false"/>
                <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02"/>
                <site name="ee" pos="0.3 0 0"/>
              </body>
            </body>
          </worldbody>
        </mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        target_q = np.array([0.55, -0.75])
        target_pos, _ = fk_pose(model, data, "ee", target_q)
        q_sol, ok = solve_ik(model, data, "ee", target_pos, None, q_init=np.array([0.1, -0.1]))
        self.assertTrue(ok)
        self.assertGreater(float(np.max(np.abs(q_sol))), 0.2)
        pos_sol, _ = fk_pose(model, data, "ee", q_sol)
        np.testing.assert_allclose(pos_sol, target_pos, atol=1e-4)

    def test_p2_16_list_inputs_linf_pos_ik_and_zero_damping_5dof(self):
        # Python list inputs work for solve_ik and solve_ik_trajectory
        model5 = mujoco.MjModel.from_xml_path(str(model_dir("xarm5") / "xarm5.xml"))
        data5 = mujoco.MjData(model5)
        q_seed = [0.1, -0.5, -0.8, 0.4, 0.2]
        pos0, _ = fk_pose(model5, data5, "attachment_site", q_seed)
        q_sol, ok = solve_ik(
            model5, data5, "attachment_site", (pos0 + np.array([0.005, 0.0, 0.0])).tolist(),
            None, q_init=q_seed, pos_tol=1e-4,
        )
        self.assertTrue(ok)
        pos_reached, _ = fk_pose(model5, data5, "attachment_site", q_sol)
        self.assertLess(float(np.max(np.abs(pos_reached - (pos0 + [0.005, 0.0, 0.0])))), 1e-4)

        from ufactory_mujoco.kinematics import solve_ik_trajectory
        q_traj, ok_t = solve_ik_trajectory(
            model5, data5, "attachment_site", [pos0.tolist(), (pos0 + [0.0, 0.01, 0.0]).tolist()],
            None, q_seed,
        )
        self.assertTrue(ok_t)
        self.assertEqual(q_traj.shape, (2, 5))

        # solve_joint_velocity with damping=0.0 works on underactuated 5-DOF & singular configs via lstsq
        qd0 = solve_joint_velocity(model5, data5, "attachment_site", [0.05, 0.0, 0.0, 0.0, 0.0, 0.0],
                                   [0.0] * 5, damping=0.0)
        self.assertTrue(np.all(np.isfinite(qd0)))
        self.assertEqual(qd0.shape, (5,))

        # Pos-only L-inf stop matches pos_tol even when L2 > pos_tol and Linf < pos_tol
        with patch("ufactory_mujoco.kinematics.mujoco.mj_jacSite",
                   side_effect=AssertionError("Linf converged pos-only IK must exit before Jacobian")):
            q_exact_seed, ok_exact = solve_ik(
                model5, data5, "attachment_site", (pos0 + np.array([7e-5, 7e-5, 7e-5])).tolist(),
                None, q_init=q_seed, pos_tol=1e-4,
            )
            self.assertTrue(ok_exact)
            np.testing.assert_allclose(q_exact_seed, q_seed)


if __name__ == "__main__":
    unittest.main()
