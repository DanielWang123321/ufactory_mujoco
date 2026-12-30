"""Pick-and-place, box-packing, and trajectory check/detour tests."""

import importlib
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import pytest

from ufactory_mujoco import model_dir
from ufactory_mujoco.config import ConfigError, load_task_config, resolve_arm_scene
from ufactory_mujoco.kinematics import fk_pose
from ufactory_mujoco.planning import CollisionChecker, _edge_free
from ufactory_mujoco.sim_robot import SimRobot
from ufactory_mujoco.tasks._common import TASK_START
from ufactory_mujoco.trajectory_check import (
    _CHECK_RES,
    DETOUR_MAX_ACC,
    DETOUR_MAX_VEL,
    GRIP_DOWN_QUAT,
    PHASES,
    SegmentPlan,
    box_task_heights,
    check_box_pack_trajectory,
    check_pick_place_trajectory,
    make_box_pack_checker,
    make_checker,
    plan_detour_trajectory,
    plan_line_segment,
    plan_segment,
    tcp_line_path,
    tcp_task_heights,
)

# ==========================================================================
# Pick and place
# ==========================================================================

pick_place = importlib.import_module("ufactory_mujoco.tasks.pick_place")


class TaskStartPoseTest(unittest.TestCase):
    def test_tasks_start_every_arm_at_the_same_tcp_pose(self):
        """Pick-place and box-pack start each arm at rest, TCP at [300, 0, 300] mm pointing down."""
        for task in ("pick_place", "box_pack"):
            for arm in ARMS:
                with self.subTest(task=task, arm=arm):
                    config = load_task_config(preset=(task, arm))
                    with SimRobot(config.scene_spec(), viewer=False, start=TASK_START) as robot:
                        pos, quat = robot.get_tcp_pose()
                        np.testing.assert_allclose(pos, TASK_START[0], atol=5e-4)
                        self.assertAlmostEqual(abs(float(np.dot(quat, GRIP_DOWN_QUAT))), 1.0, places=6)
                        np.testing.assert_allclose(robot.data.ctrl[:robot.n_arm],
                                                   robot.get_joint_positions(), atol=1e-12)
                        props = {0}  # world: floor and stands
                        for name in ("cube", "cube_0", "cube_1", "cube_2", "pack_box"):
                            body = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, name)
                            if body >= 0:
                                props.add(body)
                        bodies = robot.model.geom_bodyid
                        arm_contacts = [i for i in range(robot.data.ncon)
                                        if {int(bodies[robot.data.contact[i].geom1]),
                                            int(bodies[robot.data.contact[i].geom2])} - props]
                        self.assertEqual(arm_contacts, [], "the arm must start contact-free")

ROOT = Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def _pick_place_scene() -> Path:
    return resolve_arm_scene("xarm6", "gripper_g2", "pick_place")


class PickPlaceSceneTest(unittest.TestCase):
    def test_scene_props(self):
        """scene_pick_place.xml: 30 mm / 17 g cube free body + visual-only target marker."""
        m = mujoco.MjModel.from_xml_path(str(_pick_place_scene()))
        cube_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.assertGreaterEqual(cube_id, 0)
        geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        self.assertAlmostEqual(m.body_mass[cube_id], 0.017, places=6)
        np.testing.assert_allclose(m.geom_size[geom_id], [0.015, 0.015, 0.015], atol=1e-12)
        # cube is a free body
        jnt_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube")
        self.assertEqual(int(m.jnt_type[jnt_id]), int(mujoco.mjtJoint.mjJNT_FREE))
        # target marker: visual only, at (0.30, 0.30, 0.015)
        marker_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "target_marker")
        self.assertGreaterEqual(marker_id, 0)
        self.assertEqual(m.geom_contype[marker_id], 0)
        self.assertEqual(m.geom_conaffinity[marker_id], 0)
        np.testing.assert_allclose(m.geom_pos[marker_id], [0.30, 0.30, 0.015], atol=1e-12)

    def test_simrobot_init_keeps_cube_at_authored_pose(self):
        """Keyframe state init must keep the free-joint cube at its authored qpos0 pose."""
        from ufactory_mujoco import SimRobot

        with SimRobot(_pick_place_scene(), viewer=False, start=TASK_START) as robot:
            cube_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
            np.testing.assert_allclose(robot.data.body(cube_id).xpos,
                                       [0.30, 0.0, 0.015], atol=1e-9)

    def test_resolve_scene(self):
        config = load_task_config(preset=("pick_place", "xarm6"))
        self.assertEqual(config.scene_path, _pick_place_scene())
        with self.assertRaises(ConfigError):
            load_task_config(preset=("pick_place", "xarm6"), overrides={"executor": "servo"})

class IkJointLimitTest(unittest.TestCase):
    def test_solve_ik_respects_joint_limits(self):
        """DLS IK must clamp hinge/slide joints to their ranges (numpy-scalar enum
        comparison silently skipped the clamp before, allowing multi-turn escapes)."""
        from ufactory_mujoco.kinematics import solve_ik

        m = mujoco.MjModel.from_xml_path(str(_pick_place_scene()))
        d = mujoco.MjData(m)
        q, ok = solve_ik(m, d, "attachment_site", np.array([0.30, 0.0, 0.45]),
                         GRIP_DOWN_QUAT, q_init=np.zeros(m.nq))
        self.assertTrue(ok)
        for j in range(m.njnt):
            if int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                adr = m.jnt_qposadr[j]
                lo, hi = m.jnt_range[j]
                # multi-turn equivalents (e.g. -396 deg for -36 deg) must be folded into range
                self.assertGreaterEqual(q[adr], lo - 1e-9, f"joint {m.joint(j).name} below range")
                self.assertLessEqual(q[adr], hi + 1e-9, f"joint {m.joint(j).name} above range")

class PickPlaceEndToEndTest(unittest.TestCase):
    def test_open_gripper_refuses_lift(self):
        """Fingers start open and clear of the cube, so the lift gate must refuse."""
        from ufactory_mujoco import SimRobot
        from ufactory_mujoco.grippers import GraspError

        with SimRobot(_pick_place_scene(), viewer=False, start=TASK_START) as robot:
            cube_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
            z_before = float(robot.data.body(cube_id).xpos[2])
            with self.assertRaises(GraspError):
                robot.require_bilateral_contact("cube")
            self.assertAlmostEqual(float(robot.data.body(cube_id).xpos[2]), z_before)

class TaskGripperMatrixTests(unittest.TestCase):
    """Robotiq, Bio Gripper G2 and vacuum task scenes and presets (ufactory_genesis 0.3.11)."""

    def test_mode_matrix_follows_hardware_support(self):
        from ufactory_mujoco.config import task_gripper_mode_error

        # Controller modes are open on every arm that carries the gripper.
        combos = (("pick_place", "bio_gripper_g2"), ("pick_place", "robotiq_2f_85"),
                  ("pick_place", "robotiq_2f_140"), ("pick_place", "vacuum_gripper"),
                  ("box_pack", "gripper_g2"), ("box_pack", "robotiq_2f_85"), ("box_pack", "robotiq_2f_140"))
        for arm in ("xarm5", "xarm6", "xarm7", "uf850"):
            for task, gripper in combos:
                for mode in ("dry-run", "sdk-sim", "real"):
                    with self.subTest(arm=arm, task=task, gripper=gripper, mode=mode):
                        self.assertIsNone(task_gripper_mode_error(task, arm, gripper, mode))
        self.assertIsNone(task_gripper_mode_error("pick_place", "uf850", "robotiq_2f_140", "sim"))
        self.assertIsNone(task_gripper_mode_error("box_pack", "xarm7", "robotiq_2f_140", "sim"))
        # Physical and feature limits stay: no grasp physics, and no box-pack for Bio G2 or suction.
        self.assertIn("no grasp physics", task_gripper_mode_error("pick_place", "xarm6", "vacuum_gripper", "sim"))
        self.assertIn("no grasp physics", task_gripper_mode_error("pick_place", "xarm7", "bio_gripper_g2", "sim"))
        self.assertIn("no task scene", task_gripper_mode_error("box_pack", "xarm6", "vacuum_gripper", "dry-run"))
        self.assertIn("no task scene", task_gripper_mode_error("box_pack", "xarm7", "bio_gripper_g2", "real"))

    @pytest.mark.slow
    def test_gripper_overrides_keep_the_grasp_tcp_and_default_hashes(self):
        base = load_task_config(preset=("pick_place", "xarm6"))
        self.assertEqual(load_task_config(preset=("pick_place", "xarm6"),
                                          overrides={"gripper": "gripper_g2"}).sha256, base.sha256)
        tcp_len = {"gripper_g2": 0.1735, "robotiq_2f_85": 0.173253, "robotiq_2f_140": 0.245466,
                   "vacuum_gripper": 0.126, "bio_gripper_g2": 0.05752}
        for arm in ("xarm5", "xarm6", "xarm7", "uf850"):
            for gripper, length in tcp_len.items():
                with self.subTest(arm=arm, gripper=gripper):
                    cfg = load_task_config(preset=("pick_place", arm), overrides={"gripper": gripper})
                    grasp_tcp_z = cfg.pick_place.flange_grasp_z_m - length
                    expected = {"vacuum_gripper": 0.05, "bio_gripper_g2": 0.10}.get(gripper, 0.0136)
                    self.assertAlmostEqual(grasp_tcp_z, expected, delta=3e-4)
                    scene = resolve_arm_scene(arm, gripper, "pick_place")
                    self.assertTrue(scene.is_file())
        bio = load_task_config(preset=("pick_place", "xarm6"), overrides={"gripper": "bio_gripper_g2"})
        self.assertEqual(bio.pick_place.cube_xy, (0.38, -0.12))
        self.assertEqual(bio.sources[-1], "preset:pick_place/xarm6/bio_gripper_g2")

    @pytest.mark.slow
    def test_dry_run_plans_every_new_gripper(self):
        for gripper in ("robotiq_2f_85", "robotiq_2f_140", "bio_gripper_g2", "vacuum_gripper"):
            with self.subTest(gripper=gripper):
                config = load_task_config(preset=("pick_place", "xarm6"), overrides={"gripper": gripper})
                with SimRobot(config.scene_spec(), viewer=False, start=TASK_START) as robot:
                    report = check_pick_place_trajectory(robot, config)
                    self.assertEqual(robot.n_arm, 6)
                self.assertTrue(report.ok, report.phases)

    def test_robotiq_pick_place_headless(self):
        config = load_task_config(preset=("pick_place", "xarm6"), overrides={"gripper": "robotiq_2f_85"})
        with SimRobot(config.scene_spec(), viewer=False, start=TASK_START) as robot:
            results = pick_place.run_pick_place(robot, config, cycles=1)
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]["cube_lifted"])
        self.assertLess(results[0]["place_error_mm"], 15.0)
        self.assertLess(results[0]["home_drift_mm"], 10.0)

    def test_trajectory_check_reports_accurate_gripper_failure_reasons(self):
        from ufactory_mujoco.compose import compose_spec, task_scene_spec

        # Bare arm has no gripper -> "unsupported_gripper" (not "ik")
        pp_cfg = load_task_config(preset=("pick_place", "xarm6"))
        with SimRobot(compose_spec(arm="xarm6", scene=True), viewer=False) as bare:
            report_pp = check_pick_place_trajectory(bare, pp_cfg)
        close_phase = next(p for p in report_pp.phases if p.name == "闭合")
        self.assertEqual((close_phase.status, close_phase.reason), ("fail", "unsupported_gripper"))

        bp_cfg = load_task_config(preset=("box_pack", "xarm6"))
        vac_bp_spec = task_scene_spec("xarm6", "box_pack", bp_cfg.box_pack, gripper="vacuum_gripper")
        with SimRobot(vac_bp_spec, viewer=False) as vac:
            report_bp = check_box_pack_trajectory(vac, bp_cfg, cycles=1)
        grasp_phase = next(p for p in report_bp.phases if p.name == "抓取#1")
        self.assertEqual((grasp_phase.status, grasp_phase.reason), ("fail", "unsupported_gripper"))

        # Gap outside [closed_gap_m, open_gap_m] -> "grasp_gap" (not "joint_limit")
        bad_gap_pp = load_task_config(preset=("pick_place", "xarm6"), overrides={"pick_place": {"grasp_gap_m": 0.20}})
        with SimRobot(bad_gap_pp.scene_spec(), viewer=False, start=TASK_START) as robot:
            bad_pp_report = check_pick_place_trajectory(robot, bad_gap_pp)
        bad_close = next(p for p in bad_pp_report.phases if p.name == "闭合")
        self.assertEqual((bad_close.status, bad_close.reason), ("fail", "grasp_gap"))

        bad_gap_bp = load_task_config(preset=("box_pack", "xarm6"), overrides={"box_pack": {"grasp_gap_m": 0.20}})
        with SimRobot(bad_gap_bp.scene_spec(), viewer=False, start=TASK_START) as robot:
            bad_bp_report = check_box_pack_trajectory(robot, bad_gap_bp, cycles=1)
        bad_grasp = next(p for p in bad_bp_report.phases if p.name == "抓取#1")
        self.assertEqual((bad_grasp.status, bad_grasp.reason), ("fail", "grasp_gap"))

    def test_python_api_enforces_task_gripper_modes(self):
        from dataclasses import replace

        for gripper in ("bio_gripper_g2", "vacuum_gripper"):
            cfg = load_task_config(preset=("pick_place", "xarm6"), overrides={"gripper": gripper})
            with SimRobot(cfg.scene_spec(), viewer=False, start=TASK_START) as robot:
                with self.assertRaisesRegex(ConfigError, "no grasp physics"):
                    pick_place.run_pick_place(robot, cfg, dry_run=False)
                dry_report = pick_place.run_pick_place(robot, cfg, dry_run=True)
                self.assertTrue(dry_report.ok)

        bp_cfg = load_task_config(preset=("box_pack", "xarm6"))
        bad_bp_cfg = replace(bp_cfg, gripper="vacuum_gripper")
        with SimRobot(bp_cfg.scene_spec(), viewer=False, start=TASK_START) as robot:
            for dry in (False, True):
                with self.assertRaisesRegex(ConfigError, "no task scene"):
                    box_pack.run_box_pack(robot, bad_bp_cfg, dry_run=dry)


class MultiArmPickPlaceTests(unittest.TestCase):
    ARMS = ("xarm5", "xarm6", "xarm7", "uf850", "lite6")

    def _config(self, robot, executor):
        return load_task_config(preset=("pick_place", robot), overrides={"executor": executor})

    def test_presets_resolve_and_lite6_gap_fits(self):
        for robot in self.ARMS:
            with self.subTest(robot=robot):
                config = self._config(robot, "servo_cartesian")
                self.assertEqual(config.scene, "pick_place")
                self.assertTrue(config.scene_path.is_file())
                self.assertEqual(config.scene_path.name, "scene_pick_place.xml")
        lite6 = self._config("lite6", "servo_cartesian")
        task = lite6.pick_place
        self.assertGreaterEqual(task.grasp_gap_m, 0.020)
        self.assertLessEqual(task.grasp_gap_m, 0.038)
        self.assertLess(task.grasp_gap_m, 2 * task.cube_half_m)
        self.assertLess(2 * task.cube_half_m, 0.038)

    def test_arms_share_one_layout(self):
        """All five arms pick the cube off the floor below the task start and lift it equally high."""
        layouts, lifts = set(), []
        for robot_name in self.ARMS:
            config = self._config(robot_name, "servo_cartesian")
            task = config.pick_place
            with self.subTest(robot=robot_name), \
                    SimRobot(config.scene_spec(), viewer=False, start=TASK_START) as robot:
                for stand in ("pick_stand", "place_stand"):
                    self.assertEqual(
                        mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, stand), -1)
                np.testing.assert_allclose(robot.data.body("cube").xpos,
                                           [*task.cube_xy, task.cube_half_m], atol=1e-9)
                np.testing.assert_allclose(TASK_START[0][:2], task.cube_xy, atol=1e-12)
                heights, _ = tcp_task_heights(robot, task)
                lifts.append(heights["lift_z"])
                layouts.add((tuple(task.cube_xy), tuple(task.target_xy)))
        self.assertEqual(len(layouts), 1, f"arms use different cube/target spots: {layouts}")
        self.assertLess(max(lifts) - min(lifts), 1e-3, f"TCP lift heights differ: {lifts}")

    def test_grasp_and_place_ik(self):
        from ufactory_mujoco import SimRobot

        for robot_name in self.ARMS:
            config = self._config(robot_name, "servo_j")
            task = config.pick_place
            with self.subTest(robot=robot_name):
                with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
                    heights, q_home = tcp_task_heights(robot, task)
                    for xy, z in (
                        (task.cube_xy, heights["grasp_z"]),
                        (task.target_xy, heights["lift_z"]),
                    ):
                        q, ok = robot.solve_tcp(
                            [xy[0], xy[1], z], GRIP_DOWN_QUAT, q_init=q_home)
                        self.assertTrue(ok, f"IK failed at {xy} z={z}")
                        self.assertEqual(len(q), robot.model.nq)

    @pytest.mark.slow
    def test_headless_both_executors(self):
        """Each arm descends from the task start to the grasp in one straight motion, lifts
        within 1 s of the jaw starting to close, and places the cube."""
        from unittest import mock

        from ufactory_mujoco.tasks._common import close_until_contact

        for robot_name in self.ARMS:
            executors = ("servo_cartesian", "servo_j") if robot_name in ("xarm6", "lite6") else ("servo_cartesian",)
            for executor in executors:
                with self.subTest(robot=robot_name, executor=executor):
                    config = self._config(robot_name, executor)
                    times, tcp, marks = [], [], {}

                    def timed_close(robot, obj, gap, _marks=marks):
                        _marks["close"] = robot.data.time
                        gap = close_until_contact(robot, obj, gap)
                        _marks["lift"] = robot.data.time
                        return gap

                    with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
                        h, _ = tcp_task_heights(robot, config.pick_place)

                        def record(_times=times, _tcp=tcp, _robot=robot):
                            _times.append(_robot.data.time)
                            _tcp.append(_robot.get_tcp_pose()[0])

                        with robot.step_callback(record), \
                                mock.patch.object(pick_place, "close_until_contact", timed_close):
                            results = pick_place.run_pick_place(robot, config, cycles=1)
                    self.assertEqual(len(results), 1)
                    report = results[0]
                    self.assertEqual(report["robot"], robot_name)
                    self.assertEqual(report["executor"], executor)
                    self.assertTrue(report["cube_lifted"])
                    self.assertTrue(np.isfinite(report["place_error_mm"]))
                    max_place_err_mm = 15.0 if (robot_name == "xarm6" and executor == "servo_cartesian") else 50.0
                    self.assertLess(report["place_error_mm"], max_place_err_mm)
                    self.assertLess(report["home_drift_mm"], 10.0)

                    # From 10 mm below the start to 10 mm above the grasp, the TCP keeps moving
                    # down over the cube. Two motions would slow to a stop where they meet.
                    t, p = np.array(times), np.array(tcp)
                    grid = np.arange(t[0], marks["close"], 0.05)
                    z = np.interp(grid, t, p[:, 2])
                    way_down = (z <= z[0] - 0.01) & (z >= h["grasp_z"] + 0.01)
                    speed = (z[:-2] - z[2:]) / 0.1
                    self.assertGreater(float(speed[way_down[1:-1]].min()), 0.02,
                                       "the arm stopped on its way down to the cube")
                    xy = np.c_[np.interp(grid, t, p[:, 0]), np.interp(grid, t, p[:, 1])]
                    off = np.linalg.norm(xy[way_down] - config.pick_place.cube_xy, axis=1)
                    self.assertLess(float(off.max()), 3e-3, "the descent left the line above the cube")
                    self.assertLess(marks["lift"] - marks["close"], 1.0,
                                    "the lift started more than 1 s after the jaw began to close")

def _cube_in_tcp(robot) -> np.ndarray:
    pos, quat = robot.get_tcp_pose()
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, quat)
    return rot.reshape(3, 3).T @ (robot.data.body("cube").xpos - pos)

class GraspHoldTests(unittest.TestCase):
    """The jaw stalls at the cube surface and the held cube does not creep."""

    @staticmethod
    def _grasp_and_hold(robot_name: str, hold_s: float = 2.0) -> tuple[float, float, float]:
        """Grasp and lift the preset cube, then hold still.

        Returns the deepest finger-cube penetration (m), the measured jaw gap (m) and how
        far the cube moved relative to the TCP during the hold (m).
        """
        from ufactory_mujoco.grippers import identify_gripper
        from ufactory_mujoco.tasks import _common
        from ufactory_mujoco.tasks._common import close_until_contact

        config = load_task_config(preset=("pick_place", robot_name))
        task = config.pick_place
        with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
            mover = _common.Mover(robot, config.executor, task.cart_v_m_s, task.cart_a_m_s2,
                                  np.deg2rad(90.0), 3.5)
            h, q_seed = tcp_task_heights(robot, task)
            x, y = task.cube_xy
            robot.open_gripper(wait=True)
            robot.move_joints(q_seed[:robot.n_arm], duration=3.0)
            for start, end in (("lift_z", "pre_grasp_z"), ("pre_grasp_z", "grasp_z")):
                mover.move(np.array([x, y, h[end]]), mover.duration(h[start] - h[end]),
                           robot.data.qpos.copy())
            close_until_contact(robot, "cube", task.grasp_gap_m)

            m, d = robot.model, robot.data
            spec = identify_gripper(m)
            cube = m.body("cube").id
            fingers = {m.body(spec.left_body).id, m.body(spec.right_body).id}
            depth = 0.0
            for i in range(d.ncon):
                contact = d.contact[i]
                pair = {int(m.geom_bodyid[contact.geom1]), int(m.geom_bodyid[contact.geom2])}
                if cube in pair and pair & fingers:
                    depth = max(depth, -float(contact.dist))
            gap = robot.get_gripper_gap(measured=True)

            mover.move(np.array([x, y, h["lift_z"]]), mover.duration(h["lift_z"] - h["grasp_z"]),
                       robot.data.qpos.copy())
            before = _cube_in_tcp(robot)
            robot.settle(hold_s)
            drift = float(np.linalg.norm(_cube_in_tcp(robot) - before))
        return depth, gap, drift

    def test_task_scenes_enable_noslip(self):
        for task_name in ("pick_place", "box_pack"):
            for robot_name in ("xarm6", "lite6"):
                with self.subTest(task=task_name, robot=robot_name):
                    config = load_task_config(preset=(task_name, robot_name))
                    model = mujoco.MjModel.from_xml_path(str(config.scene_path))
                    self.assertGreater(model.opt.noslip_iterations, 0)

    def test_g2_pads_stop_at_cube_surface_and_hold_still(self):
        depth, gap, drift = self._grasp_and_hold("xarm6")
        self.assertLess(depth, 1e-3, "pads sank more than 1 mm into the 30 mm cube")
        self.assertGreater(gap, 0.028, "the jaw closed far past the 30 mm cube")
        self.assertLess(drift, 5e-4, "the held cube moved more than 0.5 mm relative to the TCP")

    def test_lite6_held_cube_does_not_creep(self):
        _, _, drift = self._grasp_and_hold("lite6")
        self.assertLess(drift, 5e-4, "the held cube moved more than 0.5 mm relative to the TCP")

# ==========================================================================
# Box packing
# ==========================================================================

box_pack = importlib.import_module("ufactory_mujoco.tasks.box_pack")

ARMS = ("xarm5", "xarm6", "xarm7", "uf850", "lite6")

def _config(robot, executor=None, overrides=None):
    merged = dict(overrides or {})
    if executor:
        merged["executor"] = executor
    return load_task_config(preset=("box_pack", robot), overrides=merged or None)

class BoxPackConfigTest(unittest.TestCase):
    def test_default_section(self):
        config = load_task_config()
        task = config.box_pack
        self.assertEqual(len(task.feed_xy), 3)
        self.assertEqual(len(task.drop_xy), 3)
        self.assertEqual(task.speed_scale, 1.0)
        self.assertEqual(task.release_above_rim_m, 0.05)

    def test_presets_resolve(self):
        for robot in ARMS:
            with self.subTest(robot=robot):
                config = _config(robot)
                self.assertEqual(config.scene, "box_pack")
                self.assertTrue(config.scene_path.is_file())
                self.assertEqual(config.scene_path.name, "scene_box_pack.xml")
                self.assertEqual(len(config.box_pack.feed_xy), 3)

    def test_invalid_values(self):
        cases = (
            "box_pack:\n  speed_scale: 0\n",
            "box_pack:\n  feed_xy: []\n",
            "box_pack:\n  feed_xy: [[0.3, 0.0, 0.1]]\n",
            "box_pack:\n  drop_xy: [[0.3, 0.3]]\n",
            "box_pack:\n  bogus: 1\n",
        )
        for text in cases:
            with self.subTest(text=text), tempfile.TemporaryDirectory() as tmp:
                cfg_file = Path(tmp) / "override.yaml"
                cfg_file.write_text(text, encoding="utf-8")
                with self.assertRaises(ConfigError):
                    load_task_config(cfg_file)

class BoxPackSceneTest(unittest.TestCase):
    def test_scene_props_mirror_yaml(self):
        for robot in ARMS:
            with self.subTest(robot=robot):
                config = _config(robot)
                task = config.box_pack
                m = mujoco.MjModel.from_xml_path(str(config.scene_path))
                box_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pack_box")
                self.assertGreaterEqual(box_id, 0)
                np.testing.assert_allclose(m.body_pos[box_id][:2], task.box_center_xy,
                                           atol=1e-12)
                for i, xy in enumerate(task.feed_xy):
                    body = f"cube_{i}"
                    body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
                    self.assertGreaterEqual(body_id, 0)
                    geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM,
                                                f"{body}_geom")
                    np.testing.assert_allclose(m.geom_size[geom_id],
                                               [task.cube_half_m] * 3, atol=1e-12)
                    self.assertAlmostEqual(float(m.body_mass[body_id]),
                                           task.cube_mass_kg, places=9)
                    jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, body)
                    self.assertEqual(int(m.jnt_type[jnt]), int(mujoco.mjtJoint.mjJNT_FREE))
                    adr = int(m.jnt_qposadr[jnt])
                    np.testing.assert_allclose(m.qpos0[adr:adr + 2], xy, atol=1e-12)
                # box geoms mirror the YAML dimensions
                hx, hy = task.box_inner_half_xy
                w, f, rim = task.box_wall_m, task.box_floor_m, task.box_rim_z_m
                floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "box_floor")
                np.testing.assert_allclose(m.geom_size[floor], [hx + w, hy + w, f / 2],
                                           atol=1e-12)
                np.testing.assert_allclose(m.geom_pos[floor], [0, 0, f / 2], atol=1e-12)
                wall = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "box_wall_px")
                np.testing.assert_allclose(
                    m.geom_size[wall], [w / 2, hy + w, (rim - f) / 2], atol=1e-12)
                np.testing.assert_allclose(
                    m.geom_pos[wall], [hx + w / 2, 0, (rim + f) / 2], atol=1e-12)

    def test_lite6_feed_stands(self):
        config = _config("lite6")
        m = mujoco.MjModel.from_xml_path(str(config.scene_path))
        for i, xy in enumerate(config.box_pack.feed_xy):
            geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"feed_stand_{i}")
            self.assertGreaterEqual(geom, 0)
            np.testing.assert_allclose(m.geom_pos[geom][:2], xy, atol=1e-12)

    def test_custom_layout_builds_the_scene_in_its_own_file(self):
        """A config's own box and feed layout places the scene props; the preset scene file is untouched."""
        layout = {"feed_xy": [[0.23, -0.12], [0.32, -0.16], [0.41, -0.16]],
                  "drop_xy": [[0.32, 0.20], [0.28, 0.20], [0.36, 0.20]],
                  "box_center_xy": [0.32, 0.20], "box_inner_half_xy": [0.058, 0.0275],
                  "box_wall_m": 0.005, "box_floor_m": 0.005, "box_rim_z_m": 0.083}
        preset = _config("xarm7")
        preset_path = preset.scene_path
        config = _config("xarm7", overrides={"box_pack": layout})
        self.assertNotEqual(config.scene_path, preset_path)
        task = config.box_pack
        hx, hy = task.box_inner_half_xy
        w, f, rim = task.box_wall_m, task.box_floor_m, task.box_rim_z_m
        for m in (config.scene_spec().compile(), mujoco.MjModel.from_xml_path(str(config.scene_path))):
            box_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pack_box")
            np.testing.assert_allclose(m.body_pos[box_id][:2], task.box_center_xy, atol=1e-12)
            floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "box_floor")
            np.testing.assert_allclose(m.geom_size[floor], [hx + w, hy + w, f / 2], atol=1e-12)
            wall = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "box_wall_py")
            np.testing.assert_allclose(m.geom_size[wall], [hx, w / 2, (rim - f) / 2], atol=1e-12)
            np.testing.assert_allclose(m.geom_pos[wall], [0, hy + w / 2, (rim + f) / 2], atol=1e-12)
            jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_0")
            adr = int(m.jnt_qposadr[jnt])
            np.testing.assert_allclose(m.qpos0[adr:adr + 2], task.feed_xy[0], atol=1e-12)
        p = preset.box_pack
        m0 = mujoco.MjModel.from_xml_path(str(preset_path))
        floor = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_GEOM, "box_floor")
        np.testing.assert_allclose(
            m0.geom_size[floor],
            [p.box_inner_half_xy[0] + p.box_wall_m, p.box_inner_half_xy[1] + p.box_wall_m, p.box_floor_m / 2],
            atol=1e-12)

    def test_custom_pick_place_layout_moves_the_cube_and_target(self):
        config = load_task_config(preset=("pick_place", "xarm6"),
                                  overrides={"pick_place": {"cube_xy": [0.32, 0.05], "target_xy": [0.32, 0.25]}})
        m = config.scene_spec().compile()
        jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube")
        adr = int(m.jnt_qposadr[jnt])
        np.testing.assert_allclose(m.qpos0[adr:adr + 2], (0.32, 0.05), atol=1e-12)
        marker = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "target_marker")
        np.testing.assert_allclose(m.geom_pos[marker][:2], (0.32, 0.25), atol=1e-12)

class BoxPackTrajectoryCheckTest(unittest.TestCase):
    def test_dry_run_all_phases_ok_no_detour(self):
        from ufactory_mujoco import SimRobot
        from ufactory_mujoco.trajectory_check import check_box_pack_trajectory

        pack_phases = ("接近", "抓取", "抬起", "运送", "释放", "回位")

        config = _config("xarm6")
        with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
            report = check_box_pack_trajectory(robot, config, cycles=3)
            self.assertEqual(robot.data.time, 0.0)
        self.assertTrue(report.ok)
        self.assertEqual(len(report.phases), 3 * len(pack_phases))
        for i in range(3):
            names = [p.name for p in report.phases[i * 6:(i + 1) * 6]]
            self.assertEqual(names, [f"{name}#{i + 1}" for name in pack_phases])
        self.assertTrue(all(not seg.detour for seg in report.segments.values()))

    def test_drop_outside_box_fails_without_stepping(self):
        from ufactory_mujoco import SimRobot
        from ufactory_mujoco.trajectory_check import check_box_pack_trajectory

        config = _config("xarm6", overrides={
            "box_pack": {"drop_xy": [[0.30, 0.42], [0.30, 0.30], [0.345, 0.30]]},
        })
        with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
            report = check_box_pack_trajectory(robot, config, cycles=1)
            self.assertEqual(robot.data.time, 0.0)
        self.assertFalse(report.ok)
        phase = next(p for p in report.phases if p.name == "释放#1")
        self.assertEqual(phase.status, "fail")
        self.assertEqual(phase.reason, "out_of_box")

    def test_unreachable_feed_fails_without_stepping(self):
        from ufactory_mujoco import SimRobot
        from ufactory_mujoco.trajectory_check import check_box_pack_trajectory

        config = _config("xarm6", overrides={
            "box_pack": {"feed_xy": [[1.5, 0.0], [0.30, -0.18], [0.39, -0.18]]},
        })
        with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
            report = check_box_pack_trajectory(robot, config, cycles=1)
            self.assertEqual(robot.data.time, 0.0)
        self.assertFalse(report.ok)
        phase = next(p for p in report.phases if p.name == "接近#1")
        self.assertEqual(phase.reason, "ik")

    def test_unreachable_box_center_fails_without_stepping(self):
        from ufactory_mujoco import SimRobot
        from ufactory_mujoco.trajectory_check import check_box_pack_trajectory

        config = _config("xarm6", overrides={"box_pack": {"box_center_xy": [1.5, 0.0]}})
        with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
            report = check_box_pack_trajectory(robot, config, cycles=1)
            self.assertEqual(robot.data.time, 0.0)
        self.assertFalse(report.ok)
        self.assertTrue(all(p.status == "fail" and p.reason == "ik"
                            for p in report.phases if not p.name.startswith("抓取")))

class BoxPackSimTest(unittest.TestCase):
    def test_xarm6_single_cycle_free_fall(self):
        from ufactory_mujoco import SimRobot

        config = _config("xarm6")
        task = config.box_pack
        with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
            results = box_pack.run_box_pack(robot, config, cycles=1)
        self.assertEqual(len(results), 1)
        r = results[0]
        self.assertTrue(r["cube_lifted"])
        self.assertTrue(r["cube_rested"])
        self.assertTrue(r["in_box"])
        self.assertGreaterEqual(r["bounds_margin_mm"], -1.0)
        self.assertLess(r["home_drift_mm"], 10.0)
        # released at rim + 50 mm (cube bottom), then fell into the box
        release_bottom = r["released_z"] - task.cube_half_m
        self.assertAlmostEqual(release_bottom,
                               task.box_rim_z_m + task.release_above_rim_m, delta=0.01)
        self.assertLess(r["rest_xyz"][2], r["released_z"] - 0.03)

    @pytest.mark.slow
    def test_five_arms_headless(self):
        """Sample remaining families locally (xarm6 is covered above; full 5-arm sweep runs in accept_installed)."""
        from ufactory_mujoco import SimRobot

        for robot_name in ("lite6", "xarm5"):
            with self.subTest(robot=robot_name):
                config = _config(robot_name)
                with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
                    results = box_pack.run_box_pack(robot, config, cycles=1)
                self.assertEqual(len(results), 1)
                r = results[0]
                self.assertTrue(r["cube_lifted"])
                self.assertTrue(r["in_box"])
                self.assertLess(r["home_drift_mm"], 10.0)

    @pytest.mark.slow
    def test_servo_j_executor(self):
        from ufactory_mujoco import SimRobot

        for robot_name in ("xarm6", "lite6"):
            with self.subTest(robot=robot_name):
                config = _config(robot_name, executor="servo_j")
                with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
                    results = box_pack.run_box_pack(robot, config, cycles=1)
                self.assertEqual(len(results), 1)
                r = results[0]
                self.assertTrue(r["cube_lifted"])
                self.assertTrue(r["in_box"])
                self.assertLess(r["home_drift_mm"], 10.0)

    @pytest.mark.slow
    def test_multi_cycle_all_in_box(self):
        from ufactory_mujoco import SimRobot

        config = _config("xarm6")
        with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
            results = box_pack.run_box_pack(robot, config, cycles=3)
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertTrue(r["cube_lifted"])
            self.assertTrue(r["in_box"])
            self.assertLess(r["home_drift_mm"], 10.0)

    @pytest.mark.slow
    def test_speed_scale_shortens_motion(self):
        from ufactory_mujoco import SimRobot

        times = []
        for speed in (1.0, 2.0):
            config = _config("xarm6", overrides={"box_pack": {"speed_scale": speed}})
            with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
                results = box_pack.run_box_pack(robot, config, cycles=1)
                times.append(robot.data.time)
            self.assertTrue(results[0]["in_box"])
        self.assertLess(times[1], times[0] * 0.8)

# ==========================================================================
# Trajectory check
# ==========================================================================

OBSTACLES = model_dir("xarm6") / "scene_obstacles.xml"

def _key(model, name):
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, name)
    return model.key(key_id).qpos.copy()

class TrajectoryCheckTests(unittest.TestCase):
    def test_joint_limit_fails_without_stepping(self):
        config = load_task_config(preset=("pick_place", "xarm6"))
        with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
            checker = make_checker(config.scene_path)
            q0 = robot.get_joint_positions()
            q1 = checker.q_hi + 0.2
            _, reason = plan_segment(q0, q1, checker)
            self.assertEqual(reason, "joint_limit")
            self.assertEqual(robot.data.time, 0.0)

    def test_penetrating_goal_fails(self):
        checker = CollisionChecker(OBSTACLES, safety_margin=0.0, query_margin=0.02)
        model = checker.model
        start = _key(model, "start")
        goal = _key(model, "goal")
        blocked = None
        for t in np.linspace(0.0, 1.0, 21):
            q = (1.0 - t) * start + t * goal
            if checker.in_collision(q):
                blocked = q
                break
        self.assertIsNotNone(blocked)
        _, reason = plan_segment(blocked, blocked, checker)
        self.assertEqual(reason, "collision")

    def test_obstacle_segment_detours(self):
        checker = CollisionChecker(OBSTACLES, safety_margin=0.0, query_margin=0.02)
        model = checker.model
        start = _key(model, "start")
        goal = _key(model, "goal")
        path, reason = plan_segment(start, goal, checker, seed=0)
        self.assertIsNone(reason)
        self.assertGreater(path.shape[0], 2)
        for qa, qb in zip(path[:-1], path[1:], strict=True):
            self.assertTrue(_edge_free(checker, qa, qb, _CHECK_RES, None))
        traj, method, traj_reason = plan_detour_trajectory(path, checker)
        self.assertIsNone(traj_reason)
        self.assertIn(method, ("spline", "stop"))
        self.assertIsNotNone(traj)
        assert traj is not None
        self.assertTrue(np.all(traj.q >= checker.q_lo - 1e-9))
        self.assertTrue(np.all(traj.q <= checker.q_hi + 1e-9))
        self.assertFalse(any(checker.in_collision(q) for q in traj.q))

    def test_free_segment_is_the_endpoints(self):
        config = load_task_config(preset=("pick_place", "xarm6"))
        checker = make_checker(config.scene_path)
        with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
            q0 = robot.get_joint_positions()
        q1 = q0.copy()
        q1[5] = np.clip(q1[5] + 0.05, checker.q_lo[5], checker.q_hi[5])
        path, reason = plan_segment(q0, q1, checker)
        self.assertIsNone(reason)
        self.assertEqual(path.shape[0], 2)
        np.testing.assert_allclose(path[0], q0)
        np.testing.assert_allclose(path[1], q1)

    def test_line_segment_clear_blocked_and_unreachable(self):
        """Executed TCP lines are checked along the line; a blocked or unreachable line moves in joint space."""
        checker = CollisionChecker(OBSTACLES, safety_margin=0.0, query_margin=0.02)
        model = checker.model
        start = _key(model, "start")
        goal = _key(model, "goal")
        q1 = start.copy()
        q1[5] += 0.05
        free_line = np.linspace(start, q1, 6)
        path, reason, detour = plan_line_segment(start, q1, checker, free_line)
        self.assertIsNone(reason)
        self.assertFalse(detour)
        self.assertEqual(path.shape[0], 2)
        # The joint straight line from start to q1 is free, but IK failed on the TCP line.
        path, reason, detour = plan_line_segment(start, q1, checker, None)
        self.assertIsNone(reason)
        self.assertTrue(detour)
        np.testing.assert_allclose(path, np.vstack((start, q1)))
        # A line through the obstacle: the segment detours around it in joint space.
        blocked_line = np.linspace(start, goal, 21)
        self.assertTrue(any(checker.in_collision(q) for q in blocked_line))
        path, reason, detour = plan_line_segment(start, goal, checker, blocked_line)
        self.assertIsNone(reason)
        self.assertTrue(detour)
        self.assertGreater(path.shape[0], 2)
        for qa, qb in zip(path[:-1], path[1:], strict=True):
            self.assertTrue(_edge_free(checker, qa, qb, _CHECK_RES, None))
        traj, method, traj_reason = plan_detour_trajectory(path, checker)
        self.assertIsNone(traj_reason)
        self.assertIn(method, ("spline", "stop"))
        self.assertIsNotNone(traj)
        assert traj is not None
        self.assertFalse(any(checker.in_collision(q) for q in traj.q))
        _, reason, detour = plan_line_segment(start, checker.q_hi + 0.2, checker, None)
        self.assertEqual(reason, "joint_limit")
        self.assertFalse(detour)

    def test_detour_uses_002_check_res_and_falls_back_to_stop_on_spline_collision_or_limit(self):
        from ufactory_mujoco.trajectory import plan_joint_waypoints

        checker = CollisionChecker(OBSTACLES, safety_margin=0.0, query_margin=0.02)
        model = checker.model
        start = _key(model, "start")
        goal = _key(model, "goal")

        # 1) Seeds that previously slipped through 0.05 rad RRT checks now satisfy 0.02 rad and trajectory checks.
        for seed in (11, 15):
            path, reason = plan_segment(start, goal, checker, seed=seed)
            self.assertIsNone(reason)
            for qa, qb in zip(path[:-1], path[1:], strict=True):
                self.assertTrue(_edge_free(checker, qa, qb, _CHECK_RES, None))
            traj, method, traj_reason = plan_detour_trajectory(path, checker)
            self.assertIsNone(traj_reason)
            self.assertIn(method, ("spline", "stop"))
            self.assertIsNotNone(traj)
            assert traj is not None
            self.assertFalse(any(checker.in_collision(q) for q in traj.q))

        # 2) Seed whose spline cuts a corner into collision must fall back to collision-free 'stop'.
        path_s3, reason_s3 = plan_segment(start, goal, checker, seed=3)
        self.assertIsNone(reason_s3)
        raw_spline = plan_joint_waypoints(
            path_s3, max_vel=DETOUR_MAX_VEL, max_acc=DETOUR_MAX_ACC, dt=0.002, method="spline"
        )
        self.assertTrue(any(checker.in_collision(q) for q in raw_spline.q))
        traj_s3, method_s3, tre_s3 = plan_detour_trajectory(path_s3, checker)
        self.assertIsNone(tre_s3)
        self.assertEqual(method_s3, "stop")
        self.assertIsNotNone(traj_s3)
        assert traj_s3 is not None
        self.assertFalse(any(checker.in_collision(q) for q in traj_s3.q))

        # 3) Waypoints within joint limits whose spline overshoots q_hi must fall back to 'stop' and run cleanly.
        with SimRobot("xarm6", viewer=False) as robot:
            arm_checker = CollisionChecker(robot.model, safety_margin=0.0, query_margin=0.02,
                                           ignore_pairs=[("link_base", "world")])
            q0 = np.zeros(robot.n_arm)
            hi = arm_checker.q_hi
            # Joint 6 (wrist roll) is collision-free across its full range; swing near hi[5] so spline overshoots.
            near_limit = np.vstack([
                q0,
                np.array([0.0, 0.0, 0.0, 0.0, 0.0, hi[5] - 0.002]),
                np.array([0.0, 0.0, 0.0, 0.0, 0.0, hi[5] - 0.001]),
                q0,
            ])
            overshoot = plan_joint_waypoints(
                near_limit, max_vel=DETOUR_MAX_VEL, max_acc=DETOUR_MAX_ACC,
                dt=robot.model.opt.timestep, method="spline",
            )
            self.assertGreater(float(overshoot.q[:, 5].max()), float(hi[5]) + 1e-4)
            with self.assertRaisesRegex(ValueError, "outside arm joint limits"):
                robot.execute_trajectory(overshoot, wait=False)
            traj_lim, method_lim, tre_lim = plan_detour_trajectory(
                near_limit, arm_checker, dt=robot.model.opt.timestep
            )
            self.assertIsNone(tre_lim)
            self.assertEqual(method_lim, "stop")
            self.assertIsNotNone(traj_lim)
            assert traj_lim is not None
            self.assertTrue(np.all(traj_lim.q >= arm_checker.q_lo - 1e-9))
            self.assertTrue(np.all(traj_lim.q <= arm_checker.q_hi + 1e-9))
            robot.execute_trajectory(traj_lim, wait=False)

        # 4) Fail closed when both spline and stop collide.
        blocked_traj, blocked_method, blocked_reason = plan_detour_trajectory(
            np.vstack((start, goal)), checker
        )
        self.assertIsNone(blocked_traj)
        self.assertIsNone(blocked_method)
        self.assertEqual(blocked_reason, "collision")

    def test_pick_place_and_box_pack_detour_check_matches_executed_trajectory(self):
        from ufactory_mujoco.tasks import _common
        from ufactory_mujoco.trajectory import plan_joint_waypoints

        def _exec_detour_and_measure_penetration(model_obs, config, segment_name, report, mover):
            seg = report.segments[segment_name]
            self.assertTrue(seg.detour)
            self.assertGreaterEqual(len(seg.waypoints), 3)
            self.assertIsNotNone(seg.trajectory)
            assert seg.trajectory is not None
            blocker_id = mujoco.mj_name2id(model_obs, mujoco.mjtObj.mjOBJ_BODY, "blocker")
            captured = []
            mon = {"max_pen": 0.0, "steps": 0}
            with SimRobot(model_obs, viewer=False, start=seg.waypoints[0]) as exec_robot:
                exec_mover = _common.Mover(
                    exec_robot, config.executor, mover.max_lin_vel, mover.max_lin_acc,
                    mover.detour_max_vel, mover.detour_max_acc,
                )
                orig_exec = exec_robot.execute_trajectory

                def _capture(traj, wait=True):
                    captured.append(traj)
                    return orig_exec(traj, wait=wait)

                def _contact_cb():
                    step_pen = 0.0
                    for i in range(exec_robot.data.ncon):
                        c = exec_robot.data.contact[i]
                        b1 = int(exec_robot.model.geom_bodyid[c.geom1])
                        b2 = int(exec_robot.model.geom_bodyid[c.geom2])
                        if blocker_id in (b1, b2):
                            step_pen = max(step_pen, -float(c.dist))
                    if step_pen > 1e-6:
                        mon["steps"] += 1
                        mon["max_pen"] = max(mon["max_pen"], step_pen)

                exec_robot.execute_trajectory = _capture  # type: ignore[method-assign]
                try:
                    with exec_robot.step_callback(_contact_cb):
                        exec_mover.segment(segment_name, np.zeros(3), 1.0, exec_robot.data.qpos.copy(), report)
                finally:
                    exec_robot.execute_trajectory = orig_exec  # type: ignore[method-assign]
            self.assertEqual(len(captured), 1)
            self.assertIs(captured[0], seg.trajectory)
            self.assertEqual(mon["steps"], 0, f"{segment_name} penetrated blocker by {mon['max_pen'] * 1000:.3f} mm")

        # 1) pick-place with cylinder blocking transport/return: return_home spline collides -> falls back to 'stop'.
        pp_cfg = load_task_config(preset=("pick_place", "xarm6"))
        pp_spec = pp_cfg.scene_spec()
        blocker = pp_spec.worldbody.add_body(name="blocker", pos=[0.32, 0.15, 0.18])
        blocker.add_geom(name="blocker_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.02, 0.18, 0.0])
        pp_model = pp_spec.compile()
        with SimRobot(pp_model, viewer=False, start=TASK_START) as robot:
            pp_checker = make_checker(pp_model)
            pp_report = check_pick_place_trajectory(robot, pp_cfg, checker=pp_checker)
            self.assertTrue(pp_report.ok, pp_report.phases)
            ret_seg = pp_report.segments["return_home"]
            self.assertTrue(ret_seg.detour)
            self.assertEqual(ret_seg.trajectory_method, "stop")
            self.assertIsNotNone(ret_seg.trajectory)
            assert ret_seg.trajectory is not None
            self.assertFalse(any(pp_checker.in_collision(q) for q in ret_seg.trajectory.q))
            self.assertTrue(np.all(ret_seg.trajectory.q >= pp_checker.q_lo - 1e-9))
            self.assertTrue(np.all(ret_seg.trajectory.q <= pp_checker.q_hi + 1e-9))
            pp_mover = _common.Mover(
                robot, pp_cfg.executor, pp_cfg.pick_place.cart_v_m_s, pp_cfg.pick_place.cart_a_m_s2,
                DETOUR_MAX_VEL, DETOUR_MAX_ACC,
            )
            _exec_detour_and_measure_penetration(pp_model, pp_cfg, "return_home", pp_report, pp_mover)

            # Manual SegmentPlan without a cached trajectory must default safely to 'stop' (not spline).
            manual_report = type(pp_report)(
                ok=True,
                phases=[],
                segments={"return_home": SegmentPlan("回位", ret_seg.waypoints, True, None)},
            )
            manual_captured = []
            orig_exec = robot.execute_trajectory
            robot.execute_trajectory = lambda traj, wait=True: manual_captured.append(traj)  # type: ignore[method-assign]
            try:
                pp_mover.segment("return_home", np.zeros(3), 1.0, robot.data.qpos.copy(), manual_report, wait=False)
            finally:
                robot.execute_trajectory = orig_exec  # type: ignore[method-assign]
            expected_stop = plan_joint_waypoints(
                ret_seg.waypoints, max_vel=DETOUR_MAX_VEL, max_acc=DETOUR_MAX_ACC,
                dt=robot.model.opt.timestep, method="stop",
            )
            np.testing.assert_allclose(manual_captured[0].q, expected_stop.q, atol=1e-12)

        # 2) box-pack with wall blocking transport and non-1.0 speed_scale: check & execution share trajectory.
        bp_cfg = load_task_config(preset=("box_pack", "xarm6"), overrides={"box_pack": {"speed_scale": 1.5}})
        bp_spec = bp_cfg.scene_spec()
        wall = bp_spec.worldbody.add_body(name="blocker", pos=[0.30, 0.06, 0.14])
        wall.add_geom(name="blocker_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.08, 0.015, 0.14])
        bp_model = bp_spec.compile()
        with SimRobot(bp_model, viewer=False, start=TASK_START) as robot:
            bp_checker = make_box_pack_checker(bp_model)
            bp_report = check_box_pack_trajectory(robot, bp_cfg, cycles=1, checker=bp_checker)
            self.assertTrue(bp_report.ok, bp_report.phases)
            tr_seg = bp_report.segments["运送#1"]
            self.assertTrue(tr_seg.detour)
            self.assertEqual(tr_seg.trajectory_method, "stop")
            self.assertIsNotNone(tr_seg.trajectory)
            assert tr_seg.trajectory is not None
            self.assertFalse(any(bp_checker.in_collision(q) for q in tr_seg.trajectory.q))
            self.assertTrue(np.all(tr_seg.trajectory.q >= bp_checker.q_lo - 1e-9))
            self.assertTrue(np.all(tr_seg.trajectory.q <= bp_checker.q_hi + 1e-9))
            s = bp_cfg.box_pack.speed_scale
            bp_mover = _common.Mover(
                robot, bp_cfg.executor, bp_cfg.box_pack.cart_v_m_s * s, bp_cfg.box_pack.cart_a_m_s2 * s * s,
                DETOUR_MAX_VEL * s, DETOUR_MAX_ACC * s,
            )
            _exec_detour_and_measure_penetration(bp_model, bp_cfg, "运送#1", bp_report, bp_mover)

    def test_tcp_line_path_follows_move_tcp_line(self):
        """Trajectory check inspects the joints SimRobot.move_tcp drives: on the TCP line, eval_data unchanged."""
        config = load_task_config(preset=("pick_place", "xarm6"))
        with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
            heights, q_home_full = tcp_task_heights(robot, config.pick_place)
            n = robot.n_arm
            cube = np.asarray(config.pick_place.cube_xy, dtype=float)
            q0 = np.asarray(q_home_full[:n], dtype=float)
            q_grasp, ok = robot.solve_tcp(np.array([cube[0], cube[1], heights["grasp_z"]]), GRIP_DOWN_QUAT,
                                          q_init=q_home_full)
            self.assertTrue(ok)
            before = robot.eval_data.qpos.copy()
            path = tcp_line_path(robot, q_home_full, q0, q_grasp[:n])
            np.testing.assert_array_equal(robot.eval_data.qpos, before)
            self.assertEqual(path.shape, (51, n))
            np.testing.assert_allclose(path[0], q0)
            site = robot._tcp_site_name()
            full = q_home_full.copy()
            points = []
            for q in path:
                full[:n] = q
                points.append(fk_pose(robot.model, robot.eval_data, site, full)[0])
            points = np.asarray(points)
            # solve_ik_trajectory converges to 0.2 mm (pos_tol), like move_tcp.
            np.testing.assert_allclose(points[:, :2], np.tile(cube, (len(points), 1)), atol=3e-4)
            self.assertAlmostEqual(float(points[-1, 2]), heights["grasp_z"], delta=3e-4)
            self.assertTrue(np.all(np.diff(points[:, 2]) < 0))
            robot.eval_data.qpos[:] = before

    def test_xarm6_dry_run_phases(self):
        import importlib
        pick_place = importlib.import_module("ufactory_mujoco.tasks.pick_place")
        config = load_task_config(preset=("pick_place", "xarm6"))
        with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
            report = pick_place.run_pick_place(robot, config, dry_run=True)
            self.assertEqual(robot.data.time, 0.0)
        self.assertTrue(report.ok)
        self.assertEqual([phase.name for phase in report.phases], list(PHASES))
        self.assertTrue(all(phase.status == "ok" for phase in report.phases))
        self.assertTrue(all(not segment.detour for segment in report.segments.values()))

    def test_xarm7_trajectory_check_idempotent_and_matches_execution_geometry(self):
        self.assertAlmostEqual(_CHECK_RES, 0.02)

        pp_cfg = load_task_config(preset=("pick_place", "xarm7"))
        with SimRobot(pp_cfg.scene_path, viewer=False, start=TASK_START) as robot:
            plan1 = check_pick_place_trajectory(robot, pp_cfg)
            plan2 = check_pick_place_trajectory(robot, pp_cfg)
            self.assertTrue(plan1.ok)
            self.assertTrue(plan2.ok)
            q_home_1 = plan1.segments["return_home"].waypoints[-1]
            q_home_2 = plan2.segments["return_home"].waypoints[-1]
            np.testing.assert_allclose(q_home_1, q_home_2, atol=1e-12)
            # Perturb eval_data to simulate mid-run state before execution geometry query
            robot.eval_data.qpos[:7] = np.array([0.4, -0.5, 0.3, 1.1, -0.2, 0.8, -0.4])
            _, q_exec_pp_full = tcp_task_heights(robot, pp_cfg.pick_place)
            np.testing.assert_allclose(q_exec_pp_full[:7], q_home_1, atol=1e-12)

        bp_cfg = load_task_config(preset=("box_pack", "xarm7"))
        with SimRobot(bp_cfg.scene_path, viewer=False, start=TASK_START) as robot:
            bp1 = check_box_pack_trajectory(robot, bp_cfg)
            bp2 = check_box_pack_trajectory(robot, bp_cfg)
            self.assertTrue(bp1.ok)
            self.assertTrue(bp2.ok)
            np.testing.assert_allclose(
                bp1.segments["approach_deploy#1"].waypoints[-1],
                bp2.segments["approach_deploy#1"].waypoints[-1],
                atol=1e-12,
            )
            _, q_bp_ref = box_task_heights(robot, bp_cfg.box_pack)
            robot.eval_data.qpos[:7] = np.array([-0.3, -0.4, -0.2, 0.9, 0.3, 0.7, 0.2])
            _, q_exec_bp = box_task_heights(robot, bp_cfg.box_pack)
            np.testing.assert_allclose(q_exec_bp[:7], q_bp_ref[:7], atol=1e-12)

    def test_p2_held_cube_checked_during_transport_for_pick_place_and_box_pack(self):
        # 1) pick-place: bar placed only at held-cube height (arm/gripper clear by ~6.4 mm) must trigger detour.
        pp_cfg = load_task_config(preset=("pick_place", "xarm6"))
        pp_spec = pp_cfg.scene_spec()
        bar = pp_spec.worldbody.add_body(name="low_bar", pos=[0.30, 0.15, 0.10])
        bar.add_geom(name="low_bar_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.01, 0.03])
        with SimRobot(pp_spec, viewer=False, start=TASK_START) as robot:
            checker = make_checker(pp_spec)
            rep = check_pick_place_trajectory(robot, pp_cfg, checker=checker)
            self.assertTrue(rep.ok, rep.phases)
            tr = rep.segments["运送"]
            self.assertTrue(tr.detour)
            self.assertIsNotNone(tr.trajectory)
            assert tr.trajectory is not None
            heights, q_home = tcp_task_heights(robot, pp_cfg.pick_place)
            q_grasp, ok_g = robot.solve_tcp(
                [*pp_cfg.pick_place.cube_xy, heights["grasp_z"]], GRIP_DOWN_QUAT, q_init=q_home
            )
            self.assertTrue(ok_g)
            rel_pos, rel_quat = checker.body_relative_pose(q_grasp[:6], "cube", "link6")
            with checker.attached_body(
                "cube", "link6", rel_pos, rel_quat, ignore_bodies=tuple(checker._intra_gripper_bodies)
            ):
                self.assertFalse(any(checker.in_collision(q) for q in tr.trajectory.q))

        # 2) pick-place: cube-only blocker at transport endpoint must fail closed.
        pp_end_spec = pp_cfg.scene_spec()
        end_blk = pp_end_spec.worldbody.add_body(name="cube_blocker", pos=[0.30, 0.30, 0.11])
        end_blk.add_geom(name="cube_blocker_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.04, 0.04, 0.015])
        with SimRobot(pp_end_spec, viewer=False, start=TASK_START) as robot:
            rep_end = check_pick_place_trajectory(robot, pp_cfg, checker=make_checker(pp_end_spec))
            self.assertFalse(rep_end.ok)
            self.assertTrue(
                any(p.name == "运送" and p.status == "fail" and p.reason == "collision" for p in rep_end.phases)
            )

        # 3) box-pack: cube-only bar across transport must trigger detour for cube_0.
        bp_cfg = load_task_config(preset=("box_pack", "xarm6"))
        bp_spec = bp_cfg.scene_spec()
        bp_bar = bp_spec.worldbody.add_body(name="bp_bar", pos=[0.23, 0.05, 0.10])
        bp_bar.add_geom(name="bp_bar_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.15, 0.01, 0.03])
        with SimRobot(bp_spec, viewer=False, start=TASK_START) as robot:
            rep_bp = check_box_pack_trajectory(robot, bp_cfg, cycles=1, checker=make_box_pack_checker(bp_spec))
            self.assertTrue(rep_bp.ok, rep_bp.phases)
            self.assertTrue(rep_bp.segments["运送#1"].detour)


# ==========================================================================
# Task scenes on the base plate
# ==========================================================================

_PLATE_THICKNESS_M = {"xarm5": 0.008, "xarm6": 0.008, "xarm7": 0.008, "uf850": 0.010, "lite6": 0.005}


class BasePlateTaskTests(unittest.TestCase):
    """base_plate: the arm base stays at the origin; the floor, the props and every task height
    move down by the plate thickness."""

    @staticmethod
    def _pair(task, arm):
        return (load_task_config(preset=(task, arm)),
                load_task_config(preset=(task, arm), overrides={"base_plate": True}))

    def test_config_switch_hash_and_scene_file(self):
        default, plate = self._pair("pick_place", "xarm6")
        explicit_off = load_task_config(preset=("pick_place", "xarm6"), overrides={"base_plate": False})
        self.assertFalse(default.base_plate)
        self.assertTrue(plate.base_plate)
        self.assertEqual(explicit_off.sha256, default.sha256)  # no plate: the hash is unchanged
        self.assertNotEqual(plate.sha256, default.sha256)
        self.assertEqual(default.scene_path.name, "scene_pick_place.xml")
        self.assertEqual(plate.scene_path.name, "scene_pick_place_base_plate.xml")
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "plate.yaml"
            cfg_file.write_text("base_plate: true\npick_place:\n  lift_z_m: 0.31\n", encoding="utf-8")
            custom = load_task_config(cfg_file, preset=("pick_place", "xarm6"))
            self.assertTrue(custom.base_plate)
            self.assertRegex(custom.scene_path.name, r"^scene_pick_place_[0-9a-f]{12}_base_plate\.xml$")
            cfg_file.write_text("base_plate: 1\n", encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "base_plate must be true or false"):
                load_task_config(cfg_file, preset=("pick_place", "xarm6"))
        with self.assertRaisesRegex(ConfigError, "base_plate applies to the task scenes"):
            load_task_config(overrides={"base_plate": True})  # the default scene is the bare arm
        self.assertTrue(pick_place._load("xarm6", None, None, None, base_plate=True).base_plate)
        self.assertTrue(box_pack._load("xarm6", None, None, None, 2.0, base_plate=True).base_plate)

    @pytest.mark.slow
    def test_scene_moves_the_table_and_props_down_by_the_plate(self):
        from ufactory_mujoco.trajectory_check import scene_table_z

        for task in ("pick_place", "box_pack"):
            for arm in ARMS:
                with self.subTest(task=task, arm=arm):
                    default, plate = self._pair(task, arm)
                    m0, m1 = default.scene_spec().compile(), plate.scene_spec().compile()
                    d0, d1 = mujoco.MjData(m0), mujoco.MjData(m1)
                    mujoco.mj_forward(m0, d0)
                    mujoco.mj_forward(m1, d1)
                    t = _PLATE_THICKNESS_M[arm]
                    self.assertEqual(scene_table_z(m0), 0.0)
                    self.assertAlmostEqual(scene_table_z(m1), -t, places=12)
                    self.assertLess(mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "base_plate"), 0)
                    self.assertGreaterEqual(mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_BODY, "base_plate"), 0)
                    np.testing.assert_allclose(d1.body("link_base").xpos, 0.0, atol=1e-15)
                    for name in ("cube", "cube_0", "cube_1", "cube_2", "pack_box"):
                        if mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, name) >= 0:
                            np.testing.assert_allclose(d1.body(name).xpos, d0.body(name).xpos - [0, 0, t],
                                                       atol=1e-9, err_msg=name)
                    stands0 = [i for i in range(m0.ngeom) if (m0.geom(i).name or "").endswith("_stand")
                               or (m0.geom(i).name or "").startswith("feed_stand")]
                    for i in stands0:
                        np.testing.assert_allclose(d1.geom(m0.geom(i).name).xpos, d0.geom_xpos[i] - [0, 0, t],
                                                   atol=1e-9)
                    # same arm at the same place: every arm link keeps its pose
                    for body in range(m0.nbody):
                        name = m0.body(body).name
                        if name.startswith("link"):
                            np.testing.assert_allclose(d1.body(name).xpos, d0.xpos[body], atol=1e-15, err_msg=name)

    @pytest.mark.slow
    def test_heights_count_from_the_table(self):
        for task, heights in (("pick_place", tcp_task_heights), ("box_pack", box_task_heights)):
            for arm in ARMS:
                with self.subTest(task=task, arm=arm):
                    default, plate = self._pair(task, arm)
                    with SimRobot(default.scene_spec(), viewer=False, start=TASK_START) as robot:
                        h0, _ = heights(robot, getattr(default, task))
                    with SimRobot(plate.scene_spec(), viewer=False, start=TASK_START) as robot:
                        h1, _ = heights(robot, getattr(plate, task))
                    self.assertEqual(set(h0), set(h1))
                    for key in h0:
                        self.assertAlmostEqual(h1[key], h0[key] - _PLATE_THICKNESS_M[arm], places=9, msg=key)

    def test_cube_box_margin_counts_from_the_box_floor(self):
        from ufactory_mujoco.trajectory_check import cube_box_margin

        task = load_task_config(preset=("box_pack", "xarm6")).box_pack
        rest = np.array([*task.box_center_xy, task.box_floor_m + task.cube_half_m])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        on_table = cube_box_margin(task, rest, quat)
        self.assertAlmostEqual(cube_box_margin(task, rest - [0, 0, 0.008], quat, -0.008), on_table, places=12)
        self.assertAlmostEqual(cube_box_margin(task, rest - [0, 0, 0.008], quat), on_table - 0.008, places=12)

    @pytest.mark.slow
    def test_sim_tasks_succeed_on_the_plate(self):
        import json

        for arm in ("xarm6",):
            for task, run in (("pick_place", pick_place.run_pick_place), ("box_pack", box_pack.run_box_pack)):
                with self.subTest(arm=arm, task=task), tempfile.TemporaryDirectory() as tmp:
                    _, config = self._pair(task, arm)
                    report_path = Path(tmp) / "report.json"
                    with SimRobot(config.scene_path, viewer=False, start=TASK_START) as robot:
                        results = run(robot, config, cycles=1, report_path=str(report_path))
                    self.assertEqual(len(results), 1)
                    r = results[0]
                    self.assertTrue(r["cube_lifted"])
                    self.assertLess(r["home_drift_mm"], 10.0)
                    if task == "pick_place":
                        self.assertLess(r["place_error_mm"], 50.0)
                    else:
                        self.assertTrue(r["in_box"])
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    self.assertTrue(report["ok"])
                    self.assertIs(report["base_plate"], True)
                    self.assertAlmostEqual(report["table_z_mm"], -1000.0 * _PLATE_THICKNESS_M[arm], places=6)

    def test_reports_without_the_plate_carry_no_plate_fields(self):
        config = load_task_config(preset=("pick_place", "xarm6"))
        with SimRobot(config.scene_spec(), viewer=False, start=TASK_START) as robot:
            report = pick_place.run_pick_place(robot, config, dry_run=True)
        from ufactory_mujoco.tasks._common import task_report
        payload = task_report(report, config, True, 1)
        self.assertNotIn("base_plate", payload)
        self.assertNotIn("table_z_mm", payload)


class PickPlaceMultiCycleRegressionTest(unittest.TestCase):
    def test_pick_place_two_cycles_resets_cube_to_feed_xy(self):
        from unittest.mock import patch

        from ufactory_mujoco.tasks import _common

        config = load_task_config(preset=("pick_place", "xarm6"))
        set_cube_xy_calls: list[tuple[float, float]] = []
        orig_set_cube = _common.set_cube

        def spy_set_cube(robot, joint_name, xy, scene_kind):
            set_cube_xy_calls.append((float(xy[0]), float(xy[1])))
            return orig_set_cube(robot, joint_name, xy, scene_kind)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(_common, "set_cube", side_effect=spy_set_cube),
            SimRobot(config.scene_spec(), viewer=False, start=TASK_START) as robot,
        ):
            cube_id = robot.model.body("cube").id
            orig_open = robot.open_gripper
            cycle_start_xy: list[np.ndarray] = []

            def spy_open(*args, **kwargs):
                # Capture the cube position at start of cycle before grasp (when it resets on cycle > 1).
                if len(cycle_start_xy) == 0 or (len(set_cube_xy_calls) > len(cycle_start_xy)):
                    cycle_start_xy.append(robot.data.body(cube_id).xpos[:2].copy())
                return orig_open(*args, **kwargs)

            robot.open_gripper = spy_open  # type: ignore[method-assign]
            results = pick_place.run_pick_place(
                robot, config, cycles=2, report_path=str(Path(tmp) / "pp2.json")
            )

        self.assertEqual(len(results), 2)
        self.assertEqual(len(set_cube_xy_calls), 2)
        for r in results:
            self.assertTrue(r["cube_lifted"], r)
            self.assertLess(r["place_error_mm"], 50.0, r)
        for xy in cycle_start_xy:
            np.testing.assert_allclose(xy, config.pick_place.cube_xy, atol=2e-3)


class P2TaskAndTrajectoryCheckHardeningTests(unittest.TestCase):
    def test_p2_28_trajectory_check_catch_negative_duration_viewer_close_and_sim_flag(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from ufactory_mujoco.safety import SafetyGateError
        from ufactory_mujoco.tasks import _common
        from ufactory_mujoco.trajectory_check import check_pick_place_trajectory

        config = load_task_config(preset=("pick_place", "xarm6"))
        with SimRobot(config.scene_spec(), viewer=False, start=TASK_START) as robot:
            with patch("ufactory_mujoco.trajectory_check.tcp_task_heights", side_effect=RuntimeError("unreachable")):
                rep = check_pick_place_trajectory(robot, config)
            self.assertFalse(rep.ok)
            self.assertTrue(all(p.status == "fail" and p.reason == "ik" for p in rep.phases))

            mover = _common.Mover(robot, "servo_j", 0.2, 0.5, 1.0, 2.0)
            self.assertEqual(mover.duration(-0.4), mover.duration(0.4))
            for bad in (float("nan"), float("inf"), True):
                with self.assertRaises(ValueError):
                    mover.duration(bad)

        # Mid-cycle viewer close returns empty results without appending incomplete cycle.
        with SimRobot(config.scene_spec(), viewer=False, start=TASK_START) as robot:
            checks = {"n": 0}

            def _flips_closed():
                checks["n"] += 1
                return checks["n"] < 2

            with (
                patch.object(type(robot), "has_viewer", new=property(lambda _s: True)),
                patch.object(type(robot), "viewer_is_running", new=property(lambda _s: _flips_closed())),
            ):
                results = pick_place.run_pick_place(robot, config, cycles=1)
            self.assertEqual(results, [])

        # Unreadable is_simulation_robot (None) fails closed in tasks._common real motion guard.
        from contextlib import nullcontext

        from ufactory_mujoco import load_model

        fake_hw_robot = SimpleNamespace(
            _arm=SimpleNamespace(is_simulation_robot=None),
            model=load_model("xarm6"),
            serial_number="SN",
            calibration=SimpleNamespace(sha256="c" * 64),
            tool_load=lambda: None,
        )
        fake_args = SimpleNamespace(
            cycles=1, mode="real", ip="192.0.2.1", calibration="cal.yaml",
            confirm_real=True, vacuum_hardware_version=1,
        )
        fake_evidence = SimpleNamespace(passed=True, as_dict=lambda: {})
        fake_program = SimpleNamespace(
            stream=np.zeros((2, 6)), dt=0.02, preposition=np.zeros((1, 6)),
            sha256="p" * 64, as_dict=lambda: {},
        )
        with (
            patch("ufactory_mujoco.tasks._common.XArmRobot", return_value=nullcontext(fake_hw_robot)),
            patch("ufactory_mujoco.tasks._common.scene_table_z", return_value=0.0),
            patch("ufactory_mujoco.tasks._common.check_pick_place_trajectory",
                  return_value=SimpleNamespace(
                      ok=True, segments={}, phases=[],
                      as_dict=lambda _m: {"mode": _m, "ok": True, "phases": []},
                  )),
            patch("ufactory_mujoco.tasks._common.compile_hardware_program", return_value=fake_program),
            patch("ufactory_mujoco.tasks._common.check_controller_tcp_offset", return_value={"ok": True}),
            patch("ufactory_mujoco.tasks._common.run_sdk_simulation", return_value=fake_evidence),
            patch("ufactory_mujoco.tasks._common.make_checker", return_value=None),
        ):
            with self.assertRaisesRegex(SafetyGateError, "refusing real motion"):
                _common._run_hardware_manipulation("pick-place", fake_args, config)

    def test_z14_trajectory_check_reuses_q_home_full_without_pose_or_phase_drift(self):
        from ufactory_mujoco.trajectory_check import _ik_full

        cases = (
            ("lite6", False),
            ("xarm6", False),
            ("uf850", False),
            ("xarm6", True),
        )
        for robot_name, base_plate in cases:
            with self.subTest(robot=robot_name, base_plate=base_plate):
                config = load_task_config(
                    preset=("pick_place", robot_name),
                    overrides={"base_plate": base_plate},
                )
                with SimRobot(config.scene_spec(), viewer=False, start=TASK_START) as robot:
                    heights, q_home_full = tcp_task_heights(robot, config.pick_place)
                    cube_xy = np.asarray(config.pick_place.cube_xy, dtype=float)
                    recomputed = _ik_full(
                        robot,
                        np.array([cube_xy[0], cube_xy[1], heights["lift_z"]], dtype=float),
                        q_home_full,
                    )
                    self.assertIsNotNone(recomputed)
                    assert recomputed is not None
                    np.testing.assert_allclose(q_home_full, recomputed, atol=1e-9)

                    report = check_pick_place_trajectory(robot, config)
                    self.assertTrue(report.ok, f"{robot_name} base_plate={base_plate}: {report.phases}")
                    self.assertEqual([p.name for p in report.phases], list(PHASES))
                    np.testing.assert_allclose(
                        report.segments["抬起"].waypoints[-1],
                        q_home_full[: robot.n_arm],
                        atol=1e-9,
                    )
                    np.testing.assert_allclose(
                        report.segments["运送"].waypoints[0],
                        q_home_full[: robot.n_arm],
                        atol=1e-9,
                    )

    def test_z15_mover_servo_j_passes_planned_trajectory_and_validates_dim(self):
        from types import SimpleNamespace

        from ufactory_mujoco.tasks import _common
        from ufactory_mujoco.trajectory import JointTrajectory

        config = load_task_config(preset=("pick_place", "xarm6"))
        with SimRobot(config.scene_spec(), viewer=False, start=TASK_START) as robot:
            self.assertGreater(robot.model.nq, robot.n_arm)
            captured = []
            orig_exec = robot.execute_trajectory

            def _capture_exec(traj, wait=True):
                captured.append(traj)
                return orig_exec(traj, wait=wait)

            mover = _common.Mover(robot, "servo_j", 0.2, 0.5, 1.0, 2.0)
            q_now = robot.get_joint_positions()
            target_pos, _ = fk_pose(robot.model, robot.eval_data, robot._tcp_site_name(), robot.data.qpos.copy())
            target_pos = target_pos + np.array([0.0, 0.0, 0.02])
            robot.execute_trajectory = _capture_exec  # type: ignore[method-assign]
            try:
                mover.move(target_pos, 0.5, q_now, wait=False)
            finally:
                robot.execute_trajectory = orig_exec  # type: ignore[method-assign]

            self.assertEqual(len(captured), 1)
            self.assertEqual(captured[0].n_joints, robot.n_arm)

        # Custom backend returning mismatched n_joints is rejected before execute_trajectory.
        bad_traj = JointTrajectory(np.array([0.0, 0.1]), np.zeros((2, 7)), np.zeros((2, 7)), np.zeros((2, 7)))
        executed = []
        fake_robot = SimpleNamespace(
            n_arm=6,
            plan_cartesian_trajectory=lambda *_a, **_kw: (bad_traj, True),
            execute_trajectory=lambda traj, wait=True: executed.append((traj, wait)),
        )
        bad_mover = _common.Mover(fake_robot, "servo_j", 0.2, 0.5, 1.0, 2.0)
        with self.assertRaisesRegex(ValueError, "n_joints must be 6, got 7"):
            bad_mover.move(np.zeros(3), 0.5, np.zeros(6))
        self.assertEqual(executed, [])


if __name__ == "__main__":
    unittest.main()
