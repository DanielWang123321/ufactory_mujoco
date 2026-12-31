"""Collision queries, RRT-Connect path planning, and obstacle-avoidance integration tests."""

import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from ufactory_mujoco import model_dir, plan_joint_waypoints
from ufactory_mujoco.planning import (
    CollisionChecker,
    PlanningError,
    _edge_free,
    arm_joint_limits,
    optimize_path_clearance,
    plan_collision_free,
    shortcut_path,
)
from ufactory_mujoco.sim_robot import SimRobot
from ufactory_mujoco.trajectory_check import (
    _CHECK_RES,
    make_box_pack_checker,
    make_checker,
    plan_detour_trajectory,
    plan_segment,
)

# ==========================================================================
# Collision checking
# ==========================================================================

ROOT = Path(__file__).resolve().parent.parent

PLANAR_XML = ROOT / "tests" / "fixtures" / "planar_arm.xml"

COLLIDING = np.array([0.0, 0.0])

NEAR_MISS = np.array([0.2, 0.4])          # ~17 mm clearance to the disk

FREE_FOLDED = np.array([1.2, -0.6])

FREE_OTHER = np.array([-1.2, 0.6])

GRIPPER_BOUNDARY_XML = """
<mujoco model="boundary">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.2">
      <joint name="j1" type="hinge" axis="0 0 1" range="-1 1"/>
      <geom type="box" size="0.05 0.05 0.1"/>
      <body name="link" pos="0 0 0.2">
        <joint name="j2" type="hinge" axis="0 0 1" range="-2 2"/>
        <geom type="box" size="0.05 0.05 0.1"/>
        <body name="finger" pos="0 0 0.2">
          <joint name="slide" type="slide" axis="0 0 1" range="0 0.04"/>
          <geom type="box" size="0.02 0.02 0.05"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <general name="act1" joint="j1" gainprm="1" biasprm="0 -1 0"/>
    <general name="act2" joint="j2" gainprm="1" biasprm="0 -1 0"/>
    <general name="gripper" joint="slide" gainprm="1" biasprm="0 -1 0"/>
  </actuator>
</mujoco>
"""

class ArmJointLimitsTests(unittest.TestCase):
    def test_synthetic_arm_limits(self):
        n, lo, hi = arm_joint_limits(mujoco.MjModel.from_xml_path(str(PLANAR_XML)))
        self.assertEqual(n, 2)
        np.testing.assert_allclose(lo, [-3.14, -3.14])
        np.testing.assert_allclose(hi, [3.14, 3.14])

    def test_gripper_actuator_excluded(self):
        n, lo, hi = arm_joint_limits(mujoco.MjModel.from_xml_string(GRIPPER_BOUNDARY_XML))
        self.assertEqual(n, 2)  # slide joint driven by 'gripper' is not arm
        np.testing.assert_allclose(lo, [-1.0, -2.0])
        np.testing.assert_allclose(hi, [1.0, 2.0])

    def test_xarm6_limits(self):
        n, lo, hi = arm_joint_limits(
            mujoco.MjModel.from_xml_path(str(model_dir("xarm6") / "xarm6.xml")))
        self.assertEqual(n, 6)
        np.testing.assert_allclose(lo[1], -2.059)   # joint2 range from the MJCF
        np.testing.assert_allclose(hi[1], 2.0944)

class CollisionCheckerTests(unittest.TestCase):
    def setUp(self):
        self.checker = CollisionChecker(PLANAR_XML, safety_margin=0.0)

    def test_known_states(self):
        self.assertTrue(self.checker.in_collision(COLLIDING))
        self.assertLess(self.checker.min_distance(COLLIDING), 0.0)
        for q in (FREE_FOLDED, FREE_OTHER, NEAR_MISS):
            self.assertFalse(self.checker.in_collision(q), q)
            self.assertGreater(self.checker.min_distance(q), 0.0, q)

    def test_min_distance_decreases_when_approaching(self):
        d_far = self.checker.min_distance(np.array([0.25, 0.4]))
        d_near = self.checker.min_distance(NEAR_MISS)
        self.assertGreater(d_far, d_near)
        self.assertGreater(d_near, self.checker.min_distance(COLLIDING))

    def test_safety_margin_catches_near_miss(self):
        self.assertFalse(self.checker.in_collision(NEAR_MISS))
        self.assertTrue(self.checker.in_collision(NEAR_MISS, safety_margin=0.05))
        strict = CollisionChecker(PLANAR_XML, safety_margin=0.05)
        self.assertTrue(strict.in_collision(NEAR_MISS))
        self.assertFalse(strict.in_collision(np.array([0.3, 0.4])))  # > 5 cm gap

    def test_ignore_pairs(self):
        ignored = CollisionChecker(
            PLANAR_XML, ignore_pairs=[("base", "disk"), ("elbow", "disk")])
        self.assertFalse(ignored.in_collision(COLLIDING))

    def test_repeated_queries_are_deterministic(self):
        d1 = self.checker.min_distance(NEAR_MISS)
        d2 = self.checker.min_distance(NEAR_MISS)
        self.assertEqual(d1, d2)
        self.assertEqual(self.checker.in_collision(COLLIDING),
                         self.checker.in_collision(COLLIDING))

    def test_checker_does_not_touch_simulation_model(self):
        scene = model_dir("xarm6") / "scene.xml"
        robot_model = mujoco.MjModel.from_xml_path(str(scene))
        robot_data = mujoco.MjData(robot_model)
        mujoco.mj_forward(robot_model, robot_data)
        ncon_before = robot_data.ncon

        checker = CollisionChecker(scene)
        checker.in_collision(np.zeros(6))

        np.testing.assert_array_equal(robot_model.geom_margin, 0.0)
        mujoco.mj_forward(robot_model, robot_data)
        self.assertEqual(robot_data.ncon, ncon_before)

    def test_xarm6_ready_pose_is_free(self):
        checker = CollisionChecker(model_dir("xarm6") / "scene.xml")
        self.assertFalse(checker.in_collision(np.zeros(6)))

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            self.checker.in_collision(np.zeros(3))
        with self.assertRaises(ValueError):
            self.checker.in_collision(np.full(2, np.nan))
        with self.assertRaises(ValueError):
            CollisionChecker(PLANAR_XML, safety_margin=0.1, query_margin=0.05)
        with self.assertRaises(ValueError):
            CollisionChecker(PLANAR_XML, safety_margin=-0.1)
        with self.assertRaises(ValueError):
            CollisionChecker(PLANAR_XML, ignore_pairs=[("base", "nope")])
        with self.assertRaises(TypeError):
            CollisionChecker(42)

# ==========================================================================
# Path planning
# ==========================================================================

FREE_A = np.array([1.2, -0.6])

FREE_B = np.array([-1.2, 0.6])

FREE_C = np.array([2.6, 0.5])

def _segments_free(checker: CollisionChecker, waypoints: np.ndarray,
                   res: float = 0.02) -> bool:
    for qa, qb in zip(waypoints[:-1], waypoints[1:], strict=True):
        n = max(int(np.ceil(np.linalg.norm(qb - qa) / res)), 1)
        for t in np.linspace(0.0, 1.0, n + 1):
            if checker.in_collision(qa + t * (qb - qa)):
                return False
    return True

def path_length(waypoints) -> float:
    return float(np.linalg.norm(np.diff(np.asarray(waypoints, dtype=float), axis=0), axis=1).sum())

class StraightLineFastPathTests(unittest.TestCase):
    def setUp(self):
        self.checker = CollisionChecker(PLANAR_XML)

    def test_direct_segment_is_used_when_free(self):
        path = plan_collision_free(FREE_A, FREE_C, checker=self.checker, seed=0)
        self.assertEqual(path.shape, (2, 2))
        np.testing.assert_allclose(path[0], FREE_A)
        np.testing.assert_allclose(path[1], FREE_C)

    def test_fixture_endpoints_are_blocked_in_a_straight_line(self):
        self.assertTrue(self.checker.in_collision((FREE_A + FREE_B) / 2.0))

class RRTConnectTests(unittest.TestCase):
    def setUp(self):
        self.checker = CollisionChecker(PLANAR_XML)

    def test_detour_found_around_obstacle(self):
        path = plan_collision_free(FREE_A, FREE_B, checker=self.checker,
                                   seed=0, step=0.2)
        self.assertGreaterEqual(path.shape[0], 3)  # straight line is impossible
        np.testing.assert_allclose(path[0], FREE_A)
        np.testing.assert_allclose(path[-1], FREE_B)
        self.assertTrue(_segments_free(self.checker, path))
        self.assertTrue(np.all(path >= self.checker.q_lo - 1e-9))
        self.assertTrue(np.all(path <= self.checker.q_hi + 1e-9))

    def test_reproducible_with_seed(self):
        p1 = plan_collision_free(FREE_A, FREE_B, checker=self.checker, seed=7, step=0.2)
        p2 = plan_collision_free(FREE_A, FREE_B, checker=self.checker, seed=7, step=0.2)
        np.testing.assert_array_equal(p1, p2)

    def test_goal_in_collision_raises(self):
        with self.assertRaises(PlanningError):
            plan_collision_free(FREE_A, COLLIDING, checker=self.checker, seed=0)

    def test_start_in_collision_raises(self):
        with self.assertRaises(PlanningError):
            plan_collision_free(COLLIDING, FREE_B, checker=self.checker, seed=0)

    def test_iteration_budget_exhaustion_raises(self):
        with self.assertRaises(PlanningError):
            plan_collision_free(FREE_A, FREE_B, checker=self.checker,
                                seed=0, step=0.2, max_iter=1)

    def test_parameter_validation(self):
        for kwargs in ({"step": 0.0}, {"max_iter": 0}, {"goal_bias": 1.5},
                       {"check_res": 0.0}):
            with self.assertRaises(ValueError):
                plan_collision_free(FREE_A, FREE_B, checker=self.checker, **kwargs)
        with self.assertRaises(ValueError):
            plan_collision_free(np.zeros(3), FREE_B, checker=self.checker)
        with self.assertRaises(ValueError):
            plan_collision_free([0.0, 10.0], FREE_B, checker=self.checker)  # over limit

class ShortcutTests(unittest.TestCase):
    def setUp(self):
        self.checker = CollisionChecker(PLANAR_XML)
        self.path = plan_collision_free(FREE_A, FREE_B, checker=self.checker,
                                        seed=0, step=0.2)

    def test_shortcut_stays_valid_and_shortens(self):
        short = shortcut_path(self.checker, self.path, seed=0)
        self.assertLessEqual(len(short), len(self.path))
        self.assertLessEqual(path_length(short), path_length(self.path) + 1e-9)
        np.testing.assert_allclose(short[0], self.path[0])
        np.testing.assert_allclose(short[-1], self.path[-1])
        self.assertTrue(_segments_free(self.checker, short))

    def test_shortcut_reproducible_with_seed(self):
        s1 = shortcut_path(self.checker, self.path, seed=3)
        s2 = shortcut_path(self.checker, self.path, seed=3)
        np.testing.assert_array_equal(s1, s2)

    def test_shortcut_validation(self):
        with self.assertRaises(ValueError):
            shortcut_path(self.checker, [FREE_A])
        with self.assertRaises(ValueError):
            shortcut_path(self.checker, self.path, iterations=-1)

class TimeParameterizationHandoffTests(unittest.TestCase):
    def test_rrt_path_feeds_time_parameterization(self):
        checker = CollisionChecker(PLANAR_XML)
        path = plan_collision_free(FREE_A, FREE_B, checker=checker, seed=0, step=0.2, check_res=0.02)
        path = shortcut_path(checker, path, seed=0, check_res=0.02)
        traj, method, reason = plan_detour_trajectory(path, checker, max_vel=2.0, max_acc=4.0)
        self.assertIsNone(reason)
        self.assertIn(method, ("spline", "stop"))
        self.assertIsNotNone(traj)
        assert traj is not None
        np.testing.assert_allclose(traj.q[0], path[0], atol=1e-9)
        np.testing.assert_allclose(traj.q[-1], path[-1], atol=1e-9)
        self.assertGreater(traj.duration, 0.0)
        self.assertLessEqual(np.abs(traj.qd).max(), 2.0 + 1e-6)
        self.assertTrue(np.all(traj.q >= checker.q_lo - 1e-9))
        self.assertTrue(np.all(traj.q <= checker.q_hi + 1e-9))
        self.assertFalse(any(checker.in_collision(q) for q in traj.q))

# ==========================================================================
# Obstacle avoidance
# ==========================================================================

SCENE = model_dir("xarm6") / "scene_obstacles.xml"
_MAX_VEL = np.deg2rad(90.0)
_MAX_ACC = 3.5
_SAMPLES = 21


def _key_qpos(model: mujoco.MjModel, name: str) -> np.ndarray:
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, name)
    if key_id < 0:
        raise ValueError(f"scene has no keyframe '{name}'")
    return model.key(key_id).qpos.copy()


def _straight_baseline(checker: CollisionChecker, q0: np.ndarray, q1: np.ndarray):
    states = np.linspace(0.0, 1.0, _SAMPLES)[:, None] * (q1 - q0) + q0
    hits = sum(checker.in_collision(q) for q in states)
    dists = [checker.min_distance(q) for q in states]
    finite = [d for d in dists if np.isfinite(d)]
    return hits, float(min(finite)) if finite else float("inf")


def _timed_trajectory(checker: CollisionChecker, path: np.ndarray):
    for method in ("spline", "stop"):
        traj = plan_joint_waypoints(path, max_vel=_MAX_VEL, max_acc=_MAX_ACC, method=method)
        if not any(checker.in_collision(q) for q in traj.q):
            return traj, method
    raise RuntimeError("timed trajectory leaves the collision-free path")


def _run_avoidance(robot: SimRobot, checker: CollisionChecker, *, seed: int = 0) -> dict:
    q_start = _key_qpos(robot.model, "start")
    q_goal = _key_qpos(robot.model, "goal")
    hits, _straight_min = _straight_baseline(checker, q_start, q_goal)
    waypoints = plan_collision_free(q_start, q_goal, checker=checker, seed=seed, step=0.15, max_iter=2000)
    short = shortcut_path(checker, waypoints, seed=seed)
    traj, _method = _timed_trajectory(checker, short)
    clearances = [checker.min_distance(q) for q in np.vstack([short, traj.q])]
    finite = [d for d in clearances if np.isfinite(d)]
    monitor = {"max_penetration": 0.0}

    def check_contacts() -> None:
        for contact in robot.data.contact:
            monitor["max_penetration"] = max(monitor["max_penetration"], -float(contact.dist))

    with robot.step_callback(check_contacts):
        robot.move_joints(q_start[: robot.n_arm], duration=1.5)
        robot.execute_trajectory(traj)

    error = float(np.max(np.abs(robot.get_joint_positions() - q_goal)))
    min_clearance = float(min(finite)) if finite else float("inf")
    return {
        "straight_blocked": hits > 0,
        "min_clearance_m": min_clearance,
        "max_penetration_m": monitor["max_penetration"],
        "final_error_rad": error,
        "success": bool(
            hits > 0 and min_clearance > 0.0 and monitor["max_penetration"] <= 1e-6 and error < 0.01
        ),
    }


class ObstacleSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_xml_path(str(SCENE))
        cls.checker = CollisionChecker(SCENE, safety_margin=0.0)

    @classmethod
    def tearDownClass(cls):
        cls.model = None
        cls.checker = None

    def test_obstacles_are_physical(self):
        for name in ("pillar_geom", "board_geom"):
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            self.assertGreaterEqual(gid, 0, name)
            self.assertNotEqual(int(self.model.geom_contype[gid]), 0)
            self.assertNotEqual(int(self.model.geom_conaffinity[gid]), 0)

    def test_keyframes_exist_and_are_free(self):
        q0 = _key_qpos(self.model, "start")
        q1 = _key_qpos(self.model, "goal")
        self.assertEqual(q0.shape, (6,))
        self.assertFalse(self.checker.in_collision(q0))
        self.assertFalse(self.checker.in_collision(q1))

    def test_straight_line_between_keyframes_is_blocked(self):
        q0 = _key_qpos(self.model, "start")
        q1 = _key_qpos(self.model, "goal")
        hits, min_dist = _straight_baseline(self.checker, q0, q1)
        self.assertGreater(hits, 0, "fixture broken: straight line no longer blocked")
        self.assertLess(min_dist, 0.0)


class AvoidancePlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_xml_path(str(SCENE))
        cls.checker = CollisionChecker(SCENE, safety_margin=0.002)
        cls.q0 = _key_qpos(cls.model, "start")
        cls.q1 = _key_qpos(cls.model, "goal")

    @classmethod
    def tearDownClass(cls):
        cls.model = None
        cls.checker = None

    def test_detour_waypoints_are_collision_free(self):
        path = plan_collision_free(self.q0, self.q1, checker=self.checker, seed=0, step=0.15)
        path = shortcut_path(self.checker, path, seed=0)
        np.testing.assert_allclose(path[0], self.q0)
        np.testing.assert_allclose(path[-1], self.q1)
        self.assertGreaterEqual(len(path), 3)
        for qa, qb in zip(path[:-1], path[1:], strict=True):
            for t in np.linspace(0.0, 1.0, 21):
                self.assertFalse(self.checker.in_collision(qa + t * (qb - qa)))

    def test_timed_trajectory_stays_on_valid_states(self):
        path = plan_collision_free(self.q0, self.q1, checker=self.checker, seed=0, step=0.15)
        path = shortcut_path(self.checker, path, seed=0)
        traj, method = _timed_trajectory(self.checker, path)
        self.assertIn(method, ("spline", "stop"))
        self.assertGreater(traj.duration, 0.0)
        self.assertFalse(any(self.checker.in_collision(q) for q in traj.q))


class AvoidanceExecutionTests(unittest.TestCase):
    def test_end_to_end_execution_without_penetration(self):
        checker = CollisionChecker(SCENE, safety_margin=0.002)
        with SimRobot(SCENE, viewer=False) as robot:
            metrics = _run_avoidance(robot, checker, seed=0)
        self.assertTrue(metrics["straight_blocked"])
        self.assertGreater(metrics["min_clearance_m"], 0.0)
        self.assertLessEqual(metrics["max_penetration_m"], 1e-6)
        self.assertLess(metrics["final_error_rad"], 0.01)
        self.assertTrue(metrics["success"])

    def test_second_seed_also_succeeds(self):
        checker = CollisionChecker(SCENE, safety_margin=0.002)
        with SimRobot(SCENE, viewer=False) as robot:
            metrics = _run_avoidance(robot, checker, seed=1)
        self.assertTrue(metrics["success"], metrics)


class P1PlanningAndCollisionTests(unittest.TestCase):
    def test_unlimited_arm_joint_limits_and_planning(self):
        xml = """<mujoco>
          <worldbody>
            <body pos="0 0 0.5">
              <joint name="j1" type="hinge" axis="0 0 1" limited="false"/>
              <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/>
              <body pos="0.2 0 0">
                <joint name="j2" type="hinge" axis="0 0 1" limited="false"/>
                <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/>
              </body>
            </body>
          </worldbody>
          <actuator>
            <position name="a1" joint="j1"/>
            <position name="a2" joint="j2"/>
          </actuator>
        </mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
        n_arm, lo, hi = arm_joint_limits(model)
        self.assertEqual(n_arm, 2)
        self.assertTrue(np.all(np.isneginf(lo)))
        self.assertTrue(np.all(np.isposinf(hi)))
        checker = CollisionChecker(xml)
        path = plan_collision_free([0.0, 0.0], [1.2, -0.8], checker=checker, seed=0)
        np.testing.assert_allclose(path[0], [0.0, 0.0])
        np.testing.assert_allclose(path[-1], [1.2, -0.8])

    def test_safety_margin_exceeding_query_margin_is_rejected(self):
        checker = CollisionChecker(PLANAR_XML, safety_margin=0.0, query_margin=0.05)
        for bad_margin in (-1e-4, 0.06, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                checker.in_collision(NEAR_MISS, safety_margin=bad_margin)
            with self.assertRaises(ValueError):
                plan_collision_free(NEAR_MISS, [0.5, 0.5], checker=checker, safety_margin=bad_margin)
            with self.assertRaises(ValueError):
                shortcut_path(checker, [NEAR_MISS, [0.5, 0.5]], safety_margin=bad_margin)

    def test_intra_gripper_filter_and_initial_keyframe_non_arm_sync(self):
        for model_name in ("xarm6_with_gripper", "xarm6_with_robotiq_2f_85", "xarm6_with_robotiq_2f_140"):
            with self.subTest(model=model_name):
                default_checker = CollisionChecker(model_name, ignore_pairs=[("link_base", "world")])
                strict_checker = CollisionChecker(
                    model_name, ignore_pairs=[("link_base", "world")], ignore_intra_gripper=False
                )
                ready = default_checker.data.qpos[:default_checker.n_arm_qpos].copy()
                self.assertFalse(default_checker.in_collision(ready, safety_margin=0.02))
                self.assertTrue(strict_checker.in_collision(ready, safety_margin=0.02))

        from ufactory_mujoco.compose import initial_keyframe
        from ufactory_mujoco.config import load_task_config

        cfg = load_task_config(preset=("pick_place", "xarm6"), overrides={"gripper": "bio_gripper_g2"})
        spec = cfg.scene_spec()
        checker = CollisionChecker(spec)
        kid = initial_keyframe(checker.model)
        self.assertGreaterEqual(kid, 0)
        # Bio G2 non-arm fingers follow initial_keyframe open state, while cube keeps qpos0.
        cube_jnt = mujoco.mj_name2id(checker.model, mujoco.mjtObj.mjOBJ_JOINT, "cube")
        cube_adr = int(checker.model.jnt_qposadr[cube_jnt])
        np.testing.assert_allclose(
            checker.data.qpos[cube_adr:cube_adr + 7],
            checker.model.qpos0[cube_adr:cube_adr + 7],
            atol=1e-12,
        )
        np.testing.assert_allclose(checker.data.qpos[6:8], checker.model.key_qpos[kid, 6:8], atol=1e-12)

    def test_shortcut_path_rejects_invalid_check_res(self):
        checker = CollisionChecker(PLANAR_XML)
        for bad_res in (0.0, -0.05, float("nan"), float("inf"), True):
            with self.subTest(check_res=bad_res), self.assertRaises(ValueError):
                shortcut_path(checker, [[-1.0, 0.0], [1.0, 0.0]], check_res=bad_res)

    def test_collision_and_distance_single_forward_and_semantics(self):
        from unittest.mock import patch

        checker = CollisionChecker(PLANAR_XML, query_margin=0.05)

        # Single mj_collision for _collision_and_distance vs two for separate calls, with zero mj_forward.
        with (
            patch.object(mujoco, "mj_collision", wraps=mujoco.mj_collision) as col_mock,
            patch.object(mujoco, "mj_forward", wraps=mujoco.mj_forward) as fwd_mock,
        ):
            col_comb, dist_comb = checker.collision_and_distance(NEAR_MISS)
            n_combined = col_mock.call_count
            col_mock.reset_mock()
            col_sep = checker.in_collision(NEAR_MISS)
            dist_sep = checker.min_distance(NEAR_MISS)
            n_separate = col_mock.call_count
            n_fwd = fwd_mock.call_count
        self.assertEqual(n_fwd, 0)
        self.assertEqual(n_combined, 1)
        self.assertEqual(n_separate, 2)
        self.assertEqual((col_comb, dist_comb), (col_sep, dist_sep))
        self.assertGreater(dist_comb, 0.0)
        self.assertLess(dist_comb, checker.query_margin)

        # Strict < margin boundary: dist == safety_margin is NOT colliding.
        self.assertEqual(checker.collision_and_distance(NEAR_MISS, safety_margin=dist_comb), (False, dist_comb))
        if dist_comb + 1e-6 <= checker.query_margin:
            self.assertEqual(
                checker.collision_and_distance(NEAR_MISS, safety_margin=dist_comb + 1e-6),
                (True, dist_comb),
            )

        # Empty contact set returns (False, inf).
        col_far, dist_far = checker.collision_and_distance([-1.5, -1.0])
        self.assertFalse(col_far)
        self.assertEqual(dist_far, float("inf"))

        # Intra-gripper ignore filter matches separate calls; non-arm change is not stale-cached.
        g2_checker = CollisionChecker("xarm6_with_gripper", ignore_pairs=[("link_base", "world")])
        ready = g2_checker.data.qpos[:g2_checker.n_arm_qpos].copy()
        self.assertEqual(
            g2_checker.collision_and_distance(ready, safety_margin=0.01),
            (g2_checker.in_collision(ready, safety_margin=0.01), g2_checker.min_distance(ready)),
        )
        strict_g2 = CollisionChecker(
            "xarm6_with_gripper",
            ignore_pairs=[("link_base", "world")],
            ignore_intra_gripper=False,
        )
        res_open = strict_g2.collision_and_distance(ready, safety_margin=0.01)
        tail = strict_g2.data.qpos[strict_g2.n_arm_qpos:].copy()
        strict_g2.data.qpos[strict_g2.n_arm_qpos:] = np.full_like(tail, 0.85)
        mujoco.mj_forward(strict_g2.model, strict_g2.data)
        res_closed = strict_g2.collision_and_distance(ready, safety_margin=0.01)
        self.assertEqual(
            res_closed,
            (strict_g2.in_collision(ready, safety_margin=0.01), strict_g2.min_distance(ready)),
        )
        self.assertNotEqual(res_open, res_closed)


class CollisionAndPlanningHardeningTests(unittest.TestCase):
    """Regression coverage for P0-P2 collision, adaptive edge, native filter, cache, and clearance fixes."""

    def test_p0_multiccd_grazing_poses_match_exact_geom_distance(self):
        checker = CollisionChecker(SCENE, safety_margin=0.0, query_margin=0.05)
        self.assertTrue(bool(checker.model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_MULTICCD))

        q_pen = np.array([0.811, -0.578, -1.0, 0.9, 0.5, 0.0])
        col0, dist0 = checker.collision_and_distance(q_pen, safety_margin=0.0)
        self.assertTrue(col0)
        self.assertTrue(checker.in_collision(q_pen, safety_margin=0.0))
        self.assertLess(dist0, -2.5e-4)

        q_near = np.array([0.811, -0.5835, -1.0, 0.9, 0.5, 0.0])
        col2, dist2 = checker.collision_and_distance(q_near, safety_margin=0.002)
        self.assertTrue(col2)
        self.assertTrue(checker.in_collision(q_near, safety_margin=0.002))
        self.assertAlmostEqual(dist2 * 1000.0, 1.765, delta=0.01)

    def test_p0_body_margin_refreshed_and_pairwise_window_not_doubled(self):
        q_start = _key_qpos(mujoco.MjModel.from_xml_path(str(SCENE)), "start")
        checker = CollisionChecker(SCENE, safety_margin=0.04, query_margin=0.05)
        self.assertTrue(np.any(checker.model.body_margin > 0.0))
        col, dist = checker.collision_and_distance(q_start)
        self.assertTrue(col)
        self.assertAlmostEqual(dist * 1000.0, 38.2875, delta=0.02)

        # Declared 30 mm window must not report the 38.287 mm pair or the 85.239 mm board pair.
        narrow = CollisionChecker(SCENE, safety_margin=0.0, query_margin=0.03)
        self.assertEqual(narrow.min_distance(q_start), float("inf"))

    def test_p0_short_edge_interior_collision_is_detected_by_adaptive_bisection(self):
        checker = CollisionChecker(SCENE, safety_margin=0.0, query_margin=0.05)
        qa = np.array([0.810, -0.5787, -1.0, 0.9, 0.5, 0.0])
        qb = qa.copy()
        qb[0] = 0.829  # 0.019 rad < _CHECK_RES=0.02 rad
        qm = 0.5 * (qa + qb)
        self.assertFalse(checker.in_collision(qa))
        self.assertFalse(checker.in_collision(qb))
        self.assertTrue(checker.in_collision(qm))
        self.assertFalse(_edge_free(checker, qa, qb, _CHECK_RES, 0.0))

        path, reason = plan_segment(qa, qb, checker, seed=0)
        self.assertIsNone(reason)
        self.assertGreater(path.shape[0], 2)

    def test_p1_native_filtering_avoids_ignored_contacts_for_spec_and_model(self):
        from ufactory_mujoco.config import load_task_config

        for preset, factory in (
            (("pick_place", "xarm6"), make_checker),
            (("box_pack", "xarm6"), make_box_pack_checker),
        ):
            cfg = load_task_config(preset=preset)
            for label, scene_in in (("spec", cfg.scene_spec()), ("model", cfg.scene_spec().compile())):
                with self.subTest(preset=preset, kind=label):
                    ch = factory(scene_in)
                    q_ready = ch.data.qpos[:ch.n_arm_qpos].copy()
                    self.assertFalse(ch.in_collision(q_ready))
                    self.assertEqual(ch.data.ncon, 0)

    def test_p1_shortcut_path_caches_edges_without_duplicate_checks(self):
        import ufactory_mujoco.planning as pl

        checker = CollisionChecker(SCENE, safety_margin=0.002)
        m = mujoco.MjModel.from_xml_path(str(SCENE))
        q0, q1 = _key_qpos(m, "start"), _key_qpos(m, "goal")
        rrt = plan_collision_free(q0, q1, checker=checker, seed=0, step=0.15)
        seen_edges: list[tuple[bytes, bytes]] = []
        orig = pl._edge_free

        def spy_edge(ch, qa, qb, res, margin):
            key = pl._edge_key(np.asarray(qa, dtype=float), np.asarray(qb, dtype=float))
            seen_edges.append(key)
            return orig(ch, qa, qb, res, margin)

        with patch.object(pl, "_edge_free", side_effect=spy_edge):
            short = shortcut_path(checker, rrt, seed=0)
        self.assertEqual(len(seen_edges), len(set(seen_edges)))
        self.assertLessEqual(len(short), len(rrt))

    def test_p1_boolean_query_uses_narrow_window_without_far_candidates(self):
        checker = CollisionChecker(SCENE, safety_margin=0.002, query_margin=0.05)
        q_start = _key_qpos(mujoco.MjModel.from_xml_path(str(SCENE)), "start")
        # Nearest pair at start is 38.287 mm; boolean query at 2 mm must generate 0 contacts.
        self.assertFalse(checker.in_collision(q_start))
        self.assertEqual(checker.data.ncon, 0)
        # Distance query still restores full 50 mm window and reports exact 38.287 mm.
        self.assertAlmostEqual(checker.min_distance(q_start) * 1000.0, 38.2875, delta=0.02)

    def test_p2_clearance_gradient_and_optimize_path_clearance(self):
        checker = CollisionChecker(SCENE, safety_margin=0.0, query_margin=0.05)
        m = mujoco.MjModel.from_xml_path(str(SCENE))
        q0, q1 = _key_qpos(m, "start"), _key_qpos(m, "goal")

        # Finite-difference check on clearance_gradient at a single-active-pair pose.
        q_probe = np.array([0.811, -0.5835, -1.0, 0.9, 0.5, 0.0])
        d0, grad = checker.clearance_gradient(q_probe, target_clearance=0.005)
        eps = 1e-6
        fd = np.zeros(6)
        for j in range(6):
            qp = q_probe.copy()
            qp[j] += eps
            qm = q_probe.copy()
            qm[j] -= eps
            fd[j] = (checker.min_distance(qp) - checker.min_distance(qm)) / (2.0 * eps)
        expected_grad = (0.005 - d0) * fd
        np.testing.assert_allclose(grad, expected_grad, atol=1e-4)

        rrt = plan_collision_free(q0, q1, checker=checker, seed=3, step=0.15)
        short = shortcut_path(checker, rrt, seed=3)
        opt = optimize_path_clearance(checker, short, target_clearance=0.02)

        def dense_min(path: np.ndarray) -> float:
            dmin = float("inf")
            for a, b in zip(path[:-1], path[1:], strict=True):
                n = max(int(np.ceil(np.linalg.norm(b - a) / 0.005)), 1)
                for t in np.linspace(0.0, 1.0, n + 1):
                    dmin = min(dmin, checker.min_distance(a + float(t) * (b - a)))
            return dmin

        before_mm = dense_min(short) * 1000.0
        after_mm = dense_min(opt) * 1000.0
        self.assertLess(before_mm, 1.0)
        self.assertGreater(after_mm, 6.0)
        np.testing.assert_allclose(opt[0], q0)
        np.testing.assert_allclose(opt[-1], q1)
        for a, b in zip(opt[:-1], opt[1:], strict=True):
            self.assertTrue(_edge_free(checker, a, b, 0.02, 0.0))

        guarded = shortcut_path(checker, rrt, seed=3, min_clearance=0.0015)
        self.assertGreaterEqual(dense_min(guarded) * 1000.0, 1.5 - 1e-2)

if __name__ == "__main__":
    unittest.main()
