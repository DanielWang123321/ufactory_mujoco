"""Pick-and-place and box-packing task geometry, preflight checks, and detours.

Waypoint IK and height probes use ``robot.eval_data`` and never step physics;
``_close_until_contact`` steps the simulation while closing the gripper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from .calibration import apply_calibration_to_model
from .kinematics import fk_pose, solve_ik_trajectory, tcp_line_targets
from .planning import CollisionChecker, PlanningError, plan_collision_free

if TYPE_CHECKING:
    from .sim_robot import SimRobot

GRIP_DOWN_QUAT = np.array([0.0, 1.0, 0.0, 0.0])

# Phase names are report data keys (approach, close/grasp, lift, transport, place/release,
# return); they stay unchanged so existing reports and tooling keep matching.
PHASES = ("接近", "闭合", "抬起", "运送", "放置", "回位")
# Body names; cube stands are world geoms and stay checked.
_IGNORED_BODIES = ("cube",)
_BOX_PACK_PREFIXES = ("cube",)
_BASE_BODIES = ("link_base",)
_FINGER_PAIR = ("uflite_finger1", "uflite_finger2")
_CHECK_RES = 0.02
# Waypoints of one SimRobot.move_tcp straight line (its default ``steps``).
_LINE_STEPS = 50


def _close_until_contact(robot, object_body: str, gap_m: float, *, hold_s: float = 0.2) -> float:
    """Command ``gap_m`` and shrink it until both pads touch, then hold ``hold_s`` to build the pinch.

    Returns as soon as the grasp holds instead of after a fixed wait. Raises ``GraspError``
    when the pads never touch, so the caller does not lift.
    """
    spec = getattr(robot, "_gripper_spec", None)
    min_gap = float(spec.closed_gap_m) if spec is not None else 0.0
    gap = gap_m

    def touching() -> bool:
        return robot.bilateral_finger_contact(object_body)

    robot.set_gripper_gap(gap)
    robot.settle_until(touching, 2.5)
    while not touching() and gap > min_gap:
        gap = max(min_gap, gap - 0.002)
        robot.set_gripper_gap(gap)
        robot.settle_until(touching, 0.3)
    robot.settle(hold_s)
    robot.require_bilateral_contact(object_body)
    return gap


def _flange_tcp_offset(robot: SimRobot, x: float, y: float, lift_z: float) -> tuple[float, np.ndarray]:
    """Solve a grip-down pose above ``(x, y)`` and return the TCP-minus-flange z offset and its joints."""
    q_seed, ok = robot.solve_tcp([x, y, lift_z + 0.15], GRIP_DOWN_QUAT, q_init=robot.model.qpos0.copy())
    if not ok:  # a long tool (Robotiq 2F-140) cannot reach 150 mm higher; seed at the lift height
        q_seed, ok = robot.solve_tcp([x, y, lift_z], GRIP_DOWN_QUAT, q_init=robot.model.qpos0.copy())
    if not ok:
        raise RuntimeError("IK failed while reaching the seed pose")
    q, ok = robot.solve_tcp([x, y, lift_z], GRIP_DOWN_QUAT, q_init=q_seed)
    if not ok:
        raise RuntimeError("IK failed while measuring the flange->TCP offset")
    robot.eval_data.qpos[:] = q
    mujoco.mj_forward(robot.model, robot.eval_data)
    site_id = robot._site
    z_axis = robot.eval_data.site_xmat[site_id].reshape(3, 3)[:, 2]
    if float(z_axis @ np.array([0.0, 0.0, -1.0])) < 0.999:
        raise RuntimeError(f"TCP is not gripper-down (site z-axis {z_axis})")
    tcp_z = float(robot.eval_data.site_xpos[site_id][2])
    link_name = f"link{robot.n_arm}"
    link_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, link_name)
    flange_z = float(robot.eval_data.body(link_id).xpos[2])
    return tcp_z - flange_z, q


def _deploy_pose(robot: SimRobot, x: float, y: float, lift_z: float, q: np.ndarray) -> np.ndarray:
    """Joint pose with the TCP at ``(x, y, lift_z)``, seeded from ``q``."""
    q_home, ok = robot.solve_tcp([x, y, lift_z], GRIP_DOWN_QUAT, q_init=q)
    if not ok:
        raise RuntimeError("IK failed while solving the deployment pose")
    return q_home


def scene_table_z(model: mujoco.MjModel) -> float:
    """Height of the scene's table (its ``floor`` plane) in the arm base frame.

    0 for an arm standing on the table, minus the plate thickness for an arm on its base plate.
    Task heights count from it.
    """
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    return float(model.geom_pos[floor, 2]) if floor >= 0 else 0.0


def tcp_task_heights(robot: SimRobot, task) -> tuple[dict[str, float], np.ndarray]:
    """Task TCP heights in the base frame: the table-relative flange heights, shifted by the
    table height and the measured flange-to-TCP offset."""
    cube_x, cube_y = task.cube_xy
    off, q = _flange_tcp_offset(robot, cube_x, cube_y, task.lift_z_m)
    table = scene_table_z(robot.model)
    heights = {
        "grasp_z": task.flange_grasp_z_m + table + off,
        "pre_grasp_z": task.flange_grasp_z_m + table + task.approach_m + off,
        "lift_z": task.lift_z_m + table + off,
    }
    return heights, _deploy_pose(robot, cube_x, cube_y, heights["lift_z"], q)


def _cube_rest_z(robot: SimRobot, cube_name: str = "cube_0") -> float:
    joint_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_JOINT, cube_name)
    if joint_id < 0:
        raise ValueError(f"Scene has no {cube_name!r} joint; load a box-pack scene")
    return float(robot.model.qpos0[int(robot.model.jnt_qposadr[joint_id]) + 2])


def box_task_heights(robot: SimRobot, task) -> tuple[dict[str, float], np.ndarray]:
    """Task TCP heights in the base frame: the table-relative flange heights and rim, shifted by
    the table height and the measured flange-to-TCP offset."""
    cx, cy = task.box_center_xy
    off, q = _flange_tcp_offset(robot, cx, cy, task.lift_z_m)
    table = scene_table_z(robot.model)
    grasp_z = task.flange_grasp_z_m + table + off
    heights = {
        "grasp_z": grasp_z,
        "pre_grasp_z": grasp_z + task.approach_m,
        "lift_z": task.lift_z_m + table + off,
        "release_z": (task.box_rim_z_m + table + task.release_above_rim_m + task.cube_half_m
                      + (grasp_z - _cube_rest_z(robot))),
    }
    return heights, _deploy_pose(robot, cx, cy, heights["lift_z"], q)


def cube_box_margin(task, pos: np.ndarray, quat: np.ndarray, table_z: float = 0.0) -> float:
    """Signed clearance (m) of the cube's collision bounds inside the box standing at ``table_z``."""
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, np.asarray(quat, dtype=float))
    ext = np.abs(rot.reshape(3, 3)) @ np.full(3, task.cube_half_m)
    cx, cy = task.box_center_xy
    hx, hy = task.box_inner_half_xy
    z = pos[2] - table_z
    return min(
        hx - (abs(pos[0] - cx) + ext[0]),
        hy - (abs(pos[1] - cy) + ext[1]),
        (z - ext[2]) - task.box_floor_m,
        task.box_rim_z_m - (z + ext[2]),
    )


@dataclass
class PhaseResult:
    """Preflight result for one task phase: name, ``ok``/``fail`` status and failure reason."""
    name: str
    status: str
    reason: str | None = None


@dataclass
class SegmentPlan:
    """One arm motion. ``detour`` is true when RRT replaced the straight line."""

    phase: str
    waypoints: np.ndarray
    detour: bool
    reason: str | None = None


@dataclass
class PreflightReport:
    """Overall preflight verdict, per-phase results and the planned arm segments."""
    ok: bool
    phases: list[PhaseResult]
    segments: dict[str, SegmentPlan] = field(default_factory=dict)

    def as_dict(self, mode: str) -> dict:
        """JSON-ready summary of the verdict and phases for report ``mode``."""
        return {
            "mode": mode,
            "ok": self.ok,
            "phases": [
                {"name": phase.name, "status": phase.status, "reason": phase.reason}
                for phase in self.phases
            ],
        }


def _within_limits(q: np.ndarray, checker: CollisionChecker) -> bool:
    return bool(np.all(q >= checker.q_lo - 1e-9) and np.all(q <= checker.q_hi + 1e-9))


def _segment_blocked(checker: CollisionChecker, q0: np.ndarray, q1: np.ndarray) -> bool:
    dist = float(np.linalg.norm(q1 - q0))
    n = max(int(np.ceil(dist / _CHECK_RES)), 1)
    for t in np.linspace(0.0, 1.0, n + 1):
        if checker.in_collision(q0 + t * (q1 - q0)):
            return True
    return False


def plan_segment(q0: np.ndarray, q1: np.ndarray, checker: CollisionChecker, *,
                 seed: int = 0) -> tuple[np.ndarray, str | None]:
    """Return arm waypoints and a failure reason."""
    q0 = np.asarray(q0, dtype=float).reshape(-1)
    q1 = np.asarray(q1, dtype=float).reshape(-1)
    ends = np.vstack((q0, q1))
    if not _within_limits(q0, checker) or not _within_limits(q1, checker):
        return ends, "joint_limit"
    if checker.in_collision(q0) or checker.in_collision(q1):
        return ends, "collision"
    if not _segment_blocked(checker, q0, q1):
        return ends, None
    try:
        path = plan_collision_free(q0, q1, checker=checker, seed=seed)
    except PlanningError:
        return ends, "collision"
    return path, None


def plan_line_segment(q0: np.ndarray, q1: np.ndarray, checker: CollisionChecker, line: np.ndarray | None, *,
                      seed: int = 0) -> tuple[np.ndarray, str | None, bool]:
    """Check a segment the executor runs as a TCP straight line; return ``(waypoints, reason, detour)``.

    ``line`` holds the arm joints along that line (``tcp_line_path``), ``None`` when IK fails on it.
    A clear line keeps the two end points. A blocked or unreachable line becomes a joint-space move
    (``detour``): the joint straight line when it is free, else a planned path.
    """
    q0 = np.asarray(q0, dtype=float).reshape(-1)
    q1 = np.asarray(q1, dtype=float).reshape(-1)
    ends = np.vstack((q0, q1))
    if not _within_limits(q0, checker) or not _within_limits(q1, checker):
        return ends, "joint_limit", False
    if checker.in_collision(q0) or checker.in_collision(q1):
        return ends, "collision", False
    if line is not None and all(_within_limits(q, checker) for q in line) and not any(
            _segment_blocked(checker, qa, qb) for qa, qb in zip(line[:-1], line[1:], strict=True)):
        return ends, None, False
    if not _segment_blocked(checker, q0, q1):
        return ends, None, True
    try:
        path = plan_collision_free(q0, q1, checker=checker, seed=seed)
    except PlanningError:
        return ends, "collision", False
    return path, None, True


def tcp_line_path(robot, base_qpos: np.ndarray, q0: np.ndarray, q1: np.ndarray, *,
                  steps: int = _LINE_STEPS) -> np.ndarray | None:
    """Arm joints along the TCP straight line ``SimRobot.move_tcp`` runs from ``q0``'s pose to ``q1``'s
    position with the grip-down orientation (its waypoints and IK), ``q0`` first; ``None`` when IK fails.

    ``base_qpos`` fills the non-arm joints. Uses ``robot.eval_data`` and restores it.
    """
    n = robot.n_arm
    model, data = robot.model, robot.eval_data
    site = robot._tcp_site_name()
    saved = data.qpos.copy()
    try:
        full0 = np.asarray(base_qpos, dtype=float).copy()
        full0[:n] = q0
        pos0, quat0 = fk_pose(model, data, site, full0)
        full1 = full0.copy()
        full1[:n] = q1
        pos1, _ = fk_pose(model, data, site, full1)
        waypoints, quats = tcp_line_targets(pos0, quat0, pos1, GRIP_DOWN_QUAT, steps)
        q_traj, ok = solve_ik_trajectory(model, data, site, waypoints, quats, full0)
    finally:
        data.qpos[:] = saved
        mujoco.mj_forward(model, data)
    if not ok:
        return None
    return np.vstack((np.asarray(q0, dtype=float)[None, :n], q_traj[:, :n]))


def _finger_pairs(names: set[str]) -> list[tuple[str, str]]:
    if all(name in names for name in _FINGER_PAIR):
        return [_FINGER_PAIR]
    return []


def _base_world_pairs(names: set[str]) -> list[tuple[str, str]]:
    return [(base_name, "world") for base_name in _BASE_BODIES if base_name in names]


def make_checker(scene) -> CollisionChecker:
    """Penetration-only checker that checks floor contacts while ignoring base-floor, cube, and finger pair."""
    checker = CollisionChecker(scene, safety_margin=0.0, query_margin=0.01)
    names = {checker.model.body(i).name for i in range(checker.model.nbody)}
    checker.add_ignore_pairs([*_finger_pairs(names), *_base_world_pairs(names)])
    checker.add_ignore_bodies(_IGNORED_BODIES)
    return checker


def make_box_pack_checker(scene) -> CollisionChecker:
    """Penetration-only checker: feed props and base-floor ignored, floor and pack box are checked."""
    checker = CollisionChecker(scene, safety_margin=0.0, query_margin=0.01)
    names = {checker.model.body(i).name for i in range(checker.model.nbody)}
    checker.add_ignore_pairs([*_finger_pairs(names), *_base_world_pairs(names)])
    checker.add_ignore_bodies([n for n in names if n.startswith(_BOX_PACK_PREFIXES)])
    return checker


def _ik_full(robot, pos: np.ndarray, q_init: np.ndarray) -> np.ndarray | None:
    q, ok = robot.solve_tcp(pos, GRIP_DOWN_QUAT, q_init=q_init)
    if not ok:
        return None
    return np.asarray(q, dtype=float)


def _phase(name: str, reasons: list[str | None]) -> PhaseResult:
    for reason in reasons:
        if reason is not None:
            return PhaseResult(name, "fail", reason)
    return PhaseResult(name, "ok", None)


def _check_grasp_phase(name: str, spec, grasp_gap_m: float, *, allow_vacuum: bool) -> PhaseResult:
    """Validate gripper compatibility and target gap for the grasp/close phase."""
    if allow_vacuum and spec is not None and spec.kind == "vacuum":
        return PhaseResult(name, "ok", None)  # suction on, no jaw gap to check
    if spec is None or spec.kind != "jaw":
        return PhaseResult(name, "fail", "unsupported_gripper")
    if not spec.closed_gap_m - 1e-9 <= grasp_gap_m <= spec.open_gap_m + 1e-9:
        return PhaseResult(name, "fail", "grasp_gap")
    return PhaseResult(name, "ok", None)


def _connect(phase: str, pairs: list[tuple[str, np.ndarray, np.ndarray]],
             checker: CollisionChecker, segments: dict[str, SegmentPlan], line=None) -> list[str | None]:
    """Plan ``pairs``. ``line(q0, q1)`` gives the joints along a TCP straight line; deploy moves
    (``approach_deploy*``) are joint moves and keep the joint straight-line check."""
    reasons = []
    for name, q0, q1 in pairs:
        if line is None or name.startswith("approach_deploy"):
            waypoints, reason = plan_segment(q0, q1, checker)
            detour = waypoints.shape[0] > 2
        else:
            waypoints, reason, detour = plan_line_segment(q0, q1, checker, line(q0, q1))
        segments[name] = SegmentPlan(phase, waypoints, detour, reason)
        reasons.append(reason)
    return reasons


def preflight_pick_place(robot, config, *, checker: CollisionChecker | None = None) -> PreflightReport:
    """Plan one pick-and-place cycle and check it without stepping physics."""
    task = config.pick_place
    checker = make_checker(config.scene_spec()) if checker is None else checker
    calib = getattr(robot, "calibration", None)
    if calib is not None:
        apply_calibration_to_model(checker.model, calib, checker.data)
    try:
        heights, q_home_full = tcp_task_heights(robot, task)
    except RuntimeError:
        ordered = [PhaseResult(name, "fail", "ik") for name in PHASES]
        return PreflightReport(False, ordered, {})
    q_home = np.asarray(q_home_full[:robot.n_arm], dtype=float)
    q_now = np.asarray(robot.get_joint_positions(), dtype=float)

    def line(q0, q1):
        return tcp_line_path(robot, q_home_full, q0, q1)

    def pose(xy, z, seed_full):
        solved = _ik_full(robot, np.array([xy[0], xy[1], z], dtype=float), seed_full)
        if solved is None:
            return None
        return solved

    cube_xy = np.asarray(task.cube_xy, dtype=float)
    target_xy = np.asarray(task.target_xy, dtype=float)
    segments: dict[str, SegmentPlan] = {}
    phases: list[PhaseResult] = []

    pre = pose(cube_xy, heights["pre_grasp_z"], q_home_full)
    grasp = pose(cube_xy, heights["grasp_z"], q_home_full if pre is None else pre)
    lift = pose(cube_xy, heights["lift_z"], q_home_full)
    above = pose(target_xy, heights["lift_z"], q_home_full)
    place = pose(target_xy, heights["grasp_z"], q_home_full if above is None else above)

    approach_reasons: list[str | None] = []
    if pre is None or grasp is None:
        approach_reasons.append("ik")
    else:
        approach_reasons.extend(_connect("接近", [
            ("approach_deploy", q_now, q_home),
            ("approach_pre", q_home, pre[:robot.n_arm]),
            ("approach_grasp", pre[:robot.n_arm], grasp[:robot.n_arm]),
        ], checker, segments, line))
    phases.append(_phase("接近", approach_reasons))

    spec = robot._gripper_spec
    phases.append(_check_grasp_phase("闭合", spec, task.grasp_gap_m, allow_vacuum=True))

    def motion(name: str, q0, q1) -> None:
        if q0 is None or q1 is None:
            phases.append(PhaseResult(name, "fail", "ik"))
            return
        reasons = _connect(name, [(name, q0, q1)], checker, segments, line)
        phases.append(_phase(name, reasons))

    motion("抬起", None if grasp is None else grasp[:robot.n_arm],
           None if lift is None else lift[:robot.n_arm])
    motion("运送", None if lift is None else lift[:robot.n_arm],
           None if above is None else above[:robot.n_arm])
    motion("放置", None if above is None else above[:robot.n_arm],
           None if place is None else place[:robot.n_arm])

    return_reasons: list[str | None] = []
    if place is None or above is None:
        return_reasons.append("ik")
    else:
        return_reasons.extend(_connect("回位", [
            ("return_up", place[:robot.n_arm], above[:robot.n_arm]),
            ("return_home", above[:robot.n_arm], q_home),
        ], checker, segments, line))
    phases.append(_phase("回位", return_reasons))

    ordered = []
    by_name = {phase.name: phase for phase in phases}
    for name in PHASES:
        ordered.append(by_name[name])
    return PreflightReport(all(phase.status == "ok" for phase in ordered), ordered, segments)


def _drop_in_box(task, xy: np.ndarray) -> bool:
    """Drop point must place the cube footprint inside the box interior."""
    cx, cy = task.box_center_xy
    hx, hy = task.box_inner_half_xy
    return (abs(float(xy[0]) - cx) + task.cube_half_m <= hx + 1e-9
            and abs(float(xy[1]) - cy) + task.cube_half_m <= hy + 1e-9)


def preflight_box_pack(robot, config, cycles: int = 1, *, checker: CollisionChecker | None = None) -> PreflightReport:
    """Plan ``cycles`` box-pack cycles and check them without stepping physics."""
    task = config.box_pack
    n_blocks = len(task.feed_xy)
    if not 1 <= cycles <= n_blocks:
        raise ValueError(f"cycles must be within 1..{n_blocks}, got {cycles}")
    checker = make_box_pack_checker(config.scene_spec()) if checker is None else checker
    calib = getattr(robot, "calibration", None)
    if calib is not None:
        apply_calibration_to_model(checker.model, calib, checker.data)
    try:
        heights, q_home_full = box_task_heights(robot, task)
    except RuntimeError:
        heights, q_home_full = None, None
    n_arm = robot.n_arm

    def pose(xy, z, seed_full):
        if heights is None:
            return None
        return _ik_full(robot, np.array([xy[0], xy[1], z], dtype=float), seed_full)

    def line(q0, q1):
        return tcp_line_path(robot, q_home_full, q0, q1)

    segments: dict[str, SegmentPlan] = {}
    phases: list[PhaseResult] = []
    spec = robot._gripper_spec
    q_prev = np.asarray(robot.get_joint_positions(), dtype=float)

    for i in range(cycles):
        tag = f"#{i + 1}"
        feed = np.asarray(task.feed_xy[i], dtype=float)
        drop = np.asarray(task.drop_xy[i], dtype=float)
        if heights is None:
            home = pre = grasp = above = release = None
        else:
            home = pose(feed, heights["lift_z"], q_home_full)
            pre = pose(feed, heights["pre_grasp_z"], q_home_full if home is None else home)
            grasp = pose(feed, heights["grasp_z"], q_home_full if pre is None else pre)
            above = pose(drop, heights["lift_z"], q_home_full)
            release = pose(drop, heights["release_z"],
                           q_home_full if above is None else above)

        approach_reasons: list[str | None] = []
        if home is None or pre is None or grasp is None:
            approach_reasons.append("ik")
        else:
            approach_reasons.extend(_connect("接近", [
                (f"approach_deploy{tag}", q_prev, home[:n_arm]),
                (f"approach_pre{tag}", home[:n_arm], pre[:n_arm]),
                (f"approach_grasp{tag}", pre[:n_arm], grasp[:n_arm]),
            ], checker, segments, line))
        phases.append(_phase(f"接近{tag}", approach_reasons))

        phases.append(_check_grasp_phase(f"抓取{tag}", spec, task.grasp_gap_m, allow_vacuum=False))

        def motion(name: str, q0, q1) -> None:
            if q0 is None or q1 is None:
                phases.append(PhaseResult(f"{name}{tag}", "fail", "ik"))
                return
            reasons = _connect(name, [(f"{name}{tag}", q0, q1)], checker, segments, line)
            phases.append(_phase(f"{name}{tag}", reasons))

        motion("抬起", None if grasp is None else grasp[:n_arm],
               None if home is None else home[:n_arm])
        motion("运送", None if home is None else home[:n_arm],
               None if above is None else above[:n_arm])

        release_reasons: list[str | None] = []
        if above is None or release is None:
            release_reasons.append("ik")
        else:
            release_reasons.extend(_connect("释放", [
                (f"释放{tag}", above[:n_arm], release[:n_arm]),
            ], checker, segments, line))
        if not _drop_in_box(task, drop):
            release_reasons.append("out_of_box")
        phases.append(_phase(f"释放{tag}", release_reasons))

        return_reasons: list[str | None] = []
        if release is None or above is None or home is None:
            return_reasons.append("ik")
        else:
            return_reasons.extend(_connect("回位", [
                (f"return_up{tag}", release[:n_arm], above[:n_arm]),
                (f"return_home{tag}", above[:n_arm], home[:n_arm]),
            ], checker, segments, line))
        phases.append(_phase(f"回位{tag}", return_reasons))

        if home is not None:
            q_prev = home[:n_arm]

    return PreflightReport(all(phase.status == "ok" for phase in phases), phases, segments)
