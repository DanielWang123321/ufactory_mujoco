"""Pick-and-place and box-packing task geometry, trajectory checks, and detours.

Waypoint IK and height probes use ``robot.eval_data`` and never step physics.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np

from .calibration import apply_calibration_to_model
from .compose import load_spec
from .kinematics import fk_pose, solve_ik_trajectory, tcp_line_targets
from .planning import (
    CollisionChecker,
    PlanningError,
    _edge_free,
    _path_free,
    optimize_path_clearance,
    plan_collision_free,
)
from .trajectory import JointTrajectory, plan_joint_waypoints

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
# Default joint-space detour limits shared by task trajectory checks and simulation execution.
DETOUR_MAX_VEL = float(np.deg2rad(90.0))
DETOUR_MAX_ACC = 3.5
_DETOUR_DEFAULT_DT = 0.002
# Waypoints of one SimRobot.move_tcp straight line (its default ``steps``).
_LINE_STEPS = 50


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
    """Trajectory check result for one task phase: name, ``ok``/``fail`` status and failure reason."""
    name: str
    status: str
    reason: str | None = None


@dataclass
class SegmentPlan:
    """One arm motion. ``detour`` is true when a joint-space move replaced the TCP straight line."""

    phase: str
    waypoints: np.ndarray
    detour: bool
    reason: str | None = None
    trajectory: JointTrajectory | None = None
    trajectory_method: str | None = None


@dataclass
class TrajectoryCheckReport:
    """Overall trajectory check result, per-phase results and the planned arm segments."""
    ok: bool
    phases: list[PhaseResult]
    segments: dict[str, SegmentPlan] = field(default_factory=dict)

    def as_dict(self, mode: str) -> dict:
        """JSON-ready summary of the check result and phases for report ``mode``."""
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


def _check_segment_endpoints(
    q0: np.ndarray, q1: np.ndarray, checker: CollisionChecker
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str | None]:
    q0_arr = np.asarray(q0, dtype=float).reshape(-1)
    q1_arr = np.asarray(q1, dtype=float).reshape(-1)
    ends = np.vstack((q0_arr, q1_arr))
    if not _within_limits(q0_arr, checker) or not _within_limits(q1_arr, checker):
        return q0_arr, q1_arr, ends, "joint_limit"
    if checker.in_collision(q0_arr) or checker.in_collision(q1_arr):
        return q0_arr, q1_arr, ends, "collision"
    return q0_arr, q1_arr, ends, None


def _segment_blocked(checker: CollisionChecker, q0: np.ndarray, q1: np.ndarray) -> bool:
    return not _edge_free(checker, q0, q1, _CHECK_RES, None)


def _robot_dt(robot: Any) -> float:
    model = getattr(robot, "model", None)
    opt = getattr(model, "opt", None)
    dt = getattr(opt, "timestep", None)
    return float(dt) if dt is not None and np.isfinite(dt) and dt > 0.0 else _DETOUR_DEFAULT_DT


def _trajectory_valid(
    traj: JointTrajectory,
    checker: CollisionChecker,
    *,
    limit_margin: float = 0.0,
) -> str | None:
    """Return None when every sample of ``traj`` stays within joint limits and collision-free."""
    lo = checker.q_lo + limit_margin
    hi = checker.q_hi - limit_margin
    if np.any(traj.q < lo[None, :] - 1e-9) or np.any(traj.q > hi[None, :] + 1e-9):
        return "joint_limit"
    for q in traj.q:
        if checker.in_collision(q):
            return "collision"
    return None


def plan_detour_trajectory(
    waypoints: np.ndarray,
    checker: CollisionChecker,
    *,
    max_vel: float | np.ndarray = DETOUR_MAX_VEL,
    max_acc: float | np.ndarray = DETOUR_MAX_ACC,
    dt: float = _DETOUR_DEFAULT_DT,
    limit_margin: float = 0.0,
) -> tuple[JointTrajectory | None, str | None, str | None]:
    """Time-parameterize detour ``waypoints`` and verify every sample against limits and collisions.

    Tries smooth ``spline`` first and falls back to straight-line ``stop`` when the spline cuts a
    corner into collision or overshoots a joint limit. Returns ``(traj, method, reason)``.
    """
    last_reason: str | None = None
    for method in ("spline", "stop"):
        traj = plan_joint_waypoints(
            waypoints, max_vel=max_vel, max_acc=max_acc, dt=dt, method=method
        )
        reason = _trajectory_valid(traj, checker, limit_margin=limit_margin)
        if reason is None:
            return traj, method, None
        last_reason = reason
    return None, None, last_reason or "collision"


def plan_segment(q0: np.ndarray, q1: np.ndarray, checker: CollisionChecker, *,
                 seed: int = 0, target_clearance: float = 0.0) -> tuple[np.ndarray, str | None]:
    """Return arm waypoints and a failure reason."""
    q0, q1, ends, reason = _check_segment_endpoints(q0, q1, checker)
    if reason is not None:
        return ends, reason
    if not _segment_blocked(checker, q0, q1):
        return ends, None
    try:
        path = plan_collision_free(q0, q1, checker=checker, check_res=_CHECK_RES, seed=seed)
    except PlanningError:
        return ends, "collision"
    if target_clearance > 0.0 and path.shape[0] > 2:
        path = optimize_path_clearance(
            checker, path, target_clearance=target_clearance, check_res=_CHECK_RES
        )
    return path, None


def plan_line_segment(q0: np.ndarray, q1: np.ndarray, checker: CollisionChecker, line: np.ndarray | None, *,
                      seed: int = 0, target_clearance: float = 0.0) -> tuple[np.ndarray, str | None, bool]:
    """Check a segment the executor runs as a TCP straight line; return ``(waypoints, reason, detour)``.

    ``line`` holds the arm joints along that line (``tcp_line_path``), ``None`` when IK fails on it.
    A clear line keeps the two end points. A blocked or unreachable line becomes a joint-space move
    (``detour``): the joint straight line when it is free, else a planned path.
    """
    q0, q1, ends, reason = _check_segment_endpoints(q0, q1, checker)
    if reason is not None:
        return ends, reason, False
    if line is not None and all(_within_limits(q, checker) for q in line) and _path_free(
            checker, line, _CHECK_RES, None):
        return ends, None, False
    if not _segment_blocked(checker, q0, q1):
        return ends, None, True
    try:
        path = plan_collision_free(q0, q1, checker=checker, check_res=_CHECK_RES, seed=seed)
    except PlanningError:
        return ends, "collision", False
    if target_clearance > 0.0 and path.shape[0] > 2:
        path = optimize_path_clearance(
            checker, path, target_clearance=target_clearance, check_res=_CHECK_RES
        )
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


_SUPPORT_GEOM_NAMES = ("floor", "pick_stand", "place_stand")


def _support_geom_names(model: mujoco.MjModel) -> tuple[str, ...]:
    names: list[str] = []
    for g in range(model.ngeom):
        gname = model.geom(g).name
        if gname and (gname in _SUPPORT_GEOM_NAMES or gname.startswith("feed_stand")):
            names.append(gname)
    return tuple(names)


def held_object_context(
    checker: CollisionChecker,
    body_name: str | None,
    flange_body: str | None,
    grasp_q: np.ndarray | None,
    *,
    allow_support_contact: bool = False,
):
    """Attach free-joint ``body_name`` rigidly to ``flange_body`` at ``grasp_q`` while held.

    Returns a no-op context when ``body_name`` is absent or not a free-joint body in ``checker.model``.
    ``allow_support_contact=True`` ignores resting contacts between the held cube and the table/stands
    during lift-off and table placement while still checking all obstacles and arm links.
    """
    if body_name is None or flange_body is None or grasp_q is None:
        return contextlib.nullcontext()
    body_id = mujoco.mj_name2id(checker.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        return contextlib.nullcontext()
    jnt_num = int(checker.model.body_jntnum[body_id])
    jnt_adr = int(checker.model.body_jntadr[body_id])
    if jnt_num != 1 or int(checker.model.jnt_type[jnt_adr]) != int(mujoco.mjtJoint.mjJNT_FREE):
        return contextlib.nullcontext()
    qadr = int(checker.model.jnt_qposadr[jnt_adr])
    saved_cube = checker.data.qpos[qadr:qadr + 7].copy()
    try:
        checker.data.qpos[qadr:qadr + 7] = checker.model.qpos0[qadr:qadr + 7]
        rel_pos, rel_quat = checker.body_relative_pose(grasp_q, body_name, flange_body)
    finally:
        checker.data.qpos[qadr:qadr + 7] = saved_cube
    ignore_geoms = _support_geom_names(checker.model) if allow_support_contact else ()
    return checker.attached_body(
        body_name,
        flange_body,
        rel_pos,
        rel_quat,
        ignore_bodies=tuple(checker._intra_gripper_bodies),
        ignore_geoms=ignore_geoms,
    )


def _scene_body_names(scene) -> tuple[Any, set[str]]:
    if isinstance(scene, mujoco.MjModel):
        return scene, {scene.body(i).name for i in range(scene.nbody)}
    if isinstance(scene, mujoco.MjSpec):
        spec = scene.copy()
    elif isinstance(scene, str) and scene.lstrip().startswith("<"):
        spec = mujoco.MjSpec.from_string(scene)
    elif isinstance(scene, (str, Path)):
        spec = load_spec(scene, scene=True)
    else:
        return scene, set()
    return spec, {b.name for b in spec.bodies if b.name}


def _make_task_checker(scene, ignore_bodies: Any) -> CollisionChecker:
    resolved_scene, names = _scene_body_names(scene)
    return CollisionChecker(
        resolved_scene,
        safety_margin=0.0,
        query_margin=0.01,
        ignore_pairs=[*_finger_pairs(names), *_base_world_pairs(names)],
        ignore_bodies=ignore_bodies(names),
    )


def make_checker(scene) -> CollisionChecker:
    """Penetration-only checker that checks floor contacts while ignoring base-floor, cube, and finger pair."""
    return _make_task_checker(scene, lambda _names: _IGNORED_BODIES)


def make_box_pack_checker(scene) -> CollisionChecker:
    """Penetration-only checker: feed props and base-floor ignored, floor and pack box are checked."""
    return _make_task_checker(scene, lambda names: [n for n in names if n.startswith(_BOX_PACK_PREFIXES)])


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


def _connect(
    phase: str,
    pairs: list[tuple[str, np.ndarray, np.ndarray]],
    checker: CollisionChecker,
    segments: dict[str, SegmentPlan],
    line=None,
    *,
    detour_max_vel: float = DETOUR_MAX_VEL,
    detour_max_acc: float = DETOUR_MAX_ACC,
    dt: float = _DETOUR_DEFAULT_DT,
) -> list[str | None]:
    """Plan ``pairs``. ``line(q0, q1)`` gives the joints along a TCP straight line; deploy moves
    (``approach_deploy*``) are joint moves and keep the joint straight-line check.

    Detour segments are time-parameterized and verified sample-by-sample so execution runs the
    exact trajectory checked during trajectory check.
    """
    reasons = []
    for name, q0, q1 in pairs:
        if line is None or name.startswith("approach_deploy"):
            waypoints, reason = plan_segment(q0, q1, checker)
            detour = waypoints.shape[0] > 2
        else:
            waypoints, reason, detour = plan_line_segment(q0, q1, checker, line(q0, q1))
        traj: JointTrajectory | None = None
        method: str | None = None
        if reason is None and detour:
            traj, method, reason = plan_detour_trajectory(
                waypoints,
                checker,
                max_vel=detour_max_vel,
                max_acc=detour_max_acc,
                dt=dt,
            )
        segments[name] = SegmentPlan(phase, waypoints, detour, reason, traj, method)
        reasons.append(reason)
    return reasons


def _prepare_calibrated_checker(robot, scene_spec, checker: CollisionChecker | None, factory) -> CollisionChecker:
    """Build a scene checker if omitted and apply active arm calibration."""
    resolved = factory(scene_spec) if checker is None else checker
    calib = getattr(robot, "calibration", None)
    if calib is not None:
        apply_calibration_to_model(resolved.model, calib, resolved.data)
    return resolved


def _plan_cycle_phases(
    *,
    q_start: np.ndarray,
    home_q: np.ndarray | None,
    pre_q: np.ndarray | None,
    grasp_q: np.ndarray | None,
    above_q: np.ndarray | None,
    drop_q: np.ndarray | None,
    spec,
    grasp_gap_m: float,
    allow_vacuum: bool,
    checker: CollisionChecker,
    segments: dict[str, SegmentPlan],
    line,
    tag: str = "",
    grasp_phase_name: str,
    drop_phase_name: str,
    extra_drop_reasons: tuple[str | None, ...] = (),
    held_body: str | None = None,
    flange_body: str | None = None,
    allow_drop_support_contact: bool = False,
    detour_max_vel: float = DETOUR_MAX_VEL,
    detour_max_acc: float = DETOUR_MAX_ACC,
    dt: float = _DETOUR_DEFAULT_DT,
) -> list[PhaseResult]:
    """Plan the 6 manipulation cycle phases (approach, grasp, lift, transport, drop, return)."""
    phases: list[PhaseResult] = []
    connect_kw = {
        "detour_max_vel": detour_max_vel,
        "detour_max_acc": detour_max_acc,
        "dt": dt,
    }

    approach_reasons: list[str | None] = []
    if home_q is None or pre_q is None or grasp_q is None:
        approach_reasons.append("ik")
    else:
        approach_reasons.extend(_connect("接近", [
            (f"approach_deploy{tag}", q_start, home_q),
            (f"approach_pre{tag}", home_q, pre_q),
            (f"approach_grasp{tag}", pre_q, grasp_q),
        ], checker, segments, line, **connect_kw))
    phases.append(_phase(f"接近{tag}", approach_reasons))

    phases.append(_check_grasp_phase(grasp_phase_name, spec, grasp_gap_m, allow_vacuum=allow_vacuum))

    def motion(
        base_name: str,
        q0: np.ndarray | None,
        q1: np.ndarray | None,
        *,
        with_held: bool = False,
        allow_support: bool = False,
    ) -> None:
        phase_name = f"{base_name}{tag}"
        if q0 is None or q1 is None:
            phases.append(PhaseResult(phase_name, "fail", "ik"))
            return
        ctx = (
            held_object_context(
                checker, held_body, flange_body, grasp_q, allow_support_contact=allow_support
            )
            if with_held
            else contextlib.nullcontext()
        )
        with ctx:
            reasons = _connect(base_name, [(phase_name, q0, q1)], checker, segments, line, **connect_kw)
        phases.append(_phase(phase_name, reasons))

    motion("抬起", grasp_q, home_q, with_held=True, allow_support=True)
    motion("运送", home_q, above_q, with_held=True, allow_support=False)

    drop_reasons: list[str | None] = []
    drop_base = drop_phase_name[:-len(tag)] if tag and drop_phase_name.endswith(tag) else drop_phase_name
    if above_q is None or drop_q is None:
        drop_reasons.append("ik")
    else:
        with held_object_context(
            checker, held_body, flange_body, grasp_q, allow_support_contact=allow_drop_support_contact
        ):
            drop_reasons.extend(_connect(drop_base, [
                (drop_phase_name, above_q, drop_q),
            ], checker, segments, line, **connect_kw))
    drop_reasons.extend(extra_drop_reasons)
    phases.append(_phase(drop_phase_name, drop_reasons))

    return_reasons: list[str | None] = []
    if drop_q is None or above_q is None or home_q is None:
        return_reasons.append("ik")
    else:
        return_reasons.extend(_connect("回位", [
            (f"return_up{tag}", drop_q, above_q),
            (f"return_home{tag}", above_q, home_q),
        ], checker, segments, line, **connect_kw))
    phases.append(_phase(f"回位{tag}", return_reasons))
    return phases


def check_pick_place_trajectory(robot, config, *, checker: CollisionChecker | None = None) -> TrajectoryCheckReport:
    """Plan one pick-and-place cycle and check it without stepping physics."""
    task = config.pick_place
    checker = _prepare_calibrated_checker(robot, config.scene_spec(), checker, make_checker)
    try:
        heights, q_home_full = tcp_task_heights(robot, task)
    except RuntimeError:
        ordered = [PhaseResult(name, "fail", "ik") for name in PHASES]
        return TrajectoryCheckReport(False, ordered, {})
    n_arm = robot.n_arm
    q_now = np.asarray(robot.get_joint_positions(), dtype=float)

    def line(q0, q1):
        return tcp_line_path(robot, q_home_full, q0, q1)

    def pose(xy, z, seed_full):
        return _ik_full(robot, np.array([xy[0], xy[1], z], dtype=float), seed_full)

    cube_xy = np.asarray(task.cube_xy, dtype=float)
    target_xy = np.asarray(task.target_xy, dtype=float)
    segments: dict[str, SegmentPlan] = {}

    pre = pose(cube_xy, heights["pre_grasp_z"], q_home_full)
    grasp = pose(cube_xy, heights["grasp_z"], q_home_full if pre is None else pre)
    lift = np.asarray(q_home_full, dtype=float).copy()
    above = pose(target_xy, heights["lift_z"], q_home_full)
    place = pose(target_xy, heights["grasp_z"], q_home_full if above is None else above)

    phases = _plan_cycle_phases(
        q_start=q_now,
        home_q=lift[:n_arm],
        pre_q=None if pre is None else pre[:n_arm],
        grasp_q=None if grasp is None else grasp[:n_arm],
        above_q=None if above is None else above[:n_arm],
        drop_q=None if place is None else place[:n_arm],
        spec=robot._gripper_spec,
        grasp_gap_m=task.grasp_gap_m,
        allow_vacuum=True,
        checker=checker,
        segments=segments,
        line=line,
        grasp_phase_name="闭合",
        drop_phase_name="放置",
        held_body="cube",
        flange_body=f"link{n_arm}",
        allow_drop_support_contact=True,
        detour_max_vel=DETOUR_MAX_VEL,
        detour_max_acc=DETOUR_MAX_ACC,
        dt=_robot_dt(robot),
    )
    by_name = {phase.name: phase for phase in phases}
    ordered = [by_name[name] for name in PHASES]
    return TrajectoryCheckReport(all(phase.status == "ok" for phase in ordered), ordered, segments)


def _drop_in_box(task, xy: np.ndarray) -> bool:
    """Drop point must place the cube footprint inside the box interior."""
    cx, cy = task.box_center_xy
    hx, hy = task.box_inner_half_xy
    return (abs(float(xy[0]) - cx) + task.cube_half_m <= hx + 1e-9
            and abs(float(xy[1]) - cy) + task.cube_half_m <= hy + 1e-9)


def check_box_pack_trajectory(
    robot, config, cycles: int = 1, *, checker: CollisionChecker | None = None
) -> TrajectoryCheckReport:
    """Plan ``cycles`` box-pack cycles and check them without stepping physics."""
    task = config.box_pack
    n_blocks = len(task.feed_xy)
    if not 1 <= cycles <= n_blocks:
        raise ValueError(f"cycles must be within 1..{n_blocks}, got {cycles}")
    checker = _prepare_calibrated_checker(robot, config.scene_spec(), checker, make_box_pack_checker)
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
    speed_scale = float(task.speed_scale)
    dt = _robot_dt(robot)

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

        home_arm = None if home is None else home[:n_arm]
        extra_drop = () if _drop_in_box(task, drop) else ("out_of_box",)
        phases.extend(_plan_cycle_phases(
            q_start=q_prev,
            home_q=home_arm,
            pre_q=None if pre is None else pre[:n_arm],
            grasp_q=None if grasp is None else grasp[:n_arm],
            above_q=None if above is None else above[:n_arm],
            drop_q=None if release is None else release[:n_arm],
            spec=spec,
            grasp_gap_m=task.grasp_gap_m,
            allow_vacuum=False,
            checker=checker,
            segments=segments,
            line=line,
            tag=tag,
            grasp_phase_name=f"抓取{tag}",
            drop_phase_name=f"释放{tag}",
            extra_drop_reasons=extra_drop,
            held_body=f"cube_{i}",
            flange_body=f"link{n_arm}",
            allow_drop_support_contact=False,
            detour_max_vel=DETOUR_MAX_VEL * speed_scale,
            detour_max_acc=DETOUR_MAX_ACC * speed_scale,
            dt=dt,
        ))
        if home_arm is not None:
            q_prev = home_arm

    return TrajectoryCheckReport(all(phase.status == "ok" for phase in phases), phases, segments)
