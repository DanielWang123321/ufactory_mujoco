"""Hardware task programs: TCP straight lines compiled to one joint stream for sdk-sim and real runs.

Trajectory checking plans each task motion between grip-down poses. On a controller, every motion after the
deploy move runs as a TCP straight line: sequential IK on the calibrated model, sampled at 50 Hz
and streamed with ``set_servo_angle_j``. sdk-sim replays the same stream the real run sends, so
the path the checks see is the path the arm moves.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from .._rotations import quat_angle as _quat_angle
from ..bio_g2 import gap_to_q as bio_g2_gap_to_q
from ..calibration import apply_calibration_to_model
from ..g2 import gripper_g2_gap_m_to_sim_drive
from ..grippers import GRIPPER_ACTUATOR_NAMES, GripperSpec, gap_to_position
from ..kinematics import fk_pose
from ..planning import CollisionChecker, _edge_free
from ..robotiq import ROBOTIQ_GRIPPER_KEYS, robotiq_gap_m_to_sim_drive
from ..safety import SafetyGateError, _strict_int, hardware_program_sha256
from ..trajectory import plan_cartesian_line, plan_joint_waypoints
from ..trajectory_check import held_object_context
from ..xarm_robot import XArmRobot

HARDWARE_EXECUTOR = "servo_j"   # TCP lines through IK, streamed as joint positions
HARDWARE_DT_S = 0.02            # 50 Hz, the sdk-sim replay rate
IK_POS_TOL_M = 1e-5             # per-sample IK residual; looser values show up as stream jitter
IK_ROT_TOL_RAD = 1e-4
LINE_POS_TOL_M = 5e-4           # planned TCP distance from the straight line
LINE_ROT_TOL_RAD = 0.05
END_POS_TOL_M = 5e-4            # line end against the planned pose
END_ROT_TOL_RAD = 0.01
END_JOINT_TOL_RAD = 0.01        # arms with <= 6 joints: an IK branch change shows up here
MAX_JOINT_ACC_RAD_S2 = 4.0
JOINT_LIMIT_MARGIN_RAD = 0.02
DETOUR_MAX_ACC_RAD_S2 = 2.0
STOP_GAP_SAMPLES = 6            # finger openings checked where the arm stops for the gripper
PREPOSITION_DURATION_S = 1.5
GRIPPER_SETTLE_S = 0.5

GRASP = "grasp"
RELEASE = "release"


def _is_deploy(name: str) -> bool:
    return name == "approach_deploy" or name.startswith("approach_deploy#")


def _is_grasp_end(name: str) -> bool:
    return name == "approach_grasp" or name.startswith("approach_grasp#")


def _is_release_end(name: str) -> bool:
    return name == "放置" or name.startswith("释放#")


def _held_cube_for_segment(name: str) -> str:
    if "#" in name:
        _, _, suffix = name.partition("#")
        if suffix.isdigit():
            return f"cube_{int(suffix) - 1}"
    return "cube"


def _allow_held_support_contact(name: str) -> bool:
    return name.startswith("抬起") or name == "放置"


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _line_distance(points: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Distance of each point to the segment ``p0``-``p1``."""
    chord = p1 - p0
    length = float(np.linalg.norm(chord))
    v = points - p0
    if length < 1e-12:
        return np.linalg.norm(v, axis=1)
    u = chord / length
    t = np.clip(v @ u, 0.0, length)
    return np.linalg.norm(v - t[:, None] * u, axis=1)


@dataclass(frozen=True)
class ProgramSegment:
    """One planned motion in the stream: samples ``start``..``stop`` (inclusive)."""

    name: str
    kind: str                 # "line" (TCP straight line) or "joint" (planned detour)
    start: int
    stop: int
    fingers: str              # "open" or "closed" while the segment runs
    line_start_m: tuple[float, float, float]
    line_end_m: tuple[float, float, float]
    max_line_dev_m: float     # planned TCP distance from the straight line between the end poses
    max_rot_err_rad: float    # planned TCP orientation error ("line" segments)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "start": self.start,
            "stop": self.stop,
            "fingers": self.fingers,
            "line_start_mm": [round(v * 1000.0, 2) for v in self.line_start_m],
            "line_end_mm": [round(v * 1000.0, 2) for v in self.line_end_m],
            "max_line_dev_mm": round(self.max_line_dev_m * 1000.0, 4),
            "max_rot_err_rad": _finite_or_none(self.max_rot_err_rad),
        }


@dataclass(frozen=True)
class ProgramAction:
    """A gripper action where the arm stops at stream sample ``index``."""

    index: int
    action: str               # GRASP or RELEASE


@dataclass(frozen=True)
class HardwareProgram:
    """Deploy move plus one joint stream with gripper actions, bound by ``sha256``."""

    dt: float
    preposition: np.ndarray   # (M, n) deploy waypoints from the measured pose; [-1] == stream[0]
    stream: np.ndarray        # (N, n) joint positions at ``dt``
    segments: tuple[ProgramSegment, ...]
    actions: tuple[ProgramAction, ...]
    min_distance_m: float         # closest checker contact (the checker's own metric, as in sdk-sim)
    min_floor_clearance_m: float  # lowest tool point above the model floor, fingers as commanded
    finger_states_checked: bool
    sha256: str

    def __post_init__(self) -> None:
        pre = np.array(self.preposition, dtype=np.float64, copy=True)
        pre.setflags(write=False)
        stream = np.array(self.stream, dtype=np.float64, copy=True)
        stream.setflags(write=False)
        object.__setattr__(self, "preposition", pre)
        object.__setattr__(self, "stream", stream)

    def verify_digest(self) -> str:
        """Recompute the SHA-256 from array contents and refuse mismatches."""
        computed = program_sha256(self.dt, self.preposition, self.stream, self.actions)
        if computed != self.sha256:
            raise SafetyGateError(
                "hardware program digest mismatch: contents do not match HardwareProgram.sha256"
            )
        return computed

    def chunks(self) -> list[tuple[int, int, str | None]]:
        """``(first, last, action)`` stream ranges between gripper actions; ``last`` is inclusive."""
        out: list[tuple[int, int, str | None]] = []
        first = 0
        for act in self.actions:
            out.append((first, act.index, act.action))
            first = act.index
        if first < len(self.stream) - 1:
            out.append((first, len(self.stream) - 1, None))
        return out

    def as_dict(self) -> dict[str, Any]:
        return {
            "executor": HARDWARE_EXECUTOR,
            "path": "tcp_straight_lines",
            "command": "set_servo_angle_j",
            "rate_hz": round(1.0 / self.dt, 6),
            "dt_s": self.dt,
            "samples": int(len(self.stream)),
            "duration_s": round((len(self.stream) - 1) * self.dt, 4),
            "preposition_waypoints": int(len(self.preposition)),
            "sha256": self.sha256,
            "min_distance_m": _finite_or_none(self.min_distance_m),
            "min_floor_clearance_mm": (None if not math.isfinite(self.min_floor_clearance_m)
                                       else round(self.min_floor_clearance_m * 1000.0, 2)),
            "finger_states_checked": self.finger_states_checked,
            "segments": [seg.as_dict() for seg in self.segments],
            "actions": [{"index": act.index, "action": act.action} for act in self.actions],
        }


def program_sha256(dt: float, preposition: np.ndarray, stream: np.ndarray,
                   actions: tuple[ProgramAction, ...]) -> str:
    """SHA-256 binding the deploy waypoints, the joint stream, its rate and the gripper actions."""
    return hardware_program_sha256(
        dt,
        preposition,
        stream,
        tuple((act.index, act.action) for act in actions),
    )


# -- finger states for collision checks --------------------------------------------------------

def _finger_drive(spec: GripperSpec | None, gap_m: float) -> float | None:
    """Drive-joint position that opens the jaw to ``gap_m``; None when the gripper has no mapping."""
    if spec is None or spec.kind != "jaw":
        return None
    if spec.name == "gripper_g2":
        return float(gripper_g2_gap_m_to_sim_drive(gap_m))
    if spec.name in ROBOTIQ_GRIPPER_KEYS:
        return float(robotiq_gap_m_to_sim_drive(spec.name, gap_m))
    if spec.name == "bio_gripper_g2":
        return float(bio_g2_gap_to_q(gap_m * 1000.0))
    lo, hi = (float(v) for v in spec.drive_range_rad)
    if lo != hi:
        return lo + gap_to_position(spec, gap_m) * (hi - lo)
    return None


def _actuated_finger_joint(model: mujoco.MjModel) -> int | None:
    for a in range(model.nu):
        if (model.actuator(a).name in GRIPPER_ACTUATOR_NAMES
                and int(model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT)):
            return int(model.actuator_trnid[a, 0])
    return None


def finger_qpos(model: mujoco.MjModel, base_qpos: np.ndarray, joint_id: int, drive: float) -> np.ndarray:
    """``base_qpos`` with the finger linkage placed kinematically: the drive joint and every joint
    coupled to it by an active joint equality (linear couplings are inverted when needed)."""
    qpos = np.asarray(base_qpos, dtype=np.float64).copy()
    adr = model.jnt_qposadr
    ref = model.qpos0
    known = {int(joint_id): float(drive)}
    changed = True
    while changed:
        changed = False
        for e in range(model.neq):
            if int(model.eq_type[e]) != int(mujoco.mjtEq.mjEQ_JOINT) or not bool(model.eq_active0[e]):
                continue
            j1, j2 = int(model.eq_obj1id[e]), int(model.eq_obj2id[e])
            if j2 < 0:
                continue
            a = model.eq_data[e, :5]
            y0, x0 = float(ref[adr[j1]]), float(ref[adr[j2]])
            if j2 in known and j1 not in known:
                dx = known[j2] - x0
                known[j1] = y0 + float(a[0] + a[1] * dx + a[2] * dx**2 + a[3] * dx**3 + a[4] * dx**4)
                changed = True
            elif j1 in known and j2 not in known and abs(float(a[1])) > 1e-12 and not np.any(a[2:5]):
                known[j2] = x0 + (known[j1] - y0 - float(a[0])) / float(a[1])
                changed = True
    for j, value in known.items():
        qpos[adr[j]] = value
    return qpos


def _tool_collision_geoms(model: mujoco.MjModel, flange_body: str) -> list[int]:
    """Collision geoms of the flange link and everything mounted below it."""
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, flange_body)
    if root < 0:
        return []
    bodies = set()
    for b in range(model.nbody):
        p = b
        while p > 0:
            if p == root:
                bodies.add(b)
                break
            p = int(model.body_parentid[p])
    return [g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) in bodies
            and (int(model.geom_contype[g]) | int(model.geom_conaffinity[g])) != 0]


def _floor_clearance(checker: CollisionChecker, floor: int, geoms: list[int]) -> float:
    """Smallest distance (m) between the floor and ``geoms`` at the checker's current state.

    The checker only reports floor contacts once a geom nearly touches the floor, so its
    ``min_distance`` says little about floor clearance; this measures it directly.
    """
    fromto = np.zeros(6)
    return min((float(mujoco.mj_geomDistance(checker.model, checker.data, floor, g, 0.2, fromto))
                for g in geoms), default=math.inf)


class _FingerStates:
    """Checker-model qpos per jaw opening; ``None`` openings keep the model's default fingers."""

    def __init__(self, checker: CollisionChecker, spec: GripperSpec | None):
        self.checker = checker
        self.spec = spec
        self.base = checker.data.qpos.copy()
        self.joint = _actuated_finger_joint(checker.model)
        self.enabled = (
            self.joint is not None
            and spec is not None
            and spec.kind == "jaw"
            and _finger_drive(spec, float(spec.open_gap_m)) is not None
        )

    def apply(self, gap_m: float | None) -> None:
        if not self.enabled or gap_m is None:
            self.checker.data.qpos[:] = self.base
            return
        gap = float(np.clip(gap_m, self.spec.closed_gap_m, self.spec.open_gap_m))
        self.checker.data.qpos[:] = finger_qpos(
            self.checker.model, self.base, self.joint, _finger_drive(self.spec, gap)
        )


# -- compile ------------------------------------------------------------------------------------

def _line_samples(model: mujoco.MjModel, data: mujoco.MjData, site: str, base_qpos: np.ndarray,
                  q0: np.ndarray, q1: np.ndarray, *, n: int, task: Any, dt: float, name: str
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Joint samples of the TCP straight line from ``q0``'s pose to ``q1``'s pose.

    Returns ``(q_samples, p0, p1, max_line_dev_m, max_rot_err_rad)``.
    """
    full0 = base_qpos.copy()
    full0[:n] = q0
    p0, quat0 = fk_pose(model, data, site, full0)
    full1 = base_qpos.copy()
    full1[:n] = q1
    p1, quat1 = fk_pose(model, data, site, full1)
    traj, ok = plan_cartesian_line(
        p0, quat0, p1, quat1, model, site_name=site,
        max_lin_vel=float(task.cart_v_m_s), max_lin_acc=float(task.cart_a_m_s2),
        q_init=full0, dt=dt, eval_data=data, ik_pos_tol=IK_POS_TOL_M, ik_rot_tol=IK_ROT_TOL_RAD,
    )
    if not ok:
        raise SafetyGateError(f"hardware program: IK along the {name!r} TCP line did not converge")
    q_full = traj.q

    # SLERP targets of the planner, to measure the orientation error per sample
    from ..kinematics import quat_path, quintic_s

    u = traj.times / traj.times[-1] if traj.times[-1] > 0 else np.ones_like(traj.times)
    s = quintic_s(u)
    targets = quat_path(quat0, quat1, s)

    points = np.empty((len(q_full), 3))
    rot_err = 0.0
    for i, q in enumerate(q_full):
        pos, quat = fk_pose(model, data, site, q)
        points[i] = pos
        rot_err = max(rot_err, _quat_angle(quat, targets[i]))
    dev = float(np.max(_line_distance(points, p0, p1)))
    if dev > LINE_POS_TOL_M:
        raise SafetyGateError(
            f"hardware program: {name!r} TCP leaves its straight line by {dev * 1000.0:.3f} mm "
            f"(limit {LINE_POS_TOL_M * 1000.0:g} mm)")
    if rot_err > LINE_ROT_TOL_RAD:
        raise SafetyGateError(
            f"hardware program: {name!r} TCP orientation error {rot_err:.4f} rad exceeds {LINE_ROT_TOL_RAD:g} rad")
    end_pos, end_quat = fk_pose(model, data, site, q_full[-1])
    if float(np.linalg.norm(end_pos - p1)) > END_POS_TOL_M or _quat_angle(end_quat, quat1) > END_ROT_TOL_RAD:
        raise SafetyGateError(f"hardware program: {name!r} TCP line does not end at the planned pose")
    q_arm = q_full[:, :n].copy()
    if n <= 6:
        jump = float(np.max(np.abs(q_arm[-1] - q1)))
        if jump > END_JOINT_TOL_RAD:
            raise SafetyGateError(
                f"hardware program: {name!r} ends {jump:.4f} rad from the planned joints "
                f"(limit {END_JOINT_TOL_RAD:g} rad; IK changed branch)")
    return q_arm, p0, p1, dev, rot_err


def _detour_samples(
    way: np.ndarray,
    checker: CollisionChecker,
    states: _FingerStates,
    *,
    jaw: bool,
    spec: GripperSpec | None,
    fingers: str,
    grasp_gap: float,
    lo: np.ndarray,
    hi: np.ndarray,
    max_speed: float,
    dt: float,
    held_body: str | None = None,
    flange_body: str | None = None,
    grasp_q: np.ndarray | None = None,
    allow_support_contact: bool = False,
) -> np.ndarray:
    """Compile a hardware detour segment: try smooth ``spline``, falling back to ``stop``.

    Returns the first candidate passing joint speed, acceleration, joint-limit margin, and
    finger-state collision checks; if neither passes, returns the ``stop`` samples so downstream
    full-stream gates report the failing check and sample index.
    """
    if jaw and spec is not None:
        states.apply(float(spec.open_gap_m) if fingers == "open" else grasp_gap)
    else:
        states.apply(None)
    q_last = way
    held_ctx = (
        held_object_context(
            checker, held_body, flange_body, grasp_q, allow_support_contact=allow_support_contact
        )
        if fingers == "closed"
        else nullcontext()
    )
    try:
        with held_ctx:
            for method in ("spline", "stop"):
                q_seg = plan_joint_waypoints(
                    way,
                    max_vel=0.8 * max_speed,
                    max_acc=DETOUR_MAX_ACC_RAD_S2,
                    dt=dt,
                    method=method,
                ).q
                q_last = q_seg
                steps = np.abs(np.diff(q_seg, axis=0))
                if steps.size and float(np.max(steps)) / dt > max_speed * 1.05:
                    continue
                if (
                    len(q_seg) > 2
                    and float(np.max(np.abs(np.diff(q_seg, n=2, axis=0)))) / dt**2 > MAX_JOINT_ACC_RAD_S2
                ):
                    continue
                if np.any((q_seg < lo) | (q_seg > hi)):
                    continue
                if any(checker.in_collision(q) for q in q_seg):
                    continue
                return q_seg
    finally:
        states.apply(None)
    return q_last


def compile_hardware_program(robot: Any, report: Any, task: Any, checker: CollisionChecker, *,
                             dt: float = HARDWARE_DT_S) -> HardwareProgram:
    """Compile trajectory check ``report`` into a checked :class:`HardwareProgram` for ``robot``.

    ``robot`` is a calibrated ``XArmRobot`` (its model plans the lines); ``checker`` is a fresh task
    collision checker, which gets the same calibration. Raises :class:`SafetyGateError` before any
    motion when a check fails.
    """
    if not bool(getattr(report, "ok", False)):
        raise SafetyGateError("trajectory check failed; no hardware program is compiled")
    names = list(report.segments)
    if not names or not _is_deploy(names[0]):
        raise SafetyGateError("hardware program: the first planned segment must be the deploy move")
    calib = getattr(robot, "calibration", None)
    if calib is None:
        raise SafetyGateError("hardware program needs a calibrated robot model")
    apply_calibration_to_model(checker.model, calib, checker.data)

    n = int(robot.n_arm)
    model = robot.model
    data = mujoco.MjData(model)
    base_qpos = np.asarray(robot.eval_data.qpos, dtype=np.float64).copy()
    site = robot._tcp_site_name()
    max_speed = float(robot.max_joint_speed_rad_s)
    lo = checker.q_lo[:n] + JOINT_LIMIT_MARGIN_RAD
    hi = checker.q_hi[:n] - JOINT_LIMIT_MARGIN_RAD
    spec = getattr(robot, "_gripper_spec", None)
    states = _FingerStates(checker, spec)
    jaw = spec is not None and spec.kind == "jaw"
    grasp_gap = float(task.grasp_gap_m)

    preposition = np.asarray(report.segments[names[0]].waypoints, dtype=np.float64)[:, :n].copy()
    q_cur = preposition[-1].copy()
    rows: list[np.ndarray] = [q_cur[None, :]]
    count = 1
    fingers = "open"
    flange_body = f"link{n}"
    active_grasp_q: np.ndarray | None = None
    active_held_body: str | None = None
    segment_held_meta: list[tuple[str | None, np.ndarray | None]] = []
    segments: list[ProgramSegment] = []
    actions: list[ProgramAction] = []
    for name in names[1:]:
        seg = report.segments[name]
        w = np.asarray(seg.waypoints, dtype=np.float64)[:, :n]
        start = count - 1
        if seg.detour:
            way = w.copy()
            way[0] = q_cur
            q_seg = _detour_samples(
                way,
                checker,
                states,
                jaw=jaw,
                spec=spec,
                fingers=fingers,
                grasp_gap=grasp_gap,
                lo=lo,
                hi=hi,
                max_speed=max_speed,
                dt=dt,
                held_body=active_held_body,
                flange_body=flange_body,
                grasp_q=active_grasp_q,
                allow_support_contact=_allow_held_support_contact(name),
            )
            full = base_qpos.copy()
            pts = np.empty((len(q_seg), 3))
            for i, q in enumerate(q_seg):
                full[:n] = q
                pts[i] = fk_pose(model, data, site, full)[0]
            p0, p1 = pts[0], pts[-1]
            dev, rot = float(np.max(_line_distance(pts, p0, p1))), math.nan
            kind = "joint"
        else:
            q_seg, p0, p1, dev, rot = _line_samples(
                model, data, site, base_qpos, q_cur, w[-1], n=n, task=task, dt=dt, name=name)
            kind = "line"
        rows.append(q_seg[1:])
        count += len(q_seg) - 1
        q_cur = q_seg[-1].copy()
        segments.append(ProgramSegment(
            name, kind, start, count - 1, fingers,
            tuple(float(v) for v in p0), tuple(float(v) for v in p1), dev, rot))
        segment_held_meta.append((active_held_body, active_grasp_q) if fingers == "closed" else (None, None))
        if _is_grasp_end(name):
            actions.append(ProgramAction(count - 1, GRASP))
            fingers = "closed"
            active_grasp_q = q_cur.copy()
            active_held_body = _held_cube_for_segment(name)
        elif _is_release_end(name):
            actions.append(ProgramAction(count - 1, RELEASE))
            fingers = "open"
            active_grasp_q = None
            active_held_body = None
    stream = np.vstack(rows)

    steps = np.abs(np.diff(stream, axis=0))
    if steps.size and float(np.max(steps)) / dt > max_speed * 1.05:
        raise SafetyGateError(
            f"hardware program peak joint speed {float(np.max(steps)) / dt:.4f} rad/s exceeds "
            f"{max_speed:.4f} rad/s")
    if len(stream) > 2:
        acc = float(np.max(np.abs(np.diff(stream, n=2, axis=0)))) / dt**2
        if acc > MAX_JOINT_ACC_RAD_S2:
            raise SafetyGateError(
                f"hardware program peak joint acceleration {acc:.3f} rad/s^2 exceeds {MAX_JOINT_ACC_RAD_S2:g} rad/s^2")
    outside_pre = (preposition < lo) | (preposition > hi)
    if np.any(outside_pre):
        wp, joint = (int(v) for v in np.argwhere(outside_pre)[0])
        raise SafetyGateError(
            f"hardware program preposition comes within {JOINT_LIMIT_MARGIN_RAD:g} rad of a joint limit "
            f"(waypoint {wp}, joint{joint + 1})"
        )
    outside = (stream < lo) | (stream > hi)
    if np.any(outside):
        sample, joint = (int(v) for v in np.argwhere(outside)[0])
        raise SafetyGateError(
            f"hardware program comes within {JOINT_LIMIT_MARGIN_RAD:g} rad of a joint limit "
            f"(sample {sample}, joint{joint + 1})")

    floor = mujoco.mj_name2id(checker.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    tool_geoms = _tool_collision_geoms(checker.model, f"link{n}") if floor >= 0 else []
    min_dist = math.inf
    clearance = math.inf

    def _clearance_at(q_pos: np.ndarray) -> tuple[bool, float]:
        return checker.collision_and_distance(q_pos)

    if len(preposition) > 0:
        q_init_pre = preposition[0]
        if states.enabled and jaw:
            open_lo = min(max(float(spec.closed_gap_m), 1e-3), float(spec.open_gap_m))
            open_gaps = np.linspace(open_lo, float(spec.open_gap_m), STOP_GAP_SAMPLES)
            for gap in open_gaps:
                states.apply(float(gap))
                if checker.in_collision(q_init_pre):
                    raise SafetyGateError(
                        f"hardware program: preposition start collides while opening fingers "
                        f"at {gap * 1000.0:.1f} mm"
                    )
                if tool_geoms:
                    clearance = min(clearance, _floor_clearance(checker, floor, tool_geoms))

        states.apply(float(spec.open_gap_m) if jaw else None)
        colliding, sample_dist = _clearance_at(q_init_pre)
        if colliding:
            raise SafetyGateError("hardware program: preposition start collides (open fingers)")
        min_dist = min(min_dist, sample_dist)
        if tool_geoms:
            clearance = min(clearance, _floor_clearance(checker, floor, tool_geoms))
        for seg_idx, (qa, qb) in enumerate(zip(preposition[:-1], preposition[1:], strict=True)):
            if not _edge_free(checker, qa, qb, 0.02, None):
                raise SafetyGateError(
                    f"hardware program: preposition segment {seg_idx} collides (open fingers)"
                )
            dist = float(np.linalg.norm(qb - qa))
            n_sub = max(int(np.ceil(dist / 0.02)), 1)
            for t in np.linspace(0.0, 1.0, n_sub + 1)[1:]:
                q_pre = qa + float(t) * (qb - qa)
                colliding, sample_dist = _clearance_at(q_pre)
                if colliding:
                    raise SafetyGateError(
                        f"hardware program: preposition segment {seg_idx} collides (open fingers)"
                    )
                min_dist = min(min_dist, sample_dist)
                if tool_geoms:
                    clearance = min(clearance, _floor_clearance(checker, floor, tool_geoms))

    for seg, (held_body, grasp_q) in zip(segments, segment_held_meta, strict=True):
        if jaw:
            states.apply(float(spec.open_gap_m) if seg.fingers == "open" else grasp_gap)
        else:
            states.apply(None)
        held_ctx = (
            held_object_context(
                checker,
                held_body,
                flange_body,
                grasp_q,
                allow_support_contact=_allow_held_support_contact(seg.name),
            )
            if seg.fingers == "closed"
            else nullcontext()
        )
        with held_ctx:
            for idx in range(seg.start, seg.stop + 1):
                q = stream[idx]
                colliding, sample_dist = _clearance_at(q)
                if colliding:
                    raise SafetyGateError(
                        f"hardware program: {seg.name!r} sample {idx} collides ({seg.fingers} fingers)")
                min_dist = min(min_dist, sample_dist)
                if tool_geoms:
                    clearance = min(clearance, _floor_clearance(checker, floor, tool_geoms))
    if states.enabled:
        gaps = np.linspace(grasp_gap, float(spec.open_gap_m), STOP_GAP_SAMPLES)
        for act in actions:
            for gap in gaps:
                states.apply(float(gap))
                if checker.in_collision(stream[act.index]):
                    raise SafetyGateError(
                        f"hardware program: fingers at {gap * 1000.0:.1f} mm collide where the arm "
                        f"stops to {act.action} (sample {act.index})")
                if tool_geoms:
                    clearance = min(clearance, _floor_clearance(checker, floor, tool_geoms))
    states.apply(None)

    acts = tuple(actions)
    return HardwareProgram(
        dt=float(dt),
        preposition=preposition,
        stream=stream,
        segments=tuple(segments),
        actions=acts,
        min_distance_m=min_dist,
        min_floor_clearance_m=clearance,
        finger_states_checked=bool(states.enabled),
        sha256=program_sha256(dt, preposition, stream, acts),
    )


# -- execute --------------------------------------------------------------------------------------

def execute_hardware_program(robot: Any, program: HardwareProgram, *, grasp_gap_m: float,
                             clock: Any = None) -> tuple[dict[str, Any], np.ndarray]:
    """Run ``program`` on an unlocked ``XArmRobot``.

    Gripper actions run in position mode (mode 0) between streams, through the same calls as
    before. Returns ``(record, feedback)``: the record holds per-stream statistics and gripper
    readbacks; ``feedback`` is the measured joint position for each stream sample (NaN where
    nothing was measured). On a failure the arm is stopped and the exception carries on, with the
    partial record in ``exc.hardware_record``.
    """
    program.verify_digest()
    jaw = robot.gripper_kind == "jaw"
    vacuum = robot.gripper_kind == "vacuum"
    record: dict[str, Any] = {"streams": [], "gripper_status": {}, "gripper_actuated": False}
    feedback = np.full(program.stream.shape, np.nan)
    primary_exc: BaseException | None = None
    exec_ctx = (
        robot._verified_program_execution(
            dt=program.dt,
            preposition=program.preposition,
            stream=program.stream,
            actions=tuple((act.index, act.action) for act in program.actions),
        )
        if isinstance(robot, XArmRobot)
        else nullcontext()
    )
    with exec_ctx:
        try:
            robot.enter_position_mode()
            if jaw:
                robot.open_gripper(wait=True)
                robot.settle(0.3)
                record["gripper_actuated"] = True
            elif vacuum:
                robot.set_suction(False)
                record["gripper_actuated"] = True
            for q in program.preposition[1:]:
                robot.move_joints(q, duration=PREPOSITION_DURATION_S, wait=True)
            q_start = robot.get_joint_positions()
            feedback[0] = q_start
            record["preposition_error_rad"] = float(np.max(np.abs(q_start - program.stream[0])))
            for first, last, action in program.chunks():
                stats = robot.stream_joint_positions(program.stream[first:last + 1], program.dt, clock=clock)
                feedback[first + 1:last + 1] = stats.feedback
                record["streams"].append({"first": first, "last": last, "action": action, **stats.as_dict()})
                if action == GRASP:
                    if jaw:
                        robot.set_gripper_gap(float(grasp_gap_m))
                        robot.settle(GRIPPER_SETTLE_S)
                        record["measured_grasp_gap_m"] = float(robot.get_gripper_gap(measured=True))
                        record["gripper_status"]["after_close"] = robot.gripper_status()
                    elif vacuum:
                        robot.set_suction(True)
                        robot.settle(GRIPPER_SETTLE_S)
                elif action == RELEASE:
                    if jaw:
                        record["gripper_status"]["before_release"] = robot.gripper_status()
                        robot.open_gripper(wait=True)
                        robot.settle(GRIPPER_SETTLE_S)
                        record["gripper_status"]["after_release"] = robot.gripper_status()
                    elif vacuum:
                        robot.set_suction(False)
                        robot.settle(GRIPPER_SETTLE_S)
        except BaseException as exc:
            primary_exc = exc
            robot.stop()
            exc.hardware_record = record  # type: ignore[attr-defined]
            exc.hardware_feedback = feedback  # type: ignore[attr-defined]
            raise
        finally:
            if vacuum:
                try:
                    shutdown_code = robot.shutdown_suction()
                    parsed_shutdown = _strict_int(shutdown_code)
                    if parsed_shutdown is None or parsed_shutdown != 0:
                        raise SafetyGateError(
                            f"shutdown_suction() failed with SDK code {shutdown_code!r}"
                        )
                except Exception as shutdown_exc:
                    record["suction_shutdown_error"] = str(shutdown_exc)
                    if primary_exc is None:
                        raise
    return record, feedback


def feedback_line_deviation(robot: Any, program: HardwareProgram, feedback: np.ndarray) -> list[dict[str, Any]]:
    """Per segment: largest distance (mm) of the measured TCP from the planned straight line."""
    n = int(robot.n_arm)
    model = robot.model
    data = mujoco.MjData(model)
    full = np.asarray(robot.eval_data.qpos, dtype=np.float64).copy()
    site = robot._tcp_site_name()
    out = []
    for seg in program.segments:
        rows = feedback[seg.start:seg.stop + 1]
        rows = rows[np.all(np.isfinite(rows), axis=1)]
        if len(rows) == 0:
            out.append({"name": seg.name, "kind": seg.kind, "samples": 0, "max_line_dev_mm": None})
            continue
        pts = np.empty((len(rows), 3))
        for i, q in enumerate(rows):
            full[:n] = q
            pts[i] = fk_pose(model, data, site, full)[0]
        dev = _line_distance(pts, np.asarray(seg.line_start_m), np.asarray(seg.line_end_m))
        out.append({"name": seg.name, "kind": seg.kind, "samples": int(len(rows)),
                    "max_line_dev_mm": round(float(np.max(dev)) * 1000.0, 3)})
    return out


def object_flags(record: dict[str, Any], grasp_gap_m: float) -> dict[str, bool | None]:
    """``object_detected`` after closing and ``object_held_until_release`` from the gripper readbacks.

    Robotiq reports the object directly (gOBJ 2: contact while closing); other jaws stop wider than
    the commanded gap (more than 2 mm) when something is between the fingers.
    """
    status = record.get("gripper_status", {})

    def held(entry: dict[str, Any] | None) -> bool | None:
        if not entry:
            return None
        regs = entry.get("registers")
        if isinstance(regs, dict) and "gOBJ" in regs:
            return int(regs["gOBJ"]) == 2
        gap = entry.get("gap_mm")
        return None if gap is None else float(gap) > float(grasp_gap_m) * 1000.0 + 2.0

    return {
        "object_detected": held(status.get("after_close")),
        "object_held_until_release": held(status.get("before_release")),
    }
