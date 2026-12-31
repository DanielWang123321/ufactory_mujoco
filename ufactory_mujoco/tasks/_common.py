"""Shared reporting, motion, config overrides, and CLI scaffolding for simulation tasks."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..collision_monitor import CollisionMonitorError
from ..config import (
    EXECUTORS,
    ConfigError,
    ModelResourceError,
    _read_yaml,
    load_task_config,
    task_gripper_mode_error,
)
from ..joint_dynamics import FRICTION_COMPENSATED, JOINT_FRICTION_MODES, selection_from_args
from ..robots import ARMS, MODELS_ROOT
from ..safety import (
    SafetyError,
    check_controller_tcp_offset,
    enforce_single_cycle,
    prepare_verified_real_motion,
    resolve_xarm_ip,
    run_sdk_simulation,
)
from ..trajectory import plan_joint_waypoints
from ..trajectory_check import (
    GRIP_DOWN_QUAT,
    check_box_pack_trajectory,
    check_pick_place_trajectory,
    make_box_pack_checker,
    make_checker,
    scene_table_z,
)
from ..xarm_robot import XArmRobot
from .hardware import (
    HARDWARE_EXECUTOR,
    compile_hardware_program,
    execute_hardware_program,
    feedback_line_deviation,
    object_flags,
)

MODES = ("sim", "dry-run", "sdk-sim", "real")

# Simulated pick-place and box-pack start every arm with the TCP at [300, 0, 300] mm,
# RPY [180, 0, 0] deg. Hardware modes start from the arm's measured pose.
TASK_START = ((0.30, 0.0, 0.30), tuple(float(v) for v in GRIP_DOWN_QUAT))


def write_report(path, report_data):
    """Write ``report_data`` as strict JSON to ``path``; ``None`` skips writing."""
    if path is None:
        return
    text = json.dumps(report_data, ensure_ascii=False, allow_nan=False, indent=2)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text + "\n", encoding="utf-8")


def _mm(z_m: float) -> float:
    return round(z_m * 1000.0, 3)


def table_line(base_plate: bool, table_z: float) -> str:
    """One line on the mount: base plate on or off and the table height in the base frame."""
    return (f"Base plate: {'on' if base_plate else 'off'}; table at z = {table_z * 1000.0:.1f} mm "
            "in the arm base frame")


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        return False
    return math.isfinite(float(value))


def _normalize_task_name(task: str) -> str:
    if not isinstance(task, str):
        raise ValueError(f"unknown manipulation task: {task!r}")
    key = task.strip().replace("_", "-")
    if key in ("pick-place", "box-pack"):
        return key
    raise ValueError(f"unknown manipulation task: {task!r}")


def cycle_succeeded(result: Mapping[str, Any], task: str) -> bool:
    """Return True when one cycle report meets the strict success criteria for ``task``."""
    normalized_task = _normalize_task_name(task)
    if not isinstance(result, Mapping):
        return False
    cube_lifted = result.get("cube_lifted")
    bilateral_contact = result.get("bilateral_contact")
    home_drift = result.get("home_drift_mm")
    if (
        not isinstance(cube_lifted, (bool, np.bool_))
        or not bool(cube_lifted)
        or not isinstance(bilateral_contact, (bool, np.bool_))
        or not bool(bilateral_contact)
        or not _is_finite_number(home_drift)
        or not (float(home_drift) < 10.0)
    ):
        return False
    if normalized_task == "pick-place":
        place_err = result.get("place_error_mm")
        return _is_finite_number(place_err) and float(place_err) < 50.0
    in_box = result.get("in_box")
    return isinstance(in_box, (bool, np.bool_)) and bool(in_box)


def cycles_succeeded(
    cycles: Sequence[Mapping[str, Any]] | None,
    requested_cycles: int,
    task: str,
) -> bool:
    """Return True when all ``requested_cycles`` completed and passed ``task`` criteria."""
    normalized_task = _normalize_task_name(task)
    if type(requested_cycles) is not int or requested_cycles <= 0 or cycles is None:
        return False
    if len(cycles) != requested_cycles:
        return False
    return all(cycle_succeeded(r, normalized_task) for r in cycles)


def task_report(check_report, config, dry_run, requested_cycles, cycles=None, *, task: str | None = None,
                joint_dynamics=None, table_z=0.0,
                collision_event: dict[str, Any] | None = None,
                error_code: int | None = None,
                error: str | None = None):
    """Build the task report from trajectory check results, config, per-cycle results and joint dynamics.

    A run on the base plate also records ``base_plate`` and the table height ``table_z_mm``.
    """
    resolved_task = (
        task
        if task is not None
        else ("box-pack" if getattr(config, "scene", None) == "box_pack" else "pick-place")
    )
    normalized_task = _normalize_task_name(resolved_task)
    report_data = check_report.as_dict("dry-run" if dry_run else "sim")
    report_data.update(
        robot=config.robot,
        gripper=config.gripper,
        executor=config.executor,
        config_sha256=config.sha256,
        joint_dynamics=joint_dynamics,
        trajectory_ok=check_report.ok,
        requested_cycles=requested_cycles,
    )
    if config.base_plate:
        report_data.update(base_plate=True, table_z_mm=_mm(table_z))
    completed = check_report.ok if dry_run else (cycles is not None and len(cycles) == requested_cycles)
    success = check_report.ok and completed
    if not dry_run:
        report_data["cycles"] = cycles or []
        success = success and cycles_succeeded(report_data["cycles"], requested_cycles, normalized_task)
    if collision_event is not None:
        report_data["collision_event"] = collision_event
        report_data["error_code"] = (
            int(error_code) if error_code is not None else int(collision_event.get("error_code", 31))
        )
        if error is not None:
            report_data["error"] = error
        completed = False
        success = False
    elif error_code is not None:
        report_data["error_code"] = int(error_code)
        if error is not None:
            report_data["error"] = error
        completed = False
        success = False
    report_data.update(ok=success, success=success, completed=completed)
    return report_data


def viewer_closed(robot) -> bool:
    """Return True once the passive viewer exists and has been closed by the user."""
    return bool(robot.has_viewer and not robot.viewer_is_running)


def prepare_sim_task(
    robot,
    config,
    *,
    task_section: str,
    task_name: str,
    cycles: int,
    dry_run: bool,
    check_fn,
    report_path: str | None,
) -> tuple[Any, bool]:
    """Validate cycle count and gripper mode, run trajectory check, and handle early exit/dry-run report."""
    if type(cycles) is not int or cycles <= 0:
        raise ValueError("cycles must be a positive integer")
    mode_error = task_gripper_mode_error(
        task_section, config.robot, config.gripper, "dry-run" if dry_run else "sim"
    )
    if mode_error is not None:
        raise ConfigError(mode_error)
    report = check_fn()
    print_phases(report)
    if dry_run or not report.ok:
        write_report(
            report_path,
            task_report(
                report,
                config,
                dry_run,
                cycles,
                task=task_name,
                joint_dynamics=getattr(robot, "joint_dynamics_record", None),
                table_z=scene_table_z(robot.model),
            ),
        )
        return report, True
    return report, False


def run_lift_and_transport(
    mover: "Mover",
    robot,
    report,
    *,
    lift_seg: str,
    transport_seg: str,
    home: np.ndarray,
    above_target: np.ndarray,
    lift_dist: float,
    q_seed: np.ndarray,
    cube_id: int,
) -> tuple[np.ndarray, float] | None:
    """Lift the grasped cube, read its lifted height, and transport above the target."""
    q_seed = mover.segment(lift_seg, home, mover.duration(lift_dist), q_seed, report)
    if viewer_closed(robot):
        return None
    cube_lift_z = float(robot.data.body(cube_id).xpos[2])
    q_seed = mover.segment(
        transport_seg,
        above_target,
        mover.duration(float(np.linalg.norm(above_target - home))),
        q_seed,
        report,
    )
    if viewer_closed(robot):
        return None
    return q_seed, cube_lift_z


def run_retreat_home(
    mover: "Mover",
    robot,
    report,
    *,
    up_seg: str,
    home_seg: str,
    above: np.ndarray,
    home: np.ndarray,
    up_dist: float,
    settle_s: float,
    q_seed: np.ndarray,
) -> np.ndarray | None:
    """Retreat straight above the target, return home, and settle."""
    q_seed = mover.segment(up_seg, above, mover.duration(up_dist), q_seed, report)
    if viewer_closed(robot):
        return None
    q_seed = mover.segment(
        home_seg,
        home,
        mover.duration(float(np.linalg.norm(home - above))),
        q_seed,
        report,
    )
    phase_ctx = (
        robot.collision_phase(home_seg) if hasattr(robot, "collision_phase") else nullcontext()
    )
    with phase_ctx:
        robot.settle(settle_s)
    if viewer_closed(robot):
        return None
    return q_seed


def set_cube(robot, joint_name: str, xy, scene_kind: str) -> None:
    """Place a free-joint cube at ``xy`` on its authored height, upright and at rest."""
    joint_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        raise ValueError(f"Scene has no {joint_name!r} joint; load a {scene_kind} scene")
    adr = int(robot.model.jnt_qposadr[joint_id])
    authored_z = float(robot.model.qpos0[adr + 2])
    robot.data.qpos[adr:adr + 3] = (xy[0], xy[1], authored_z)
    robot.data.qpos[adr + 3:adr + 7] = (1.0, 0.0, 0.0, 0.0)
    dof = int(robot.model.jnt_dofadr[joint_id])
    robot.data.qvel[dof:dof + 6] = 0.0
    mujoco.mj_forward(robot.model, robot.data)


@dataclass(frozen=True)
class Mover:
    """Executor and already-scaled Cartesian/detour limits for one task run."""

    robot: Any
    executor: str
    max_lin_vel: float
    max_lin_acc: float
    detour_max_vel: float
    detour_max_acc: float

    def duration(self, dist: float) -> float:
        """Trapezoidal segment time for distance ``dist`` under the Cartesian limits."""
        if isinstance(dist, bool):
            raise ValueError(f"dist must be finite, got {dist!r}")
        dist_f = abs(float(dist))
        if not math.isfinite(dist_f):
            raise ValueError(f"dist must be finite, got {dist!r}")
        return dist_f / self.max_lin_vel + self.max_lin_vel / self.max_lin_acc + 0.1

    def move(self, pos: np.ndarray, duration: float, q_seed: np.ndarray, *,
             wait: bool = True) -> np.ndarray:
        """Move the TCP to ``pos`` with a grip-down orientation and return the resulting joint seed.

        ``wait=False`` skips the final settle, for a motion that the next one continues.
        """
        robot = self.robot
        if self.executor == "servo_j":
            traj, ok = robot.plan_cartesian_trajectory(
                pos, GRIP_DOWN_QUAT, max_lin_vel=self.max_lin_vel, max_lin_acc=self.max_lin_acc)
            if ok:
                if traj.n_joints != robot.n_arm:
                    raise ValueError(
                        f"planned Cartesian trajectory n_joints must be {robot.n_arm}, got {traj.n_joints}"
                    )
                robot.execute_trajectory(traj, wait=wait)
                return robot.data.qpos.copy()
            q, ok = robot.solve_tcp(pos, GRIP_DOWN_QUAT, q_init=q_seed)
            if not ok:
                raise RuntimeError(f"IK failed for joint move to {pos}")
            robot.move_joints(q[:robot.n_arm], duration, wait=wait)
            return q
        robot.move_tcp(pos, GRIP_DOWN_QUAT, duration=duration, wait=wait)
        return robot.data.qpos.copy()

    def segment(self, name: str, pos: np.ndarray, duration: float, q_seed: np.ndarray,
                report, *, wait: bool = True) -> np.ndarray:
        """Run planned segment ``name``: a joint-space detour when trajectory check planned one, else ``move``."""
        segment = report.segments.get(name)
        phase_ctx = (
            self.robot.collision_phase(name)
            if hasattr(self.robot, "collision_phase")
            else nullcontext()
        )
        with phase_ctx:
            if segment is not None and segment.detour:
                traj = segment.trajectory
                if traj is None:
                    traj = plan_joint_waypoints(
                        segment.waypoints,
                        max_vel=self.detour_max_vel,
                        max_acc=self.detour_max_acc,
                        dt=self.robot.model.opt.timestep,
                        method="stop",
                    )
                self.robot.execute_trajectory(traj, wait=wait)
                return self.robot.data.qpos.copy()
            return self.move(pos, duration, q_seed, wait=wait)


def print_phases(report) -> None:
    """Print each trajectory check phase status and its failure reason."""
    print("Trajectory check:")
    for phase in report.phases:
        reason = f" ({phase.reason})" if phase.reason else ""
        print(f"  {phase.name}: {phase.status}{reason}")


def load_config_overrides(task_name: str, robot: str | None, gripper: str | None, executor: str | None,
                          config: str | None, extra: dict[str, Any] | None = None):
    """Load ``config`` (or built-in ``(task_name, robot)`` preset) with optional CLI overrides."""
    overrides: dict[str, Any] = {}
    if gripper:
        overrides["gripper"] = gripper
    if executor:
        overrides["executor"] = executor
    if extra:
        overrides.update(extra)

    if config is None:
        effective_robot = robot or "xarm6"
        return load_task_config(preset=(task_name, effective_robot), overrides=overrides or None)

    config_path = Path(config)
    if robot is None:
        return load_task_config(config_path, overrides or None)

    custom_raw = _read_yaml(config_path)
    if "robot" in custom_raw and custom_raw["robot"] != robot:
        raise ConfigError(
            f"--robot {robot!r} conflicts with robot {custom_raw['robot']!r} in {config_path}"
        )
    return load_task_config(config_path, overrides or None, preset=(task_name, robot))


def positive_int(value):
    """argparse type for positive integers."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def positive_float(value):
    """argparse type for finite positive floats."""
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def _hardware_execution_summary(record: dict, robot, program, feedback) -> dict:
    """Timing, tracking and measured TCP straightness of a real run, for the report."""
    streams = record.get("streams", [])
    return {
        "preposition_error_rad": record.get("preposition_error_rad"),
        "sent_samples": int(sum(s["sent_samples"] for s in streams)),
        "max_lateness_ms": max((s["max_lateness_ms"] for s in streams), default=None),
        "minor_lateness_count": int(sum(s["minor_lateness_count"] for s in streams)),
        "max_tracking_error_rad": max((s["max_tracking_error_rad"] for s in streams), default=None),
        "max_lag_error_rad": max((s["max_lag_error_rad"] for s in streams), default=None),
        "streams": streams,
        "tcp_line_deviation": feedback_line_deviation(robot, program, feedback),
    }


def close_until_contact(robot, object_body: str, gap_m: float, *, hold_s: float = 0.2) -> float:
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


def write_collision_task_report(
    exc: CollisionMonitorError,
    *,
    report_path: str | None,
    report: Any,
    config: Any,
    cycles: int,
    results: list[dict],
    task_name: str,
    robot: Any,
    active_phase: str | None,
    table_z: float | None,
) -> None:
    """Attach phase fallback, write a collision task report, and mark ``exc._report_written``."""
    event = exc.event_dict()
    if not event.get("phase") and active_phase:
        event["phase"] = active_phase
    write_report(
        report_path,
        task_report(
            report,
            config,
            False,
            cycles,
            results,
            task=task_name,
            joint_dynamics=getattr(robot, "joint_dynamics_record", None),
            table_z=table_z,
            collision_event=event,
            error_code=exc.error_code,
            error=str(exc),
        ),
    )
    exc._report_written = True


@contextmanager
def track_sim_task_report(
    robot: Any,
    config: Any,
    *,
    report: Any,
    report_path: str | None,
    cycles: int,
    results: list[dict],
    task_name: str,
):
    """Track active collision phase and write either a collision or completion task report."""
    phase = {"active": ""}
    try:
        yield phase
    except CollisionMonitorError as exc:
        write_collision_task_report(
            exc,
            report_path=report_path,
            report=report,
            config=config,
            cycles=cycles,
            results=results,
            task_name=task_name,
            robot=robot,
            active_phase=phase["active"],
            table_z=scene_table_z(robot.model),
        )
        raise
    else:
        write_report(
            report_path,
            task_report(
                report,
                config,
                False,
                cycles,
                results,
                task=task_name,
                joint_dynamics=getattr(robot, "joint_dynamics_record", None),
                table_z=scene_table_z(robot.model),
            ),
        )


def _run_hardware_manipulation(command: str, args, config) -> tuple[int, dict]:
    """Run sdk-sim or real mode with fail-closed calibration, trajectory check, and cycle checks.

    Both modes compile the planned motions into TCP straight lines streamed as joint positions
    (``tasks.hardware``) and replay that stream in controller simulation. A real run then sends the
    same program to the arm, refusing to move unless the replay passed.
    """
    mode = args.mode
    enforce_single_cycle(args.cycles, mode)
    ip = resolve_xarm_ip(args.ip)
    if not ip:
        raise SafetyError(f"mode={mode!r} requires --ip or XARM_IP")
    if mode == "real" and not args.confirm_real:
        raise SafetyError("real motion requires explicit confirmation (--confirm-real); refusing to move")

    with XArmRobot(
        ip,
        robot=config.robot,
        gripper=config.gripper,
        scene=config.scene,
        model_path=config.scene_spec(),
        calibration=args.calibration,
        read_only=True,
        vacuum_hardware_version=getattr(args, "vacuum_hardware_version", 1),
    ) as robot:
        table_z = scene_table_z(robot.model)
        print(table_line(config.base_plate, table_z))
        if command == "pick-place":
            task_checker = make_checker(config.scene_spec())
            report = check_pick_place_trajectory(robot, config, checker=task_checker)
            task_cfg = config.pick_place
        else:
            task_checker = make_box_pack_checker(config.scene_spec())
            report = check_box_pack_trajectory(robot, config, cycles=1, checker=task_checker)
            task_cfg = config.box_pack

        tcp_check = check_controller_tcp_offset(
            robot._arm, tool=config.gripper, mode=mode, expected_load=robot.tool_load()
        )
        program = compile_hardware_program(robot, report, task_cfg, task_checker)
        report_data = report.as_dict(mode)
        report_data.update(
            robot=config.robot,
            gripper=config.gripper,
            executor=HARDWARE_EXECUTOR,
            requested_executor=config.executor,
            serial_number=robot.serial_number,
            calibration_sha256=robot.calibration.sha256,
            config_sha256=config.sha256,
            base_plate=config.base_plate,
            table_z_mm=_mm(table_z),
            trajectory_ok=report.ok,
            requested_cycles=args.cycles,
            tcp_offset_check=tcp_check,
            hardware_program=program.as_dict(),
        )
        sim_result = run_sdk_simulation(
            robot._arm,
            robot=config.robot,
            calibration=robot.calibration,
            planned_trajectory_rad=program.stream,
            checker=task_checker,
            trajectory_ok=report.ok,
            cycles=args.cycles,
            step_dt_s=program.dt,
        )
        report_data["sdk_sim"] = sim_result.as_dict()
        if mode == "sdk-sim":
            ok = bool(report.ok and sim_result.passed)
            report_data.update(ok=ok, success=ok, completed=True)
            return (0 if ok else 1), report_data

        report_data["confirm_real"] = True
        if not sim_result.passed:
            report_data["error"] = "sdk-sim replay of the program failed; real motion refused"
            print(report_data["error"], file=sys.stderr)
            report_data.update(ok=False, success=False, completed=False)
            return 1, report_data
        verified_motion = prepare_verified_real_motion(
            robot._arm,
            robot=config.robot,
            calibration=robot.calibration,
            trajectory_ok=report.ok,
            confirm_real=bool(args.confirm_real),
            cycles=args.cycles,
            sim_result=sim_result,
            expected_start_q=program.preposition[0],
            live_q=lambda: robot.get_joint_positions(),
            hardware_program=program,
            bound_connection=robot,
        )
        robot.unlock_motion(verified_motion)
        grasp_gap_m = float(task_cfg.grasp_gap_m)
        vacuum = robot.gripper_kind == "vacuum"
        error = None
        try:
            record, feedback = execute_hardware_program(robot, program, grasp_gap_m=grasp_gap_m)
        except Exception as exc:
            record = getattr(exc, "hardware_record", {})
            feedback = getattr(exc, "hardware_feedback", np.full(program.stream.shape, np.nan))
            error = f"{type(exc).__name__}: {exc}"
        try:
            home_err_rad: float | None = float(
                np.max(np.abs(robot.get_joint_positions() - program.stream[-1])))
        except Exception:
            home_err_rad = None
        measured = record.get("measured_grasp_gap_m")
        actuated = bool(record.get("gripper_actuated", False))
        report_data.update(
            gripper_actuated=actuated,
            vacuum_hardware_version=getattr(args, "vacuum_hardware_version", 1) if vacuum else None,
            commanded_grasp_gap_m=grasp_gap_m if actuated and not vacuum else None,
            measured_grasp_gap_m=measured,
            object_grasped_inferred=bool(measured > grasp_gap_m + 0.002) if measured is not None else False,
            **object_flags(record, grasp_gap_m),
            gripper_status=record.get("gripper_status", {}),
            hardware_execution=_hardware_execution_summary(record, robot, program, feedback),
            final_joint_error_rad=home_err_rad,
        )
        ok = bool(error is None and report.ok and home_err_rad is not None and home_err_rad < 0.05)
        if error is not None:
            report_data["error"] = error
            print(error, file=sys.stderr)
        report_data.update(ok=ok, success=ok, completed=error is None)
        return (0 if ok else 1), report_data


def manipulation_main(command, argv=None):
    """Shared CLI for ``pick-place`` and ``box-pack``: parse arguments, run the mode, return the exit code."""
    task = importlib.import_module(f"ufactory_mujoco.tasks.{command.replace('-', '_')}")
    parser = argparse.ArgumentParser(prog=f"ufactory-mujoco {command}", description=task.__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=tuple(ARMS), default=None,
                        help="arm key (defaults to xarm6 when --config is omitted)")
    parser.add_argument("--gripper", help="override the preset or config gripper")
    parser.add_argument("--executor", choices=EXECUTORS,
                        help="servo_cartesian (default) tracks TCP waypoints; servo_j moves the joints through IK")
    parser.add_argument("--config", help="custom config YAML overriding the robot default")
    parser.add_argument("--base-plate", action="store_true",
                        help="the arm stands on its UFACTORY base plate (xArm 8 mm, UF850 10 mm, Lite 6 5 mm): "
                             "the floor and the props sit one plate thickness lower and the task heights "
                             "count from the table (config: base_plate: true). Only with the plate fitted")
    parser.add_argument("--mode", choices=MODES, default=None,
                        help="execution mode: sim (default), dry-run, sdk-sim, or real")
    parser.add_argument("--ip", default=None, help="xArm controller IPv4 address (or XARM_IP)")
    parser.add_argument(
        "--calibration",
        help="optional robot-bound kinematic calibration YAML (auto-synced from controller FK in sdk-sim/real)",
    )
    parser.add_argument(
        "--joint-friction", choices=JOINT_FRICTION_MODES, default=None,
        help=(
            "sim/dry-run arm joint dry-friction model: "
            "compensated (default; frictionloss 0) or coulomb (physical Coulomb frictionloss)"
        ),
    )
    parser.add_argument("--dynamics-calibration",
                        help="sim/dry-run per-unit joint dynamics calibration YAML path, filename, or 'auto' "
                             "(with --calibration; falls back to XARM_DYNAMICS_CALIBRATION)")
    parser.add_argument("--dynamics-calibration-dir",
                        help="directory searched for bare --dynamics-calibration filenames "
                             "(default: XARM_DYNAMICS_CALIBRATION_DIR, ./calibrations)")
    parser.add_argument("--collision-sensitivity", type=int, choices=range(0, 6), default=None,
                        help="sim: enable C31 current-dynamics collision detection (0=off, 1..5=sensitivity)")
    parser.add_argument("--collision-rebound", action="store_true",
                        help="sim: execute post-collision joint rebound when C31 triggers")
    parser.add_argument("--confirm-real", action="store_true",
                        help="explicitly confirm single-cycle real robot motion")
    parser.add_argument("--headless", action="store_true", help="run without a viewer")
    parser.add_argument("--dry-run", action="store_true", help="check trajectory without physics steps")
    parser.add_argument("--report", help="write JSON relative to the current directory")
    parser.add_argument("--cycles", type=positive_int, default=1,
                        help="number of cycles (default: 1; box-pack: up to one per feed cube; "
                             "sdk-sim and real: 1)")
    if command == "box-pack":
        parser.add_argument("--speed", type=positive_float,
                            help="motion speed multiplier (default: the preset speed_scale, 1.0)")
    else:
        parser.add_argument("--vacuum-hardware-version", type=int, choices=(1, 2), default=1,
                            help="vacuum gripper hardware version for real runs: 1 plug-in (TGPIO 0/1, "
                                 "default) or 2 contact (TGPIO 3/4)")
    args = parser.parse_args(argv)

    if args.dry_run and args.mode not in (None, "dry-run"):
        parser.error("--dry-run cannot be combined with --mode " + str(args.mode))
    effective_mode = "dry-run" if args.dry_run else (args.mode or "sim")
    args.mode = effective_mode
    args.dry_run = effective_mode == "dry-run"

    code = 1
    report_data = None
    try:
        if not MODELS_ROOT.is_dir():
            raise FileNotFoundError(f"Model resource directory not found: {MODELS_ROOT}")
        load_args = [args.robot, args.gripper, args.executor, args.config]
        if command == "box-pack":
            load_args.append(args.speed)
        config = task._load(*load_args, base_plate=args.base_plate)
        expected_scene = "pick_place" if command == "pick-place" else "box_pack"
        if config.scene != expected_scene:
            raise ConfigError(
                f"{command} requires scene={expected_scene!r}, got {config.scene!r}"
            )
        if command == "box-pack" and args.cycles > len(config.box_pack.feed_xy):
            raise ConfigError(f"cycles must be in 1..{len(config.box_pack.feed_xy)}")
        mode_error = task_gripper_mode_error(expected_scene, config.robot, config.gripper, effective_mode)
        if mode_error is not None:
            raise ConfigError(mode_error)
        if effective_mode in ("sdk-sim", "real") and (
            args.dynamics_calibration
            or args.dynamics_calibration_dir
            or args.joint_friction not in (None, FRICTION_COMPENSATED)
        ):
            raise ConfigError(
                "--joint-friction and --dynamics-calibration set the MuJoCo simulation (sim, dry-run); "
                f"{effective_mode} runs on the controller"
            )
        if effective_mode != "sim" and (
            args.collision_sensitivity is not None or args.collision_rebound
        ):
            if effective_mode == "dry-run":
                raise ConfigError(
                    "--collision-sensitivity and --collision-rebound apply only to MuJoCo simulation "
                    "(--mode sim); dry-run only checks trajectory without physics steps"
                )
            raise ConfigError(
                "--collision-sensitivity and --collision-rebound apply only to MuJoCo simulation "
                f"(--mode sim); {effective_mode} does not modify controller collision settings"
            )
        resolved_collision_sensitivity = (
            0 if args.collision_sensitivity is None else args.collision_sensitivity
        )
        offline_calib = None
        offline_sn: str | None = None
        if effective_mode not in ("sdk-sim", "real") and args.calibration:
            from ..calibration import load_kinematics_calibration

            offline_calib = load_kinematics_calibration(
                args.calibration, robot=config.robot
            )
            offline_sn = offline_calib.serial_number
        joint_dynamics = (
            None
            if effective_mode in ("sdk-sim", "real")
            else selection_from_args(
                args.joint_friction,
                args.dynamics_calibration,
                robot=config.robot,
                serial_number=offline_sn,
                calibration_dir=args.dynamics_calibration_dir,
                auto_sn_hint=(
                    "pass --calibration <kinematics.yaml> for offline SN lookup, "
                    "or pass an explicit --dynamics-calibration YAML path/filename"
                ),
            )
        )
    except ModelResourceError as exc:
        report_data = {"error": str(exc)}
    except (ConfigError, ValueError, TypeError, KeyError) as exc:
        code = 2
        report_data = {"error": str(exc)}
    except Exception as exc:
        report_data = {"error": f"{type(exc).__name__}: {exc}"}
    else:
        if effective_mode in ("sdk-sim", "real"):
            try:
                code, hw_report = _run_hardware_manipulation(command, args, config)
                try:
                    write_report(args.report, hw_report)
                except (OSError, ValueError, TypeError) as exc:
                    print(f"Report failed: {exc}", file=sys.stderr)
                    code = 1
            except Exception as exc:
                report_data = {"error": f"{type(exc).__name__}: {exc}"}
        else:
            try:
                sim_kwargs: dict[str, Any] = {
                    "viewer": not args.headless and not args.dry_run,
                    "start": TASK_START,
                    "joint_dynamics": joint_dynamics,
                    "collision_sensitivity": resolved_collision_sensitivity,
                    "collision_rebound": bool(args.collision_rebound),
                }
                if offline_calib is not None:
                    sim_kwargs["calibration"] = offline_calib
                with task.SimRobot(
                    config.scene_spec(),
                    **sim_kwargs,
                ) as robot:
                    run = task.run_pick_place if command == "pick-place" else task.run_box_pack
                    outcome = run(robot, config, cycles=args.cycles,
                                  dry_run=args.dry_run, report_path=args.report)
                ok = outcome.ok if args.dry_run else cycles_succeeded(outcome, args.cycles, command)
                code = 0 if ok else 1
            except CollisionMonitorError as exc:
                code = 1
                if getattr(exc, "_report_written", False):
                    print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
                else:
                    report_data = {
                        "error": f"{type(exc).__name__}: {exc}",
                        "error_code": exc.error_code,
                        "collision_event": exc.event_dict(),
                    }
            except Exception as exc:
                report_data = {"error": f"{type(exc).__name__}: {exc}"}
    if report_data is not None:
        print(report_data["error"], file=sys.stderr)
        report_data.update(ok=False, success=False, completed=False,
                           mode=effective_mode, exit_code=code)
        try:
            write_report(args.report, report_data)
        except (OSError, ValueError, TypeError) as exc:
            print(f"Report failed: {exc}", file=sys.stderr)
            code = 1
    print(f"\n{command}: {'PASS' if code == 0 else 'FAIL'}")
    return code
