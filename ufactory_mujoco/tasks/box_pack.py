#!/usr/bin/env python3
"""Box-packing showcase for five arm and gripper pairs.

Geometry, speed and grasp gap come from the box_pack presets in configs/default.yaml.
Each cycle picks one feed cube, transports it above the box, and releases it
release_above_rim_m above the rim; the cube free-falls and may rebound.
speed_scale shortens commanded durations; free-fall physics is not scaled.

Success: every released cube is at rest with its collision bounds inside the
box (1 mm contact tolerance) and the TCP returns within 10 mm of home.

Usage:
    ufactory-mujoco box-pack
    ufactory-mujoco box-pack --robot lite6 --cycles 3 --speed 2.0
    ufactory-mujoco box-pack --dry-run
"""

import mujoco
import numpy as np

from ufactory_mujoco import CollisionMonitorError, SimRobot
from ufactory_mujoco.preflight import (
    GRIP_DOWN_QUAT,
    _close_until_contact,
    _cube_rest_z,
    box_task_heights,
    cube_box_margin,
    preflight_box_pack,
    scene_table_z,
)

from . import _common
from ._common import manipulation_main, task_report, write_report

IN_BOX_TOL_M = 1e-3
_REST_LIN_VEL = 2e-3
_REST_ANG_VEL = 2e-2
_REST_HOLD_S = 0.15


def _wait(task, seconds: float) -> float:
    return seconds / task.speed_scale


def _settle_cube(robot: SimRobot, cube_name: str, timeout: float) -> bool:
    """Free-fall settle: step until the cube is at rest or the timeout hits."""
    joint_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_JOINT, cube_name)
    dof = int(robot.model.jnt_dofadr[joint_id])
    state = {"since": None}

    def at_rest() -> bool:
        vel = robot.data.qvel[dof:dof + 6]
        if (np.linalg.norm(vel[:3]) < _REST_LIN_VEL
                and np.linalg.norm(vel[3:]) < _REST_ANG_VEL):
            if state["since"] is None:
                state["since"] = robot.data.time
            return robot.data.time - state["since"] >= _REST_HOLD_S
        state["since"] = None
        return False

    return robot.settle_until(at_rest, timeout)


def run_box_pack(robot: SimRobot, config, cycles: int = 1, *,
                 dry_run: bool = False, report_path: str | None = None):
    """Run the box-pack sequence and return one report dict per cycle.

    ``dry_run`` only preflights. A failed preflight does not step the simulation.
    """
    report, done = _common.prepare_sim_task(
        robot,
        config,
        task_section="box_pack",
        task_name="box-pack",
        cycles=cycles,
        dry_run=dry_run,
        preflight_fn=lambda: preflight_box_pack(robot, config, cycles),
        report_path=report_path,
    )
    if done:
        return report if dry_run else []

    task = config.box_pack
    s = task.speed_scale
    mover = _common.Mover(robot, config.executor, task.cart_v_m_s * s, task.cart_a_m_s2 * s * s,
                          np.deg2rad(90.0) * s, 3.5 * s)
    h, q_seed = box_task_heights(robot, task)
    n_arm = robot.n_arm

    results = []
    active_phase = ""
    try:
        for i in range(cycles):
            tag = f"#{i + 1}"
            cube = f"cube_{i}"
            feed = np.asarray(task.feed_xy[i], dtype=float)
            drop = np.asarray(task.drop_xy[i], dtype=float)
            _common.set_cube(robot, cube, feed, "box-pack")
            cube_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, cube)
            cube_z0 = _cube_rest_z(robot, cube)
            if _common.viewer_closed(robot):
                break
            print(f"\n--- Cycle {i + 1}/{cycles}: {config.robot} {config.gripper} "
                  f"{config.executor} x{task.speed_scale:g}, {cube} at "
                  f"({feed[0]:.3f}, {feed[1]:.3f}) ---")

            home = np.array([feed[0], feed[1], h["lift_z"]])
            pre_grasp = np.array([feed[0], feed[1], h["pre_grasp_z"]])
            grasp = np.array([feed[0], feed[1], h["grasp_z"]])
            above_box = np.array([drop[0], drop[1], h["lift_z"]])
            release = np.array([drop[0], drop[1], h["release_z"]])

            q_home, ok = robot.solve_tcp(home, GRIP_DOWN_QUAT, q_init=q_seed)
            if not ok:
                raise RuntimeError(f"IK failed for the deployment pose above {feed}")

            print("  Open gripper and deploy above the feed cube ...")
            active_phase = f"open_gripper{tag}"
            with robot.collision_phase(active_phase):
                robot.open_gripper(wait=False)
                robot.settle(_wait(task, 0.5))
            deploy_seg = report.segments.get(f"approach_deploy{tag}")
            active_phase = f"approach_deploy{tag}"
            if deploy_seg is not None and deploy_seg.detour:
                q_seed = mover.segment(f"approach_deploy{tag}", home, _wait(task, 3.0), q_home, report)
            else:
                with robot.collision_phase(active_phase):
                    robot.move_joints(q_home[:n_arm], duration=_wait(task, 3.0))
                q_seed = robot.data.qpos.copy()
            if _common.viewer_closed(robot):
                break
            print("  Approach pre-grasp and descend ...")
            active_phase = f"approach_pre{tag}"
            q_seed = mover.segment(f"approach_pre{tag}", pre_grasp,
                                   mover.duration(abs(h["lift_z"] - h["pre_grasp_z"])),
                                   q_seed, report)
            if _common.viewer_closed(robot):
                break
            active_phase = f"approach_grasp{tag}"
            q_seed = mover.segment(f"approach_grasp{tag}", grasp,
                                   mover.duration(abs(h["pre_grasp_z"] - h["grasp_z"])),
                                   q_seed, report)
            if _common.viewer_closed(robot):
                break

            print(f"  Close gripper to gap {task.grasp_gap_m * 1000:.0f} mm ...")
            active_phase = f"grasp{tag}"
            with robot.collision_phase(active_phase):
                gap = _close_until_contact(robot, cube, task.grasp_gap_m)
            if _common.viewer_closed(robot):
                break
            print(f"  Bilateral pad contact at {gap * 1000:.0f} mm; lifting ...")

            active_phase = f"抬起{tag}"
            lifted = _common.run_lift_and_transport(
                mover,
                robot,
                report,
                lift_seg=f"抬起{tag}",
                transport_seg=f"运送{tag}",
                home=home,
                above_target=above_box,
                lift_dist=abs(h["lift_z"] - h["grasp_z"]),
                q_seed=q_seed,
                cube_id=cube_id,
            )
            if lifted is None:
                break
            q_seed, cube_lift_z = lifted
            cube_lifted = cube_lift_z > cube_z0 + 0.05

            print(f"  Release {task.release_above_rim_m * 1000:.0f} mm above the rim ...")
            active_phase = f"释放{tag}"
            q_seed = mover.segment(f"释放{tag}", release,
                                   mover.duration(abs(h["lift_z"] - h["release_z"])),
                                   q_seed, report)
            if _common.viewer_closed(robot):
                break
            released_z = float(robot.data.body(cube_id).xpos[2])
            active_phase = f"release{tag}"
            with robot.collision_phase(active_phase):
                robot.open_gripper(wait=False)
                rested = _settle_cube(robot, cube, task.settle_timeout_s)
            if _common.viewer_closed(robot):
                break

            print("  Retreat and return home ...")
            active_phase = f"return_up{tag}"
            if (
                _common.run_retreat_home(
                    mover,
                    robot,
                    report,
                    up_seg=f"return_up{tag}",
                    home_seg=f"return_home{tag}",
                    above=above_box,
                    home=home,
                    up_dist=abs(h["lift_z"] - h["release_z"]),
                    settle_s=_wait(task, 0.5),
                    q_seed=q_seed,
                )
                is None
            ):
                break

            rest_pos = robot.data.body(cube_id).xpos.copy()
            rest_quat = robot.data.body(cube_id).xquat.copy()
            margin_m = cube_box_margin(task, rest_pos, rest_quat, scene_table_z(robot.model))
            in_box = bool(rested) and bool(margin_m >= -IN_BOX_TOL_M)
            tcp_final, _ = robot.get_tcp_pose()
            home_drift_mm = float(np.linalg.norm(tcp_final - home) * 1000.0)
            result = {
                "robot": config.robot,
                "gripper": config.gripper,
                "executor": config.executor,
                "speed_scale": task.speed_scale,
                "cycle": i + 1,
                "cube": cube,
                "grasp_gap_m": gap,
                "cube_lifted": bool(cube_lifted),
                "bilateral_contact": True,
                "released_z": released_z,
                "cube_rested": bool(rested),
                "rest_xyz": [float(v) for v in rest_pos],
                "bounds_margin_mm": float(margin_m * 1000.0),
                "in_box": in_box,
                "home_drift_mm": home_drift_mm,
            }
            results.append(result)
            print(f"  cube_lifted={result['cube_lifted']} (z={cube_lift_z:.3f})  "
                  f"in_box={in_box} (margin={result['bounds_margin_mm']:.1f} mm)  "
                  f"home_drift={home_drift_mm:.1f} mm")
    except CollisionMonitorError as exc:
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
                task="box-pack",
                joint_dynamics=getattr(robot, "joint_dynamics_record", None),
                table_z=scene_table_z(robot.model),
                collision_event=event,
                error_code=exc.error_code,
                error=str(exc),
            ),
        )
        exc._report_written = True
        raise
    write_report(report_path, task_report(report, config, False, cycles, results,
                                          task="box-pack",
                                          joint_dynamics=getattr(robot, "joint_dynamics_record", None),
                                          table_z=scene_table_z(robot.model)))
    return results


def _load(robot: str | None, gripper: str | None, executor: str | None, config: str | None,
          speed: float | None, *, base_plate: bool = False):
    extra: dict = {"box_pack": {"speed_scale": speed}} if speed is not None else {}
    if base_plate:
        extra["base_plate"] = True
    return _common.load_overlay("box_pack", robot, gripper, executor, config, extra or None)


def main(argv=None) -> None:
    """``ufactory-mujoco box-pack`` command line entry point."""
    raise SystemExit(manipulation_main("box-pack", argv))


if __name__ == "__main__":
    main()
