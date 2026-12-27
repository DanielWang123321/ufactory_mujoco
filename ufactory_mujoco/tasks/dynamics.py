#!/usr/bin/env python3
"""Five-arm dynamics, collision and monitored motion validation.

    ufactory-mujoco dynamics
    ufactory-mujoco dynamics --robot all --headless --report build/dynamics/report.json

All modes execute home -> ready -> target -> ready. No robot SDK is required.
The xArm6 additionally retains the historical 3 kg payload checks.
"""

import argparse
import hashlib
import json
import platform
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ufactory_mujoco.calibration import (
    apply_calibration_to_model,
    has_per_unit_kinematics_calibration,
    read_tcp_offset_settled,
)
from ufactory_mujoco.collision_monitor import CollisionMonitorError
from ufactory_mujoco.config import arm_scene_spec, resolve_arm_scene
from ufactory_mujoco.dynamics import MAX_DYNAMICS_MOVE_SPEED_RAD_S, ArmDynamics
from ufactory_mujoco.ft_sensor import has_ft_sensor, is_hardware_ft_sensor_enabled
from ufactory_mujoco.joint_dynamics import (
    DEFAULT_JOINT_DYNAMICS,
    PROFILES,
    JointDynamicsError,
    JointDynamicsSelection,
    selection_from_args,
)
from ufactory_mujoco.planning import CollisionChecker
from ufactory_mujoco.robots import ARMS, model_dir
from ufactory_mujoco.safety import (
    SafetyGateError,
    check_controller_tcp_offset,
    prepare_verified_real_motion,
    resolve_xarm_ip,
    run_sdk_simulation,
    stream_sha256,
    tool_stack_for_gripper_key,
)
from ufactory_mujoco.sim_robot import SimRobot, _quintic
from ufactory_mujoco.trajectory import plan_ptp_quintic
from ufactory_mujoco.xarm_robot import XArmRobot

from ._common import write_report

# Report format identifier written to every JSON report; kept stable for report consumers.
VALIDATION_VERSION = "batch6-v1"
THRESHOLDS = {
    "mass_asymmetry": 1e-12,              # strict <
    "mass_min_eigenvalue": 0.0,          # strict >
    "coriolis_at_rest_nm": 1e-9,         # strict <
    "id_fd_round_trip_rad_s2": 1e-8,     # strict <
    "penetration_m": 1e-6,               # <=
    "joint_limit_excess_rad": 1e-6,      # <=
    "arrival_error_rad": 0.01,           # strict <
    "collision_fixture_penetration_m": 0.001,  # strict >
    "payload_gravity_error_nm": 1e-6,    # <=
    "payload_reference_relative_error": 0.05,  # <=
    "feedforward_utilization": 1.0,     # <=
}
SETTLE_SECONDS = 0.3
XARM6 = model_dir("xarm6") / "xarm6.xml"
SCENE = model_dir("xarm6") / "scene.xml"
READY = np.array([0.0, -0.8, -1.2, 1.0, 0.3, 0.0])
TARGET = np.array([0.5, -1.2, -1.0, 0.8, 0.6, 0.4])
PAYLOAD = (3.0, [0.0, 0.0, 0.021])
REAL_J2, REAL_J3 = -5.46, -21.10  # Historical reference, no new hardware run.
REAL_TOL = THRESHOLDS["payload_reference_relative_error"]

# Fixed fixtures; never regenerate these from the current calculation.
PAYLOAD_GRAVITY_BASELINE = (
    0.0, -5.462099852974736, -21.552282045241267,
    -1.548964151681691, -1.5779067359994878, 0.0025181361379145173,
)
PRESETS = {
    "lite6": (np.deg2rad([0.0, 9.9, 31.8, 0.0, 21.9, 0.0]),
              [0.3, -0.8, 0.3, 0.2, 0.5, -0.3]),
    "xarm5": ([0.0] * 5, [0.3, -0.7, -0.3, 0.2, 0.6]),
    "xarm6": (READY, TARGET),
    "xarm7": ([0.0] * 7, [0.3, -0.7, 0.2, 0.5, 0.2, 0.2, -0.3]),
    "uf850": ([0.0] * 6, [0.3, -0.7, -0.3, 0.2, 0.4, -0.3]),
}
# First >1 mm penetration in each arm's independent seed-0, 32-pose sample.
COLLISION_POSES = {
    "lite6": [4.4912779532244995, -2.4421365994120947, 3.8039540832087884,
              -4.075834722372415, 1.5719836474992492, 0.5210174489137813],
    "xarm5": [-4.075834722372415, 1.5261273360880185, -1.6967320630183966,
              -0.24399488248358114, -0.9715417572861691],
    "xarm6": [1.4499731572157986, -0.46543364612869365, 0.1804877813170438,
              6.042359584490842, 1.621323856490987, 1.8907284401063622],
    "xarm7": [1.721112608322577, -0.9384678630531413, -5.768301128278682,
              -0.12390299981069924, 3.93667286848152, 2.7198016036837824,
              1.3400256798851737],
    "uf850": [4.4912779532244995, -2.149079088088024, -1.0972818286577795,
              -4.075834722372415, 1.5719836474992492, 0.5210174489137813],
}


class ValidationFailure(RuntimeError):
    """A failed or incomplete validation; stops this arm's motion."""


@dataclass(frozen=True)
class MotionSegment:
    """One monitored joint move: name, goal joints (rad) and duration (s)."""
    name: str
    goal: np.ndarray
    duration: float


def motion_segments(ready, target) -> tuple[MotionSegment, ...]:
    """Deploy to ``ready``, move to ``target`` and return to ``ready``."""
    return (
        MotionSegment("deploy", np.asarray(ready), 1.5),
        MotionSegment("outbound", np.asarray(target), 3.0),
        MotionSegment("return", np.asarray(ready), 3.0),
    )


def command_phases(home, segments, dt):
    """The exact move_joints quintic command samples, plus constant holds."""
    start = np.asarray(home, dtype=float)
    for segment in segments:
        steps = int(np.ceil(segment.duration / dt))
        times = np.minimum(np.arange(1, steps + 1) * dt, segment.duration)
        yield segment.name, _quintic(times, start, segment.goal, segment.duration)
        yield segment.name + "_settle", np.tile(
            segment.goal, (int(np.ceil(SETTLE_SECONDS / dt)), 1))
        start = segment.goal


def make_checker(scene) -> CollisionChecker:
    """Collision checker that only ignores contact between the base link and the world."""
    # Do not ignore world contacts involving any moving link.
    return CollisionChecker(scene, ignore_pairs=[("link_base", "world")])


def finite_array(value, shape, name) -> np.ndarray:
    """Return ``value`` as a float array, raising ValidationFailure unless it is finite with ``shape``."""
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValidationFailure(f"{name}: expected finite array of shape {shape}")
    return array


def pose_metrics(checker: CollisionChecker, q) -> dict:
    """Minimum distance, penetration, joint-limit excess and collision flags for joint pose ``q``."""
    q = finite_array(q, (checker.n_arm_qpos,), "joint position")
    contacts = checker._contacts(q)
    if any(not np.isfinite(distance) for _, _, distance in contacts):
        raise ValidationFailure("non-finite contact distance")
    distance = min((d for _, _, d in contacts), default=None)
    colliding = [(a, b, d) for a, b, d in contacts if d < 0]
    return {
        "min_distance_m": distance,
        "penetration_m": max(0.0, -distance) if distance is not None else 0.0,
        "joint_limit_excess_rad": float(max(
            0.0, np.max(checker.q_lo - q), np.max(q - checker.q_hi))),
        "in_collision": bool(colliding),
        "self_collision": any(a != 0 and b != 0 for a, b, _ in colliding),
        "floor_collision": any(a == 0 or b == 0 for a, b, _ in colliding),
    }


def safety_failures(metrics) -> list[str]:
    """Threshold violations (penetration, joint-limit excess) for one ``pose_metrics`` result."""
    failures = []
    if metrics["penetration_m"] > THRESHOLDS["penetration_m"]:
        failures.append(f"penetration {metrics['penetration_m']:.9g} m")
    if metrics["joint_limit_excess_rad"] > THRESHOLDS["joint_limit_excess_rad"]:
        failures.append(f"joint limit excess {metrics['joint_limit_excess_rad']:.9g} rad")
    return failures


def check_dynamics(dyn: ArmDynamics, poses, rng) -> dict:
    """Rigid-body identities at named and random poses, with no added load."""
    n = dyn.n_arm
    records, failures = [], []
    for name, q in poses:
        record = {"pose": name, "q": q.tolist()}
        records.append(record)
        try:
            matrix = finite_array(dyn.mass_matrix(q), (n, n), "mass matrix")
            gravity = finite_array(dyn.gravity(q), (n,), "gravity")
            coriolis = finite_array(dyn.coriolis(q, np.zeros(n)), (n,), "Coriolis")
            qd, qdd = rng.uniform(-1, 1, n), rng.uniform(-2, 2, n)
            tau = finite_array(dyn.inverse_dynamics(q, qd, qdd), (n,), "inverse dynamics")
            recovered = finite_array(dyn.forward_dynamics(q, qd, tau), (n,), "forward dynamics")
            record.update(
                mass_asymmetry=float(np.max(np.abs(matrix - matrix.T))),
                mass_min_eigenvalue=float(np.min(np.linalg.eigvalsh(matrix))),
                gravity_nm=gravity.tolist(),
                coriolis_at_rest_nm=float(np.max(np.abs(coriolis))),
                id_fd_round_trip_rad_s2=float(np.max(np.abs(recovered - qdd))),
            )
            for metric in ("mass_asymmetry", "coriolis_at_rest_nm", "id_fd_round_trip_rad_s2"):
                if not record[metric] < THRESHOLDS[metric]:
                    failures.append(f"{name}: {metric} = {record[metric]:.9g}")
            if not record["mass_min_eigenvalue"] > 0:
                failures.append(f"{name}: mass matrix is not positive definite")
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
    valid = [record for record in records if "mass_asymmetry" in record]
    return {
        "success": not failures,
        "pose_count": len(poses),
        "evaluated_pose_count": len(valid),
        "mass_asymmetry": max((r["mass_asymmetry"] for r in valid), default=None),
        "mass_min_eigenvalue": min((r["mass_min_eigenvalue"] for r in valid), default=None),
        "coriolis_at_rest_nm": max((r["coriolis_at_rest_nm"] for r in valid), default=None),
        "id_fd_round_trip_rad_s2": max((r["id_fd_round_trip_rad_s2"] for r in valid), default=None),
        "poses": records,
        "failures": failures,
    }


def check_feedforward(dyn: ArmDynamics, q, dt: float) -> dict:
    """Check that inverse-dynamics feedforward along ``q`` stays inside the actuator force ranges."""
    tau = finite_array(dyn.feedforward_traj(q, dt), (len(q), dyn.n_arm), "feedforward")
    ranges = finite_array(dyn.model.actuator_forcerange, (dyn.n_arm, 2), "actuator ranges")
    if (not np.all(dyn.model.actuator_forcelimited)
            or np.any(ranges[:, 0] >= 0) or np.any(ranges[:, 1] <= 0)):
        raise ValidationFailure("expected bounded, signed actuator force ranges")
    minimum, maximum = tau.min(axis=0), tau.max(axis=0)
    utilization = float(np.max(np.where(tau >= 0, tau / ranges[:, 1], tau / ranges[:, 0])))
    passed = bool(np.all(minimum >= ranges[:, 0]) and np.all(maximum <= ranges[:, 1]))
    return {
        "success": passed, "samples": len(q), "dt_s": dt,
        "min_tau_nm": minimum.tolist(), "max_tau_nm": maximum.tolist(),
        "peak_tau_nm": np.max(np.abs(tau), axis=0).tolist(),
        "actuator_force_ranges_nm": ranges.tolist(), "utilization": utilization,
        "failures": [] if passed else ["feedforward exceeds actuator force range"],
    }


def check_collision_fixtures(checker, robot, ready, random_q) -> dict:
    """Check the known safe pose, the known colliding pose and the random poses for collisions."""
    safe = pose_metrics(checker, ready)
    collision = pose_metrics(checker, COLLISION_POSES[robot])
    failures = []
    if safe["in_collision"] or safe["joint_limit_excess_rad"] > 0:
        failures.append("safe fixture is colliding or outside joint limits")
    if collision["penetration_m"] <= THRESHOLDS["collision_fixture_penetration_m"]:
        failures.append("collision fixture has no penetration greater than 1 mm")
    if collision["joint_limit_excess_rad"] > 0:
        failures.append("collision fixture is outside joint limits")
    classified = [{"sample": i, "q": q.tolist(), **pose_metrics(checker, q)}
                  for i, q in enumerate(random_q)]
    return {
        "success": not failures,
        "safe_fixture": {"q": ready.tolist(), **safe},
        "collision_fixture": {"q": COLLISION_POSES[robot], **collision},
        "random_poses": classified,
        "random_collision_count": sum(r["in_collision"] for r in classified),
        "failures": failures,
    }


def preflight_motion(checker, home, segments) -> dict:
    """Query every command at the physical timestep without advancing time."""
    report = {
        "success": False, "completed": False, "samples_checked": 0,
        "max_penetration_m": 0.0, "max_joint_limit_excess_rad": 0.0,
        "phases": [], "failures": [],
    }
    phases = [("initial", np.asarray([home]))]
    phases.extend(command_phases(home, segments, checker.model.opt.timestep))
    for name, commands in phases:
        phase = {"name": name, "samples_checked": 0, "completed": False}
        report["phases"].append(phase)
        for index, q in enumerate(commands):
            report["samples_checked"] += 1
            phase["samples_checked"] += 1
            try:
                metrics = pose_metrics(checker, q)
                report["max_penetration_m"] = max(report["max_penetration_m"], metrics["penetration_m"])
                report["max_joint_limit_excess_rad"] = max(
                    report["max_joint_limit_excess_rad"], metrics["joint_limit_excess_rad"])
                failures = safety_failures(metrics)
            except Exception as exc:
                failures = [f"{type(exc).__name__}: {exc}"]
            if failures:
                report["failures"] = [f"{name} sample {index}: {reason}" for reason in failures]
                report["failed_q"] = np.asarray(q).tolist()
                return report
        phase["completed"] = True
    report.update(success=True, completed=True)
    return report


def empty_motion_report() -> dict:
    """Motion report skeleton used before or without a run."""
    return {
        "success": False, "completed": False, "steps": 0,
        "observations": 0, "simulated_seconds": 0.0,
        "max_penetration_m": 0.0, "max_joint_limit_excess_rad": 0.0,
        "max_arrival_error_rad": 0.0,
        "torque_overload_steps": 0, "max_total_torque_utilization": 0.0,
        "warnings": {}, "phases": [], "failures": [],
    }


class MonitoredSimRobot(SimRobot):
    """Inspect the integrated state after *every* SimRobot physics step.

    mj_step contacts describe the state before integration. Re-querying the
    independent checker is required to inspect the new qpos, including the
    final step of each deployment, move, settle and return.
    """

    def __init__(self, scene, checker, *, viewer=False,
                 joint_dynamics: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS,
                 collision_sensitivity: int = 0, collision_rebound: bool = False):
        super().__init__(
            scene,
            viewer=viewer,
            joint_dynamics=joint_dynamics,
            overload_mode="ignore",
            collision_sensitivity=collision_sensitivity,
            collision_rebound=collision_rebound,
        )
        self.checker = checker
        self.motion_report = empty_motion_report()
        self._start_time = float(self.data.time)
        self.phase = None
        self._rebound_steps = 0
        self._rebound_seconds = 0.0

    def _step_rebound(self):
        previous_time = float(self.data.time)
        super()._step_rebound()
        self._rebound_steps += 1
        self._rebound_seconds += float(self.data.time) - previous_time

    def _check_state(self):
        for name in ("qpos", "qvel", "qacc", "act", "ctrl", "qfrc_bias", "qfrc_actuator"):
            if not np.all(np.isfinite(getattr(self.data, name))):
                raise ValidationFailure(f"non-finite state: {name}")
        if not np.isfinite(self.data.time):
            raise ValidationFailure("non-finite simulation time")
        warnings = {mujoco.mjtWarning(i).name: int(stat.number)
                    for i, stat in enumerate(self.data.warning) if stat.number}
        self.motion_report["warnings"] = warnings
        if warnings:
            raise ValidationFailure(f"MuJoCo warning: {warnings}")
        summary = self.torque_overload_summary()
        self.motion_report["torque_overload_steps"] = summary.overload_steps
        self.motion_report["max_total_torque_utilization"] = float(summary.max_utilization)
        if summary.overload_steps > 0:
            peak = summary.peak_event
            detail = (
                f"{peak.joint_name} at step {peak.step}: "
                f"{peak.tau_total:.3f} Nm exceeds [{peak.limit_low:.3f}, {peak.limit_high:.3f}] Nm"
                if peak is not None
                else f"{summary.overload_steps} overload step(s)"
            )
            raise ValidationFailure(f"arm torque overload ({detail})")
        if self._viewer is not None and not self._viewer.is_running():
            raise ValidationFailure("viewer closed before validation completed")

    def inspect_position(self):
        """Record collision and joint-limit metrics for the current integrated joint positions."""
        metrics = pose_metrics(self.checker, self.get_joint_positions())
        report = self.motion_report
        report["observations"] += 1
        report["max_penetration_m"] = max(report["max_penetration_m"], metrics["penetration_m"])
        report["max_joint_limit_excess_rad"] = max(
            report["max_joint_limit_excess_rad"], metrics["joint_limit_excess_rad"])
        failures = safety_failures(metrics)
        if failures:
            raise ValidationFailure("; ".join(failures))

    def _step(self):
        self._check_state()  # Detect invalid input before MuJoCo can auto-reset it.
        previous_time = float(self.data.time)
        self._rebound_steps = 0
        self._rebound_seconds = 0.0
        report = self.motion_report
        try:
            super()._step()
        except CollisionMonitorError as exc:
            if float(self.data.time) > previous_time + 1e-12:
                report["steps"] += 1
                report["simulated_seconds"] = float(exc.sim_time) - self._start_time
                if self.phase is not None:
                    self.phase["steps"] += 1
            if self._rebound_steps > 0 or self._rebound_seconds > 0.0:
                report["rebound_steps"] = report.get("rebound_steps", 0) + self._rebound_steps
                report["rebound_seconds"] = report.get("rebound_seconds", 0.0) + self._rebound_seconds
            raise
        report["steps"] += 1
        report["simulated_seconds"] = float(self.data.time) - self._start_time
        if self.phase is not None:
            self.phase["steps"] += 1
        self._check_state()
        if abs(self.data.time - previous_time - self.model.opt.timestep) > 1e-10:
            raise ValidationFailure("physics time did not advance by one timestep")
        self.inspect_position()


def execute_motion(robot: MonitoredSimRobot, segments) -> dict:
    """Run all segments with settling phases, checking every physics step; returns the motion report."""
    report = robot.motion_report
    try:
        robot._check_state()
        robot.inspect_position()
        for segment in segments:
            for settle in (False, True):
                name = segment.name + ("_settle" if settle else "")
                duration = SETTLE_SECONDS if settle else segment.duration
                phase = {"name": name, "steps": 0, "completed": False}
                report["phases"].append(phase)
                robot.phase = phase
                start_time = float(robot.data.time)
                phase_ctx = (
                    robot.collision_phase(name)
                    if hasattr(robot, "collision_phase")
                    else nullcontext()
                )
                with phase_ctx:
                    if settle:
                        robot.settle(duration)
                    else:
                        robot.move_joints(segment.goal, duration, wait=False)
                robot._check_state()
                elapsed = float(robot.data.time) - start_time
                minimum_steps = int(np.ceil(duration / robot.model.opt.timestep))
                if (phase["steps"] < minimum_steps or elapsed < duration - 1e-10
                        or elapsed > duration + robot.model.opt.timestep + 1e-10):
                    raise ValidationFailure(f"{name}: motion ended early or exceeded duration")
                if settle:
                    error = float(np.max(np.abs(robot.get_joint_positions() - segment.goal)))
                    phase["arrival_error_rad"] = error
                    report["max_arrival_error_rad"] = max(report["max_arrival_error_rad"], error)
                    if not error < THRESHOLDS["arrival_error_rad"]:
                        raise ValidationFailure(f"{name}: arrival error {error:.9g} rad")
                phase["completed"] = True
        report.update(success=True, completed=True)
    except CollisionMonitorError as exc:
        phase_name = robot.phase["name"] if robot.phase is not None else "initial"
        event = exc.event_dict()
        if not event.get("phase"):
            event["phase"] = phase_name
        report["error_code"] = exc.error_code
        report["collision_event"] = event
        report["failures"].append(f"{phase_name}: {type(exc).__name__}: {exc}")
    except Exception as exc:
        phase_name = robot.phase["name"] if robot.phase is not None else "initial"
        report["failures"].append(f"{phase_name}: {type(exc).__name__}: {exc}")
    return report


def check_payload_regression(
    *,
    joint_dynamics: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS,
) -> dict:
    """Compare the xArm6 3 kg payload gravity torques at the ready pose with the frozen baseline."""
    dyn = ArmDynamics(XARM6, payload=PAYLOAD, site=ARMS["xarm6"].tcp_site, joint_dynamics=joint_dynamics)
    gravity = finite_array(dyn.gravity(READY), (6,), "payload gravity")
    baseline = np.asarray(PAYLOAD_GRAVITY_BASELINE)
    error = float(np.max(np.abs(gravity - baseline)))
    references = np.array([REAL_J2, REAL_J3])
    reference_error = np.abs(gravity[1:3] - references) / np.abs(references)
    # Keep the original 3 kg ready->target quintic feedforward demonstration.
    trajectory = plan_ptp_quintic(READY, TARGET, max_vel=1.0, max_acc=2.0, dt=0.01)
    feedforward = check_feedforward(dyn, trajectory.q, 0.01)
    failures = []
    if error > THRESHOLDS["payload_gravity_error_nm"]:
        failures.append(f"fixed six-axis gravity baseline error {error:.9g} Nm")
    if np.any(reference_error > REAL_TOL):
        failures.append("historical J2/J3 reference exceeds 5% tolerance")
    failures.extend(feedforward["failures"])
    return {
        "success": not failures, "mass_kg": PAYLOAD[0], "com_m": PAYLOAD[1],
        "q": READY.tolist(), "gravity_nm": gravity.tolist(),
        "baseline_gravity_nm": list(PAYLOAD_GRAVITY_BASELINE),
        "max_baseline_error_nm": error,
        "historical_j2_j3_nm": references.tolist(),
        "historical_relative_errors": reference_error.tolist(),
        "new_hardware_validation": False,
        "feedforward": feedforward, "failures": failures,
    }


def empty_robot_report(robot) -> dict:
    """Per-robot report skeleton marked as failed and not completed."""
    arm = ARMS.get(robot)
    return {
        "robot": robot, "success": False, "completed": False,
        "dof": arm.dof if arm is not None else None,
        "tcp_site": arm.tcp_site if arm is not None else None,
        "model_path": str(model_dir(robot) / f"{robot}.xml"),
        "scene_path": str(model_dir(robot) / "scene.xml"),
        "dynamics": None, "feedforward": None, "collision": None,
        "payload": None, "preflight": None, "motion": empty_motion_report(),
        "failures": [],
    }


def run_checks(robot="xarm6", samples=32, seed=0, *, viewer=False,
               joint_dynamics: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS,
               collision_sensitivity: int = 0, collision_rebound: bool = False) -> dict:
    """One independent, reproducible validation, including actual motion."""
    report = empty_robot_report(robot)
    try:
        arm = ARMS[robot]
        scene = resolve_arm_scene(robot, None, "scene")
        model_path = scene.parent / f"{arm.key}.xml"
        report.update(dof=arm.dof, tcp_site=arm.tcp_site,
                      model_path=str(model_path), scene_path=str(scene),
                      sampling={"samples": samples, "seed": seed})
        checker = make_checker(scene)
        dyn = ArmDynamics(model_path, site=arm.tcp_site, joint_dynamics=joint_dynamics)
        if joint_dynamics is not None:
            report["joint_dynamics"] = joint_dynamics.record(arm.key)
        report.update(timestep_s=float(checker.model.opt.timestep),
                      joint_limits_rad=np.column_stack((checker.q_lo, checker.q_hi)).tolist())
        if (dyn.n_arm != arm.dof or checker.n_arm_qpos != arm.dof
                or dyn.model.nu != arm.dof or dyn.model.nv != arm.dof):
            raise ValidationFailure("model DOFs do not match the arm registry")
        if mujoco.mj_name2id(dyn.model, mujoco.mjtObj.mjOBJ_SITE, arm.tcp_site) < 0:
            raise ValidationFailure("registry TCP site is missing")
        home = checker.model.key("home").qpos[:arm.dof].copy()
        ready, target = (np.asarray(q, dtype=float) for q in PRESETS[robot])
        rng = np.random.default_rng(seed)
        random_q = rng.uniform(checker.q_lo, checker.q_hi, (samples, arm.dof))
        poses = [("home", home), ("ready", ready), ("target", target)]
        poses.extend((f"random_{i:03d}", q) for i, q in enumerate(random_q))
        report["dynamics"] = check_dynamics(dyn, poses, rng)
        report["collision"] = check_collision_fixtures(checker, robot, ready, random_q)
        segments = motion_segments(ready, target)
        report["preflight"] = preflight_motion(checker, home, segments)
        commands = np.vstack([home, *(q for _, q in command_phases(
            home, segments, checker.model.opt.timestep))])
        report["feedforward"] = check_feedforward(dyn, commands, checker.model.opt.timestep)
        if robot == "xarm6":
            report["payload"] = check_payload_regression(joint_dynamics=joint_dynamics)
        for name in ("dynamics", "collision", "preflight", "feedforward", "payload"):
            section = report[name]
            if section is not None:
                report["failures"].extend(f"{name}: {reason}" for reason in section["failures"])
        if report["failures"]:
            report["motion"]["failures"].append("motion not started: static checks or preflight failed")
            return report
        with MonitoredSimRobot(
            scene,
            checker,
            viewer=viewer,
            joint_dynamics=joint_dynamics,
            collision_sensitivity=collision_sensitivity,
            collision_rebound=collision_rebound,
        ) as simulation:
            report["motion"] = simulation.motion_report
            if not np.array_equal(simulation.get_joint_positions(), home):
                raise ValidationFailure("initial simulation pose differs from preflight home")
            execute_motion(simulation, segments)
        if "error_code" in report["motion"]:
            report["error_code"] = report["motion"]["error_code"]
        report["failures"].extend(f"motion: {reason}" for reason in report["motion"]["failures"])
        report["completed"] = report["motion"]["completed"]
        report["success"] = bool(report["completed"] and not report["failures"])
    except CollisionMonitorError as exc:
        report["error_code"] = exc.error_code
        report["motion"]["collision_event"] = exc.event_dict()
        report["motion"]["failures"].append(str(exc))
        report["failures"].append(f"motion: {exc}")
    except KeyboardInterrupt:
        report["interrupted"] = True
        report["failures"].append("validation interrupted")
    except Exception as exc:
        report["failures"].append(f"{type(exc).__name__}: {exc}")
    return report


def run_validation(robot="xarm6", samples=32, seed=0, *, headless=True,
                   joint_dynamics: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS,
                   collision_sensitivity: int = 0, collision_rebound: bool = False) -> dict:
    """Validate one robot or ``all``; returns the full JSON-serializable report."""
    if robot not in (*ARMS, "all"):
        raise ValueError(f"unknown robot: {robot}")
    if robot == "all" and joint_dynamics is not None and joint_dynamics.calibration is not None:
        raise ValueError("a per-unit dynamics calibration cannot be combined with robot='all'")
    if not isinstance(samples, int) or isinstance(samples, bool) or samples <= 0:
        raise ValueError("samples must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    names = tuple(ARMS) if robot == "all" else (robot,)
    report = {
        "schema_version": 1, "validation_version": VALIDATION_VERSION,
        "environment": {
            "python": platform.python_version(), "executable": sys.executable,
            "mujoco": mujoco.__version__, "numpy": np.__version__,
            "platform": platform.platform(), "machine": platform.machine(),
        },
        "sampling": {"samples": samples, "seed": seed},
        "thresholds": dict(THRESHOLDS), "headless": headless,
        "success": False, "completed": False, "robots": [],
    }
    interrupted = False
    for name in names:
        result = empty_robot_report(name)
        if interrupted:
            result["failures"].append("not started: validation interrupted")
        else:
            try:
                result = run_checks(
                    name,
                    samples,
                    seed,
                    viewer=not headless,
                    joint_dynamics=joint_dynamics,
                    collision_sensitivity=collision_sensitivity,
                    collision_rebound=collision_rebound,
                )
                interrupted = result.get("interrupted", False)
            except KeyboardInterrupt:
                interrupted = True
                result["failures"].append("validation interrupted")
            except Exception as exc:
                result["failures"].append(f"{type(exc).__name__}: {exc}")
        report["robots"].append(result)
    report["completed"] = all(r["completed"] for r in report["robots"])
    report["success"] = report["completed"] and all(r["success"] for r in report["robots"])
    return report


def json_safe(value):
    """Represent unavailable/non-finite measurements as null, never NaN/Infinity."""
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def integer_argument(value, *, positive=False):
    """argparse type for integers, optionally requiring a positive value."""
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number < (1 if positive else 0):
        raise argparse.ArgumentTypeError("must be positive" if positive else "must be nonnegative")
    return number


def run_hardware_dynamics_validation(
    robot: str = "xarm6",
    *,
    mode: str,
    ip: str | None = None,
    calibration: str | Path | None = None,
    no_calibration: bool = False,
    confirm_real: bool = False,
    gripper: str | None = None,
) -> dict:
    """Validate dynamics on a real xArm controller with fail-closed confirmation gates."""
    resolved_ip = resolve_xarm_ip(ip)
    report = {
        "schema_version": 1,
        "validation_version": VALIDATION_VERSION,
        "mode": mode,
        "robot": robot,
        "gripper": gripper,
        "success": False,
        "completed": False,
        "failures": [],
    }
    try:
        if robot == "all" or robot not in ARMS:
            raise SafetyGateError(f"hardware dynamics mode={mode!r} requires a single robot key, got {robot!r}")
        if not resolved_ip:
            raise SafetyGateError(f"dynamics mode={mode!r} requires --ip or XARM_IP")
        if calibration and no_calibration:
            raise SafetyGateError("--calibration and --no-calibration/--nominal-model are mutually exclusive")
        if no_calibration and mode != "real-read-only":
            raise SafetyGateError(
                f"dynamics mode={mode!r} requires --calibration YAML "
                "(--no-calibration is only allowed in real-read-only mode)"
            )
        if not calibration and not no_calibration:
            if mode == "real-read-only":
                raise SafetyGateError(
                    "dynamics mode='real-read-only' requires --calibration YAML "
                    "(or pass --no-calibration to use the standard default model)"
                )
            raise SafetyGateError(f"dynamics mode={mode!r} requires --calibration YAML")
        if mode == "real" and not confirm_real:
            raise SafetyGateError("real motion requires explicit confirmation (--confirm-real); refusing to move")

        def scene_spec():
            return arm_scene_spec(robot, gripper, "scene")

        model_path = model_dir(robot) / f"{robot}.xml"
        with XArmRobot(
            resolved_ip,
            robot=robot,
            gripper=gripper,
            scene="scene",
            model_path=scene_spec(),
            calibration=None if no_calibration else calibration,
            read_only=True,
            max_joint_speed_rad_s=MAX_DYNAMICS_MOVE_SPEED_RAD_S,
        ) as hw_robot:
            calib = hw_robot.calibration
            if calib is None and has_per_unit_kinematics_calibration(hw_robot.serial_number, robot):
                print(
                    f"[WARN] SN {hw_robot.serial_number} usually has factory kinematics compensation; "
                    "running real-read-only dynamics with the standard uncalibrated model "
                    "(expect ~2-4 mm kinematic offset).",
                    file=sys.stderr,
                )
            settled_tcp_offset = read_tcp_offset_settled(hw_robot._arm)
            state = hw_robot.read_state()
            q_now, _qd_now, tau_real = hw_robot.get_joint_states()
            load_raw = state.get("tcp_load") if isinstance(state, dict) else None
            if not isinstance(load_raw, (list, tuple)) or len(load_raw) < 2:
                raise SafetyGateError(f"controller tcp_load is unreadable or invalid: {load_raw!r}")
            raw_mass, raw_com = load_raw[0], load_raw[1]
            if isinstance(raw_mass, (bool, np.bool_)) or not isinstance(raw_mass, (int, float, np.number)):
                raise SafetyGateError(f"controller tcp_load mass is unreadable or invalid: {load_raw!r}")
            mass_kg = float(raw_mass)
            if not bool(np.isfinite(mass_kg)) or mass_kg < 0.0:
                raise SafetyGateError(f"controller tcp_load mass must be finite and >= 0: {load_raw!r}")
            if not isinstance(raw_com, (list, tuple, np.ndarray)) or len(raw_com) != 3:
                raise SafetyGateError(f"controller tcp_load CoM is unreadable or invalid: {load_raw!r}")
            if any(isinstance(v, (bool, np.bool_)) for v in raw_com):
                raise SafetyGateError(f"controller tcp_load CoM contains boolean: {load_raw!r}")
            try:
                com_mm_arr = np.asarray(raw_com, dtype=float)
            except (TypeError, ValueError) as exc:
                raise SafetyGateError(f"controller tcp_load CoM is non-numeric: {load_raw!r}") from exc
            if com_mm_arr.shape != (3,) or not bool(np.all(np.isfinite(com_mm_arr))):
                raise SafetyGateError(f"controller tcp_load CoM must be 3 finite values: {load_raw!r}")
            com_m = (com_mm_arr / 1000.0).tolist()
            offset_xyz_norm_mm = float(np.linalg.norm(np.asarray(settled_tcp_offset[:3], dtype=float)))
            ft_enabled = is_hardware_ft_sensor_enabled(hw_robot._arm)
            model_has_ft = has_ft_sensor(hw_robot.model)

            if mode in ("sdk-sim", "real") and ft_enabled and not model_has_ft:
                raise SafetyGateError(
                    "controller reports an enabled F/T sensor while the selected MuJoCo model "
                    "has no F/T sensor; pass --gripper ft_sensor (or ft_sensor_and_gripper / "
                    "ft_sensor_and_vacuum_gripper) so collision preflight and dynamics include the sensor"
                )

            if mode in ("sdk-sim", "real") and gripper is None and (mass_kg > 0.05 or offset_xyz_norm_mm > 1.0):
                raise SafetyGateError(
                    f"controller reports attached tool (tcp_load={mass_kg:.3f} kg, "
                    f"|tcp_offset_xyz|={offset_xyz_norm_mm:.1f} mm) while --gripper is omitted; "
                    "pass --gripper (e.g. --gripper gripper_g2) so collision preflight includes the end effector"
                )

            if mode in ("sdk-sim", "real") and gripper is not None:
                tool, tool_on_ft = tool_stack_for_gripper_key(gripper)
                # Joint-space dynamics runs only warn: earlier AI1500 runs kept the controller TCP at zero.
                report["tcp_offset_check"] = check_controller_tcp_offset(
                    hw_robot._arm, tool=tool, ft_sensor=tool_on_ft, mode=mode,
                    expected_load=hw_robot.tool_load(), enforce=False,
                )

            tcp_load_info: dict[str, object] = {"mass_kg": mass_kg, "com_m": com_m}
            if model_has_ft and mass_kg <= 0.05:
                dyn = ArmDynamics(scene_spec())
                tcp_load_info["controller_tcp_load_unconfigured_for_sensor"] = True
            elif mass_kg > 1e-6:
                dyn = ArmDynamics(model_path, payload=(mass_kg, com_m))
            elif gripper is not None:
                dyn = ArmDynamics(scene_spec())
            else:
                dyn = ArmDynamics(model_path, payload=(mass_kg, com_m))
            if calib is not None:
                apply_calibration_to_model(dyn.model, calib, dyn.data)
            tau_gravity = dyn.gravity(q_now)
            delta_nm = tau_real - tau_gravity

            checker = make_checker(scene_spec())
            if calib is not None:
                apply_calibration_to_model(checker.model, calib, checker.data)
            ready, target = (np.asarray(p, dtype=float) for p in PRESETS[robot])
            segments = motion_segments(ready, target)
            start_q = np.asarray(q_now, dtype=float).copy()
            preflight = preflight_motion(checker, start_q, segments)

            report.update(
                serial_number=hw_robot.serial_number,
                calibration_sha256=None if calib is None else calib.sha256,
                calibration_mode="default" if calib is None else "calibrated",
                tcp_load=tcp_load_info,
                ft_sensor_enabled=ft_enabled,
                static_observation={
                    "q_rad": q_now.tolist(),
                    "tau_real_nm": tau_real.tolist(),
                    "tau_mujoco_gravity_nm": tau_gravity.tolist(),
                    "delta_nm": delta_nm.tolist(),
                    "max_abs_delta_nm": float(np.max(np.abs(delta_nm))),
                },
                preflight={
                    "start_q_rad": start_q.tolist(),
                    "success": preflight["success"],
                    "samples_checked": preflight["samples_checked"],
                    "max_penetration_m": preflight["max_penetration_m"],
                    "max_joint_limit_excess_rad": preflight["max_joint_limit_excess_rad"],
                    "failures": preflight["failures"],
                },
            )
            if hw_robot.has_ft_sensor:
                report["ft_sensor_observation"] = {
                    "config": hw_robot.get_ft_sensor_config(),
                    "reading": hw_robot.get_ft_sensor_reading().as_dict(),
                }
            if not preflight["success"]:
                report["failures"].extend(f"preflight: {f}" for f in preflight["failures"])
                return report

            if mode == "real-read-only":
                report["completed"] = True
                report["success"] = not report["failures"]
                return report

            # Build velocity- and acceleration-bounded shadow stream starting from measured q_now
            def _seg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
                disp = float(np.max(np.abs(b - a)))
                t_v = disp * 1.875 / MAX_DYNAMICS_MOVE_SPEED_RAD_S
                t_a = float(np.sqrt(5.7735 * disp / 4.0))
                dur = max(0.6, t_v, t_a)
                return plan_ptp_quintic(a, b, duration=dur, dt=0.02).q

            shadow_chunks = [
                _seg(start_q, ready),
                _seg(ready, target)[1:],
                _seg(target, ready)[1:],
            ]
            shadow_q = np.vstack(shadow_chunks)
            cfg_hash = hashlib.sha256(
                json.dumps(
                    {
                        "robot": robot,
                        "gripper": gripper,
                        "calibration_sha256": calib.sha256,
                    },
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()
            prog_hash = stream_sha256(shadow_q)

            evidence = run_sdk_simulation(
                hw_robot._arm,
                robot=robot,
                calibration=calib,
                shadow_joint_stream_rad=shadow_q,
                checker=checker,
                preflight_ok=preflight["success"],
                cycles=1,
                config_sha256=cfg_hash,
                program_sha256=prog_hash,
                step_dt_s=0.02,
            )
            report["sdk_sim"] = evidence.as_dict()
            if mode == "sdk-sim":
                if not evidence.passed:
                    report["failures"].extend(f"sdk_sim: {f}" for f in evidence.failures)
                report["completed"] = True
                report["success"] = bool(evidence.passed and not report["failures"])
                return report

            # mode == "real"
            if not evidence.passed:
                report["failures"].extend(f"sdk_sim: {f}" for f in evidence.failures)
                report["failures"].append("sdk-sim replay failed; real motion refused")
                return report
            approval = prepare_verified_real_motion(
                hw_robot._arm,
                robot=robot,
                calibration=calib,
                preflight_ok=preflight["success"],
                confirm_real=confirm_real,
                cycles=1,
                config_sha256=cfg_hash,
                program_sha256=prog_hash,
                sdk_evidence=evidence,
                expected_start_q=start_q,
                live_q=lambda: hw_robot.get_joint_positions(),
            )
            hw_robot.unlock_motion(approval)
            stream_stats = hw_robot.stream_joint_positions(shadow_q, dt=0.02)
            q_end = hw_robot.get_joint_positions()
            arrival_err = float(np.max(np.abs(q_end - ready)))
            report["real_motion"] = {
                "program_sha256": prog_hash,
                "arrival_error_rad": arrival_err,
                "passed": arrival_err < 0.02,
                "stream": stream_stats.as_dict(),
            }
            if arrival_err >= 0.02:
                report["failures"].append(f"real arrival error {arrival_err:.5f} rad >= 0.02 rad")
            report["completed"] = True
            report["success"] = not report["failures"]
    except Exception as exc:
        report["failures"].append(f"{type(exc).__name__}: {exc}")
    return report


def main(argv=None) -> None:
    """``ufactory-mujoco dynamics`` command line entry point."""
    parser = argparse.ArgumentParser(prog="ufactory-mujoco dynamics", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=(*ARMS, "all"), default="xarm6",
                        help="arm key, or all for every arm in sim mode (default: xarm6)")
    parser.add_argument("--gripper", default=None, help="mounted end effector for hardware collision preflight")
    parser.add_argument("--headless", action="store_true", help="validate without a viewer")
    parser.add_argument("--samples", type=lambda s: integer_argument(s, positive=True), default=32,
                        help="random poses per arm (default: 32)")
    parser.add_argument("--seed", type=integer_argument, default=0,
                        help="seed of the random poses (default: 0)")
    parser.add_argument("--report", type=Path, help="write a strict JSON validation report")
    parser.add_argument("--mode", choices=("sim", "real-read-only", "sdk-sim", "real"), default="sim",
                        help="execution mode: sim (default), real-read-only, sdk-sim, or real")
    parser.add_argument("--ip", default=None, help="xArm controller IPv4 address (or XARM_IP)")
    parser.add_argument("--calibration", type=Path, help="robot-bound kinematic calibration YAML")
    parser.add_argument(
        "--no-calibration",
        "--nominal-model",
        dest="no_calibration",
        action="store_true",
        help="skip per-unit calibration YAML in --mode real-read-only (use standard uncalibrated MJCF model)",
    )
    parser.add_argument("--confirm-real", action="store_true",
                        help="explicitly authorize single-cycle real robot motion")
    parser.add_argument("--dynamics-profile", choices=PROFILES, default=None,
                        help="sim: arm joint dynamics profile: compensated (default) or raw (Coulomb friction)")
    parser.add_argument("--dynamics-calibration", default=None,
                        help="sim: per-unit schema-v1 joint dynamics YAML path or filename "
                             "(falls back to XARM_DYNAMICS_CALIBRATION)")
    parser.add_argument("--dynamics-calibration-dir", default=None,
                        help="sim: directory searched for bare --dynamics-calibration filenames "
                             "(default: XARM_DYNAMICS_CALIBRATION_DIR, ./calibrations)")
    parser.add_argument("--collision-sensitivity", type=int, choices=range(0, 6), default=None,
                        help="sim: enable C31 current-dynamics collision detection (0=off, 1..5=sensitivity)")
    parser.add_argument("--collision-rebound", action="store_true",
                        help="sim: execute post-collision joint rebound when C31 triggers")
    args = parser.parse_args(argv)
    if args.mode != "sim" and (args.collision_sensitivity is not None or args.collision_rebound):
        parser.error(
            "--collision-sensitivity and --collision-rebound are only supported in --mode sim"
        )
    if args.mode != "sim" and (
        args.dynamics_profile is not None
        or args.dynamics_calibration is not None
        or args.dynamics_calibration_dir is not None
    ):
        parser.error(
            "--dynamics-profile and --dynamics-calibration are only supported in --mode sim"
        )
    resolved_collision_sensitivity = (
        0 if args.collision_sensitivity is None else args.collision_sensitivity
    )
    if args.no_calibration and args.mode != "real-read-only":
        parser.error(
            "--no-calibration is only supported in --mode real-read-only (sdk-sim and real require --calibration)"
        )
    if args.calibration is not None and args.no_calibration:
        parser.error("--calibration and --no-calibration/--nominal-model are mutually exclusive")
    if args.mode == "sim" and args.gripper is not None:
        parser.error("--gripper is only supported in hardware modes (--mode real-read-only, sdk-sim, real)")
    if args.mode != "sim" and args.robot == "all":
        parser.error("--robot all is only supported in --mode sim")
    if args.mode != "sim":
        report = run_hardware_dynamics_validation(
            args.robot,
            mode=args.mode,
            ip=args.ip,
            calibration=args.calibration,
            no_calibration=args.no_calibration,
            confirm_real=args.confirm_real,
            gripper=args.gripper,
        )
        print(f"dynamics ({args.mode} {args.robot}): {'PASS' if report['success'] else 'FAIL'}")
        for reason in report["failures"]:
            print(f"  {reason}", file=sys.stderr)
        if args.report is not None:
            try:
                write_report(args.report, json_safe(report))
                print(f"Report: {args.report}")
            except (OSError, TypeError, ValueError) as exc:
                print(f"Report failed: {exc}", file=sys.stderr)
                raise SystemExit(1) from exc
        raise SystemExit(0 if report["success"] and report["completed"] else 1)

    try:
        joint_dynamics = selection_from_args(
            args.dynamics_profile,
            args.dynamics_calibration,
            robot=None if args.robot == "all" else args.robot,
            calibration_dir=args.dynamics_calibration_dir,
        )
    except JointDynamicsError as exc:
        parser.error(str(exc))

    run_kwargs: dict[str, object] = {
        "headless": args.headless,
        "collision_sensitivity": resolved_collision_sensitivity,
        "collision_rebound": args.collision_rebound,
    }
    if not joint_dynamics.is_default:
        run_kwargs["joint_dynamics"] = joint_dynamics
    report = run_validation(
        args.robot,
        args.samples,
        args.seed,
        **run_kwargs,
    )
    for result in report["robots"]:
        motion = result["motion"]
        print(f"{result['robot']}: {'PASS' if result['success'] else 'FAIL'}; "
              f"steps={motion['steps']}, time={motion['simulated_seconds']:.3f} s, "
              f"penetration={motion['max_penetration_m']:.3g} m, "
              f"arrival={motion['max_arrival_error_rad']:.5f} rad")
        dynamics = result["dynamics"]
        if dynamics is not None and dynamics["evaluated_pose_count"]:
            print(f"  M: asymmetry {dynamics['mass_asymmetry']:.1e}, "
                  f"min eigenvalue {dynamics['mass_min_eigenvalue']:.6f}; "
                  f"C(0) {dynamics['coriolis_at_rest_nm']:.1e} Nm; "
                  f"ID/FD {dynamics['id_fd_round_trip_rad_s2']:.1e} rad/s^2")
        if result["feedforward"] is not None:
            print(f"  bare-arm feedforward utilization: {result['feedforward']['utilization']:.1%}")
        if result["payload"] is not None:
            gravity = result["payload"]["gravity_nm"]
            print(f"  3 kg payload: J2 {gravity[1]:.10f}, J3 {gravity[2]:.10f} Nm "
                  f"(historical reference {REAL_J2}, {REAL_J3})")
            feedforward = result["payload"]["feedforward"]
            print(f"  3 kg feedforward peaks: {np.round(feedforward['peak_tau_nm'], 3).tolist()} Nm; "
                  f"utilization {feedforward['utilization']:.1%}")
        for reason in result["failures"]:
            print(f"  {reason}")
    if args.report is not None:
        try:
            write_report(args.report, json_safe(report))
            print(f"Report: {args.report}")
        except (OSError, TypeError, ValueError) as exc:
            print(f"Report failed: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
    raise SystemExit(0 if report["success"] and report["completed"] else 1)


if __name__ == "__main__":
    main()
