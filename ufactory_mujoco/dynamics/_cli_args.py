"""Shared CLI argument parsing and dynamics configuration helpers."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..calibration import validate_ipv4_address
from ..joint_dynamics import (
    PROFILE_COMPENSATED,
    PROFILES,
    TORQUE_SOURCE_CURRENT,
    TORQUE_SOURCE_ESTIMATED,
    TORQUE_SOURCES,
    JointDynamicsSelection,
    kt_output,
    selection_from_args,
)
from ..safety import resolve_xarm_ip
from .analysis import parse_strict_static_layers
from .backends import read_joint_armature, read_joint_damping, read_joint_frictionloss
from .profiles import (
    get_robot_runtime_profile,
    robot_runtime_cli_choices,
    validate_dynamics_move_speed,
)

_PD_HOLD_TORQUE_DEF = (
    "In MuJoCo simulation, joint torques computed by the PD actuator to hold target joint angles."
)


def _select_poses(
    configs: Sequence[tuple[str, np.ndarray]],
    names_csv: str | None,
) -> tuple[list[tuple[str, np.ndarray]], set[str]]:
    if not names_csv:
        return list(configs), set()
    wanted = {p.strip() for p in names_csv.split(",") if p.strip()}
    selected = [(name, q) for name, q in configs if name in wanted]
    missing = wanted - {name for name, _ in selected}
    return selected, missing


def _add_shared_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--robot", default="xarm6", choices=robot_runtime_cli_choices())
    parser.add_argument("--ip", type=str, default=None, help="xArm IP")
    parser.add_argument("--kinematics-suffix", type=str, default=None)
    parser.add_argument("--kinematics-yaml", type=str, default=None)
    parser.add_argument("--kinematics-yaml-dir", type=str, default=None)
    parser.add_argument(
        "--force-kinematics",
        action="store_true",
        help="Use kinematics YAML even when SN rules out factory compensation",
    )
    parser.add_argument(
        "--no-calibration",
        "--nominal-model",
        dest="nominal_model",
        action="store_true",
        help="Skip per-unit kinematics YAML and use the standard uncalibrated MJCF model",
    )
    parser.add_argument("--z-min-mm", type=float, default=None, help="Minimum EE z (mm)")
    parser.add_argument(
        "--reference-backend",
        choices=("auto", "mujoco-rnea", "pinocchio", "none"),
        default="auto",
        help="Analytical reference backend (default: auto -> mujoco-rnea; optional pinocchio)",
    )
    parser.add_argument("--urdf-path", type=str, default=None, help="Optional URDF path for Pinocchio backend")
    parser.add_argument("--require-reference", action="store_true", help="Fail if reference backend is unavailable")
    parser.add_argument(
        "--zero-joint-frictionloss",
        action="store_true",
        help="Set per-joint frictionloss to 0 for this run (applied after the dynamics profile)",
    )
    parser.add_argument(
        "--dynamics-profile",
        choices=PROFILES,
        default=PROFILE_COMPENSATED,
        help="Arm joint dynamics profile: compensated (default; frictionloss 0) or raw (Coulomb friction)",
    )
    parser.add_argument(
        "--dynamics-calibration",
        type=str,
        default=None,
        help="Per-unit schema-v1 joint dynamics YAML path, filename, or 'auto' (checked against robot and SN; "
        "falls back to XARM_DYNAMICS_CALIBRATION)",
    )
    parser.add_argument(
        "--dynamics-calibration-dir",
        type=str,
        default=None,
        help="Directory searched for --dynamics-calibration auto / bare filenames "
        "(default: XARM_DYNAMICS_CALIBRATION_DIR, ./calibrations)",
    )
    parser.add_argument("--strict-static", action="store_true", help="Treat L2/L3 warnings as FAIL")
    parser.add_argument("--strict-static-layers", type=str, default=None, help="l2a,l2b,l3a,l3b or l2,l3,all")
    parser.add_argument("--report", type=str, default=None, help="CSV report output path")
    parser.add_argument("--jsonl-report", type=str, default=None, help="JSONL report output path")


def _joint_dynamics_selection(
    args: argparse.Namespace, runtime: Any, serial_number: str | None = None
) -> JointDynamicsSelection:
    return selection_from_args(
        args.dynamics_profile,
        args.dynamics_calibration,
        robot=runtime.model.robot_name,
        serial_number=serial_number,
        calibration_dir=getattr(args, "dynamics_calibration_dir", None),
    )


def _record_joint_dynamics(run_config: Any, ctx: Any, *, torque_source: str | None = None) -> None:
    """Fill the run_config joint dynamics fields from the probe model and its selection."""
    run_config.joint_frictionloss = read_joint_frictionloss(ctx).tolist()
    run_config.joint_armature = read_joint_armature(ctx).tolist()
    run_config.joint_damping = read_joint_damping(ctx).tolist()
    selection = getattr(ctx, "joint_dynamics", None)
    run_config.dynamics_profile = selection.profile if selection is not None else None
    calibration = selection.calibration if selection is not None else None
    run_config.dynamics_calibration_path = calibration.source_path if calibration is not None else None
    run_config.dynamics_calibration_sha256 = calibration.sha256 if calibration is not None else None
    if torque_source is not None:
        run_config.torque_source = torque_source
        if torque_source == TORQUE_SOURCE_CURRENT:
            run_config.kt_output_nm_per_a = kt_output(ctx.runtime_profile.model.robot_name).tolist()


def _resolve_strict_static_layers(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> frozenset[str]:
    if args.strict_static_layers is not None and not args.strict_static:
        parser.error("--strict-static-layers requires --strict-static")
    if not args.strict_static:
        return frozenset()
    try:
        return parse_strict_static_layers(args.strict_static_layers)
    except ValueError as exc:
        parser.error(str(exc))


def _parse_hardware_check_args(
    argv: Sequence[str] | None,
    move_strategies: Sequence[str],
    move_strategy_direct: str,
) -> tuple[argparse.Namespace, Any, frozenset[str]]:
    parser = argparse.ArgumentParser(
        description=f"UFACTORY MuJoCo vs real static torque validation. {_PD_HOLD_TORQUE_DEF}"
    )
    _add_shared_model_args(parser)
    parser.add_argument("--dry-run", action="store_true", help="MuJoCo torques + safe poses only")
    parser.add_argument(
        "--confirm-real",
        action="store_true",
        help="Required before hardware controller motion or configuration changes",
    )
    parser.add_argument(
        "--hold-current-only",
        action="store_true",
        help="Read-only check of real torque at current pose without enabling motors or altering config",
    )
    parser.add_argument("--clear-tcp-offset", action="store_true", help="Zero controller tcp_offset before checks")
    parser.add_argument(
        "--clear-tcp-load",
        action="store_true",
        help="Allow temporarily zeroing non-zero controller tcp_load during bare-arm check",
    )
    parser.add_argument(
        "--no-return-home",
        action="store_true",
        help="Stay at the last evaluated pose instead of returning to home_qpos",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="Joint speed in rad/s (default & max: 40 deg/s = 0.6981 rad/s)",
    )
    parser.add_argument("--move-strategy", choices=move_strategies, default=move_strategy_direct)
    parser.add_argument("--sample-duration", type=float, default=3.0, help="Seconds of hold samples per pose")
    parser.add_argument("--sample-poll", type=float, default=0.1, help="Seconds between hold samples")
    parser.add_argument("--repeats", type=int, default=1, help="Hardware repeats per pose")
    parser.add_argument("--poses", type=str, default=None, help="Comma-separated pose names to run")
    parser.add_argument(
        "--torque-source",
        choices=TORQUE_SOURCES,
        default=TORQUE_SOURCE_ESTIMATED,
        help="Hardware torque to compare: estimated (controller estimated torque, firmware friction "
        "removed; default) or current (motor current x kt_out, judged outside a +-frictionloss band "
        "at standstill, plus an informational port-30000 250 Hz motion check)",
    )
    parser.add_argument(
        "--save-rt30000",
        type=str,
        default=None,
        help="Optional .npz output path for the raw port-30000 stream (--torque-source current hardware runs only)",
    )
    args = parser.parse_args(argv)
    if args.nominal_model and (args.kinematics_yaml or args.kinematics_suffix):
        parser.error(
            "--no-calibration/--nominal-model cannot be combined with --kinematics-yaml or --kinematics-suffix"
        )

    if args.dry_run and args.hold_current_only:
        parser.error("--dry-run cannot be combined with --hold-current-only")
    if args.hold_current_only and (args.clear_tcp_offset or args.clear_tcp_load):
        parser.error(
            "--hold-current-only is strictly read-only and cannot be combined with "
            "--clear-tcp-offset or --clear-tcp-load"
        )
    if args.save_rt30000 and (
        args.torque_source != TORQUE_SOURCE_CURRENT or args.dry_run or args.hold_current_only
    ):
        parser.error("--save-rt30000 requires hardware mode with --torque-source current")
    if not np.isfinite(args.sample_duration) or args.sample_duration <= 0.0:
        parser.error("--sample-duration must be finite and positive")
    if not np.isfinite(args.sample_poll) or args.sample_poll <= 0.0:
        parser.error("--sample-poll must be finite and positive")
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")

    runtime = get_robot_runtime_profile(args.robot)
    strict_layers = _resolve_strict_static_layers(parser, args)
    if args.z_min_mm is None:
        args.z_min_mm = runtime.dynamics.default_z_min_mm
    if args.speed is None:
        args.speed = runtime.dynamics.default_move_speed_rad_s
    try:
        args.speed = validate_dynamics_move_speed(args.speed)
    except ValueError as exc:
        parser.error(str(exc))

    if not args.dry_run:
        args.ip = resolve_xarm_ip(args.ip)
    if not args.dry_run and not args.ip:
        parser.error("--ip is required unless --dry-run (or set XARM_IP)")
    if not args.dry_run and not args.hold_current_only and not args.confirm_real:
        parser.error("--confirm-real is required before hardware controller motion or configuration changes")

    if args.z_min_mm < 50.0:
        print(f"[WARN] z_min={args.z_min_mm:.1f} mm is a low-margin hardware mode")
    return args, runtime, strict_layers


def _parse_ipv4(value: str) -> str:
    try:
        return validate_ipv4_address(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
