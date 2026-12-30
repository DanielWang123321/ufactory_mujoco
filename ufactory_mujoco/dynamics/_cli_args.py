"""Shared CLI argument parsing and dynamics configuration helpers."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..calibration import validate_ipv4_address
from ..joint_dynamics import (
    FRICTION_COMPENSATED,
    JOINT_FRICTION_MODES,
    TORQUE_SOURCE_CURRENT,
    TORQUE_SOURCE_ESTIMATED,
    TORQUE_SOURCES,
    JointDynamicsSelection,
    selection_from_args,
)
from ..safety import resolve_xarm_ip
from .analysis import parse_strict_static_layers
from .specs import (
    get_robot_dynamics_spec,
    supported_robot_choices,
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


def _shared_model_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--robot", default="xarm6", choices=supported_robot_choices())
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
        choices=("auto", "mujoco-rnea", "none"),
        default="auto",
        help="Same-model MuJoCo reference (auto selects mujoco-rnea, none disables it)",
    )
    parser.add_argument("--require-reference", action="store_true", help="Fail if reference backend is unavailable")
    parser.add_argument(
        "--zero-joint-frictionloss",
        action="store_true",
        help="Set per-joint frictionloss to 0 for this run (applied after --joint-friction)",
    )
    parser.add_argument(
        "--joint-friction",
        choices=JOINT_FRICTION_MODES,
        default=FRICTION_COMPENSATED,
        help="Arm joint dry-friction model: compensated (default; frictionloss 0) or "
        "coulomb (physical Coulomb frictionloss)",
    )
    parser.add_argument(
        "--dynamics-calibration",
        type=str,
        default=None,
        help="Per-unit joint dynamics calibration YAML path, filename, or 'auto' (checked against robot and SN; "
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
    return parser


def _joint_dynamics_selection(
    args: argparse.Namespace, runtime: Any, serial_number: str | None = None
) -> JointDynamicsSelection:
    return selection_from_args(
        args.joint_friction,
        args.dynamics_calibration,
        robot=runtime.model.robot_name,
        serial_number=serial_number,
        calibration_dir=getattr(args, "dynamics_calibration_dir", None),
    )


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
        description=f"UFACTORY MuJoCo vs real static torque validation. {_PD_HOLD_TORQUE_DEF}",
        parents=[_shared_model_parser()],
    )
    parser.add_argument("--dry-run", action="store_true", help="MuJoCo torques + safe poses only")
    parser.add_argument(
        "--confirm-real",
        action="store_true",
        help="Required before hardware controller motion",
    )
    parser.add_argument(
        "--hold-current-only",
        action="store_true",
        help="Read-only check of real torque at current pose without enabling motors or altering config",
    )
    parser.add_argument("--clear-tcp-offset", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--clear-tcp-load", action="store_true", help=argparse.SUPPRESS)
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
    if args.require_reference and args.reference_backend == "none":
        parser.error("--require-reference cannot be combined with --reference-backend none")

    if args.clear_tcp_offset or args.clear_tcp_load:
        rejected = ", ".join(
            flag
            for flag, enabled in (
                ("--clear-tcp-offset", args.clear_tcp_offset),
                ("--clear-tcp-load", args.clear_tcp_load),
            )
            if enabled
        )
        parser.error(
            f"{rejected} is no longer supported by dynamics-hardware-check: "
            "bare-arm hardware check never modifies controller settings (tcp_offset, tcp_load, "
            "gravity_direction, or report_tau_or_i); configure zero load/offset in UFACTORY Studio first"
        )
    if args.dry_run and args.hold_current_only:
        parser.error("--dry-run cannot be combined with --hold-current-only")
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

    runtime = get_robot_dynamics_spec(args.robot)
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
        parser.error("--confirm-real is required before hardware controller motion")

    if args.z_min_mm < 50.0:
        print(f"[WARN] z_min={args.z_min_mm:.1f} mm is a low-margin hardware mode")
    return args, runtime, strict_layers


def _parse_ipv4(value: str) -> str:
    try:
        return validate_ipv4_address(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
