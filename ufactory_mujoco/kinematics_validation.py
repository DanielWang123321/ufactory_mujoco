"""Read-only FK/IK cross-validation between calibrated MuJoCo models and xArm controller."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ._rotations import rotation_angle
from ._sdk import connect_xarm_sdk, disconnect_xarm_sdk, is_xarm_sdk_instance
from .calibration import (
    KinematicsCalibration,
    flange_m_quat_to_tcp_mm_rpy,
    normalize_robot_key,
    read_tcp_offset_settled,
    rpy_to_matrix,
    tcp_mm_rpy_to_flange_m_quat,
)
from .compose import load_model
from .controller_fk import read_world_offset, sync_controller_calibration
from .kinematics import fk_pose, solve_ik
from .robots import ARMS, model_dir
from .safety import (
    SafetyError,
    read_measured_arm_joint_positions,
    resolve_xarm_ip,
    verify_controller_identity,
    verify_hardware_identity_and_calibration,
)


def _connect_xarm_sdk(ip: str) -> Any:
    return connect_xarm_sdk(ip, is_radian=True, retry_connect=True, post_check_sleep_s=0.3)

PASS_POS_MM = 1.0
PASS_RPY_DEG = 0.5


def default_validation_poses(
    robot: str,
    current_q: np.ndarray | None = None,
) -> list[tuple[str, np.ndarray]]:
    """Standard joint configurations (rad) for FK/IK verification."""
    key = normalize_robot_key(robot)
    dof = ARMS[key].dof
    ready_map = {
        "lite6": np.deg2rad([0.0, 9.9, 31.8, 0.0, 21.9, 0.0]),
        "xarm5": np.array([0.0, -0.5, -0.8, 0.5, 0.0]),
        "xarm6": np.array([0.0, -0.8, -1.2, 1.0, 0.3, 0.0]),
        "xarm7": np.array([0.0, -0.5, 0.0, 0.6, 0.0, 0.5, 0.0]),
        "uf850": np.array([0.0, -0.5, 0.0, 0.0, 0.5, 0.0]),
    }
    poses: list[tuple[str, np.ndarray]] = [
        ("home", np.zeros(dof, dtype=np.float64)),
        ("ready", np.asarray(ready_map[key], dtype=np.float64)),
        (
            "pose_a",
            np.asarray([0.5, -0.3, 0.0, 0.0, 0.3, *([0.0] * max(0, dof - 5))], dtype=np.float64)[:dof],
        ),
    ]
    if dof >= 6:
        pose_b = (
            [0.0, 0.2, 0.6, 0.5, 0.5, 0.0]
            if key == "lite6"
            else [0.0, -0.5, -0.1, 0.5, 0.5, 0.0, *([0.0] * max(0, dof - 6))]
        )
        poses.append(
            (
                "pose_b",
                np.asarray(pose_b, dtype=np.float64)[:dof],
            )
        )
    if current_q is not None:
        poses.append(("current", np.asarray(current_q, dtype=np.float64).reshape(dof).copy()))
    return poses


def _rpy_geodesic_diff_deg(rpy_a_rad: np.ndarray, rpy_b_rad: np.ndarray) -> float:
    """Geodesic SO(3) angle (deg) between two extrinsic-XYZ ``[roll, pitch, yaw]`` (rad) orientations."""
    return math.degrees(rotation_angle(rpy_to_matrix(*rpy_a_rad), rpy_to_matrix(*rpy_b_rad)))


def _evaluate_model_fk_ik(
    arm: Any,
    model: mujoco.MjModel,
    *,
    site_name: str,
    dof: int,
    poses_and_sdk: list[tuple[str, np.ndarray, np.ndarray]],
    tcp_offset: np.ndarray,
    world_offset: np.ndarray,
    pos_tol_mm: float,
    rpy_tol_deg: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    data = mujoco.MjData(model)
    eval_data = data
    mujoco.mj_forward(model, data)

    fk_results: list[dict[str, Any]] = []
    ik_results: list[dict[str, Any]] = []
    failures: list[str] = []

    for name, q, sdk_tcp in poses_and_sdk:
        mj_pos_m, mj_quat = fk_pose(model, data, site_name, q)
        mj_tcp = flange_m_quat_to_tcp_mm_rpy(
            mj_pos_m, mj_quat, tcp_offset, world_offset_mm_rad=world_offset
        )

        pos_err_mm = float(np.linalg.norm(mj_tcp[:3] - sdk_tcp[:3]))
        rpy_err_deg = _rpy_geodesic_diff_deg(mj_tcp[3:6], sdk_tcp[3:6])
        fk_ok = bool(pos_err_mm < pos_tol_mm and rpy_err_deg < rpy_tol_deg)
        if not fk_ok:
            failures.append(
                f"FK[{name}]: pos_err={pos_err_mm:.4f} mm (tol {pos_tol_mm}), "
                f"rpy_err={rpy_err_deg:.4f} deg (tol {rpy_tol_deg})"
            )
        fk_results.append({
            "pose": name,
            "q_rad": q.tolist(),
            "sdk_tcp_mm_rad": sdk_tcp.tolist(),
            "mujoco_tcp_mm_rad": mj_tcp.tolist(),
            "pos_error_mm": pos_err_mm,
            "rpy_error_deg": rpy_err_deg,
            "passed": fk_ok,
        })

        # IK cross-check around each pose (perturbed seed)
        target_flange_m, target_quat = tcp_mm_rpy_to_flange_m_quat(
            sdk_tcp, tcp_offset, world_offset_mm_rad=world_offset
        )
        seed_q = np.clip(q + 0.05, model.jnt_range[:dof, 0], model.jnt_range[:dof, 1])
        q_ik, ik_converged = solve_ik(
            model, eval_data, site_name, target_flange_m, target_quat, q_init=seed_q
        )
        q_ik = np.asarray(q_ik[:dof], dtype=np.float64)
        ik_pos_m, ik_quat = fk_pose(model, data, site_name, q_ik)
        ik_mj_tcp = flange_m_quat_to_tcp_mm_rpy(
            ik_pos_m, ik_quat, tcp_offset, world_offset_mm_rad=world_offset
        )

        code_fk2, ik_sdk_raw = arm.get_forward_kinematics(
            q_ik.tolist(), input_is_radian=True, return_is_radian=True
        )
        if int(code_fk2) != 0:
            raise SafetyError(
                f"controller get_forward_kinematics(IK[{name}]) failed: code={code_fk2}"
            )
        ik_sdk_tcp = np.asarray(ik_sdk_raw[:6], dtype=np.float64)

        mj_ik_pos_err_mm = float(np.linalg.norm(ik_mj_tcp[:3] - sdk_tcp[:3]))
        mj_ik_rpy_err_deg = _rpy_geodesic_diff_deg(ik_mj_tcp[3:6], sdk_tcp[3:6])
        ik_pos_err_mm = float(np.linalg.norm(ik_sdk_tcp[:3] - sdk_tcp[:3]))
        ik_rpy_err_deg = _rpy_geodesic_diff_deg(ik_sdk_tcp[3:6], sdk_tcp[3:6])
        # Note: controller get_inverse_kinematics() is intentionally NOT called here because
        # xArm firmware latches warn_code=14 on singular poses (e.g. home J5=0), mutating
        # controller state during a read-only check. Controller get_forward_kinematics(q_ik)
        # verifies the IK solution against firmware POE/DH without side effects.

        ik_ok = bool(
            mj_ik_pos_err_mm < pos_tol_mm
            and mj_ik_rpy_err_deg < rpy_tol_deg
            and ik_pos_err_mm < pos_tol_mm
            and ik_rpy_err_deg < rpy_tol_deg
        )
        if not ik_ok:
            failures.append(
                f"IK[{name}]: converged={ik_converged}, mj_pos_err={mj_ik_pos_err_mm:.4f} mm, "
                f"pos_err={ik_pos_err_mm:.4f} mm, rpy_err={ik_rpy_err_deg:.4f} deg"
            )
        ik_results.append({
            "pose": name,
            "q_target_rad": q.tolist(),
            "q_solved_rad": q_ik.tolist(),
            "converged": bool(ik_converged),
            "mujoco_reproj_tcp_mm_rad": ik_mj_tcp.tolist(),
            "controller_reproj_tcp_mm_rad": ik_sdk_tcp.tolist(),
            "pos_error_mm": ik_pos_err_mm,
            "rpy_error_deg": ik_rpy_err_deg,
            "passed": ik_ok,
        })

    return fk_results, ik_results, failures


def validate_fk_ik_with_controller(
    arm: Any,
    *,
    robot: str = "xarm6",
    calibration: KinematicsCalibration | str | Path | None = None,
    compare_nominal: bool = False,
    pos_tol_mm: float = PASS_POS_MM,
    rpy_tol_deg: float = PASS_RPY_DEG,
    settle_timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Compare calibrated MuJoCo FK/IK against controller SDK FK/IK (read-only).

    When ``calibration`` is omitted, per-unit joint origins are automatically identified and
    synced from controller FK into the project ``calibrations/`` directory. When
    ``compare_nominal=True``, the uncalibrated nominal MJCF model is also evaluated on the same
    poses and recorded under ``"nominal_comparison"``.
    """
    robot_key = normalize_robot_key(robot)
    if calibration is not None:
        sn, calib = verify_hardware_identity_and_calibration(
            arm, robot=robot_key, calibration_path=calibration
        )
        calib_status = "explicit"
    else:
        verify_controller_identity(arm, robot_key)
        sn, calib, calib_status = sync_controller_calibration(
            arm, robot=robot_key, settle_timeout_s=settle_timeout_s
        )

    dof = ARMS[robot_key].dof
    site_name = ARMS[robot_key].tcp_site
    xml_path = model_dir(robot_key) / f"{robot_key}.xml"
    model = load_model(xml_path, joint_dynamics=None, calibration=calib)

    tcp_offset = read_tcp_offset_settled(arm, timeout_s=settle_timeout_s)
    if is_xarm_sdk_instance(arm) or hasattr(arm, "world_offset") or hasattr(arm, "_world_offset"):
        world_offset = read_world_offset(arm, timeout_s=settle_timeout_s)
    else:
        world_offset = np.zeros(6, dtype=np.float64)
    current_q = read_measured_arm_joint_positions(arm, dof)
    poses = default_validation_poses(robot_key, current_q=current_q)

    poses_and_sdk: list[tuple[str, np.ndarray, np.ndarray]] = []
    for name, q in poses:
        code_fk, sdk_pose_raw = arm.get_forward_kinematics(
            q.tolist(), input_is_radian=True, return_is_radian=True
        )
        if int(code_fk) != 0:
            raise SafetyError(f"controller get_forward_kinematics({name}) failed: code={code_fk}")
        poses_and_sdk.append((name, q, np.asarray(sdk_pose_raw[:6], dtype=np.float64)))

    fk_results, ik_results, failures = _evaluate_model_fk_ik(
        arm,
        model,
        site_name=site_name,
        dof=dof,
        poses_and_sdk=poses_and_sdk,
        tcp_offset=tcp_offset,
        world_offset=world_offset,
        pos_tol_mm=pos_tol_mm,
        rpy_tol_deg=rpy_tol_deg,
    )

    max_fk_pos = max((r["pos_error_mm"] for r in fk_results), default=0.0)
    max_fk_rpy = max((r["rpy_error_deg"] for r in fk_results), default=0.0)
    max_ik_pos = max((r["pos_error_mm"] for r in ik_results), default=0.0)
    max_ik_rpy = max((r["rpy_error_deg"] for r in ik_results), default=0.0)
    passed = not failures

    report: dict[str, Any] = {
        "mode": "read-only-fk-ik",
        "passed": passed,
        "success": passed,
        "completed": True,
        "robot": robot_key,
        "serial_number": sn,
        "calibration_sha256": calib.sha256,
        "calibration_path": str(calib.source_path),
        "calibration_status": calib_status,
        "calibration_mode": "calibrated",
        "tcp_offset_mm_rad": tcp_offset.tolist(),
        "world_offset_mm_rad": world_offset.tolist(),
        "thresholds": {
            "pos_tol_mm": pos_tol_mm,
            "rpy_tol_deg": rpy_tol_deg,
        },
        "max_fk_pos_error_mm": max_fk_pos,
        "max_fk_rpy_error_deg": max_fk_rpy,
        "max_ik_pos_error_mm": max_ik_pos,
        "max_ik_rpy_error_deg": max_ik_rpy,
        "fk": fk_results,
        "ik": ik_results,
        "failures": failures,
    }

    if compare_nominal:
        nominal_model = load_model(xml_path, joint_dynamics=None, calibration=None)
        nom_fk, nom_ik, nom_failures = _evaluate_model_fk_ik(
            arm,
            nominal_model,
            site_name=site_name,
            dof=dof,
            poses_and_sdk=poses_and_sdk,
            tcp_offset=tcp_offset,
            world_offset=world_offset,
            pos_tol_mm=pos_tol_mm,
            rpy_tol_deg=rpy_tol_deg,
        )
        report["nominal_comparison"] = {
            "passed": not nom_failures,
            "max_fk_pos_error_mm": max((r["pos_error_mm"] for r in nom_fk), default=0.0),
            "max_fk_rpy_error_deg": max((r["rpy_error_deg"] for r in nom_fk), default=0.0),
            "max_ik_pos_error_mm": max((r["pos_error_mm"] for r in nom_ik), default=0.0),
            "max_ik_rpy_error_deg": max((r["rpy_error_deg"] for r in nom_ik), default=0.0),
            "fk": nom_fk,
            "ik": nom_ik,
            "failures": nom_failures,
        }

    return report


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; returns 0 when every FK/IK check passes."""
    parser = argparse.ArgumentParser(
        prog="python -m ufactory_mujoco.kinematics_validation",
        description=__doc__,
    )
    parser.add_argument("--robot", choices=tuple(ARMS), default="xarm6")
    parser.add_argument("--ip", default=None, help="controller IPv4 address (or XARM_IP)")
    parser.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="optional robot-bound calibration YAML (default: auto-sync from controller FK)",
    )
    parser.add_argument("--compare-nominal", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report", type=Path, help="output JSON report path")
    args = parser.parse_args(argv)
    args.ip = resolve_xarm_ip(args.ip)

    if not args.ip:
        print("Error: --ip or XARM_IP is required", file=sys.stderr)
        return 2

    arm = None
    try:
        arm = _connect_xarm_sdk(args.ip)
        report = validate_fk_ik_with_controller(
            arm,
            robot=args.robot,
            calibration=args.calibration,
            compare_nominal=args.compare_nominal,
        )
        print(
            f"calibration: {report['calibration_path']} ({report['calibration_status']})"
        )
        if "nominal_comparison" in report:
            nom = report["nominal_comparison"]
            for fk_row, ik_row, nfk, nik in zip(
                report["fk"], report["ik"], nom["fk"], nom["ik"], strict=True
            ):
                print(
                    f"  [{fk_row['pose']:<7}] "
                    f"CAL FK: {fk_row['pos_error_mm']:.4f} mm / {fk_row['rpy_error_deg']:.4f} deg | "
                    f"IK: {ik_row['pos_error_mm']:.4f} mm / {ik_row['rpy_error_deg']:.4f} deg  ||  "
                    f"NOM FK: {nfk['pos_error_mm']:.4f} mm / {nfk['rpy_error_deg']:.4f} deg | "
                    f"IK: {nik['pos_error_mm']:.4f} mm / {nik['rpy_error_deg']:.4f} deg"
                )
        else:
            for fk_row, ik_row in zip(report["fk"], report["ik"], strict=True):
                print(
                    f"  [{fk_row['pose']:<7}] FK err: {fk_row['pos_error_mm']:.4f} mm / "
                    f"{fk_row['rpy_error_deg']:.4f} deg | "
                    f"IK err: {ik_row['pos_error_mm']:.4f} mm / {ik_row['rpy_error_deg']:.4f} deg"
                )
        print(
            f"FK/IK validation ({report['robot']} {report['serial_number']}): "
            f"{'PASS' if report['passed'] else 'FAIL'}"
        )
        code = 0 if report["passed"] else 1
    except Exception as exc:
        print(f"FK/IK validation failed: {exc}", file=sys.stderr)
        report = {
            "mode": "read-only-fk-ik",
            "passed": False,
            "success": False,
            "completed": False,
            "robot": args.robot,
            "error": f"{type(exc).__name__}: {exc}",
        }
        code = 1
    finally:
        if arm is not None and getattr(arm, "connected", False):
            disconnect_xarm_sdk(arm)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
