"""Formatting and report-emission helpers for dynamics validation CLIs."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..joint_dynamics import TORQUE_SOURCE_CURRENT, kt_output
from .analysis import STATIC_LAYERS, StaticPoseAnalysis, summarize_static_layers
from .backends import read_joint_armature, read_joint_damping, read_joint_frictionloss
from .motion import MotionCurrentAnalysis
from .plotting import write_torque_plot
from .profiles import RobotRuntimeProfile
from .report import (
    DEFAULT_REPORT_ROOT,
    DynamicsSample,
    SafePose,
    ValidationStatus,
    dynamics_report_paths,
    has_friction_band,
    joint_torque_rows,
    now_stamp,
    torque_summary,
    write_csv_report,
    write_jsonl_report,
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


def print_safe_pose_table(safe_poses: Sequence[SafePose], rejected: Sequence[tuple[str, float]]) -> None:
    print(f"\n{'Name':<20} {'EE z (mm)':>12}  Status")
    print("-" * 48)
    for pose in safe_poses:
        print(f"{pose.name:<20} {pose.ee_z_mm:>12.2f}  SAFE")
    for name, ee_z in rejected:
        z_str = f"{ee_z:>12.2f}" if np.isfinite(ee_z) else f"{'n/a':>12}"
        print(f"{name:<20} {z_str}  REJECTED")


def _display_float(value: object, width: int = 10, precision: int = 3, *, signed: bool = False) -> str:
    try:
        v = float(value)  # type: ignore[arg-type]
    except Exception:
        return f"{'n/a':>{width}}"
    if not np.isfinite(v):
        return f"{'n/a':>{width}}"
    sign = "+" if signed else ""
    return f"{v:{sign}{width}.{precision}f}"


def print_compare_table(
    results: Sequence[DynamicsSample],
    *,
    runtime_profile: RobotRuntimeProfile | None = None,
) -> None:
    banded = any(has_friction_band(r) for r in results)
    print("\n--- Torque validation summary ---")
    if banded:
        print("sdk_tau_mean_nm = kt_out * motor current (mean)")
        print("torque_l2 / abs count only the part of sdk_tau_mean_nm outside mujoco_tau_nm +- frictionloss")
        print("band use = max |sdk_tau_mean_nm - mujoco_tau_nm| / frictionloss over the joints")
    else:
        print("torque_l2_err_nm = sqrt(sum((mujoco_tau_nm - sdk_tau_mean_nm)^2))")
    band_head = f" {'Band use':>13}" if banded else ""
    print(
        f"{'Pose':<20} {'EE z mm':>8} {'Status':<18} {'torque_l2':>10} "
        f"{'Worst':>6} {'abs Nm':>9} {'rel':>7} {'N':>4} {'Warn':>4}{band_head}"
    )
    print("-" * (110 if banded else 96))
    failures: list[tuple[DynamicsSample, dict[str, Any]]] = []
    for r in results:
        summary = torque_summary(r, runtime_profile=runtime_profile)
        band_cell = ""
        if banded:
            use = summary.get("max_band_use")
            band_cell = f" {use:8.0%} {summary['max_band_use_joint']:>4}" if use is not None else f" {'n/a':>13}"
        print(
            f"{r.pose:<20} {r.ee_z_mm:8.1f} {summary['status']:<18} "
            f"{_display_float(summary['torque_l2_err_nm'], width=10)} "
            f"{str(summary['worst_joint'] or '-'):>6} "
            f"{_display_float(summary['worst_abs_err_nm'], width=9)} "
            f"{_display_float(summary['worst_rel_err'], width=7, precision=4)} "
            f"{summary['n_real_samples']:4d} {summary['warning_count']:4d}{band_cell}"
        )
        if summary["status"] != ValidationStatus.PASS.value:
            failures.append((r, summary))

    if not failures:
        return

    print("\n--- Non-PASS pose details ---")
    for r, summary in failures:
        reason = summary["status_reason"] or "non-PASS"
        print(f"\n[{r.pose}] {summary['status']}: {reason}")
        print(
            f"{'Joint':<5} {'mujoco_tau_nm':>15} {'sdk_tau_mean_nm':>16} "
            f"{'sdk_tau_std_nm':>15} {'abs_err_nm':>12} {'rel_err':>9} "
            f"{'abs_limit_nm':>13} {'rel_limit':>9}" + (f" {'band_nm':>9}" if banded else "")
        )
        print("-" * (114 if banded else 104))
        rows = joint_torque_rows(r, runtime_profile=runtime_profile)
        printed = False
        for row in rows:
            if row["joint_status"] == "PASS" and summary["status"] in {
                ValidationStatus.FAIL_BIAS.value,
                ValidationStatus.FAIL_MODEL.value,
            }:
                continue
            printed = True
            print(
                f"{row['joint']:<5} "
                f"{_display_float(row['mujoco_tau_nm'], width=15, precision=6)} "
                f"{_display_float(row['sdk_tau_mean_nm'], width=16, precision=6)} "
                f"{_display_float(row['sdk_tau_std_nm'], width=15, precision=6)} "
                f"{_display_float(row['abs_err_nm'], width=12, precision=6)} "
                f"{_display_float(row['rel_err'], width=9, precision=4)} "
                f"{_display_float(row['abs_limit_nm'], width=13, precision=3)} "
                f"{_display_float(row['rel_limit'], width=9, precision=3)}"
                + (f" {_display_float(row.get('friction_band_nm'), width=9, precision=3)}" if banded else "")
            )
        if not printed and r.notes:
            for note in r.notes[:3]:
                print(f"  note: {note}")


def _static_analyses_from_results(results: Sequence[DynamicsSample]) -> list[StaticPoseAnalysis]:
    analyses: list[StaticPoseAnalysis] = []
    for result in results:
        if not result.static_layers and not result.static_warnings:
            continue
        analyses.append(
            StaticPoseAnalysis(
                pose=result.pose,
                layers=list(result.static_layers),
                clamp_slack_est=result.clamp_slack_est,
                armature=result.armature,
                reference_mass_matrix=result.reference_mass_matrix,
                mass_rel_fro=result.l3a_mass_rel_fro,
                warnings=list(result.static_warnings),
            )
        )
    return analyses


def print_static_layer_summary(
    results: Sequence[DynamicsSample],
    *,
    strict_layers: frozenset[str] | None = None,
) -> tuple[dict[str, dict[str, int]], bool]:
    analyses = _static_analyses_from_results(results)
    if not analyses:
        print("\n--- Static layer summary (L2/L3) ---")
        print("  (no static layer data)")
        return {layer: {"pass": 0, "warn": 0, "fail": 0} for layer in STATIC_LAYERS}, False

    counts, strict_fail = summarize_static_layers(analyses, strict_layers=strict_layers or frozenset())
    print("\n--- Static layer summary (L2/L3) ---")
    print("  L2a/L2b/L3a/L3b are diagnostics; they affect Overall only with --strict-static.")
    print("  L2a/L2b/L3b are Nm L2 residuals; L3a is mass-matrix relative Frobenius error.")
    for layer in STATIC_LAYERS:
        bucket = counts.get(layer, {"pass": 0, "warn": 0, "fail": 0})
        print(f"  {layer}: pass={bucket.get('pass', 0)} warn={bucket.get('warn', 0)} fail={bucket.get('fail', 0)}")
    if strict_layers:
        print(f"  strict layers: {','.join(sorted(strict_layers))} -> {'FAIL' if strict_fail else 'PASS'}")
    return counts, strict_fail


def print_motion_current_summary(analysis: MotionCurrentAnalysis) -> None:
    print("\n--- Motor-current motion check (port 30000, 250 Hz; informational) ---")
    if analysis.status == "unavailable":
        reason = "; ".join(analysis.notes) if analysis.notes else "stream unavailable"
        print(f"  skipped (unavailable): {reason}")
        return
    if analysis.status != "ok":
        reason = "; ".join(analysis.notes) if analysis.notes else "insufficient motion samples"
        print(f"  {analysis.status}: {reason} (frames_total={analysis.frames_total})")
        return

    rate_str = f"{analysis.sample_rate_hz:.1f} Hz" if analysis.sample_rate_hz is not None else "n/a"
    if analysis.qdd_filtered and analysis.qdd_lowpass_hz is not None:
        qdd_str = f"Butterworth {analysis.qdd_lowpass_hz:g} Hz"
    else:
        qdd_str = "raw"
    print(
        f"  frames: {analysis.frames_moving} moving / {analysis.frames_total} total "
        f"(|qd| > {analysis.move_vel_tol_rad_s:g} rad/s, fs={rate_str}, qdd={qdd_str})"
    )
    print(
        f"  lag alignment ({analysis.lag_alignment_mode}): "
        f"{analysis.best_lag_ms:+.1f} ms ({analysis.best_lag_frames:+.1f} frames)"
    )
    print(
        f"  {'Joint':<5} {'N_mov (N+/N-)':>16} {'Rigid':>7} {'+Damp':>7} {'Full':>7} "
        f"{'Full(0)':>8} {'Coulomb':>8} {'f_mod':>7} {'Ratio':>7} {'Bias':>8}"
    )
    print("  " + "-" * 91)
    for jm in analysis.joints:
        cnt = f"{jm.moving_frames} ({jm.pos_frames}/{jm.neg_frames})"
        print(
            f"  {jm.joint:<5} {cnt:>16} "
            f"{_display_float(jm.rms_rigid_nm, width=7)} "
            f"{_display_float(jm.rms_rigid_damping_nm, width=7)} "
            f"{_display_float(jm.rms_full_nm, width=7)} "
            f"{_display_float(jm.rms_full_lag0_nm, width=8)} "
            f"{_display_float(jm.coulomb_amp_nm, width=8)} "
            f"{_display_float(jm.frictionloss_model_nm, width=7, precision=2)} "
            f"{_display_float(jm.coulomb_to_frictionloss_ratio, width=7)} "
            f"{_display_float(jm.model_bias_nm, width=8, signed=True)}"
        )
    print("  units: RMS / Coulomb / f_mod / Bias in Nm; Full(0) is unshifted lag=0 RMS; Ratio = Coulomb / f_mod")
    for note in analysis.notes:
        print(f"  note: {note}")
    print("  Note: informational only (does not affect Overall PASS/FAIL).")


def write_and_print_dynamics_reports(
    *,
    results: Sequence[DynamicsSample],
    args: argparse.Namespace,
    ctx: Any,
    runtime: Any,
    run_config: Any,
    model_issues: Sequence[Any],
    torque_source: str | None = None,
    motion_analysis: MotionCurrentAnalysis | None = None,
    report_root: Path | None = None,
    write_plot_fn: Callable[..., bool] | None = None,
    leading_newline: bool = False,
    summary_line: str | None = None,
) -> tuple[Path, Path, Path, bool]:
    """Write CSV/JSONL/plot dynamics validation outputs and print their locations."""
    eff_report_root = DEFAULT_REPORT_ROOT if report_root is None else report_root
    eff_write_plot = write_torque_plot if write_plot_fn is None else write_plot_fn
    stamp = now_stamp()
    csv_path, jsonl_path, plot_path = dynamics_report_paths(
        identity=run_config.robot_sn or runtime.model.key,
        report=args.report,
        jsonl_report=args.jsonl_report,
        report_root=eff_report_root,
        stamp=stamp,
    )
    _record_joint_dynamics(run_config, ctx, torque_source=torque_source)
    write_csv_report(results, csv_path, runtime_profile=runtime)
    write_jsonl_report(
        results,
        jsonl_path,
        run_config=run_config,
        model_issues=list(model_issues),
        runtime_profile=runtime,
        motion_current=motion_analysis,
    )
    plot_written = eff_write_plot(results, plot_path, runtime_profile=runtime)
    if summary_line is not None:
        print(summary_line)
    prefix = "\n" if leading_newline else ""
    print(f"{prefix}CSV report  : {csv_path}")
    print(f"JSONL report: {jsonl_path}")
    if plot_written:
        print(f"Torque plot : {plot_path}")
    else:
        print("Torque plot : skipped (no SDK torque data or matplotlib unavailable)")
    return csv_path, jsonl_path, plot_path, plot_written


def _emit_hardware_check_reports(
    *,
    results: list[DynamicsSample],
    args: argparse.Namespace,
    ctx: Any,
    runtime: Any,
    run_config: Any,
    model_issues: list[Any],
    strict_layers: frozenset[str],
    interrupted: bool,
    motion_analysis: MotionCurrentAnalysis | None = None,
    home_return_unsafe: bool = False,
    config_check_errors: Sequence[str] = (),
    report_root: Path | None = None,
    write_plot_fn: Callable[..., bool] | None = None,
) -> int:
    eff_report_root = DEFAULT_REPORT_ROOT if report_root is None else report_root
    if interrupted:
        if results:
            stamp = now_stamp()
            csv_path, jsonl_path, _ = dynamics_report_paths(
                identity=run_config.robot_sn or runtime.model.key,
                report=args.report,
                jsonl_report=args.jsonl_report,
                report_root=eff_report_root,
                stamp=stamp,
            )
            _record_joint_dynamics(run_config, ctx, torque_source=args.torque_source)
            write_csv_report(results, csv_path, runtime_profile=runtime)
            write_jsonl_report(
                results, jsonl_path, run_config=run_config, model_issues=model_issues, runtime_profile=runtime
            )
            print(f"Partial CSV report  : {csv_path}")
            print(f"Partial JSONL report: {jsonl_path}")
        return 130

    print_compare_table(results, runtime_profile=runtime)
    _, strict_static_fail = print_static_layer_summary(results, strict_layers=strict_layers)
    if motion_analysis is not None:
        print_motion_current_summary(motion_analysis)

    write_and_print_dynamics_reports(
        results=results,
        args=args,
        ctx=ctx,
        runtime=runtime,
        run_config=run_config,
        model_issues=model_issues,
        torque_source=args.torque_source,
        motion_analysis=motion_analysis,
        report_root=eff_report_root,
        write_plot_fn=write_plot_fn,
        leading_newline=True,
    )

    if args.dry_run:
        print("\n[OK] Dry-run complete (MuJoCo quantities only)")
        if strict_static_fail:
            print("[FAIL] --strict-static: one or more L2/L3 layers exceeded thresholds")
            return 1
        return 0

    eval_results = [
        r
        for r in results
        if r.status not in {ValidationStatus.NOT_SETTLED, ValidationStatus.SATURATED, ValidationStatus.UNSAFE}
    ]
    n_pass = sum(1 for r in eval_results if r.status == ValidationStatus.PASS)
    n_total = len(eval_results)
    n_unsafe = sum(1 for r in results if r.status == ValidationStatus.UNSAFE)
    n_blocked = sum(1 for r in results if r.status in {ValidationStatus.NOT_SETTLED, ValidationStatus.SATURATED})
    all_passed = n_total > 0 and n_pass == n_total and n_unsafe == 0 and n_blocked == 0
    config_check_failed = bool(config_check_errors)
    overall_ok = all_passed and not strict_static_fail and not home_return_unsafe and not config_check_failed
    print("\n" + "=" * 78)
    print(f"SUMMARY: {n_pass}/{n_total} evaluated poses passed")
    if n_unsafe:
        print(f"UNSAFE: {n_unsafe} poses skipped/aborted")
    if n_blocked:
        print(f"BLOCKED: {n_blocked} poses failed MuJoCo PD hold check (NOT_SETTLED/SATURATED)")
    print(f"Overall: {'PASS' if overall_ok else 'FAIL'}")
    if strict_static_fail:
        print("STATIC: FAIL (--strict-static L2/L3 thresholds exceeded)")
    if home_return_unsafe:
        print("RETURN_HOME: FAIL (unsafe return path or return_home failed; left stationary)")
    if config_check_failed:
        print(
            "CONTROLLER_CONFIG: FAIL "
            "(controller settings changed or became unreadable during check; inspect results)"
        )
    print("=" * 78)
    return 0 if overall_ok else 1
