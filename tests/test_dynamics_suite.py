"""Tests for ufactory_mujoco.dynamics validation suite, Schema v4 reporting, and safety gates."""

from __future__ import annotations

import builtins
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import create_autospec

import numpy as np
import pytest

from ufactory_mujoco.dynamics import (
    DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S,
    MAX_DYNAMICS_MOVE_SPEED_DEG_S,
    MAX_DYNAMICS_MOVE_SPEED_RAD_S,
    REPORT_SCHEMA_VERSION,
    ArmDynamics,
    DynamicsRunConfig,
    SafePose,
    SimDynamicsSample,
    ValidationStatus,
    attach_payload,
    validate_dynamics_move_speed,
)
from ufactory_mujoco.dynamics import cli as dyn_cli
from ufactory_mujoco.dynamics.analysis import (
    LAYER_L2A,
    LAYER_L2B,
    LAYER_L3A,
    LAYER_L3B,
    StaticPoseAnalysis,
    analyze_mass_matrices,
    analyze_ref_vs_real,
    analyze_sim_internal,
    build_dynamics_sample,
    build_static_pose_analysis,
    classify_torque_result,
    compare_torques,
    estimate_pd_residual,
    evaluate_pd_hold_gate,
    parse_strict_static_layers,
    sim_sample_for_torque_compare,
    summarize_static_layers,
    validate_mjcf_dynamics,
)
from ufactory_mujoco.dynamics.cli import cli_sim_check, print_compare_table
from ufactory_mujoco.dynamics.report import torque_plot_layout, write_torque_plot
from ufactory_mujoco.dynamics.profiles import (
    DYNAMICS_VALIDATION_POSES_YAML,
    check_joint_limit_path,
    dynamics_default_configs,
    expand_round_trip,
    filter_safe_configs,
    load_dynamics_poses,
    parse_joint_limits,
)
from ufactory_mujoco.dynamics.backends import (
    MujocoRneaReference,
    default_urdf_for_robot,
    genesis_urdf_root,
    load_reference_backend,
)
from ufactory_mujoco.dynamics.report import (
    ABS_ERR_LIMITS,
    DEFAULT_REPORT_ROOT,
    compare_report_records,
    dynamics_report_paths,
    joint_torque_rows,
    read_report_records,
    sanitize_report_identity,
    torque_summary,
    write_csv_report,
    write_jsonl_report,
)
from ufactory_mujoco.dynamics.profiles import get_robot_runtime_profile
from ufactory_mujoco.dynamics.session import RealRobotSession, RobotMotionError
from ufactory_mujoco.safety import (
    SafetyGateError,
    authorize_controller_sim,
    authorize_dynamics_hardware_check,
    authorize_real_motion,
)
from _helpers import (
    SYNTHETIC_XARM6_SN,
    body_inertia_tensor,
    make_mock_arm_api,
    make_mock_real_session,
    synthetic_calibration_path,
    write_synthetic_calibration_yaml,
)

ROOT = Path(__file__).resolve().parent.parent
ALL_ROBOTS = ("xarm5", "xarm6", "xarm7", "lite6", "uf850")


def _sim_sample(
    dof: int = 6,
    *,
    pd_hold: np.ndarray | None = None,
    dof_force: np.ndarray | None = None,
    settled: bool = True,
) -> SimDynamicsSample:
    pd = np.asarray(pd_hold if pd_hold is not None else np.ones(dof), dtype=np.float64)
    dof_arr = np.asarray(dof_force if dof_force is not None else pd, dtype=np.float64)
    return SimDynamicsSample(
        q_actual=np.zeros(dof),
        qvel=np.zeros(dof),
        pd_hold_tau=pd,
        actual_dof_force=dof_arr,
        mass_matrix=np.eye(dof),
        settled=settled,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )


def _load_jsonl(path: Path):
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item.get("type") == "sample":
                out.append(item["data"])
            elif item.get("type") == "run_config":
                out.append(("run_config", item["data"]))
    return out


# ---------------------------------------------------------------------------
# Packaging, backward compatibility, and CLI entry points
# ---------------------------------------------------------------------------


def test_package_exports():
    import ufactory_mujoco

    assert ufactory_mujoco.ArmDynamics is ArmDynamics
    assert ufactory_mujoco.attach_payload is attach_payload
    assert DYNAMICS_VALIDATION_POSES_YAML.is_file()
    assert DEFAULT_REPORT_ROOT == Path("reports")


def test_module_cli_help_and_entrypoint():
    assert dyn_cli.main(["--help"]) == 0
    proc = subprocess.run(
        [sys.executable, "-m", "ufactory_mujoco.dynamics", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0
    assert "sim-check" in proc.stdout
    assert "hardware-check" in proc.stdout


# ---------------------------------------------------------------------------
# Poses and runtime configuration
# ---------------------------------------------------------------------------


def test_all_robots_have_twenty_expanded_poses():
    for robot_key in ALL_ROBOTS:
        configs = dynamics_default_configs(robot_key)
        assert len(configs) == 20
        assert [name for name, _ in configs] == [str(i) for i in range(20)]


def test_expand_round_trip_xarm6_first_leg():
    home = [0, 0, 0, 0, 0, 0]
    end = [90, -90, -60, 170, 160, -179]
    leg = expand_round_trip(home, end)
    assert len(leg) == 10
    np.testing.assert_allclose(leg[0], np.deg2rad(np.asarray(home) + 0.2 * (np.asarray(end) - np.asarray(home))))
    np.testing.assert_allclose(leg[4], np.deg2rad(end))
    np.testing.assert_allclose(leg[9], np.zeros(6))


def test_xarm6_second_leg_starts_after_first():
    default = load_dynamics_poses("xarm6")
    assert len(default) == 20
    np.testing.assert_allclose(default[9], np.zeros(6))
    np.testing.assert_allclose(
        default[10],
        np.deg2rad(np.asarray([-90, -90, -60, -170, -20, 179]) * 0.2),
    )


@pytest.mark.parametrize(
    ("robot_key", "expected_dof"),
    [("xarm5", 5), ("xarm6", 6), ("xarm7", 7), ("lite6", 6), ("uf850", 6)],
)
def test_runtime_profile_matches_mjcf(robot_key: str, expected_dof: int):
    runtime = get_robot_runtime_profile(robot_key)
    assert runtime.dynamics.supports_hardware_validation
    assert runtime.model.dof == expected_dof
    assert len(runtime.dynamics.default_configs) == 20
    assert len(runtime.arm.effort_limits) == expected_dof
    assert len(runtime.dynamics.abs_err_limits) == expected_dof
    lo, hi = parse_joint_limits(runtime.model.model_path, runtime.arm.joint_names)
    assert lo.shape == (expected_dof,)
    assert np.all(hi > lo)


def test_filter_safe_configs_and_joint_limit_path():
    configs = [("a", np.zeros(6)), ("b", np.ones(6) * 0.2), ("c", np.ones(6) * 0.3)]
    safe, rejected = filter_safe_configs(
        configs,
        {"a": 100.0, "b": 20.0, "c": 120.0},
        z_min_mm=50.0,
        colliding_names={"c"},
    )
    assert [p.name for p in safe] == ["a"]
    assert [name for name, _ in rejected] == ["b", "c"]

    lo = np.full(6, -1.0)
    hi = np.full(6, 1.0)
    assert check_joint_limit_path(np.zeros(6), np.full(6, 0.5), lo, hi) == []
    assert check_joint_limit_path(np.zeros(6), np.full(6, 0.99), lo, hi, margin_rad=0.02)


@pytest.mark.parametrize("robot_key", ALL_ROBOTS)
def test_kinematics_validation_default_poses_within_joint_limits(robot_key: str):
    from ufactory_mujoco.kinematics_validation import default_validation_poses

    runtime = get_robot_runtime_profile(robot_key)
    lo, hi = parse_joint_limits(runtime.model.model_path, runtime.arm.joint_names)
    for name, q in default_validation_poses(robot_key):
        assert q.shape == (runtime.model.dof,), (robot_key, name)
        assert np.all(q >= lo) and np.all(q <= hi), f"{robot_key}.{name} out of joint limits: {q}"


def test_uf850_default_validation_ready_pose_aligns_with_runtime():
    from ufactory_mujoco.kinematics_validation import default_validation_poses

    runtime = get_robot_runtime_profile("uf850")
    poses = dict(default_validation_poses("uf850"))
    np.testing.assert_allclose(poses["ready"], np.asarray(runtime.arm.default_qpos, dtype=np.float64))


# ---------------------------------------------------------------------------
# Static MJCF checks, L1 classification, L2/L3 diagnostics, PD hold gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("robot_key", ALL_ROBOTS)
def test_mjcf_dynamics_static_checks_have_no_errors(robot_key: str):
    runtime = get_robot_runtime_profile(robot_key)
    issues = validate_mjcf_dynamics(runtime.model.scene_path, dof=runtime.model.dof)
    assert [issue for issue in issues if issue.severity == "ERROR"] == []


def test_estimate_pd_residual_matches_formula():
    kp = np.array([100.0, 200.0])
    kv = np.array([10.0, 20.0])
    residual = estimate_pd_residual([0.1, 0.2], [0.0, 0.0], [0.05, 0.1], kp=kp, kv=kv)
    expected = np.array([100.0 * 0.1 - 10.0 * 0.05, 200.0 * 0.2 - 20.0 * 0.1])
    np.testing.assert_allclose(residual, expected)


def test_torque_classification_distinguishes_bias_and_model_failure():
    abs_err = np.array([0.1, 0.2, 0.1, 0.1, 0.1, ABS_ERR_LIMITS[5] + 0.05])
    rel_err = abs_err / (ABS_ERR_LIMITS / 0.10)
    status = classify_torque_result(
        settled=True,
        saturated=False,
        tau_real=np.zeros(6),
        abs_err=abs_err,
        rel_err=rel_err,
        l2_err=float(np.linalg.norm(abs_err)),
    )
    assert status == ValidationStatus.FAIL_BIAS

    big_err = np.full(6, 50.0)
    status2 = classify_torque_result(
        settled=True,
        saturated=False,
        tau_real=np.zeros(6),
        abs_err=big_err,
        rel_err=big_err / (ABS_ERR_LIMITS / 0.10),
        l2_err=float(np.linalg.norm(big_err)),
    )
    assert status2 == ValidationStatus.FAIL_MODEL


def test_l2a_and_l3a_and_l3b_layers():
    runtime = get_robot_runtime_profile("xarm6")
    sample = _sim_sample()
    assert analyze_sim_internal(sample, runtime_profile=runtime).severity == "pass"
    bad_sample = _sim_sample(pd_hold=np.ones(6), dof_force=np.zeros(6))
    assert analyze_sim_internal(bad_sample, runtime_profile=runtime).severity in {"warn", "fail"}

    layer, rel = analyze_mass_matrices(np.eye(6), np.eye(6) * 1.02, runtime_profile=runtime)
    assert layer.layer == LAYER_L3A and rel > 0.0 and layer.passed

    tau_real = np.zeros(6)
    tau_real[0] = runtime.dynamics.abs_err_limits[0] * runtime.dynamics.ref_vs_real_abs_scale + 0.01
    l3b = analyze_ref_vs_real(np.zeros(6), tau_real, runtime_profile=runtime)
    assert l3b.layer == LAYER_L3B and l3b.severity == "fail"


def test_build_static_pose_analysis_and_l1_isolation():
    pose = SafePose("0", np.zeros(6), 108.0)
    runtime = get_robot_runtime_profile("xarm6")
    gravity = np.zeros(6, dtype=np.float64)
    gravity[0] = 1.0 + float(runtime.dynamics.abs_err_limits[0]) + 5.0
    reference = create_autospec(MujocoRneaReference, instance=True)
    reference.gravity.return_value = gravity
    reference.rnea.return_value = gravity
    reference.mass_matrix.return_value = np.eye(6) * 2.0

    sample = build_dynamics_sample(
        pose,
        _sim_sample(),
        runtime_profile=runtime,
        tau_real=np.ones(6),
        reference=reference,
    )
    assert sample.status == ValidationStatus.PASS
    l2b = next(layer for layer in sample.static_layers if layer.layer == LAYER_L2B)
    assert l2b.severity in {"warn", "fail"}

    analysis = build_static_pose_analysis("0", np.zeros(6), _sim_sample(), runtime_profile=runtime, reference=None)
    assert [layer.layer for layer in analysis.layers] == [LAYER_L2A]


def test_strict_static_summary_and_aliases():
    warn_layer = SimpleNamespace(layer=LAYER_L3B, severity="warn")
    _, strict_fail = summarize_static_layers(
        [StaticPoseAnalysis(pose="0", layers=[warn_layer])],
        strict_layers=frozenset({LAYER_L3B}),
    )
    assert strict_fail is True
    assert "L2a" in parse_strict_static_layers("l2")
    assert len(parse_strict_static_layers("all")) == 4


def test_pd_hold_gate_tracking_saturation_bypass():
    runtime = get_robot_runtime_profile("xarm5")
    target_q = np.deg2rad([90.0, -90.0, -60.0, 160.0, -90.0])
    q_actual = np.deg2rad([90.0, -90.216, -59.898, 155.574, -90.005])
    j4_effort = float(runtime.arm.effort_limits[3])
    sample = SimDynamicsSample(
        q_actual=q_actual,
        qvel=np.zeros(5),
        pd_hold_tau=np.array([0.0006, 11.318, -3.549, j4_effort, 0.0824]),
        actual_dof_force=np.zeros(5),
        mass_matrix=np.eye(5),
        settled=False,
        saturated=True,
        pos_err=float(np.abs(q_actual - target_q).max()),
        vel_mag=0.0,
    )
    reference = create_autospec(MujocoRneaReference, instance=True)
    reference.gravity.return_value = np.array([0.0, 11.317, -3.548, -0.897, 0.0], dtype=np.float64)

    gate = evaluate_pd_hold_gate(sample, target_q, runtime_profile=runtime, reference=reference)
    assert gate.block_hardware is False
    assert gate.reason == "pd_tracking_saturation"
    assert gate.tracking_limited_joints == (3,)

    compare_sample = sim_sample_for_torque_compare(sample, gate)
    assert compare_sample.settled is True
    assert compare_sample.saturated is False
    assert compare_sample.pd_hold_tau[3] == pytest.approx(-0.897, abs=0.05)


# ---------------------------------------------------------------------------
# Reporting, cross-repo compatibility, and torque plots
# ---------------------------------------------------------------------------


def test_report_jsonl_and_csv_roundtrip(tmp_path: Path):
    runtime = get_robot_runtime_profile("xarm6")
    pose = SafePose("0", np.zeros(6), 108.0)
    sample = build_dynamics_sample(pose, _sim_sample(), runtime_profile=runtime, tau_real=np.ones(6), n_real_samples=3)
    run_config = DynamicsRunConfig(robot_key="xarm6_1305", model_path="models/robots/xarm6/xarm6.xml", mode="unit")

    jsonl = tmp_path / "report.jsonl"
    csv_file = tmp_path / "report.csv"
    write_jsonl_report([sample], jsonl, run_config=run_config, runtime_profile=runtime)
    write_csv_report([sample], csv_file, runtime_profile=runtime)

    assert read_report_records(jsonl)[0]["pose"] == "0"
    csv_recs = read_report_records(csv_file)
    assert csv_recs[0]["pose"] == "0"
    assert csv_recs[0]["schema_version"] == REPORT_SCHEMA_VERSION
    csv_text = csv_file.read_text(encoding="utf-8")
    assert "mujoco_tau_J1_nm" in csv_text
    assert "sdk_tau_mean_J1_nm" in csv_text
    assert "l3a_mass_rel_fro" in csv_text


def test_default_dynamics_report_paths_and_explicit_precedence(tmp_path: Path):
    csv_path, jsonl_path, plot_path = dynamics_report_paths(
        identity="XI1305/ABC 123",
        report_root=tmp_path,
        stamp="20261116_170001",
    )
    assert sanitize_report_identity("XI1305/ABC 123") == "XI1305_ABC_123"
    assert (
        csv_path
        == tmp_path / "dyn_ver_XI1305_ABC_123" / "20261116_1700" / "dyn_ver_XI1305_ABC_123_20261116_170001.csv"
    )
    assert jsonl_path == csv_path.with_suffix(".jsonl")
    assert plot_path == csv_path.with_name("dyn_ver_XI1305_ABC_123_20261116_170001_torque.png")

    c2, j2, p2 = dynamics_report_paths(
        identity="XI1305",
        report=tmp_path / "manual.csv",
        jsonl_report=tmp_path / "manual-report.jsonl",
    )
    assert c2 == tmp_path / "manual.csv"
    assert j2 == tmp_path / "manual-report.jsonl"
    assert p2 == tmp_path / "manual_torque.png"


def test_read_report_records_cross_repo_genesis_and_legacy_csv(tmp_path: Path):
    genesis_csv = tmp_path / "genesis_v4.csv"
    genesis_csv.write_text(
        "schema_version,pose,status,torque_l2_err_nm,q_cmd_J1_rad,genesis_tau_J1_nm,sdk_tau_mean_J1_nm,abs_err_J1_nm\n"
        "4,0,PASS,1.0,0.0,3.5,2.0,1.5\n",
        encoding="utf-8",
    )
    rec = read_report_records(genesis_csv)[0]
    assert rec["schema_version"] == "4"
    assert rec["signed_err"] == [1.5]

    legacy_csv = tmp_path / "legacy_v2.csv"
    legacy_csv.write_text(
        "schema_version,pose,status,l2_err,q1,pd_hold_tau1,tau_real1,abs_err1\n"
        "2,home,PASS,1.0,0.0,3.0,1.0,2.0\n",
        encoding="utf-8",
    )
    rec2 = read_report_records(legacy_csv)[0]
    assert rec2["signed_err"] == [2.0]


def test_compare_report_records_and_failure_detail_print(capsys):
    old = [{"signed_err": [1, 2, 3, 4, 5, 6, 7]}]
    new = [{"signed_err": [1, 2, 3, 4, 5, 6, 9]}]
    stats = compare_report_records(old, new)
    assert len(stats) == 7
    assert stats[6]["bias_delta"] == 2

    runtime7 = get_robot_runtime_profile("xarm7")
    pose = SafePose("5", np.zeros(7), 500.0)
    sim = _sim_sample(
        7,
        pd_hold=np.array([0.0, 20.824854, 0.0, 0.0, 0.0, 0.0, 0.0]),
        dof_force=np.zeros(7),
    )
    sample = build_dynamics_sample(
        pose,
        sim,
        runtime_profile=runtime7,
        tau_real=np.array([0.0, 40.824854, 0.0, 0.0, 0.0, 0.0, 0.0]),
        tau_real_std=np.array([0.0, 0.298257, 0.0, 0.0, 0.0, 0.0, 0.0]),
        n_real_samples=31,
    )
    summary = torque_summary(sample, runtime_profile=runtime7)
    assert summary["worst_joint"] == "J2"
    rows = joint_torque_rows(sample, runtime_profile=runtime7)
    assert rows[1]["mujoco_tau_nm"] == pytest.approx(20.824854, abs=1e-6)
    print_compare_table([sample], runtime_profile=runtime7)
    out = capsys.readouterr().out
    assert "mujoco_tau_nm" in out
    match = re.search(r"^\s*J2\s+([-+]?\d+(?:\.\d+)?)", out, re.MULTILINE)
    assert match is not None and float(match.group(1)) == pytest.approx(20.824854, abs=1e-5)


def test_torque_plot_layouts_generation_and_optional_matplotlib_skip(tmp_path: Path, monkeypatch):
    assert torque_plot_layout(5) == (2, 3)
    assert torque_plot_layout(6) == (2, 3)
    assert torque_plot_layout(7) == (3, 3)

    runtime5 = get_robot_runtime_profile("xarm5")
    pose5 = SafePose("0", np.zeros(5), 112.0)
    sample5 = build_dynamics_sample(
        pose5, _sim_sample(5), runtime_profile=runtime5, tau_real=np.ones(5), n_real_samples=3
    )

    runtime6 = get_robot_runtime_profile("xarm6")
    pose6 = SafePose("0", np.zeros(6), 100.0)
    sim6 = _sim_sample()
    sample6 = build_dynamics_sample(pose6, sim6, runtime_profile=runtime6, tau_real=np.ones(6), n_real_samples=3)

    dry_sample = build_dynamics_sample(pose6, sim6, runtime_profile=runtime6, skip_reason="dry-run")
    assert not write_torque_plot([dry_sample], tmp_path / "dry.png", runtime_profile=runtime6)

    orig_import = builtins.__import__

    def _block_matplotlib(name, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("blocked for test")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_matplotlib)
    assert not write_torque_plot([sample6], tmp_path / "no_mpl.png", runtime_profile=runtime6)
    monkeypatch.undo()

    pytest.importorskip("matplotlib")
    out5 = tmp_path / "xarm5_torque.png"
    assert write_torque_plot([sample5], out5, runtime_profile=runtime5)
    assert out5.exists() and out5.stat().st_size > 0

    out6 = tmp_path / "xarm6_torque.png"
    assert write_torque_plot([sample6], out6, runtime_profile=runtime6)
    assert out6.exists() and out6.stat().st_size > 0


# ---------------------------------------------------------------------------
# Mocked hardware safety gates and RealRobotSession
# ---------------------------------------------------------------------------


def test_check_controller_tcp_offset_z_blocks_nonzero_offset_below_table(monkeypatch):
    monkeypatch.setattr("ufactory_mujoco.calibration.time.sleep", lambda *_a: None)
    session = object.__new__(RealRobotSession)
    arm = make_mock_arm_api()
    arm.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]

    def fk(angles, input_is_radian=True, return_is_radian=True):
        del input_is_radian, return_is_radian
        if np.allclose(angles, np.zeros(6)):
            return 0, [207.0, 0.0, -60.0, 3.14, 0.0, 0.0]
        return 0, [300.0, 0.0, 200.0, 3.14, 0.0, 0.0]

    arm.get_forward_kinematics.side_effect = fk
    session.arm = arm

    poses = [
        SafePose("0", np.array([0.5, -0.5, 0.0, 0.0, 0.0, 0.0]), 200.0),
        SafePose("9", np.zeros(6), 112.0),
    ]
    reasons = dyn_cli._check_controller_tcp_offset_z(session, poses, np.zeros(6))
    assert reasons == ["home: EE z -60.00 mm <= 0.00 mm"]

    # Legacy SDK (< 1.18.15) error 1..17 freezing tcp_offset fails closed
    arm.tcp_offset = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    arm.error_code = 14
    monkeypatch.setattr("ufactory_mujoco.calibration._installed_xarm_sdk_version", lambda: "1.18.4")
    err_reasons = dyn_cli._check_controller_tcp_offset_z(session, poses, np.zeros(6))
    assert len(err_reasons) == 1 and "error code 14" in err_reasons[0]

    arm.error_code = 0
    assert dyn_cli._check_controller_tcp_offset_z(session, poses, np.zeros(6)) == []


def test_cli_hardware_check_aborts_before_motion_when_tcp_offset_fails_z_precheck(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
    fake_session.arm.get_forward_kinematics.return_value = (0, [207.0, 0.0, -60.0, 3.14, 0.0, 0.0])
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *args, **kwargs: fake_session)

    rc = dyn_cli.cli_hardware_check(
        [
            "--robot",
            "xarm6",
            "--ip",
            "192.168.1.60",
            "--confirm-real",
            "--nominal-model",
            "--poses",
            "0,9",
            "--report",
            str(tmp_path / "abort.csv"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "Controller has non-zero tcp_offset and failed EE z > 0 precheck" in out
    fake_session.configure_for_dynamics.assert_not_called()
    fake_session.sample_at_hold.assert_not_called()
    fake_session.return_home.assert_not_called()
    fake_session.disconnect.assert_called_once()


def test_configure_for_dynamics_re_enables_after_gravity_and_load():
    arm = make_mock_arm_api()
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.return_value = 0
    arm.set_gravity_direction.return_value = 0
    arm.set_tcp_load.return_value = 0
    arm.set_report_tau_or_i.return_value = 0

    session = object.__new__(RealRobotSession)
    session.arm = arm
    session.dof = 6
    session.home_qpos = np.zeros(6)
    session._motion_mode = 0
    session._robot_key = "xarm6"
    session.read_only = True
    session._motion_approval = None
    session._sim_approval = None

    approval = authorize_dynamics_hardware_check(arm, robot="xarm6", confirm_real=True)
    session.unlock_motion(approval)
    session.configure_for_dynamics()
    arm.set_gravity_direction.assert_called_once_with([0.0, 0.0, -1.0])
    arm.set_tcp_load.assert_called_once_with(0, [0, 0, 0])
    arm.set_report_tau_or_i.assert_called_once_with(0)
    call_names = [call_item[0] for call_item in arm.mock_calls]
    idx_grav = call_names.index("set_gravity_direction")
    idx_load = call_names.index("set_tcp_load")
    assert idx_grav < idx_load
    assert "motion_enable" in call_names[idx_grav + 1 : idx_load]
    assert "motion_enable" in call_names[idx_load + 1 :]


def test_real_robot_session_enforces_read_only_and_sim_isolation(monkeypatch):
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)
    arm = make_mock_arm_api()
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.return_value = 0
    arm.set_gravity_direction.return_value = 0
    arm.set_tcp_load.return_value = 0
    arm.set_report_tau_or_i.return_value = 0
    arm.set_simulation_robot.return_value = 0
    arm.set_self_collision_detection.return_value = 0
    arm.get_joint_states.return_value = (0, [np.zeros(7).tolist(), np.zeros(7).tolist(), np.zeros(7).tolist()])
    arm.set_servo_angle.return_value = 0

    session = object.__new__(RealRobotSession)
    session.arm = arm
    session.dof = 6
    session.home_qpos = np.zeros(6)
    session._motion_mode = 0
    session._robot_key = "xarm6"
    session.read_only = True
    session._motion_approval = None
    session._sim_approval = None
    session._config_snapshot = None
    session._modified_dynamics = False
    session._modified_tcp_offset = False

    # Read-only by default: refuses configuration and motion
    with pytest.raises(SafetyGateError, match="read-only"):
        session.configure_for_dynamics()
    with pytest.raises(SafetyGateError, match="read-only"):
        session.configure_for_simulation_collision_check()
    with pytest.raises(SafetyGateError, match="read-only"):
        session.move_to(np.zeros(6), speed_rad_s=0.1)

    # Task-scoped MotionApproval cannot unlock RealRobotSession
    calib_path = synthetic_calibration_path("xarm6", serial_number=arm.get_robot_sn()[1])
    task_approval = authorize_real_motion(
        arm, robot="xarm6", calibration=calib_path, preflight_ok=True, confirm_real=True, cycles=1
    )
    with pytest.raises(SafetyGateError, match="scope"):
        session.unlock_motion(task_approval)

    # ControllerSimApproval allows simulation setup & virtual motion only when is_simulation_robot=True
    sim_approval, _ = authorize_controller_sim(
        arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    session.unlock_controller_sim(sim_approval)
    assert session.simulation_unlocked and not session.motion_unlocked
    with pytest.raises(SafetyGateError, match="read-only"):
        session.configure_for_dynamics()
    arm.is_simulation_robot = False
    with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
        session.move_to(np.full(6, 0.1), speed_rad_s=0.1)
    arm.set_servo_angle.assert_not_called()

    arm.set_state.side_effect = lambda st=0: setattr(arm, "state", 2 if st == 0 else st) or 0
    arm.get_state.side_effect = lambda: (0, arm.state)
    arm.set_simulation_robot.side_effect = (
        lambda on_off=False: setattr(arm, "is_simulation_robot", bool(on_off)) or 0
    )
    arm.set_self_collision_detection.side_effect = (
        lambda val: setattr(arm, "self_collision_params", [bool(val), 0, [0] * 6]) or 0
    )
    session.configure_for_simulation_collision_check()
    assert arm.is_simulation_robot is True
    assert session.move_to(np.full(6, 0.1), speed_rad_s=0.1) == 0
    assert arm.set_servo_angle.call_count == 1


def test_ensure_ready_refuses_faulted_controller_and_checks_post_enable_state(monkeypatch):
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    arm = make_mock_arm_api()
    session = _init_manual_session(arm)
    session.unlock_motion(authorize_dynamics_hardware_check(arm, robot="xarm6", confirm_real=True))
    arm.get_err_warn_code.return_value = (0, [22, 0])
    arm.get_state.return_value = (0, 4)

    with pytest.raises(SafetyGateError, match="controller is not healthy"):
        session.ensure_ready()
    arm.clean_error.assert_not_called()

    # Initial stop states (4/5) succeed when error_code == 0 and set_state(0) transitions to 2
    for init_state in (4, 5):
        arm_ok = make_mock_arm_api()
        arm_ok.state = init_state
        arm_ok.motion_enable.return_value = 0
        arm_ok.set_mode.return_value = 0
        arm_ok.set_state.return_value = 0
        arm_ok.get_state.side_effect = [(0, 2)]
        s_ok = _init_manual_session(arm_ok)
        s_ok.unlock_motion(authorize_dynamics_hardware_check(arm_ok, robot="xarm6", confirm_real=True))
        s_ok.ensure_ready()
        arm_ok.set_state.assert_called_once_with(0)

    # Post-enable get_state() returning STOP(4) or DECEL_STOP(5) stops and fails closed
    for bad_post in (4, 5):
        arm2 = make_mock_arm_api()
        arm2.motion_enable.return_value = 0
        arm2.set_mode.return_value = 0
        arm2.set_state.return_value = 0
        arm2.get_state.side_effect = [(0, bad_post)]
        session2 = _init_manual_session(arm2)
        session2.unlock_motion(authorize_dynamics_hardware_check(arm2, robot="xarm6", confirm_real=True))
        with pytest.raises(SafetyGateError, match="did not enter ready state"):
            session2.ensure_ready()
        assert arm2.set_state.call_args_list[-1].args == (4,)


def test_real_robot_collect_hold_samples_uses_statistics():
    session = object.__new__(RealRobotSession)
    arm = make_mock_arm_api()
    arm.get_joint_states.return_value = (0, [np.zeros(7).tolist(), np.zeros(7).tolist(), np.ones(7).tolist()])
    arm.get_joints_torque.return_value = (0, np.ones(7).tolist())
    session.arm = arm
    session.dof = 6
    session.home_qpos = np.zeros(6)

    sample = session.collect_hold_samples(duration_s=0.0)
    assert sample.n_samples == 1
    np.testing.assert_allclose(sample.tau, np.ones(6))
    np.testing.assert_allclose(sample.tau_direct, np.ones(6))


def test_run_sim_collision_chain_records_order_and_failure():
    arm = make_mock_arm_api()
    arm.error_code = 0
    session = object.__new__(RealRobotSession)
    session.arm = arm
    session.dof = 6

    def move_to(q, *, speed_rad_s, wait, move_strategy):
        del speed_rad_s, wait, move_strategy
        if float(np.asarray(q)[0]) == 0.2:
            raise RobotMotionError(
                "collision",
                code=22,
                waypoint_index=1,
                waypoint_count=1,
                target_q=q,
                waypoint_q=q,
            )
        return 0

    session.move_to = move_to
    poses = [
        ("0", np.zeros(6)),
        ("bad", np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])),
        ("next", np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0])),
    ]
    results = dyn_cli.run_sim_collision_chain(
        session,
        poses,
        speed_rad_s=DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S,
        move_strategy="direct",
    )
    assert [r.passed for r in results] == [True, False, True]
    assert results[1].error_code == 22


def test_validate_dynamics_move_speed_and_runtime_defaults():
    assert MAX_DYNAMICS_MOVE_SPEED_DEG_S == 40.0
    assert math.isclose(MAX_DYNAMICS_MOVE_SPEED_RAD_S, math.radians(40.0), rel_tol=0.0, abs_tol=1e-12)
    assert validate_dynamics_move_speed(0.1) == pytest.approx(0.1)
    assert validate_dynamics_move_speed(math.radians(40.0)) <= MAX_DYNAMICS_MOVE_SPEED_RAD_S
    for robot_key in ALL_ROBOTS:
        speed = get_robot_runtime_profile(robot_key).dynamics.default_move_speed_rad_s
        assert 0.0 < speed <= MAX_DYNAMICS_MOVE_SPEED_RAD_S
    for bad_speed in (0.0, -0.1, float("nan"), float("inf"), 0.70, math.radians(40.01)):
        with pytest.raises(ValueError):
            validate_dynamics_move_speed(bad_speed)


def test_cli_and_session_enforce_40deg_speed_ceiling():
    with pytest.raises(SystemExit) as exc_hw:
        dyn_cli.cli_hardware_check(["--robot", "xarm7", "--dry-run", "--speed", "0.70"])
    assert exc_hw.value.code == 2

    with pytest.raises(SystemExit) as exc_simcol:
        dyn_cli.cli_sim_collision_check(["--robot", "xarm7", "--ip", "192.0.2.1", "--speed", "0.70"])
    assert exc_simcol.value.code == 2

    arm = make_mock_arm_api()
    session = object.__new__(RealRobotSession)
    session.arm = arm
    session.dof = 6
    session.home_qpos = np.zeros(6)
    session._motion_mode = 0
    with pytest.raises(ValueError, match="40.0 deg/s"):
        session.move_to(np.zeros(6), speed_rad_s=0.70)
    arm.set_servo_angle.assert_not_called()


def test_xarm_robot_caps_joint_speed_when_configured():
    from ufactory_mujoco.safety import authorize_real_motion
    from ufactory_mujoco.xarm_robot import XArmRobot

    calib_path = synthetic_calibration_path("xarm6", serial_number=SYNTHETIC_XARM6_SN)
    arm = make_mock_arm_api()
    arm.connected = True
    arm.error_code = 0
    arm.warn_code = 0
    arm.state = 2
    arm.axis = 6
    arm.get_err_warn_code.return_value = (0, [0, 0])
    arm.get_state.return_value = (0, 2)
    arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm.get_servo_angle.return_value = (0, [0.0] * 7)
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.return_value = 0
    arm.set_servo_angle.return_value = 0

    approval = authorize_real_motion(
        arm, robot="xarm6", calibration=calib_path, preflight_ok=True, confirm_real=True, cycles=1
    )
    with XArmRobot(
        robot="xarm6",
        calibration=calib_path,
        read_only=False,
        approval=approval,
        arm_api=arm,
        max_joint_speed_rad_s=MAX_DYNAMICS_MOVE_SPEED_RAD_S,
    ) as robot:
        robot.move_joints(np.array([0.8, 0.0, 0.0, 0.0, 0.0, 0.0]), duration=0.5, wait=True)

    assert arm.set_servo_angle.call_count == 1
    cmd_speed = arm.set_servo_angle.call_args.kwargs["speed"]
    assert cmd_speed <= MAX_DYNAMICS_MOVE_SPEED_RAD_S


# ---------------------------------------------------------------------------
# Five-arm simulation regression and optional Pinocchio URDF cross-check
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("robot_key", ALL_ROBOTS)
def test_dynamics_sim_regression_all_robots(tmp_path: Path, robot_key: str):
    runtime = get_robot_runtime_profile(robot_key)
    n_dof = runtime.model.dof
    csv_path = tmp_path / f"sim_{robot_key}.csv"
    jsonl_path = tmp_path / f"sim_{robot_key}.jsonl"
    rc = cli_sim_check(
        [
            "--robot",
            robot_key,
            "--random-count",
            "0",
            "--require-reference",
            "--z-min-mm",
            "0",
            "--report",
            str(csv_path),
            "--jsonl-report",
            str(jsonl_path),
        ]
    )
    assert rc == 0

    records = _load_jsonl(jsonl_path)
    run_config = next(r[1] for r in records if isinstance(r, tuple) and r[0] == "run_config")
    samples = [r for r in records if not isinstance(r, tuple)]
    assert len(samples) == 20
    assert run_config["version"] == "4"
    assert run_config.get("joint_frictionloss") is not None

    bad_poses = [s for s in samples if s["status"] in {"NOT_SETTLED", "SATURATED"}]
    assert bad_poses == []

    for s in samples:
        tau = np.asarray(s["pd_hold_tau"], dtype=np.float64)
        ref_g = np.asarray(s["reference_gravity_tau"], dtype=np.float64)
        mass = np.asarray(s["mass_matrix"], dtype=np.float64)
        assert np.isfinite(tau).all()
        assert np.isfinite(ref_g).all()
        assert mass.shape == (n_dof, n_dof)
        assert np.allclose(mass, mass.T, atol=1e-6)
        assert (np.linalg.eigvalsh(mass) > 0.0).all()
        assert s["l2b_l2_err"] < 0.05
        assert s["l3a_mass_rel_fro"] < 1e-5


def _sync_urdf_link_inertials(urdf_path: Path, mj_model, dof: int, out_path: Path) -> Path:
    """Copy a URDF into ``out_path`` with ``link1..link{dof}`` inertials synced from ``mj_model``."""
    import xml.etree.ElementTree as ET
    import mujoco

    tree = ET.parse(str(urdf_path))
    links = {el.get("name"): el for el in tree.getroot().findall("link")}
    for i in range(1, dof + 1):
        lname = f"link{i}"
        bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, lname)
        tensor = body_inertia_tensor(mj_model, bid)
        inert = links[lname].find("inertial")
        assert inert is not None
        origin = inert.find("origin")
        assert origin is not None
        origin.set("xyz", " ".join(f"{float(v):.16g}" for v in mj_model.body_ipos[bid]))
        origin.set("rpy", "0 0 0")
        mass_el = inert.find("mass")
        assert mass_el is not None
        mass_el.set("value", f"{float(mj_model.body_mass[bid]):.16g}")
        iel = inert.find("inertia")
        assert iel is not None
        iel.set("ixx", f"{float(tensor[0, 0]):.16g}")
        iel.set("ixy", f"{float(tensor[0, 1]):.16g}")
        iel.set("ixz", f"{float(tensor[0, 2]):.16g}")
        iel.set("iyy", f"{float(tensor[1, 1]):.16g}")
        iel.set("iyz", f"{float(tensor[1, 2]):.16g}")
        iel.set("izz", f"{float(tensor[2, 2]):.16g}")
    tree.write(out_path, encoding="utf-8")
    return out_path


@pytest.mark.parametrize("robot_key", ALL_ROBOTS)
def test_mujoco_rnea_matches_pinocchio_urdf_reference(robot_key: str, tmp_path: Path):
    pytest.importorskip("pinocchio")
    urdf = default_urdf_for_robot(robot_key)
    if urdf is None:
        if genesis_urdf_root().is_dir():
            pytest.fail(f"ufactory_genesis checkout at {genesis_urdf_root()} has no {robot_key} URDF (layout changed?)")
        pytest.skip(f"Sibling URDF not found for {robot_key}")

    mj_ref = load_reference_backend(robot_key, backend="mujoco-rnea", required=True)
    assert mj_ref is not None
    # Sibling ufactory_genesis URDFs still ship legacy HT_BR2 inertials; sync xArm links in a temp copy.
    if robot_key in {"xarm5", "xarm6", "xarm7"}:
        dof = get_robot_runtime_profile(robot_key).model.dof
        urdf = _sync_urdf_link_inertials(urdf, mj_ref.dyn.model, dof, tmp_path / f"{robot_key}.urdf")
    pin_ref = load_reference_backend(robot_key, backend="pinocchio", urdf_path=urdf, required=True)
    assert pin_ref is not None

    for _pose_name, q in dynamics_default_configs(robot_key)[:6]:
        np.testing.assert_allclose(mj_ref.gravity(q), pin_ref.gravity(q), atol=1e-3)
        m_mj = mj_ref.mass_matrix(q)
        m_pin = pin_ref.mass_matrix(q)
        rel_fro = float(np.linalg.norm(m_mj - m_pin) / np.linalg.norm(m_pin))
        assert rel_fro < 1e-4


@pytest.mark.parametrize(
    ("robot_key", "expected_masses", "expected_coms", "expected_total_mass"),
    [
        (
            "xarm5",
            (2.527, 2.242, 2.24, 1.345, 0.173),
            (
                (-0.000164, 0.03594, -0.0065),
                (0.04084, -0.2403, 0.03254),
                (0.072, 0.2363, 0.00083),
                (0.06824, 0.03342, 0.00264),
                (0.0008, -0.00359, -0.01326),
            ),
            8.5270,
        ),
        (
            "xarm6",
            (2.531, 2.242, 2.019, 1.361, 1.345, 0.173),
            (
                (-0.00017, 0.03575, -0.00647),
                (0.04084, -0.2403, 0.0324),
                (0.0714, 0.1268, 0.0109),
                (0.000185, 0.01466, -0.02197),
                (0.0682, 0.03342, 0.00263),
                (0.00084, -0.00359, -0.01326),
            ),
            9.6710,
        ),
        (
            "xarm7",
            (2.507, 2.2812, 2.0, 2.1212, 1.36, 1.345, 0.17),
            (
                (0.0002, 0.03578, -0.006443),
                (-0.00022, -0.13322, 0.02018),
                (0.0464, -0.022, -0.00804),
                (0.0703, -0.12318, 0.0131),
                (0.000192, 0.014597, -0.02198),
                (0.06824, 0.033418, 0.00264),
                (0.0, -0.0036, -0.01325),
            ),
            11.7844,
        ),
    ],
)
def test_xarm_1305_uj_br_2403_link_inertials(
    robot_key: str,
    expected_masses: tuple[float, ...],
    expected_coms: tuple[tuple[float, float, float], ...],
    expected_total_mass: float,
):
    import mujoco

    runtime = get_robot_runtime_profile(robot_key)
    model = mujoco.MjModel.from_xml_path(str(runtime.model.model_path))
    dof = runtime.model.dof
    assert dof == len(expected_masses)
    masses = []
    for i, (exp_m, exp_com) in enumerate(zip(expected_masses, expected_coms), start=1):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"link{i}")
        assert bid >= 0
        m_val = float(model.body_mass[bid])
        masses.append(m_val)
        assert math.isclose(m_val, exp_m, rel_tol=0.0, abs_tol=1e-12)
        np.testing.assert_allclose(model.body_ipos[bid], exp_com, rtol=0.0, atol=1e-12)
    assert math.isclose(sum(masses), expected_total_mass, rel_tol=0.0, abs_tol=1e-9)
    issues = validate_mjcf_dynamics(model, dof=dof)
    assert [issue for issue in issues if issue.severity == "ERROR"] == []


_XARM_BASE_INERTIAL = (
    2.788411,
    (-0.002587, -0.000269, 0.103569),
    (0.008738440348, 0.008801398397, 0.003241739845, -1.7243198e-05, -0.000169824247, -4.797104e-06),
    (3236492.910e-9, 8739003.273e-9, 8806082.405e-9),
)
_UF850_BASE_INERTIAL = (
    5.869631,
    (-0.000762, -4.4e-05, 0.11761),
    (0.032711870245, 0.03295126767, 0.013458380527, 8.0733473e-05, -0.000343329636, -1.0328638e-05),
    (13452256.142e-9, 32692678.345e-9, 32976583.954e-9),
)


@pytest.mark.parametrize(
    ("robot_key", "base_inertial", "expected_bare_total_mass"),
    [
        ("xarm5", _XARM_BASE_INERTIAL, 11.315411),
        ("xarm6", _XARM_BASE_INERTIAL, 12.459411),
        ("xarm7", _XARM_BASE_INERTIAL, 14.572811),
        ("uf850", _UF850_BASE_INERTIAL, 19.844631),
    ],
)
def test_xarm_and_uf850_link_base_inertials(
    robot_key: str,
    base_inertial: tuple[float, tuple[float, float, float], tuple[float, ...], tuple[float, ...]],
    expected_bare_total_mass: float,
):
    """xArm5/6/7 (Xarm+_P01) and UF850 (Arm850_P01) share SolidWorks link_base inertials."""
    import mujoco

    expected_mass, expected_com, fi, expected_principal = base_inertial
    ixx, iyy, izz, ixy, ixz, iyz = fi
    expected_tensor = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=np.float64)

    runtime = get_robot_runtime_profile(robot_key)
    model = mujoco.MjModel.from_xml_path(str(runtime.model.model_path))
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link_base")
    assert bid >= 0
    assert math.isclose(float(model.body_mass[bid]), expected_mass, rel_tol=0.0, abs_tol=1e-12)
    np.testing.assert_allclose(model.body_ipos[bid], expected_com, rtol=0.0, atol=1e-12)

    tensor = body_inertia_tensor(model, bid)
    np.testing.assert_allclose(tensor, expected_tensor, rtol=0.0, atol=1e-12)
    eig = np.linalg.eigvalsh(tensor)
    assert eig.min() > 0.0 and eig[0] + eig[1] > eig[2]
    np.testing.assert_allclose(eig, expected_principal, rtol=0.0, atol=1e-11)

    total_mass = float(np.sum(model.body_mass))
    assert math.isclose(total_mass, expected_bare_total_mass, rel_tol=0.0, abs_tol=1e-9)
    issues = validate_mjcf_dynamics(model, dof=runtime.model.dof)
    assert [issue for issue in issues if issue.severity == "ERROR"] == []


def test_port502_calibration_decode_and_xarm5_degeneracy_skip(tmp_path: Path, monkeypatch, capsys):
    import struct
    import yaml

    from ufactory_mujoco.calibration import (
        CalibrationError,
        DegenerateCalibrationError,
        decode_kinematics_payload,
        export_kinematics_calibration,
        load_kinematics_calibration,
    )

    sn = "XF130500TEST01"

    # Valid port-502 payloads are preserved directly in meters/radians without heuristic /= 1000 scaling.
    valid_flat = [0.0] * 42
    valid_flat[0 * 6 + 2] = 0.267
    valid_flat[1 * 6 + 3] = -1.5708
    valid_flat[2 * 6 + 0] = 0.0535
    valid_flat[2 * 6 + 1] = -0.2845
    valid_flat[3 * 6 + 0] = 0.0775
    valid_flat[3 * 6 + 1] = 1.25  # > 1.0 m and <= 2.0 m must remain unscaled (in meters)
    valid_flat[4 * 6 + 0] = 0.076
    valid_flat[4 * 6 + 1] = 0.097
    valid_flat[4 * 6 + 3] = -1.5708
    valid_pkt = bytes([0, 1, 0, 2, 0, 173, 8, 16, 1, 5, 5]) + struct.pack("<42f", *valid_flat)
    robot_name, payload = decode_kinematics_payload(valid_pkt, serial_number=sn)
    assert robot_name == "xarm5"
    assert payload["joints"]["joint4"]["y"] == pytest.approx(1.25)

    yaml_path = tmp_path / "xarm5_kinematics_TEST01.yaml"
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    loaded = load_kinematics_calibration(yaml_path, robot="xarm5", serial_number=sn)
    assert loaded.serial_number == sn
    assert loaded.joints["joint4"]["y"] == pytest.approx(1.25)

    # Degenerate port-502 parallel-axis payload (~31.9 m) is rejected as DegenerateCalibrationError.
    bad_flat = [0.0] * 42
    bad_flat[6 + 1] = -31.9366
    bad_flat[12 + 2] = 31.9377
    bad_pkt = bytes([0, 1, 0, 2, 0, 173, 8, 16, 1, 5, 5]) + struct.pack("<42f", *bad_flat)
    with pytest.raises(DegenerateCalibrationError, match="--nominal-model") as exc_info:
        decode_kinematics_payload(bad_pkt, serial_number=sn)
    assert isinstance(exc_info.value, CalibrationError)

    # export_kinematics_calibration skips with exit code 2 and writes no YAML file.
    monkeypatch.setattr("ufactory_mujoco.calibration.fetch_robot_sn_from_ip", lambda _ip: sn)
    monkeypatch.setattr("ufactory_mujoco.calibration.fetch_kinematics_bytes", lambda _ip, timeout=10.0: bad_pkt)
    out_dir = tmp_path / "out_cal"
    capsys.readouterr()
    rc = export_kinematics_calibration("192.0.2.76", out_dir, source="register8")
    captured = capsys.readouterr()
    assert rc == 2
    assert "[Skipped]" in captured.err
    assert "--nominal-model" in captured.err
    assert not out_dir.exists() or list(out_dir.iterdir()) == []


def test_hold_current_only_is_strictly_read_only_and_rejects_conflicting_flags(monkeypatch):
    with pytest.raises(SystemExit) as exc_dry:
        dyn_cli.cli_hardware_check(["--robot", "xarm6", "--dry-run", "--hold-current-only"])
    assert exc_dry.value.code == 2

    with pytest.raises(SystemExit) as exc_clear:
        dyn_cli.cli_hardware_check(
            ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--clear-tcp-offset"]
        )
    assert exc_clear.value.code == 2

    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.82, [0.0, 0.0, 48.0]]
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.get_joints_torque.return_value = np.zeros(6)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *args, **kwargs: fake_session)

    rc = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--nominal-model", "--poses", "0"]
    )
    assert rc == 0
    fake_session.configure_for_dynamics.assert_not_called()
    fake_session.disconnect.assert_called_once()


def test_cli_hardware_check_blocks_nonzero_tcp_load_and_session_restores_config(monkeypatch, tmp_path):
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.calibration.time.sleep", lambda *_a: None)
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.82, [0.0, 0.0, 48.0]]
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *args, **kwargs: fake_session)

    rc = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
            "--nominal-model", "--poses", "0", "--report", str(tmp_path / "load_block.csv"),
        ]
    )
    assert rc == 1
    fake_session.configure_for_dynamics.assert_not_called()
    fake_session.sample_at_hold.assert_not_called()

    # Verify RealRobotSession.restore_controller_config restores captured load/offset/gravity/tau
    arm = make_mock_arm_api()
    arm.tcp_load = [0.82, [0.0, 0.0, 48.0]]
    arm.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
    arm.gravity_direction = [0.0, 0.0, -1.0]
    arm.self_collision_params = [False, 0, [0] * 6]
    arm.get_report_tau_or_i.return_value = (0, 1)
    arm.get_joints_torque.return_value = (0, [0.0] * 7)
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.return_value = 0
    arm.set_tcp_offset.return_value = 0
    arm.set_gravity_direction.return_value = 0
    arm.set_tcp_load.return_value = 0
    arm.set_report_tau_or_i.return_value = 0
    arm.set_simulation_robot.return_value = 0
    arm.set_self_collision_detection.return_value = 0

    session = object.__new__(RealRobotSession)
    session.arm = arm
    session.dof = 6
    session.home_qpos = np.zeros(6)
    session._motion_mode = 0
    session._robot_key = "xarm6"
    session.read_only = True
    session._motion_approval = None
    session._sim_approval = None
    session._config_snapshot = None
    session._modified_dynamics = False
    session._modified_tcp_offset = False
    session._sim_collision_sim_requested = False
    session._sim_collision_sc_requested = False

    hw_approval = authorize_dynamics_hardware_check(arm, robot="xarm6", confirm_real=True)
    session.unlock_motion(hw_approval)
    session.configure_for_dynamics(clear_tcp_offset=True)
    arm.set_tcp_load.reset_mock()
    arm.set_tcp_offset.reset_mock()
    arm.set_report_tau_or_i.reset_mock()

    # Idle/stop state=5 without active fault must NOT skip restore
    arm.state = 5
    errors = session.restore_controller_config()
    assert errors == []
    arm.set_tcp_load.assert_called_once_with(0.82, [0.0, 0.0, 48.0])
    arm.set_tcp_offset.assert_called_once_with([0.0, 0.0, 172.0, 0.0, 0.0, 0.0])
    arm.set_report_tau_or_i.assert_called_once_with(1)

    # Zero-config-write simulation collision setup never writes tool/dynamics settings
    from ufactory_mujoco.dynamics.session import read_controller_settings

    arm.set_tcp_load.reset_mock()
    arm.set_tcp_offset.reset_mock()
    arm.set_gravity_direction.reset_mock()
    arm.set_report_tau_or_i.reset_mock()
    arm.set_self_collision_detection.reset_mock()
    sim_approval, _ = authorize_controller_sim(
        arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    session.unlock_controller_sim(sim_approval)
    settings_before = read_controller_settings(arm)
    arm.set_state.side_effect = lambda st=0: setattr(arm, "state", 2 if st == 0 else st) or 0
    arm.get_state.side_effect = lambda: (0, arm.state)
    arm.set_simulation_robot.side_effect = (
        lambda on_off=False: setattr(arm, "is_simulation_robot", bool(on_off)) or 0
    )
    arm.set_self_collision_detection.side_effect = (
        lambda val: setattr(arm, "self_collision_params", [bool(val), 0, [0] * 6]) or 0
    )
    session.configure_for_simulation_collision_check()
    assert arm.is_simulation_robot is True
    arm.set_tcp_load.assert_not_called()
    arm.set_tcp_offset.assert_not_called()
    arm.set_gravity_direction.assert_not_called()
    arm.set_report_tau_or_i.assert_not_called()
    arm.self_collision_params = [True, 0, [0] * 6]
    cleanup_problems = session.finish_simulation_collision_check(settings_before, settle_timeout_s=0.0)
    assert cleanup_problems == []
    assert arm.is_simulation_robot is False
    assert ("set_self_collision_detection", (False,), {}) in [
        (c[0], c[1], c[2]) for c in arm.mock_calls
    ]


def test_cli_hardware_check_authorizes_before_controller_writes(monkeypatch, tmp_path):
    calib_path = write_synthetic_calibration_yaml(tmp_path, "xarm6", serial_number=SYNTHETIC_XARM6_SN)
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda ip: SYNTHETIC_XARM6_SN)

    # Prepare both autospec sessions before monkeypatching RealRobotSession
    bad_session = make_mock_real_session()
    bad_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    bad_session.arm.tcp_offset = [0.0] * 6
    bad_session.arm.get_robot_sn.return_value = (0, "XI130505OTHER1")
    bad_session.restore_controller_config.return_value = []

    fault_session = make_mock_real_session()
    fault_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    fault_session.arm.tcp_offset = [0.0] * 6
    fault_session.arm.get_err_warn_code.return_value = (0, [19, 0])
    fault_session.restore_controller_config.return_value = []

    # Mismatched hardware SN fails before unlock_motion or configure_for_dynamics is ever called
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **k: bad_session)
    with pytest.raises(SafetyGateError, match="serial_number"):
        dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
                "--kinematics-yaml", str(calib_path), "--poses", "0",
                "--report", str(tmp_path / "sn_bad.csv"),
            ]
        )
    bad_session.unlock_motion.assert_not_called()
    bad_session.configure_for_dynamics.assert_not_called()
    bad_session.disconnect.assert_called_once()

    # Controller fault refuses before unlock_motion or configure_for_dynamics
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **k: fault_session)
    with pytest.raises(SafetyGateError, match="error_code=19"):
        dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
                "--nominal-model", "--poses", "0",
                "--report", str(tmp_path / "err_bad.csv"),
            ]
        )
    fault_session.unlock_motion.assert_not_called()
    fault_session.configure_for_dynamics.assert_not_called()
    fault_session.disconnect.assert_called_once()


def test_cli_hardware_check_ctrl_c_stops_without_return_home_and_writes_partial(monkeypatch, tmp_path):
    from ufactory_mujoco.dynamics.session import RealRobotSample

    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    fake_session.arm.tcp_offset = [0.0] * 6
    fake_session.arm.get_robot_sn.return_value = (0, "XI130505L56A01")
    fake_session.arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.restore_controller_config.return_value = []

    call_order: list[str] = []
    fake_session.unlock_motion.side_effect = lambda _app: call_order.append("unlock")
    fake_session.configure_for_dynamics.side_effect = lambda **_kw: call_order.append("configure")

    calls = {"n": 0}

    def sample_at_hold(*args, **kwargs):
        del args, kwargs
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return RealRobotSample(q=np.zeros(6), qvel=np.zeros(6), tau=np.zeros(6), settled=True, n_samples=5)

    fake_session.sample_at_hold.side_effect = sample_at_hold
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *args, **kwargs: fake_session)

    csv_path = tmp_path / "partial.csv"
    jsonl_path = tmp_path / "partial.jsonl"
    rc = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--nominal-model",
            "--poses", "0,1", "--report", str(csv_path), "--jsonl-report", str(jsonl_path),
        ]
    )
    assert rc == 130
    assert call_order == ["unlock", "configure"]
    fake_session.stop.assert_called()
    fake_session.return_home.assert_not_called()
    assert csv_path.is_file() and jsonl_path.is_file()


def test_sim_collision_check_decouples_confirm_real_checks_stillness_and_faults(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc_gate:
        dyn_cli.cli_sim_collision_check(["--robot", "xarm6", "--ip", "192.0.2.1"])
    assert exc_gate.value.code == 2

    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_legacy:
        dyn_cli.cli_sim_collision_check(["--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real"])
    assert exc_legacy.value.code == 2
    assert "--confirm-controller-sim" in capsys.readouterr().err

    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_clear:
        dyn_cli.cli_sim_collision_check(
            ["--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim", "--clear-tcp-offset"]
        )
    assert exc_clear.value.code == 2
    assert "never modifies tool or dynamics config" in capsys.readouterr().err

    # Prepare mock sessions before monkeypatching RealRobotSession
    moving_session = make_mock_real_session()
    moving_session.arm.get_state.return_value = (0, 1)
    moving_session.restore_controller_config.return_value = []

    ok_session = make_mock_real_session()
    ok_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    ok_session.finish_simulation_collision_check.return_value = []
    order: list[str] = []
    ok_session.unlock_controller_sim.side_effect = lambda _app: order.append("unlock_sim")
    ok_session.configure_for_simulation_collision_check.side_effect = lambda **_kw: order.append("configure_sim")

    drift_session = make_mock_real_session()
    drift_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    drift_session.finish_simulation_collision_check.return_value = [
        "tcp_offset: [0,0,0,0,0,0] -> [0,0,1,0,0,0]"
    ]

    # Moving arm refused before configuring controller simulation mode
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **k: moving_session)
    with pytest.raises(SafetyGateError, match="in motion"):
        dyn_cli.cli_sim_collision_check(
            ["--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim", "--poses", "0"]
        )
    moving_session.configure_for_simulation_collision_check.assert_not_called()
    moving_session.disconnect.assert_called_once()

    # Happy path runs unlock_controller_sim -> zero-write configure -> finish_simulation_collision_check
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **k: ok_session)
    monkeypatch.setattr("ufactory_mujoco.safety.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)
    rc_ok = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "sim_col.csv"),
        ]
    )
    assert rc_ok == 0
    assert order == ["unlock_sim", "configure_sim"]
    ok_session.finish_simulation_collision_check.assert_called_once()
    ok_session.disconnect.assert_called_once()

    # Exit readback drift fails closed with exit code 1
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **k: drift_session)
    rc_drift = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "sim_col_drift.csv"),
        ]
    )
    assert rc_drift == 1

    arm = make_mock_arm_api()
    arm.error_code = 0
    session = object.__new__(RealRobotSession)
    session.arm = arm
    session.dof = 6

    def move_to(q, *, speed_rad_s, wait, move_strategy):
        del speed_rad_s, wait, move_strategy
        val = float(np.asarray(q)[0])
        if val == 0.2:
            arm.error_code = 22
            arm.get_err_warn_code.return_value = (0, [22, 0])
            raise RobotMotionError(
                "collision", code=22, waypoint_index=1, waypoint_count=1, target_q=q, waypoint_q=q
            )
        if arm.error_code != 0:
            raise RuntimeError("controller is not healthy (error_code=22)")
        return 0

    session.move_to = move_to
    poses = [
        ("0", np.zeros(6)),
        ("bad", np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])),
        ("after_fault", np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0])),
    ]
    results = dyn_cli.run_sim_collision_chain(
        session, poses, speed_rad_s=DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S, move_strategy="direct"
    )
    assert [r.passed for r in results] == [True, False, False]
    assert results[2].error_code == 22


def test_compare_report_records_rejects_mismatched_joint_counts(tmp_path: Path):
    from ufactory_mujoco.dynamics.report import compare_report_records

    rec6 = [{"signed_err": [0.1] * 6}]
    rec7 = [{"signed_err": [0.1] * 7}]
    with pytest.raises(ValueError, match="mismatched joint counts"):
        compare_report_records(rec6, rec7)

    import json

    f6 = tmp_path / "r6.jsonl"
    f7 = tmp_path / "r7.jsonl"
    f6.write_text(json.dumps({"type": "sample", "data": {"signed_err": [0.1] * 6}}) + "\n", encoding="utf-8")
    f7.write_text(json.dumps({"type": "sample", "data": {"signed_err": [0.1] * 7}}) + "\n", encoding="utf-8")
    assert dyn_cli.cli_report_compare([str(f6), str(f7)]) == 2


def test_cli_hardware_check_blocks_enabled_ft_sensor_and_hold_only_reads_ft(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    fake_session.arm.tcp_offset = [0.0] * 6
    fake_session.arm.ft_sensor_is_enable = True
    fake_session.arm.get_err_warn_code.return_value = (0, (0, 0))
    fake_session.arm.get_ft_sensor_config.return_value = (
        0,
        [0, 1, 1, 1, 200, 0.17, 0.0, [0.0, 0.0, 0.0042], [0.0] * 6],
    )
    fake_session.arm.get_ft_sensor_data.side_effect = (
        lambda is_raw=False: (
            0,
            [1.0, 2.0, 3.0, 0.1, 0.2, 0.3] if is_raw else [0.01, -0.02, 0.03, 0.0, 0.0, 0.0],
        )
    )
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.get_joints_torque.return_value = np.zeros(6)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *args, **kwargs: fake_session)

    # Hold-current-only succeeds strictly read-only and prints F/T telemetry
    rc_hold = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--nominal-model", "--poses", "0"]
    )
    assert rc_hold == 0
    out_hold = capsys.readouterr().out
    assert "enabled F/T sensor" in out_hold
    assert "ft_raw (F/T)" in out_hold and "ft_ext (F/T)" in out_hold
    fake_session.configure_for_dynamics.assert_not_called()

    # Non-hold bare-arm check refuses motion with --gripper ft_sensor hint
    rc_block = dyn_cli.cli_hardware_check(
        [
            "--robot",
            "xarm6",
            "--ip",
            "192.0.2.1",
            "--confirm-real",
            "--nominal-model",
            "--poses",
            "0",
            "--report",
            str(tmp_path / "ft_block.csv"),
        ]
    )
    assert rc_block == 1
    out_block = capsys.readouterr().out
    assert "--gripper ft_sensor" in out_block
    fake_session.sample_at_hold.assert_not_called()
    fake_session.arm.get_ft_sensor_error.assert_not_called()


def test_real_robot_session_premotion_drift_and_return_home_propagation(monkeypatch):
    from ufactory_mujoco.dynamics.session import PreMotionCheckError

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)
    arm = make_mock_arm_api()
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.return_value = 0
    arm.set_servo_angle.return_value = 0

    session = object.__new__(RealRobotSession)
    session.arm = arm
    session.dof = 6
    session.home_qpos = np.zeros(6)
    session._motion_mode = 0
    session._robot_key = "xarm6"
    session.read_only = True
    session._motion_approval = None
    session._sim_approval = None

    approval = authorize_dynamics_hardware_check(arm, robot="xarm6", confirm_real=True)
    session.unlock_motion(approval)

    # Dual-read sees > 1 deg drift -> raises PreMotionCheckError BEFORE motion_enable / set_servo_angle
    drifted = np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
    arm.get_joint_states.return_value = (0, [drifted.tolist(), [0.0] * 6, [0.0] * 6])
    with pytest.raises(PreMotionCheckError, match="drifted before motion start"):
        session.move_to(np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0]), expected_start_q=np.zeros(6))
    arm.set_servo_angle.assert_not_called()
    arm.motion_enable.assert_not_called()

    # return_home propagates motion errors rather than swallowing with [WARN]
    arm.get_joint_states.return_value = (0, [[0.2, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0] * 6, [0.0] * 6])
    arm.set_servo_angle.return_value = 11
    with pytest.raises(RobotMotionError, match="code=11"):
        session.return_home(expected_start_q=np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0]))


def test_cli_hardware_check_fails_when_return_home_fails(monkeypatch, tmp_path, capsys):
    from ufactory_mujoco.dynamics.session import RealRobotSample

    monkeypatch.setattr("ufactory_mujoco.calibration.time.sleep", lambda *_a: None)
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    fake_session.arm.tcp_offset = [0.0] * 6
    fake_session.arm.get_robot_sn.return_value = (0, "XI130505L56A01")
    fake_session.arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.restore_controller_config.return_value = []
    fake_session.sample_at_hold.return_value = RealRobotSample(
        q=np.zeros(6), qvel=np.zeros(6), tau=np.zeros(6), settled=True, n_samples=5
    )
    fake_session.return_home.side_effect = RuntimeError("home return refused")
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **k: fake_session)

    capsys.readouterr()
    rc = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--nominal-model",
            "--poses", "0", "--report", str(tmp_path / "rh_fail.csv"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "RETURN_HOME: FAIL" in out


def _wire_fake_sdk_session(monkeypatch, arm):
    """Patch ``XArmAPI`` and sleeps so real ``RealRobotSession`` runs against a mocked SDK."""
    import sys
    import types

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.calibration.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)
    wrapper_mod = types.ModuleType("xarm.wrapper")
    wrapper_mod.XArmAPI = lambda ip, is_radian=True: arm  # type: ignore[attr-defined]
    xarm_mod = types.ModuleType("xarm")
    xarm_mod.wrapper = wrapper_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "xarm", xarm_mod)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", wrapper_mod)
    return arm


def test_ctrl_c_preserves_stop_and_reports_unrestored_config(monkeypatch, tmp_path, capsys):
    arm = make_mock_arm_api()
    arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    arm.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
    arm.gravity_direction = [0.0, 0.0, -1.0]
    arm.self_collision_params = [False, 0, [0] * 6]
    arm.get_report_tau_or_i.return_value = (0, 1)
    arm.get_joints_torque.return_value = (0, [0.0] * 7)
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_tcp_offset.return_value = 0
    arm.set_gravity_direction.return_value = 0
    arm.set_tcp_load.return_value = 0
    arm.set_report_tau_or_i.return_value = 0
    arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    arm.get_joint_states.return_value = (0, [[0.0] * 7, [0.0] * 7, [0.0] * 7])

    def set_state_fn(state=0):
        arm.state = 2 if int(state) == 0 else int(state)
        return 0

    arm.set_state.side_effect = set_state_fn
    arm.get_state.side_effect = lambda: (0, arm.state)

    def interrupt_on_move(*_a, **_kw):
        raise KeyboardInterrupt

    arm.set_servo_angle.side_effect = interrupt_on_move
    _wire_fake_sdk_session(monkeypatch, arm)
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")

    capsys.readouterr()
    rc = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
            "--nominal-model", "--clear-tcp-offset", "--poses", "0",
            "--report", str(tmp_path / "ctrl_c_real_session.csv"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 130
    assert arm.state == 4
    set_state_calls = [c.args[0] for c in arm.set_state.call_args_list]
    stop_idx = len(set_state_calls) - 1 - set_state_calls[::-1].index(4)
    assert set_state_calls[stop_idx:] == [4]
    # No re-enable or config restore or return_home after STOP
    post_stop_names = [c[0] for c in arm.mock_calls[
        max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,)) + 1 :
    ]]
    assert not any(
        n in post_stop_names
        for n in ("set_state", "motion_enable", "set_mode", "set_servo_angle",
                  "set_tcp_offset", "set_gravity_direction", "set_tcp_load", "set_report_tau_or_i")
    )
    assert "tcp_offset" in out
    assert "gravity_direction" in out
    assert "tcp_load" in out
    assert "report_tau_or_i" in out


def test_session_sim_only_aborts_if_sim_exits_during_ready_or_waypoints(monkeypatch):
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    for bad_flag in (False, None, "false"):
        arm = make_mock_arm_api()
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0
        arm.set_servo_angle.return_value = 0
        arm.get_joint_states.return_value = (0, [[0.0] * 7, [0.0] * 7, [0.0] * 7])
        arm.is_simulation_robot = False

        def set_state_flip(state=0, _arm=arm, _bf=bad_flag):
            if int(state) == 0 and _arm.is_simulation_robot is True:
                _arm.is_simulation_robot = _bf
            _arm.state = 2 if int(state) == 0 else int(state)
            return 0

        arm.set_state.side_effect = set_state_flip
        session = object.__new__(RealRobotSession)
        session.arm = arm
        session.dof = 6
        session.home_qpos = np.zeros(6)
        session._motion_mode = 0
        session._robot_key = "xarm6"
        session.read_only = True
        session._motion_approval = None
        session._sim_approval = None
        sim_approval, _ = authorize_controller_sim(
            arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
        )
        session.unlock_controller_sim(sim_approval)
        arm.is_simulation_robot = True
        with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
            session.move_to(np.full(6, 0.1), speed_rad_s=0.1)
        arm.set_servo_angle.assert_not_called()

    # Exits simulation between axis-sequential waypoints -> waypoint 2 is not sent
    arm2 = make_mock_arm_api()
    arm2.motion_enable.return_value = 0
    arm2.set_mode.return_value = 0
    arm2.set_state.return_value = 0
    current_q = [0.0] * 6

    def servo_move(angle=None, **_kw):
        current_q[:] = list(angle)
        arm2.is_simulation_robot = False
        return 0

    arm2.set_servo_angle.side_effect = servo_move
    arm2.get_joint_states.side_effect = lambda **_kw: (0, [list(current_q), [0.0] * 6, [0.0] * 6])
    session2 = object.__new__(RealRobotSession)
    session2.arm = arm2
    session2.dof = 6
    session2.home_qpos = np.zeros(6)
    session2._motion_mode = 0
    session2._robot_key = "xarm6"
    session2.read_only = True
    session2._motion_approval = None
    session2._sim_approval = None
    sim_approval2, _ = authorize_controller_sim(
        arm2, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    session2.unlock_controller_sim(sim_approval2)
    arm2.is_simulation_robot = True
    with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
        session2.move_to(np.array([0.1, 0.2, 0.0, 0.0, 0.0, 0.0]), speed_rad_s=0.1, move_strategy="axis-sequential")
    assert arm2.set_servo_angle.call_count == 1


def test_session_blocks_post_ready_start_drift_and_invalid_feedback_for_sampling_and_home(monkeypatch):
    from ufactory_mujoco.dynamics.session import PreMotionCheckError

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    for action_name in ("sample_at_hold", "return_home", "invalid_feedback"):
        arm = make_mock_arm_api()
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0
        arm.set_servo_angle.return_value = 0
        read_idx = {"n": 0}
        drifted = [math.radians(3.0), 0.0, 0.0, 0.0, 0.0, 0.0]

        def get_joints(**_kw):
            read_idx["n"] += 1
            if read_idx["n"] == 1:
                return (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
            if action_name == "invalid_feedback":
                return (0, [[float("nan")] * 6, [0.0] * 6, [0.0] * 6])
            return (0, [drifted, [0.0] * 6, [0.0] * 6])

        arm.get_joint_states.side_effect = get_joints
        arm.set_state.side_effect = lambda state=0: setattr(arm, "state", 2 if int(state) == 0 else int(state)) or 0
        arm.get_state.side_effect = lambda: (0, arm.state)

        session = object.__new__(RealRobotSession)
        session.arm = arm
        session.dof = 6
        session.home_qpos = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
        session._motion_mode = 0
        session._robot_key = "xarm6"
        session.read_only = True
        session._motion_approval = None
        session._sim_approval = None
        approval = authorize_dynamics_hardware_check(arm, robot="xarm6", confirm_real=True)
        session.unlock_motion(approval)

        with pytest.raises(PreMotionCheckError):
            if action_name == "return_home":
                session.return_home(expected_start_q=np.zeros(6))
            else:
                session.sample_at_hold(np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0]), expected_start_q=np.zeros(6))
        arm.set_servo_angle.assert_not_called()

    # Drift between axis-sequential waypoints aborts before next waypoint
    arm_seq = make_mock_arm_api()
    arm_seq.motion_enable.return_value = 0
    arm_seq.set_mode.return_value = 0
    arm_seq.set_state.return_value = 0
    seq_q = [0.0] * 6

    def seq_move(angle=None, **_kw):
        seq_q[:] = list(angle)
        seq_q[0] += math.radians(3.0)  # drifted after waypoint 1
        return 0

    arm_seq.set_servo_angle.side_effect = seq_move
    arm_seq.get_joint_states.side_effect = lambda **_kw: (0, [list(seq_q), [0.0] * 6, [0.0] * 6])
    session_seq = object.__new__(RealRobotSession)
    session_seq.arm = arm_seq
    session_seq.dof = 6
    session_seq.home_qpos = np.zeros(6)
    session_seq._motion_mode = 0
    session_seq._robot_key = "xarm6"
    session_seq.read_only = True
    session_seq._motion_approval = None
    session_seq._sim_approval = None
    session_seq.unlock_motion(authorize_dynamics_hardware_check(arm_seq, robot="xarm6", confirm_real=True))
    with pytest.raises(PreMotionCheckError, match="drifted"):
        session_seq.move_to(
            np.array([0.1, 0.2, 0.0, 0.0, 0.0, 0.0]),
            speed_rad_s=0.1,
            move_strategy="axis-sequential",
        )
    assert arm_seq.set_servo_angle.call_count == 1


def test_sim_cleanup_auth_preexisting_sim_and_self_collision_readability(monkeypatch):
    from ufactory_mujoco.dynamics.session import controller_settings_changes, read_controller_settings

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    def _new_session(arm):
        s = object.__new__(RealRobotSession)
        s.arm = arm
        s.dof = 6
        s.home_qpos = np.zeros(6)
        s._motion_mode = 0
        s._robot_key = "xarm6"
        s.read_only = True
        s._motion_approval = None
        s._sim_approval = None
        return s

    # #05a: Read-only and MotionApproval-only sessions cannot call finish_simulation_collision_check or disable
    ro_arm = make_mock_arm_api()
    ro_session = _new_session(ro_arm)
    before = read_controller_settings(ro_arm)
    with pytest.raises(SafetyGateError, match="read-only|ControllerSimApproval"):
        ro_session.finish_simulation_collision_check(before)
    with pytest.raises(SafetyGateError, match="read-only|ControllerSimApproval"):
        ro_session.disable_simulation_robot()
    ro_session.unlock_motion(authorize_dynamics_hardware_check(ro_arm, robot="xarm6", confirm_real=True))
    with pytest.raises(SafetyGateError, match="ControllerSimApproval"):
        ro_session.finish_simulation_collision_check(before)
    with pytest.raises(SafetyGateError, match="ControllerSimApproval"):
        ro_session.disable_simulation_robot()
    ro_arm.set_state.assert_not_called()
    ro_arm.set_simulation_robot.assert_not_called()
    ro_arm.set_self_collision_detection.assert_not_called()
    ro_arm.motion_enable.assert_not_called()

    # #05b: Authorized session that never configured check performs zero writes on finish/disable
    auth_arm = make_mock_arm_api()
    auth_session = _new_session(auth_arm)
    sim_app, _ = authorize_controller_sim(auth_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0)
    auth_session.unlock_controller_sim(sim_app)
    assert (
        auth_session.finish_simulation_collision_check(
            read_controller_settings(auth_arm), settle_timeout_s=0.0
        )
        == []
    )
    assert auth_session.disable_simulation_robot(simulation_timeout_s=0.0) == []
    # R06: Even if another session enabled simulation later, this session must not turn it off
    auth_arm.is_simulation_robot = True
    assert auth_session.disable_simulation_robot(simulation_timeout_s=0.0) == []
    assert auth_arm.is_simulation_robot is True
    auth_arm.set_state.assert_not_called()
    auth_arm.set_simulation_robot.assert_not_called()
    auth_arm.set_self_collision_detection.assert_not_called()
    auth_arm.motion_enable.assert_not_called()
    auth_arm.set_mode.assert_not_called()

    # #05c: Pre-existing simulation mode is preserved by session cleanup (never calls set_simulation_robot(False))
    pre_arm = make_mock_arm_api()
    pre_arm.motion_enable.return_value = 0
    pre_arm.set_mode.return_value = 0
    pre_arm.set_state.return_value = 0
    pre_arm.set_self_collision_detection.side_effect = (
        lambda val: setattr(pre_arm, "self_collision_params", [bool(val), 0, [0] * 6]) or 0
    )
    pre_session = _new_session(pre_arm)
    pre_app, _ = authorize_controller_sim(pre_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0)
    pre_session.unlock_controller_sim(pre_app)
    pre_arm.is_simulation_robot = True
    pre_before = read_controller_settings(pre_arm)
    pre_session.configure_for_simulation_collision_check()
    pre_arm.set_simulation_robot.assert_not_called()
    problems = pre_session.finish_simulation_collision_check(pre_before, settle_timeout_s=0.0)
    assert problems == []
    assert pre_arm.is_simulation_robot is True
    pre_arm.set_simulation_robot.assert_not_called()

    # #06a: Missing/unreadable self_collision_params refuses configure (zero writes) and reports failure on finish
    for bad_sc in (None, [], [None, 0, []]):
        bad_arm = make_mock_arm_api()
        bad_arm.self_collision_params = bad_sc
        bad_session = _new_session(bad_arm)
        sim_app2, _ = authorize_controller_sim(
            bad_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
        )
        bad_session.unlock_controller_sim(sim_app2)
        bad_before = read_controller_settings(bad_arm)
        with pytest.raises(SafetyGateError, match="self_collision"):
            bad_session.configure_for_simulation_collision_check()
        bad_arm.set_self_collision_detection.assert_not_called()
        bad_arm.set_simulation_robot.assert_not_called()
        errs = bad_session.finish_simulation_collision_check(bad_before, settle_timeout_s=0.0)
        assert errs
        assert any("self_collision_detection" in e for e in errs)
        assert any("self_collision_detection" in e for e in controller_settings_changes(bad_before, bad_before))

    # #06b: Readable initial self_collision True and False both restore properly
    for init_sc in (False, True):
        sc_arm = make_mock_arm_api()
        sc_arm.self_collision_params = [init_sc, 0, [0] * 6]
        sc_arm.motion_enable.return_value = 0
        sc_arm.set_mode.return_value = 0
        sc_arm.set_state.side_effect = lambda st=0, _a=sc_arm: setattr(_a, "state", 2 if st == 0 else st) or 0
        sc_arm.get_state.side_effect = lambda _a=sc_arm: (0, _a.state)

        def sim_switch(on_off=False, _a=sc_arm):
            _a.is_simulation_robot = bool(on_off)
            if not on_off:
                _a.self_collision_params = [False, 0, [0] * 6]  # simulate firmware clearing SC on exit
            return 0

        sc_arm.set_simulation_robot.side_effect = sim_switch
        sc_arm.set_self_collision_detection.side_effect = (
            lambda val, _a=sc_arm: setattr(_a, "self_collision_params", [bool(val), 0, [0] * 6]) or 0
        )
        sc_session = _new_session(sc_arm)
        sc_app, _ = authorize_controller_sim(sc_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0)
        sc_session.unlock_controller_sim(sc_app)
        sc_before = read_controller_settings(sc_arm)
        sc_session.configure_for_simulation_collision_check()
        assert sc_arm.self_collision_params[0] is True
        assert sc_session.finish_simulation_collision_check(sc_before, settle_timeout_s=0.0) == []
        assert sc_arm.self_collision_params[0] is init_sc

    # cli_sim_collision_check refuses pre-existing simulation mode before any writes
    pre_cli_arm = make_mock_arm_api()
    pre_cli_arm.is_simulation_robot = True
    _wire_fake_sdk_session(monkeypatch, pre_cli_arm)
    with pytest.raises(SafetyGateError, match="already in simulation"):
        dyn_cli.cli_sim_collision_check(
            ["--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim", "--poses", "0"]
        )
    pre_cli_arm.set_simulation_robot.assert_not_called()
    pre_cli_arm.set_self_collision_detection.assert_not_called()
    pre_cli_arm.motion_enable.assert_not_called()
    pre_cli_arm.disconnect.assert_called_once()


def test_cli_hardware_check_aborts_immediately_when_first_pose_fails_pd_gate(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    fake_session.arm.tcp_offset = [0.0] * 6
    fake_session.arm.get_robot_sn.return_value = (0, "XI130505L56A01")
    fake_session.arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.restore_controller_config.return_value = []
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **k: fake_session)
    orig_run_sim = dyn_cli._run_sim_samples

    for settled_val, expected_status in ((False, "NOT_SETTLED"), (True, "SATURATED")):
        fake_session.sample_at_hold.reset_mock()
        fake_session.return_home.reset_mock()
        calls = {"n": 0}

        def fake_pd_gate(sim_sample, target_q, **_kw):
            del sim_sample, target_q
            calls["n"] += 1
            if calls["n"] == 1:
                from ufactory_mujoco.dynamics.analysis import PdHoldGateDecision

                return PdHoldGateDecision(block_hardware=True, reason="not_settled" if not settled_val else "saturated")
            from ufactory_mujoco.dynamics.analysis import PdHoldGateDecision

            return PdHoldGateDecision(block_hardware=False, reason="ok")

        from dataclasses import replace

        def tweaked_sim(ctx, safe_poses, reference, runtime, _sv=settled_val):
            data = orig_run_sim(ctx, safe_poses, reference, runtime)
            first_name = safe_poses[0].name
            data[first_name] = replace(data[first_name], settled=_sv, saturated=True)
            return data

        monkeypatch.setattr(dyn_cli, "_run_sim_samples", tweaked_sim)
        monkeypatch.setattr(dyn_cli, "evaluate_pd_hold_gate", fake_pd_gate)

        jsonl_path = tmp_path / f"pd_abort_{expected_status}.jsonl"
        capsys.readouterr()
        rc = dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--nominal-model",
                "--poses", "0,1", "--report", str(tmp_path / f"pd_abort_{expected_status}.csv"),
                "--jsonl-report", str(jsonl_path),
            ]
        )
        out = capsys.readouterr().out
        assert rc == 1
        assert calls["n"] == 1  # aborted immediately after pose 1
        fake_session.sample_at_hold.assert_not_called()
        fake_session.return_home.assert_not_called()
        assert "Overall: FAIL" in out
        assert "Overall: PASS" not in out
        assert expected_status in out
        records = _load_jsonl(jsonl_path)
        samples = [r for r in records if not isinstance(r, tuple)]
        assert len(samples) == 1
        assert samples[0]["status"] == expected_status
        assert any("MuJoCo PD hold check failed" in n for n in samples[0]["notes"])

    # Pose 1 passes, Pose 2 fails PD gate -> still returns exit code 1 and Overall: FAIL
    from ufactory_mujoco.dynamics.session import RealRobotSample
    from ufactory_mujoco.dynamics.analysis import PdHoldGateDecision

    fake_session.sample_at_hold.reset_mock()
    fake_session.return_home.reset_mock()
    fake_session.sample_at_hold.return_value = RealRobotSample(
        q=np.zeros(6), qvel=np.zeros(6), tau=np.zeros(6), settled=True, n_samples=5
    )
    gate_seq = {"n": 0}

    def second_blocked(sim_sample, target_q, **_kw):
        del sim_sample, target_q
        gate_seq["n"] += 1
        if gate_seq["n"] == 1:
            return PdHoldGateDecision(block_hardware=False, reason="ok")
        return PdHoldGateDecision(block_hardware=True, reason="saturated")

    monkeypatch.setattr(dyn_cli, "_run_sim_samples", orig_run_sim)
    monkeypatch.setattr(dyn_cli, "evaluate_pd_hold_gate", second_blocked)
    capsys.readouterr()
    rc2 = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--nominal-model",
            "--poses", "0,1", "--report", str(tmp_path / "pd_second_blocked.csv"),
        ]
    )
    out2 = capsys.readouterr().out
    assert rc2 == 1
    assert "Overall: FAIL" in out2
    assert "Overall: PASS" not in out2


def test_cli_sim_collision_check_preserves_cleanup_errors_and_ctrl_c(monkeypatch, tmp_path, capsys):
    clock = {"t": 0.0}

    def fake_monotonic() -> float:
        return clock["t"]

    def fake_sleep(dt: float) -> None:
        clock["t"] += max(float(dt), 0.1)

    # Case A & B arm mocks must be created before patching sys.modules["xarm.wrapper"]
    arm = make_mock_arm_api()
    arm2 = make_mock_arm_api()

    # Case A: virtual homing fails with code 11 AND leaving sim fails with code 12 -> both visible + disconnect
    arm.get_report_tau_or_i.return_value = (0, 0)
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_self_collision_detection.side_effect = (
        lambda val: setattr(arm, "self_collision_params", [bool(val), 0, [0] * 6]) or 0
    )
    arm.set_state.side_effect = lambda s=0: setattr(arm, "state", 2 if int(s) == 0 else int(s)) or 0
    arm.get_state.side_effect = lambda: (0, arm.state)
    arm.get_joint_states.return_value = (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
    arm.set_simulation_robot.side_effect = (
        lambda on_off=False: (setattr(arm, "is_simulation_robot", True) or 0) if on_off else 12
    )
    arm.set_servo_angle.return_value = 11
    _wire_fake_sdk_session(monkeypatch, arm)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", fake_sleep)

    capsys.readouterr()
    with pytest.raises(RobotMotionError) as exc_info:
        dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / "err_preserve.csv"),
            ]
        )
    out = capsys.readouterr().out
    assert exc_info.value.code == 11
    assert "11" in str(exc_info.value) and "12" in str(exc_info.value)
    assert "[CLEANUP ERROR]" in out
    assert "12" in out
    assert "simulation_robot" in out
    arm.disconnect.assert_called_once()

    # Case B: Ctrl-C path stops controller without re-enabling, prints cleanup errors, disconnects, returns 130
    arm2.get_report_tau_or_i.return_value = (0, 0)
    arm2.motion_enable.return_value = 0
    arm2.set_mode.return_value = 0
    arm2.set_self_collision_detection.side_effect = (
        lambda val: setattr(arm2, "self_collision_params", [bool(val), 0, [0] * 6]) or 0
    )
    arm2.set_state.side_effect = lambda s=0: setattr(arm2, "state", 2 if int(s) == 0 else int(s)) or 0
    arm2.get_state.side_effect = lambda: (0, arm2.state)
    arm2.get_joint_states.return_value = (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
    arm2.set_simulation_robot.side_effect = (
        lambda on_off=False: (setattr(arm2, "is_simulation_robot", True) or 0) if on_off else 12
    )
    arm2.set_servo_angle.side_effect = KeyboardInterrupt
    _wire_fake_sdk_session(monkeypatch, arm2)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", fake_sleep)

    capsys.readouterr()
    rc = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "ctrl_c_simcol.csv"),
        ]
    )
    out2 = capsys.readouterr().out
    assert rc == 130
    assert "[ABORT]" in out2
    assert "[CLEANUP ERROR]" in out2
    assert "12" in out2
    assert "simulation_robot" in out2
    arm2.disconnect.assert_called_once()


def _make_sim_session_mock_arm():
    arm = make_mock_arm_api()
    arm.get_report_tau_or_i.return_value = (0, 0)
    arm.get_err_warn_code.side_effect = lambda _a=arm: (0, [_a.error_code, _a.warn_code])
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.side_effect = lambda s=0, _a=arm: setattr(_a, "state", 2 if int(s) == 0 else int(s)) or 0
    arm.get_state.side_effect = lambda _a=arm: (0, _a.state)
    physical_q = [0.0] * 7
    virtual_q = [0.0] * 7
    arm._physical_q = physical_q
    arm._virtual_q = virtual_q
    arm.get_joint_states.side_effect = lambda *_a, _pq=physical_q, **_kw: (0, [list(_pq), [0.0] * 7, [0.0] * 7])

    def _get_servo_angle(servo_id=None, is_radian=True, is_real=False, _a=arm, _pq=physical_q, _vq=virtual_q):
        del servo_id, is_radian
        q = _pq if (is_real or not _a.is_simulation_robot) else _vq
        return (0, list(q))

    arm.get_servo_angle.side_effect = _get_servo_angle

    def _set_sim(on_off=False, _a=arm, _pq=physical_q, _vq=virtual_q):
        _a.is_simulation_robot = bool(on_off)
        if on_off:
            _vq[:] = list(_pq)
        return 0

    arm.set_simulation_robot.side_effect = _set_sim
    arm.set_self_collision_detection.side_effect = (
        lambda val, _a=arm: setattr(_a, "self_collision_params", [bool(val), 0, [0] * 6]) or 0
    )
    arm.set_servo_angle.return_value = 0
    return arm


def test_r01_move_to_rechecks_simulation_after_final_joint_read(monkeypatch):
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    for bad_flag in (False, None):
        arm = make_mock_arm_api()
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0
        arm.set_state.return_value = 0
        arm.set_servo_angle.return_value = 0
        arm.get_joint_states.return_value = (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
        reads = {"n": 0}

        def read_virtual(servo_id=None, is_radian=True, is_real=False, _a=arm, _bf=bad_flag, _r=reads):
            del servo_id, is_radian
            if not is_real:
                _r["n"] += 1
                if _r["n"] == 2:
                    _a.is_simulation_robot = _bf
            return (0, [0.0] * 6)

        arm.get_servo_angle.side_effect = read_virtual
        session = object.__new__(RealRobotSession)
        session.arm = arm
        session.dof = 6
        session.home_qpos = np.zeros(6)
        session._motion_mode = 0
        session._robot_key = "xarm6"
        session.read_only = True
        session._motion_approval = None
        session._sim_approval = None
        sim_app, _ = authorize_controller_sim(
            arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
        )
        session.unlock_controller_sim(sim_app)
        arm.is_simulation_robot = True
        with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
            session.move_to(np.full(6, 0.1), speed_rad_s=0.1)
        arm.set_servo_angle.assert_not_called()

        # Multi-segment axis-sequential: final read before waypoint 2 exits simulation -> waypoint 2 blocked
        arm3 = make_mock_arm_api()
        arm3.motion_enable.return_value = 0
        arm3.set_mode.return_value = 0
        arm3.set_state.return_value = 0
        arm3.get_joint_states.return_value = (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
        cur = [0.0] * 6
        arm3.set_servo_angle.side_effect = (
            lambda angle=None, _c=cur, **_kw: _c.__setitem__(slice(None), list(angle)) or 0
        )
        w2_reads = {"n": 0}

        def read_joints_wp2(servo_id=None, is_radian=True, is_real=False, _a=arm3, _bf=bad_flag, _r=w2_reads, _c=cur):
            del servo_id, is_radian
            if not is_real:
                _r["n"] += 1
                if _r["n"] == 3:
                    _a.is_simulation_robot = _bf
            return (0, [0.0] * 6 if is_real else list(_c))

        arm3.get_servo_angle.side_effect = read_joints_wp2
        session3 = object.__new__(RealRobotSession)
        session3.arm = arm3
        session3.dof = 6
        session3.home_qpos = np.zeros(6)
        session3._motion_mode = 0
        session3._robot_key = "xarm6"
        session3.read_only = True
        session3._motion_approval = None
        session3._sim_approval = None
        sim_app3, _ = authorize_controller_sim(
            arm3, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
        )
        session3.unlock_controller_sim(sim_app3)
        arm3.is_simulation_robot = True
        with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
            session3.move_to(
                np.array([0.1, 0.2, 0.0, 0.0, 0.0, 0.0]),
                speed_rad_s=0.1,
                move_strategy="axis-sequential",
            )
        assert arm3.set_servo_angle.call_count == 1


def test_r02_cli_hardware_check_ctrl_c_during_return_home_preserves_stop(monkeypatch, tmp_path, capsys):
    arm = make_mock_arm_api()
    arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    arm.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
    arm.gravity_direction = [0.0, 0.0, -1.0]
    arm.self_collision_params = [False, 0, [0] * 6]
    arm.get_report_tau_or_i.return_value = (0, 1)
    arm.get_joints_torque.return_value = (0, [0.0] * 7)
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_tcp_offset.return_value = 0
    arm.set_gravity_direction.return_value = 0
    arm.set_tcp_load.return_value = 0
    arm.set_report_tau_or_i.return_value = 0
    arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    arm.get_joint_states.return_value = (0, [[0.0] * 7, [0.0] * 7, [0.0] * 7])
    arm.set_state.side_effect = lambda s=0: setattr(arm, "state", 2 if int(s) == 0 else int(s)) or 0
    arm.get_state.side_effect = lambda: (0, arm.state)

    servo_calls = {"n": 0}

    def servo_move(*_a, **_kw):
        servo_calls["n"] += 1
        if servo_calls["n"] == 2:
            raise KeyboardInterrupt
        return 0

    arm.set_servo_angle.side_effect = servo_move
    _wire_fake_sdk_session(monkeypatch, arm)
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")

    capsys.readouterr()
    rc = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
            "--nominal-model", "--clear-tcp-offset", "--sample-duration", "0.05",
            "--poses", "0", "--report", str(tmp_path / "r02_return_home_ctrl_c.csv"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 130
    assert "[ABORT]" in out
    assert arm.state == 4
    assert arm.set_servo_angle.call_count == 2
    stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
    post_stop_names = [c[0] for c in arm.mock_calls[stop_idx + 1 :]]
    assert not any(
        n in post_stop_names
        for n in (
            "set_state",
            "motion_enable",
            "set_mode",
            "set_servo_angle",
            "set_tcp_offset",
            "set_gravity_direction",
            "set_tcp_load",
            "set_report_tau_or_i",
        )
    )
    assert "tcp_offset" in out
    assert "gravity_direction" in out
    assert "tcp_load" in out
    assert "report_tau_or_i" in out
    arm.disconnect.assert_called_once()


def test_r03_sim_collision_aborts_chain_on_external_stop_or_sim_loss(monkeypatch, tmp_path):
    arm_stop = _make_sim_session_mock_arm()
    arm_lost = _make_sim_session_mock_arm()

    def stop_after_home(*_a, **_kw):
        arm_stop.state = 4
        return 0

    arm_stop.set_servo_angle.side_effect = stop_after_home
    _wire_fake_sdk_session(monkeypatch, arm_stop)
    with pytest.raises(SafetyGateError, match="STOP"):
        dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0,1", "--report", str(tmp_path / "r03_stop.csv"),
            ]
        )
    assert arm_stop.set_servo_angle.call_count == 1
    assert arm_stop.state == 4
    assert arm_stop.is_simulation_robot is False
    stop_cleanup_idx = max(i for i, c in enumerate(arm_stop.mock_calls) if c[0] == "set_state" and c[1] == (4,))
    assert not any(c[0] == "set_state" and c[1] == (0,) for c in arm_stop.mock_calls[stop_cleanup_idx + 1 :])
    arm_stop.disconnect.assert_called_once()

    def lose_sim_after_home(*_a, **_kw):
        arm_lost.is_simulation_robot = False
        return 0

    arm_lost.set_servo_angle.side_effect = lose_sim_after_home
    _wire_fake_sdk_session(monkeypatch, arm_lost)
    with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
        dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0,1", "--report", str(tmp_path / "r03_sim_lost.csv"),
            ]
        )
    assert arm_lost.set_servo_angle.call_count == 1
    assert arm_lost.state == 4
    assert arm_lost.is_simulation_robot is False
    lost_cleanup_idx = max(i for i, c in enumerate(arm_lost.mock_calls) if c[0] == "set_state" and c[1] == (4,))
    assert not any(c[0] == "set_state" and c[1] == (0,) for c in arm_lost.mock_calls[lost_cleanup_idx + 1 :])
    arm_lost.disconnect.assert_called_once()


def test_r04_configure_sim_collision_verifies_sc_readback(monkeypatch, tmp_path):
    clock = {"t": 0.0}

    def fake_monotonic() -> float:
        return clock["t"]

    def fake_sleep(dt: float) -> None:
        clock["t"] += max(float(dt), 0.6)

    arm_stay_off = _make_sim_session_mock_arm()
    arm_unreadable = _make_sim_session_mock_arm()
    arm_clear_stay_off = _make_sim_session_mock_arm()
    arm_clear_recover = _make_sim_session_mock_arm()

    # Case 1a: initial SC=False, set_self_collision_detection(True) returns 0 but readback stays False
    arm_stay_off.self_collision_params = [False, 0, [0] * 6]
    arm_stay_off.set_self_collision_detection.side_effect = None
    arm_stay_off.set_self_collision_detection.return_value = 0
    _wire_fake_sdk_session(monkeypatch, arm_stay_off)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", fake_sleep)
    with pytest.raises(SafetyGateError, match="self_collision_detection"):
        dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / "r04_stay_off.csv"),
            ]
        )
    arm_stay_off.set_servo_angle.assert_not_called()
    assert arm_stay_off.is_simulation_robot is False
    arm_stay_off.disconnect.assert_called_once()

    # Case 1b: initial SC=False, set_self_collision_detection(True) returns 0 but readback becomes None
    clock["t"] = 0.0
    arm_unreadable.self_collision_params = [False, 0, [0] * 6]
    arm_unreadable.set_self_collision_detection.side_effect = (
        lambda _v, _a=arm_unreadable: setattr(_a, "self_collision_params", None) or 0
    )
    _wire_fake_sdk_session(monkeypatch, arm_unreadable)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", fake_sleep)
    with pytest.raises(SafetyGateError, match="self_collision_detection"):
        dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / "r04_unreadable.csv"),
            ]
        )
    arm_unreadable.set_servo_angle.assert_not_called()
    assert arm_unreadable.is_simulation_robot is False
    arm_unreadable.disconnect.assert_called_once()

    # Case 2a: initial SC=True, entering sim clears SC to False and re-enable readback stays False
    clock["t"] = 0.0
    arm_clear_stay_off.self_collision_params = [True, 0, [0] * 6]

    def sim_switch_clears(on_off=False, _a=arm_clear_stay_off):
        _a.is_simulation_robot = bool(on_off)
        _a.self_collision_params = [False, 0, [0] * 6]
        return 0

    arm_clear_stay_off.set_simulation_robot.side_effect = sim_switch_clears
    arm_clear_stay_off.set_self_collision_detection.side_effect = None
    arm_clear_stay_off.set_self_collision_detection.return_value = 0
    _wire_fake_sdk_session(monkeypatch, arm_clear_stay_off)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", fake_sleep)
    with pytest.raises(SafetyGateError, match="self_collision_detection"):
        dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / "r04_clear_stay_off.csv"),
            ]
        )
    arm_clear_stay_off.set_servo_angle.assert_not_called()
    assert arm_clear_stay_off.is_simulation_robot is False
    arm_clear_stay_off.disconnect.assert_called_once()

    # Case 2b: initial SC=True, entering sim clears SC to False, re-enabling works and check passes
    clock["t"] = 0.0
    arm_clear_recover.self_collision_params = [True, 0, [0] * 6]

    def sim_switch_clears_ok(on_off=False, _a=arm_clear_recover):
        _a.is_simulation_robot = bool(on_off)
        _a.self_collision_params = [False, 0, [0] * 6]
        return 0

    arm_clear_recover.set_simulation_robot.side_effect = sim_switch_clears_ok
    _wire_fake_sdk_session(monkeypatch, arm_clear_recover)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", fake_sleep)
    rc = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "r04_clear_recover.csv"),
        ]
    )
    assert rc == 0
    assert arm_clear_recover.self_collision_params[0] is True
    assert arm_clear_recover.set_servo_angle.call_count >= 1
    arm_clear_recover.disconnect.assert_called_once()


def test_r05_cli_sim_collision_check_restores_self_collision_after_sim_exit(monkeypatch, tmp_path, capsys):
    clock = {"t": 0.0}

    def fake_monotonic() -> float:
        return clock["t"]

    def fake_sleep(dt: float) -> None:
        clock["t"] += max(float(dt), 0.6)

    arm_true = _make_sim_session_mock_arm()
    arm_false = _make_sim_session_mock_arm()
    arm_fail = _make_sim_session_mock_arm()

    for init_sc, arm in ((True, arm_true), (False, arm_false)):
        arm.self_collision_params = [init_sc, 0, [0] * 6]

        def sim_switch(on_off=False, _a=arm):
            _a.is_simulation_robot = bool(on_off)
            if not on_off:
                _a.self_collision_params = [False, 0, [0] * 6]
            return 0

        arm.set_simulation_robot.side_effect = sim_switch
        _wire_fake_sdk_session(monkeypatch, arm)
        rc = dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / f"r05_{init_sc}.csv"),
            ]
        )
        assert rc == 0
        assert arm.is_simulation_robot is False
        assert arm.self_collision_params[0] is init_sc
        arm.disconnect.assert_called_once()
    assert arm_true.set_self_collision_detection.call_args_list[-1].args == (True,)

    # Restore attempted on exit when init_sc=True -> if firmware refuses to re-enable, fails closed with rc=1
    arm_fail.self_collision_params = [True, 0, [0] * 6]

    def sim_switch_fail(on_off=False, _a=arm_fail):
        _a.is_simulation_robot = bool(on_off)
        if not on_off:
            _a.self_collision_params = [False, 0, [0] * 6]
        return 0

    arm_fail.set_simulation_robot.side_effect = sim_switch_fail
    arm_fail.set_self_collision_detection.side_effect = None
    arm_fail.set_self_collision_detection.return_value = 0
    _wire_fake_sdk_session(monkeypatch, arm_fail)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.monotonic", fake_monotonic)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", fake_sleep)
    capsys.readouterr()
    rc_fail = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "r05_restore_fail.csv"),
        ]
    )
    out_fail = capsys.readouterr().out
    assert rc_fail == 1
    assert arm_fail.set_self_collision_detection.call_args_list[-1].args == (True,)
    assert "self_collision_detection" in out_fail
    arm_fail.disconnect.assert_called_once()


def test_r07_move_to_rejects_async_axis_sequential_and_checks_single_wait_false(monkeypatch):
    from ufactory_mujoco.dynamics.session import PreMotionCheckError

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    arm = make_mock_arm_api()
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.return_value = 0
    arm.set_servo_angle.return_value = 0
    arm.get_joint_states.return_value = (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
    session = object.__new__(RealRobotSession)
    session.arm = arm
    session.dof = 6
    session.home_qpos = np.zeros(6)
    session._motion_mode = 0
    session._robot_key = "xarm6"
    session.read_only = True
    session._motion_approval = None
    session._sim_approval = None
    session.unlock_motion(authorize_dynamics_hardware_check(arm, robot="xarm6", confirm_real=True))

    with pytest.raises(ValueError, match="axis-sequential"):
        session.move_to(
            np.array([0.1, 0.2, 0.0, 0.0, 0.0, 0.0]),
            speed_rad_s=0.1,
            wait=False,
            move_strategy="axis-sequential",
        )
    arm.set_servo_angle.assert_not_called()
    arm.motion_enable.assert_not_called()

    # Single-waypoint wait=False still runs normally and enforces drift check
    assert session.move_to(np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]), speed_rad_s=0.1, wait=False) == 0
    assert arm.set_servo_angle.call_count == 1
    assert arm.set_servo_angle.call_args.kwargs["wait"] is False

    # Synchronous axis-sequential checks J3 drift between segment 1 and segment 2
    arm_seq = make_mock_arm_api()
    arm_seq.motion_enable.return_value = 0
    arm_seq.set_mode.return_value = 0
    arm_seq.set_state.return_value = 0
    cur_q = [0.0] * 6

    def move_j1_then_drift_j3(angle=None, **_kw):
        cur_q[:] = list(angle)
        cur_q[2] += math.radians(3.0)
        return 0

    arm_seq.set_servo_angle.side_effect = move_j1_then_drift_j3
    arm_seq.get_joint_states.side_effect = lambda **_kw: (0, [list(cur_q), [0.0] * 6, [0.0] * 6])
    s_seq = object.__new__(RealRobotSession)
    s_seq.arm = arm_seq
    s_seq.dof = 6
    s_seq.home_qpos = np.zeros(6)
    s_seq._motion_mode = 0
    s_seq._robot_key = "xarm6"
    s_seq.read_only = True
    s_seq._motion_approval = None
    s_seq._sim_approval = None
    s_seq.unlock_motion(authorize_dynamics_hardware_check(arm_seq, robot="xarm6", confirm_real=True))
    with pytest.raises(PreMotionCheckError, match="drifted"):
        s_seq.move_to(
            np.array([0.1, 0.2, 0.0, 0.0, 0.0, 0.0]),
            speed_rad_s=0.1,
            wait=True,
            move_strategy="axis-sequential",
        )
    assert arm_seq.set_servo_angle.call_count == 1


def test_r08_ctrl_c_disconnects_and_reports_snapshot_when_status_reads_raise(monkeypatch, tmp_path, capsys):
    arm_ew = make_mock_arm_api()
    arm_state = make_mock_arm_api()
    bad_ew_arm = make_mock_arm_api()
    bad_state_arm = make_mock_arm_api()

    for label, arm, break_target in (("ew", arm_ew, "get_err_warn_code"), ("state", arm_state, "get_state")):
        arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
        arm.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
        arm.gravity_direction = [0.0, 0.0, -1.0]
        arm.self_collision_params = [False, 0, [0] * 6]
        arm.get_report_tau_or_i.return_value = (0, 1)
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0
        arm.set_tcp_offset.return_value = 0
        arm.set_gravity_direction.return_value = 0
        arm.set_tcp_load.return_value = 0
        arm.set_report_tau_or_i.return_value = 0
        arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
        arm.get_joint_states.return_value = (0, [[0.0] * 7, [0.0] * 7, [0.0] * 7])
        arm.set_state.side_effect = lambda s=0, _a=arm: setattr(_a, "state", 2 if int(s) == 0 else int(s)) or 0
        broken = {"on": False}

        def read_ew(_b=broken):
            if _b["on"]:
                raise OSError("socket closed")
            return (0, [0, 0])

        def read_st(_a=arm, _b=broken):
            if _b["on"]:
                raise OSError("socket closed")
            return (0, _a.state)

        if break_target == "get_err_warn_code":
            arm.get_err_warn_code.side_effect = read_ew
            arm.get_state.side_effect = lambda _a=arm: (0, _a.state)
        else:
            arm.get_state.side_effect = read_st

        def interrupt_move(*_a, _b=broken, **_kw):
            _b["on"] = True
            raise KeyboardInterrupt

        arm.set_servo_angle.side_effect = interrupt_move
        _wire_fake_sdk_session(monkeypatch, arm)
        monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")

        capsys.readouterr()
        rc = dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
                "--nominal-model", "--clear-tcp-offset", "--poses", "0",
                "--report", str(tmp_path / f"r08_{label}.csv"),
            ]
        )
        out = capsys.readouterr().out
        assert rc == 130
        assert "[ABORT]" in out
        assert "tcp_offset" in out
        assert "gravity_direction" in out
        assert "tcp_load" in out
        assert "report_tau_or_i" in out
        arm.disconnect.assert_called_once()
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        post_stop_names = [c[0] for c in arm.mock_calls[stop_idx + 1 :]]
        assert not any(
            n in post_stop_names
            for n in (
                "set_state",
                "motion_enable",
                "set_mode",
                "set_tcp_offset",
                "set_gravity_direction",
                "set_tcp_load",
                "set_report_tau_or_i",
            )
        )

    # Also verify non-preserve_stop restore fails closed when status getters raise OSError
    from ufactory_mujoco.dynamics.session import ControllerConfigSnapshot

    for bad_arm, break_getter in ((bad_ew_arm, "get_err_warn_code"), (bad_state_arm, "get_state")):
        setattr(bad_arm, break_getter, lambda: (_ for _ in ()).throw(OSError("comm drop")))
        s = object.__new__(RealRobotSession)
        s.arm = bad_arm
        s._config_snapshot = ControllerConfigSnapshot(
            tcp_load=(0.8, [0.0, 0.0, 40.0]),
            tcp_offset=[0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
            gravity_direction=[0.0, 0.0, -1.0],
            report_tau_or_i=1,
        )
        s._modified_dynamics = True
        s._modified_tcp_offset = True
        errs = s.restore_controller_config(preserve_stop=False)
        assert errs
        assert any("unrestored" in e for e in errs)
        bad_arm.set_tcp_offset.assert_not_called()
        bad_arm.set_gravity_direction.assert_not_called()
        bad_arm.set_tcp_load.assert_not_called()
        bad_arm.set_report_tau_or_i.assert_not_called()


def _init_manual_session(arm, *, dof: int = 6) -> RealRobotSession:
    s = object.__new__(RealRobotSession)
    s.arm = arm
    s.dof = dof
    s.home_qpos = np.zeros(dof)
    s._motion_mode = 0
    s._robot_key = f"xarm{dof}" if dof in (5, 6, 7) else "xarm6"
    s.read_only = True
    s._motion_approval = None
    s._sim_approval = None
    s._config_snapshot = None
    s._stopped = False
    s._stop_requested_by_session = False
    s._ready_established = False
    s._modified_dynamics = False
    s._modified_tcp_offset = False
    s._sim_collision_active = False
    s._sim_collision_sim_requested = False
    s._sim_collision_sc_requested = False
    return s


def test_r09_invalid_live_get_state_fails_closed_across_cleanup_and_restore(monkeypatch, tmp_path, capsys):
    from ufactory_mujoco.dynamics.session import ControllerConfigSnapshot, read_controller_settings

    bad_responses = ((0, 4.0), None, (0, 2.9))
    # Pre-create all mock arms before _wire_fake_sdk_session patches XArmAPI
    cli_entry_arms = {repr(br): _make_sim_session_mock_arm() for br in bad_responses}
    cli_post_arms = {repr(br): _make_sim_session_mock_arm() for br in bad_responses}
    cli_ok_arm = _make_sim_session_mock_arm()
    finish_arms = {repr(br): _make_sim_session_mock_arm() for br in bad_responses}
    finish_ok_arm = _make_sim_session_mock_arm()
    disable_arms = {repr(br): _make_sim_session_mock_arm() for br in bad_responses}
    disable_ok_arm = _make_sim_session_mock_arm()
    restore_arms = {repr(br): make_mock_arm_api() for br in bad_responses}
    restore_ok_arm = make_mock_arm_api()

    orig_finish = RealRobotSession.finish_simulation_collision_check

    # (a) cli_sim_collision_check cleanup-entry injection: rc == 1, no re-enable after set_state(4)
    for idx, bad_res in enumerate(bad_responses):
        arm = cli_entry_arms[repr(bad_res)]
        inject_once = {"armed": False}

        def read_state_entry(_a=arm, _inj=inject_once, _br=bad_res):
            if _inj["armed"]:
                _inj["armed"] = False
                return _br
            return (0, _a.state)

        arm.get_state.side_effect = read_state_entry

        def wrap_finish(self, before, *args, _inj=inject_once, **kwargs):
            _inj["armed"] = True
            return orig_finish(self, before, *args, **kwargs)

        _wire_fake_sdk_session(monkeypatch, arm)
        monkeypatch.setattr(RealRobotSession, "finish_simulation_collision_check", wrap_finish)
        capsys.readouterr()
        rc = dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / f"r09_entry_{idx}.csv"),
            ]
        )
        out = capsys.readouterr().out
        monkeypatch.setattr(RealRobotSession, "finish_simulation_collision_check", orig_finish)
        assert rc == 1
        assert "[CLEANUP ERROR]" in out
        assert "get_state()" in out
        assert arm.is_simulation_robot is False
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        post_stop = [c for c in arm.mock_calls[stop_idx + 1 :] if c[0] in ("motion_enable", "set_state")]
        assert post_stop == []
        arm.disconnect.assert_called_once()

    # (b) cli_sim_collision_check post-last-move injection: SafetyGateError, no re-enable after set_state(4)
    for idx, bad_res in enumerate(bad_responses):
        arm = cli_post_arms[repr(bad_res)]
        moves = {"n": 0}
        injected = {"done": False}
        arm.set_servo_angle.side_effect = (
            lambda *_a, _m=moves, **_kw: _m.__setitem__("n", _m["n"] + 1) or 0
        )

        def read_state_post(_a=arm, _m=moves, _inj=injected, _br=bad_res):
            if _m["n"] == 2 and not _inj["done"]:
                _inj["done"] = True
                return _br
            return (0, _a.state)

        arm.get_state.side_effect = read_state_post
        _wire_fake_sdk_session(monkeypatch, arm)
        with pytest.raises(SafetyGateError, match="get_state"):
            dyn_cli.cli_sim_collision_check(
                [
                    "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                    "--poses", "0", "--report", str(tmp_path / f"r09_post_{idx}.csv"),
                ]
            )
        assert arm.is_simulation_robot is False
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        post_stop = [c for c in arm.mock_calls[stop_idx + 1 :] if c[0] in ("motion_enable", "set_state")]
        assert post_stop == []
        arm.disconnect.assert_called_once()

    # Control: valid (0, 2) completes normally and re-enables ready state
    _wire_fake_sdk_session(monkeypatch, cli_ok_arm)
    rc_ok = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "r09_ok.csv"),
        ]
    )
    assert rc_ok == 0
    assert cli_ok_arm.state == 2
    assert cli_ok_arm.is_simulation_robot is False
    cli_ok_arm.disconnect.assert_called_once()

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    # (c) Direct finish_simulation_collision_check
    for bad_res in bad_responses:
        arm = finish_arms[repr(bad_res)]
        s = _init_manual_session(arm)
        sim_app, _ = authorize_controller_sim(arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0)
        s.unlock_controller_sim(sim_app)
        before = read_controller_settings(arm)
        s.configure_for_simulation_collision_check()
        arm.motion_enable.reset_mock()
        arm.set_state.reset_mock()
        once = {"used": False}

        def read_once(_a=arm, _o=once, _br=bad_res):
            if not _o["used"]:
                _o["used"] = True
                return _br
            return (0, _a.state)

        arm.get_state.side_effect = read_once
        problems = s.finish_simulation_collision_check(before, settle_timeout_s=0.0)
        assert any("get_state()" in p for p in problems)
        assert arm.is_simulation_robot is False
        assert arm.motion_enable.call_count == 0
        assert arm.set_state.call_args_list == [((4,), {})]

    s_fok = _init_manual_session(finish_ok_arm)
    sim_app_fok, _ = authorize_controller_sim(
        finish_ok_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    s_fok.unlock_controller_sim(sim_app_fok)
    before_fok = read_controller_settings(finish_ok_arm)
    s_fok.configure_for_simulation_collision_check()
    finish_ok_arm.set_state.reset_mock()
    assert s_fok.finish_simulation_collision_check(before_fok, settle_timeout_s=0.0) == []
    assert finish_ok_arm.state == 2
    assert finish_ok_arm.set_state.call_args_list == [((4,), {}), ((0,), {})]

    # (d) Direct disable_simulation_robot
    for bad_res in bad_responses:
        arm = disable_arms[repr(bad_res)]
        s = _init_manual_session(arm)
        sim_app, _ = authorize_controller_sim(arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0)
        s.unlock_controller_sim(sim_app)
        s.configure_for_simulation_collision_check()
        arm.motion_enable.reset_mock()
        arm.set_state.reset_mock()
        once = {"used": False}

        def read_once_dis(_a=arm, _o=once, _br=bad_res):
            if not _o["used"]:
                _o["used"] = True
                return _br
            return (0, _a.state)

        arm.get_state.side_effect = read_once_dis
        errs = s.disable_simulation_robot(simulation_timeout_s=0.0)
        assert any("get_state()" in e for e in errs)
        assert arm.is_simulation_robot is False
        assert arm.motion_enable.call_count == 0
        assert arm.set_state.call_args_list == [((4,), {})]

    s_dok = _init_manual_session(disable_ok_arm)
    sim_app_dok, _ = authorize_controller_sim(
        disable_ok_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    s_dok.unlock_controller_sim(sim_app_dok)
    s_dok.configure_for_simulation_collision_check()
    disable_ok_arm.set_state.reset_mock()
    assert s_dok.disable_simulation_robot(simulation_timeout_s=0.0) == []
    assert disable_ok_arm.state == 2
    assert disable_ok_arm.set_state.call_args_list == [((4,), {}), ((0,), {})]

    # (e) Direct restore_controller_config
    snap = ControllerConfigSnapshot(
        tcp_load=(0.8, [0.0, 0.0, 40.0]),
        tcp_offset=[0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
        gravity_direction=[0.0, 0.0, -1.0],
        report_tau_or_i=1,
    )
    for bad_res in bad_responses:
        arm = restore_arms[repr(bad_res)]
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0
        arm.set_state.return_value = 0
        once = {"used": False}

        def read_once_res(_a=arm, _o=once, _br=bad_res):
            if not _o["used"]:
                _o["used"] = True
                return _br
            return (0, 2)

        arm.get_state.side_effect = read_once_res
        s = _init_manual_session(arm)
        s._config_snapshot = snap
        s._modified_dynamics = True
        s._modified_tcp_offset = True
        errs = s.restore_controller_config(preserve_stop=False)
        assert any("unreadable/invalid" in e and "get_state()" in e for e in errs)
        assert any("unrestored tcp_offset" in e for e in errs)
        assert any("unrestored tcp_load" in e for e in errs)
        arm.set_tcp_offset.assert_not_called()
        arm.set_gravity_direction.assert_not_called()
        arm.set_tcp_load.assert_not_called()
        arm.set_report_tau_or_i.assert_not_called()
        arm.motion_enable.assert_not_called()

    restore_ok_arm.motion_enable.return_value = 0
    restore_ok_arm.set_mode.return_value = 0
    restore_ok_arm.set_state.return_value = 0
    restore_ok_arm.set_tcp_offset.return_value = 0
    restore_ok_arm.set_gravity_direction.return_value = 0
    restore_ok_arm.set_tcp_load.return_value = 0
    restore_ok_arm.set_report_tau_or_i.return_value = 0
    s_rok = _init_manual_session(restore_ok_arm)
    s_rok.unlock_motion(authorize_dynamics_hardware_check(restore_ok_arm, robot="xarm6", confirm_real=True))
    s_rok._config_snapshot = snap
    s_rok._modified_dynamics = True
    s_rok._modified_tcp_offset = True
    assert s_rok.restore_controller_config(preserve_stop=False) == []
    restore_ok_arm.set_tcp_offset.assert_called_once()
    restore_ok_arm.set_tcp_load.assert_called_once()


def test_r10_sim_collision_aborts_when_self_collision_drops_mid_session(monkeypatch, tmp_path):
    cases = [
        (init_sc, drop_val, stage)
        for init_sc in (False, True)
        for drop_val in (False, None)
        for stage in ("during_homing_read", "after_homing", "between_axis_waypoints")
    ]
    arms = [_make_sim_session_mock_arm() for _ in cases]
    ok_arms = [_make_sim_session_mock_arm(), _make_sim_session_mock_arm()]

    for idx, ((init_sc, drop_val, stage), arm) in enumerate(zip(cases, arms, strict=True)):
        arm.self_collision_params = [init_sc, 0, [0] * 6]
        reads = {"n": 0}
        moves = {"n": 0}
        cur_q = [0.0] * 6

        arm.get_joint_states.side_effect = None
        arm.get_joint_states.return_value = (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
        if stage == "during_homing_read":
            def on_read_homing(servo_id=None, is_radian=True, is_real=False, _a=arm, _r=reads, _dv=drop_val, _c=cur_q):
                del servo_id, is_radian
                if _a.is_simulation_robot and not is_real:
                    _r["n"] += 1
                    if _r["n"] == 1:
                        _a.self_collision_params = None if _dv is None else [_dv, 0, [0] * 6]
                return (0, [0.0] * 6 if is_real else list(_c))

            arm.get_servo_angle.side_effect = on_read_homing
            extra_args: list[str] = []
        elif stage == "after_homing":
            def on_move_after_home(*_a, angle=None, _arm=arm, _m=moves, _c=cur_q, _dv=drop_val, **_kw):
                _m["n"] += 1
                if angle is not None and _arm.is_simulation_robot:
                    _c[:] = list(angle)
                if _m["n"] == 1:
                    _arm.self_collision_params = None if _dv is None else [_dv, 0, [0] * 6]
                return 0

            arm.set_servo_angle.side_effect = on_move_after_home
            arm.get_servo_angle.side_effect = lambda servo_id=None, is_radian=True, is_real=False, _a=arm, _c=cur_q: (
                0,
                [0.0] * 6 if (is_real or not _a.is_simulation_robot) else list(_c),
            )
            extra_args = []
        else:
            def on_move_wp(*_a, angle=None, _arm=arm, _m=moves, _c=cur_q, _dv=drop_val, **_kw):
                _m["n"] += 1
                if angle is not None and _arm.is_simulation_robot:
                    _c[:] = list(angle)
                # Drop SC after pose 0's 1st axis-sequential waypoint (homing is move 1, wp1 is move 2)
                if _m["n"] == 2:
                    _arm.self_collision_params = None if _dv is None else [_dv, 0, [0] * 6]
                return 0

            arm.set_servo_angle.side_effect = on_move_wp
            arm.get_servo_angle.side_effect = lambda servo_id=None, is_radian=True, is_real=False, _a=arm, _c=cur_q: (
                0,
                [0.0] * 6 if (is_real or not _a.is_simulation_robot) else list(_c),
            )
            extra_args = ["--move-strategy", "axis-sequential"]

        _wire_fake_sdk_session(monkeypatch, arm)
        with pytest.raises(SafetyGateError, match="self_collision_detection"):
            dyn_cli.cli_sim_collision_check(
                [
                    "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                    "--poses", "0", "--report", str(tmp_path / f"r10_{idx}.csv"),
                    *extra_args,
                ]
            )
        expected_calls = {"during_homing_read": 0, "after_homing": 1, "between_axis_waypoints": 2}[stage]
        assert arm.set_servo_angle.call_count == expected_calls
        assert arm.is_simulation_robot is False
        assert arm.self_collision_params == [init_sc, 0, [0] * 6]
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        post_stop = [c for c in arm.mock_calls[stop_idx + 1 :] if c[0] in ("motion_enable", "set_state")]
        assert post_stop == []
        arm.disconnect.assert_called_once()

    # Normal control group passes and restores initial SC
    for init_sc, arm_ok in zip((False, True), ok_arms, strict=True):
        arm_ok.self_collision_params = [init_sc, 0, [0] * 6]
        _wire_fake_sdk_session(monkeypatch, arm_ok)
        rc = dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / f"r10_ok_{init_sc}.csv"),
            ]
        )
        assert rc == 0
        assert arm_ok.self_collision_params[0] is init_sc
        assert arm_ok.is_simulation_robot is False
        arm_ok.disconnect.assert_called_once()


def test_r11_last_pose_stop_or_sim_loss_and_cleanup_entry_fail_closed(monkeypatch, tmp_path, capsys):
    from ufactory_mujoco.dynamics.session import read_controller_settings

    # Pre-create all mock arms before _wire_fake_sdk_session
    post_modes = ("stop4", "sim_false", "sim_none")
    post_arms = {m: _make_sim_session_mock_arm() for m in post_modes}
    entry_modes = ("stop4", "sim_false", "sim_none")
    cli_entry_arms = {m: _make_sim_session_mock_arm() for m in entry_modes}
    cli_ok_arm = _make_sim_session_mock_arm()
    cli_ctrl_c_arm = _make_sim_session_mock_arm()
    direct_finish_arms = {m: _make_sim_session_mock_arm() for m in entry_modes}
    direct_finish_ok = _make_sim_session_mock_arm()
    direct_disable_arms = {m: _make_sim_session_mock_arm() for m in entry_modes}
    direct_disable_ok = _make_sim_session_mock_arm()

    # (a) Last pose set_servo_angle() flips state=4 or is_simulation_robot=False/None before returning 0
    for mode in post_modes:
        arm = post_arms[mode]
        arm.self_collision_params = [False, 0, [0] * 6]
        moves = {"n": 0}

        def on_move_last(*_a, _m=moves, _arm=arm, _mode=mode, **_kw):
            _m["n"] += 1
            if _m["n"] == 2:
                if _mode == "stop4":
                    _arm.state = 4
                elif _mode == "sim_false":
                    _arm.is_simulation_robot = False
                else:
                    _arm.is_simulation_robot = None
            return 0

        arm.set_servo_angle.side_effect = on_move_last
        _wire_fake_sdk_session(monkeypatch, arm)
        capsys.readouterr()
        expected_pat = "STOP" if mode == "stop4" else "not in confirmed simulation mode"
        with pytest.raises(SafetyGateError, match=expected_pat):
            dyn_cli.cli_sim_collision_check(
                [
                    "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                    "--poses", "0", "--report", str(tmp_path / f"r11_last_{mode}.csv"),
                ]
            )
        out = capsys.readouterr().out
        assert "1/1 poses passed" not in out
        assert arm.is_simulation_robot is False
        assert arm.self_collision_params[0] is False
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        post_stop = [c for c in arm.mock_calls[stop_idx + 1 :] if c[0] in ("motion_enable", "set_state")]
        assert post_stop == []
        arm.disconnect.assert_called_once()

    # (b) External STOP / sim loss occurring between last pose and finish_simulation_collision_check
    orig_finish = RealRobotSession.finish_simulation_collision_check
    for mode in entry_modes:
        arm = cli_entry_arms[mode]

        def wrap_finish(self, before, *args, _arm=arm, _mode=mode, **kwargs):
            if _mode == "stop4":
                _arm.state = 4
            elif _mode == "sim_false":
                _arm.is_simulation_robot = False
            else:
                _arm.is_simulation_robot = None
            return orig_finish(self, before, *args, **kwargs)

        _wire_fake_sdk_session(monkeypatch, arm)
        monkeypatch.setattr(RealRobotSession, "finish_simulation_collision_check", wrap_finish)
        capsys.readouterr()
        rc = dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / f"r11_entry_{mode}.csv"),
            ]
        )
        out = capsys.readouterr().out
        monkeypatch.setattr(RealRobotSession, "finish_simulation_collision_check", orig_finish)
        assert rc == 1
        assert "[CLEANUP ERROR]" in out
        if mode == "stop4":
            assert "STOP state (4)" in out
        else:
            assert "lost simulation mode" in out
        assert arm.is_simulation_robot is False
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        post_stop = [c for c in arm.mock_calls[stop_idx + 1 :] if c[0] in ("motion_enable", "set_state")]
        assert post_stop == []
        arm.disconnect.assert_called_once()

    # (c) Normal control group: cleanup's own set_state(4) must NOT trigger false positive
    _wire_fake_sdk_session(monkeypatch, cli_ok_arm)
    capsys.readouterr()
    rc_ok = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "r11_ok.csv"),
        ]
    )
    out_ok = capsys.readouterr().out
    assert rc_ok == 0
    assert "SUMMARY: 1/1 poses passed, 0 failed" in out_ok
    assert "[CLEANUP ERROR]" not in out_ok
    assert cli_ok_arm.state == 2
    assert cli_ok_arm.is_simulation_robot is False
    cli_ok_arm.disconnect.assert_called_once()

    # Ctrl-C path where session.stop() sets STOP and cleanup succeeds must NOT misreport external STOP
    cli_ctrl_c_arm.set_servo_angle.side_effect = KeyboardInterrupt
    _wire_fake_sdk_session(monkeypatch, cli_ctrl_c_arm)
    capsys.readouterr()
    rc_c = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0", "--report", str(tmp_path / "r11_ctrl_c.csv"),
        ]
    )
    out_c = capsys.readouterr().out
    assert rc_c == 130
    assert "[CLEANUP ERROR]" not in out_c
    assert cli_ctrl_c_arm.state == 4
    assert cli_ctrl_c_arm.is_simulation_robot is False
    cli_ctrl_c_arm.disconnect.assert_called_once()

    # (d) Direct finish_simulation_collision_check and disable_simulation_robot entry checks + healthy controls
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)
    for mode in entry_modes:
        f_arm = direct_finish_arms[mode]
        s_f = _init_manual_session(f_arm)
        app_f, _ = authorize_controller_sim(f_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0)
        s_f.unlock_controller_sim(app_f)
        before_f = read_controller_settings(f_arm)
        s_f.configure_for_simulation_collision_check()
        f_arm.motion_enable.reset_mock()
        f_arm.set_state.reset_mock()
        if mode == "stop4":
            f_arm.state = 4
        elif mode == "sim_false":
            f_arm.is_simulation_robot = False
        else:
            f_arm.is_simulation_robot = None
        probs = s_f.finish_simulation_collision_check(before_f, settle_timeout_s=0.0)
        assert probs
        assert ("STOP state (4)" if mode == "stop4" else "lost simulation mode") in "; ".join(probs)
        assert f_arm.motion_enable.call_count == 0
        assert f_arm.set_state.call_args_list == [((4,), {})]

        d_arm = direct_disable_arms[mode]
        s_d = _init_manual_session(d_arm)
        app_d, _ = authorize_controller_sim(d_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0)
        s_d.unlock_controller_sim(app_d)
        s_d.configure_for_simulation_collision_check()
        d_arm.motion_enable.reset_mock()
        d_arm.set_state.reset_mock()
        if mode == "stop4":
            d_arm.state = 4
        elif mode == "sim_false":
            d_arm.is_simulation_robot = False
        else:
            d_arm.is_simulation_robot = None
        d_errs = s_d.disable_simulation_robot(simulation_timeout_s=0.0)
        assert d_errs
        assert ("STOP state (4)" if mode == "stop4" else "lost simulation mode") in "; ".join(d_errs)
        assert d_arm.motion_enable.call_count == 0
        assert d_arm.set_state.call_args_list == [((4,), {})]

    s_fok = _init_manual_session(direct_finish_ok)
    app_fok, _ = authorize_controller_sim(
        direct_finish_ok, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    s_fok.unlock_controller_sim(app_fok)
    before_fok = read_controller_settings(direct_finish_ok)
    s_fok.configure_for_simulation_collision_check()
    assert s_fok.finish_simulation_collision_check(before_fok, settle_timeout_s=0.0) == []

    s_dok = _init_manual_session(direct_disable_ok)
    app_dok, _ = authorize_controller_sim(
        direct_disable_ok, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    s_dok.unlock_controller_sim(app_dok)
    s_dok.configure_for_simulation_collision_check()
    assert s_dok.disable_simulation_robot(simulation_timeout_s=0.0) == []


def test_p0_sim_collision_c22_mid_chain_writes_csv_and_preserves_stop(monkeypatch, tmp_path, capsys):
    import csv

    arm = _make_sim_session_mock_arm()
    arm.self_collision_params = [False, 0, [0] * 6]
    moves = {"n": 0}

    def on_move(*_a, **_kw):
        moves["n"] += 1
        # Move 1 = home, Move 2 = pose 0 (PASS), Move 3 = pose 1 (C22 self-collision)
        if moves["n"] == 3:
            arm.error_code = 22
            arm.state = 4
        return 0

    arm.set_servo_angle.side_effect = on_move
    _wire_fake_sdk_session(monkeypatch, arm)

    csv_path = tmp_path / "c22_mid_chain.csv"
    capsys.readouterr()
    rc = dyn_cli.cli_sim_collision_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
            "--poses", "0,1,2", "--report", str(csv_path),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "SUMMARY: 1/3 poses passed, 2 failed" in out
    assert "[CLEANUP ERROR]" not in out
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    assert rows[0]["passed"] == "True"
    assert rows[1]["passed"] == "False" and rows[1]["error_code"] == "22"
    assert rows[2]["passed"] == "False" and rows[2]["error_code"] == "22"
    assert "skipped after self-collision" in rows[2]["message"]
    assert arm.is_simulation_robot is False
    assert arm.state == 4
    assert arm.set_servo_angle.call_count == 3
    stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
    assert [c for c in arm.mock_calls[stop_idx + 1 :] if c[0] in ("motion_enable", "set_state")] == []
    arm.disconnect.assert_called_once()


def test_p0_hardware_pre_motion_error_restores_config_and_snapshot_checks(monkeypatch, tmp_path):
    from ufactory_mujoco.dynamics.session import (
        ControllerConfigSnapshot,
        _capture_controller_snapshot,
        _read_err_warn,
    )

    # 1) _read_err_warn fails closed on non-zero SDK return code
    bad_ew_arm = make_mock_arm_api()
    bad_ew_arm.get_err_warn_code.return_value = (-1, [0, 0])
    with pytest.raises(SafetyGateError, match="failed with SDK code"):
        _read_err_warn(bad_ew_arm)

    # 2) _capture_controller_snapshot drops non-finite fields to None
    nan_arm = make_mock_arm_api()
    nan_arm.tcp_load = [float("nan"), [0.0, 0.0, 0.0]]
    nan_arm.tcp_offset = [0.0, 0.0, float("inf"), 0.0, 0.0, 0.0]
    nan_arm.gravity_direction = [0.0, float("nan"), -1.0]
    snap_nan = _capture_controller_snapshot(nan_arm)
    assert snap_nan.tcp_load is None
    assert snap_nan.tcp_offset is None
    assert snap_nan.gravity_direction is None

    # 3) restore_controller_config reports missing snapshot fields instead of returning []
    arm_none = make_mock_arm_api()
    s_none = _init_manual_session(arm_none)
    s_none._config_snapshot = ControllerConfigSnapshot()
    s_none._modified_dynamics = True
    s_none._modified_tcp_offset = True
    errs_none = s_none.restore_controller_config(preserve_stop=False)
    assert len(errs_none) == 4
    assert all("unrestored" in e for e in errs_none)

    # 4) Pre-motion error after configure_for_dynamics() restores settings via preserve_stop=False
    arm_pre = make_mock_arm_api()
    arm_pre.tcp_load = [0.82, [0.0, 0.0, 48.0]]
    arm_pre.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
    arm_pre.gravity_direction = [0.0, 0.0, -1.0]
    arm_pre.get_report_tau_or_i.return_value = (0, 1)
    arm_pre.motion_enable.return_value = 0
    arm_pre.set_mode.return_value = 0
    arm_pre.set_state.side_effect = lambda s=0, _a=arm_pre: setattr(_a, "state", 2 if int(s) == 0 else int(s)) or 0
    arm_pre.get_state.side_effect = lambda _a=arm_pre: (0, _a.state)
    arm_pre.set_tcp_offset.return_value = 0
    arm_pre.set_gravity_direction.return_value = 0
    arm_pre.set_tcp_load.return_value = 0
    arm_pre.set_report_tau_or_i.return_value = 0
    arm_pre.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    _wire_fake_sdk_session(monkeypatch, arm_pre)
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda _ip: "XI130505L56A01")
    def _boom(*_a, **_kw):
        raise RuntimeError("pre-motion boom")

    monkeypatch.setattr(dyn_cli, "parse_joint_limits", _boom)

    with pytest.raises(RuntimeError, match="pre-motion boom"):
        dyn_cli.cli_hardware_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real",
                "--nominal-model", "--clear-tcp-offset", "--clear-tcp-load", "--poses", "0",
                "--report", str(tmp_path / "pre_motion_err.csv"),
            ]
        )
    arm_pre.set_tcp_offset.assert_any_call([0.0, 0.0, 172.0, 0.0, 0.0, 0.0])
    arm_pre.set_tcp_load.assert_any_call(0.82, [0.0, 0.0, 48.0])
    arm_pre.set_report_tau_or_i.assert_any_call(1)
    arm_pre.disconnect.assert_called_once()


def test_hold_current_only_respects_report_tau_or_i_units(monkeypatch, capsys):
    from ufactory_mujoco.dynamics import ArmDynamics

    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda _ip: "XI130505L56A01")
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    fake_session.arm.get_report_tau_or_i.return_value = (0, 1)

    q = np.zeros(6)
    amps = np.full(6, 0.5)
    torques_nm = np.full(6, 8.0)
    fake_session.get_joint_states.return_value = (q, np.zeros(6), amps)
    fake_session.get_joints_torque.return_value = torques_nm

    g_cur = ArmDynamics("xarm6").gravity(q)
    expected_l2 = float(np.linalg.norm(g_cur - torques_nm))
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **kw: fake_session)

    rc = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--nominal-model", "--poses", "0"]
    )
    assert rc == 0
    out1 = capsys.readouterr().out
    assert "joint_states effort (A)" in out1
    assert f"L2(ref_G - torque) : {expected_l2:.4f} Nm" in out1

    fake_session.get_joints_torque.return_value = None
    rc2 = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--nominal-model", "--poses", "0"]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "L2(ref_G - tau)    : unavailable (report_tau_or_i=1 reports Amps" in out2


def test_p2_batch2_dynamics_analysis_and_validation_fixes(monkeypatch, tmp_path):
    """P2-7..P2-14: FAIL_BIAS selection, profile L2 defaults, unsettled consistency, PD gate, CLI & session."""
    # P2-7: status_reason reports failing small-limit wrist joint (J4), not passing large-limit J2
    lite6 = get_robot_runtime_profile("lite6")
    lite_sim = _sim_sample(6)
    lite_sim = SimDynamicsSample(
        q_actual=lite_sim.q_actual,
        qvel=lite_sim.qvel,
        pd_hold_tau=np.zeros(6),
        actual_dof_force=np.zeros(6),
        mass_matrix=np.eye(6),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )
    tau_real_bias = np.array([0.0, 0.5, 0.0, 0.35, 0.0, 0.0])  # J2 passes (< abs limit), J4 fails (> 0.1365)
    sample_bias = build_dynamics_sample(
        SafePose(name="p", q=np.zeros(6), ee_z_mm=200.0),
        lite_sim,
        runtime_profile=lite6,
        tau_real=tau_real_bias,
        n_real_samples=5,
    )
    assert sample_bias.status == ValidationStatus.FAIL_BIAS
    summary_bias = torque_summary(sample_bias, runtime_profile=lite6)
    assert summary_bias["worst_joint"] == "J2"
    assert summary_bias["status_reason"] == "J4 exceeds torque error limit"

    # P2-8: compare_torques and classify_torque_result use runtime_profile L2 limit when omitted
    vec_l2_12_3 = np.array([5.5, 5.5, 5.5, 5.5, 5.5, 0.0])  # L2 ~ 12.30 > Lite6 11.94 Nm, < xArm6 28.53 Nm
    big_abs = np.full(6, 50.0)
    _, _, l2_lite, ok_lite = compare_torques(
        np.zeros(6), vec_l2_12_3, runtime_profile=lite6, abs_limits=big_abs, rel_limit=10.0
    )
    assert l2_lite > lite6.dynamics.l2_err_limit and not ok_lite
    st_lite = classify_torque_result(
        settled=True,
        saturated=False,
        tau_real=vec_l2_12_3,
        abs_err=vec_l2_12_3,
        rel_err=np.zeros(6),
        l2_err=l2_lite,
        runtime_profile=lite6,
        abs_limits=big_abs,
    )
    assert st_lite == ValidationStatus.FAIL_MODEL

    # P2-9: real_settled=False sets sample.settled=False and avoids contradictory settled=True on NOT_SETTLED
    sample_unsettled = build_dynamics_sample(
        SafePose(name="p", q=np.zeros(6), ee_z_mm=200.0),
        _sim_sample(6),
        runtime_profile=get_robot_runtime_profile("xarm6"),
        tau_real=np.zeros(6),
        n_real_samples=5,
        skip_reason="not settled",
        real_settled=False,
    )
    assert sample_unsettled.status == ValidationStatus.NOT_SETTLED
    assert sample_unsettled.settled is False

    # P2-10: evaluate_pd_hold_gate blocks bypass if non-saturated joints exceed pos/vel tolerances or all saturated
    runtime5 = get_robot_runtime_profile("xarm5")
    target5 = np.deg2rad([90.0, -90.0, -60.0, 160.0, -90.0])
    q_act_bad_nonsat = target5.copy()
    q_act_bad_nonsat[3] -= 0.08  # J4 saturated tracking error
    q_act_bad_nonsat[1] += 0.08  # non-saturated J2 exceeds POS_ERR_TOL (0.05)
    j4_eff = float(runtime5.arm.effort_limits[3])
    bad_pos_sample = SimDynamicsSample(
        q_actual=q_act_bad_nonsat,
        qvel=np.zeros(5),
        pd_hold_tau=np.array([0.0, 5.0, -2.0, j4_eff, 0.0]),
        actual_dof_force=np.zeros(5),
        mass_matrix=np.eye(5),
        settled=False,
        saturated=True,
        pos_err=0.08,
        vel_mag=0.0,
    )
    ref5 = create_autospec(MujocoRneaReference, instance=True)
    ref5.gravity.return_value = np.array([0.0, 5.0, -2.0, -0.5, 0.0])
    assert evaluate_pd_hold_gate(bad_pos_sample, target5, runtime_profile=runtime5, reference=ref5).block_hardware

    q_act_sat_ok = target5.copy()
    q_act_sat_ok[3] -= 0.08
    bad_vel_sample = SimDynamicsSample(
        q_actual=q_act_sat_ok,
        qvel=np.array([0.2, 0.0, 0.0, 0.0, 0.0]),  # non-saturated J1 moving > VEL_TOL (0.01)
        pd_hold_tau=np.array([0.0, 5.0, -2.0, j4_eff, 0.0]),
        actual_dof_force=np.zeros(5),
        mass_matrix=np.eye(5),
        settled=False,
        saturated=True,
        pos_err=0.08,
        vel_mag=0.2,
    )
    assert evaluate_pd_hold_gate(bad_vel_sample, target5, runtime_profile=runtime5, reference=ref5).block_hardware

    # P2-12: strict-static-layers requires --strict-static, rejects typos; NaN tcp_load fails closed;
    # PreMotionCheckError(step_index>=2) sets motion_started=True
    with pytest.raises(ValueError, match="Unknown static layer"):
        parse_strict_static_layers("l2a,typo_layer")
    with pytest.raises(ValueError, match="non-empty"):
        parse_strict_static_layers("   ")
    with pytest.raises(SystemExit) as exc_layers:
        dyn_cli.cli_hardware_check(["--robot", "xarm6", "--dry-run", "--strict-static-layers", "l2a"])
    assert exc_layers.value.code == 2

    bad_load_session = make_mock_real_session()
    bad_load_session.arm.tcp_load = [float("nan"), [0.0, 0.0, 0.0]]
    bad_load_session.arm.tcp_offset = [0.0] * 6
    args_pre = SimpleNamespace(
        robot="xarm6",
        clear_tcp_load=True,
        clear_tcp_offset=True,
    )
    assert dyn_cli._validate_hardware_preconditions(bad_load_session, args_pre, [], np.zeros(6)) is False

    # P2-12 step_index >= 2 sets motion_started=True inside _sample_hardware_poses
    from ufactory_mujoco.dynamics.session import PreMotionCheckError
    sess_step2 = make_mock_real_session()
    sess_step2.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    sess_step2.sample_at_hold.side_effect = PreMotionCheckError("way2 drift", step_index=2)
    pose0 = SafePose(name="0", q=np.zeros(6), ee_z_mm=300.0)
    monkeypatch.setattr(dyn_cli, "_hardware_path_reasons_by_waypoint", lambda **_kw: [])
    motion_started, aborted = dyn_cli._sample_hardware_poses(
        session=sess_step2,
        ctx=SimpleNamespace(joint_dynamics=None),
        safe_poses=[pose0],
        sim_data={"0": _sim_sample(6)},
        runtime=get_robot_runtime_profile("xarm6"),
        reference=None,
        args=SimpleNamespace(
            repeats=1,
            z_min_mm=50.0,
            move_strategy="axis-sequential",
            speed=0.3,
            sample_duration=0.1,
            sample_poll=0.05,
            torque_source="estimated",
        ),
        joint_lower=np.full(6, -3.14),
        joint_upper=np.full(6, 3.14),
        motion_error_cls=RuntimeError,
        results=[],
    )
    assert motion_started is True and aborted is True

    # P2-13: primary_exc still records physical drift in cleanup_errors
    arm_drift = _make_sim_session_mock_arm()
    drift_after = [0.05, 0.0, 0.0, 0.0, 0.0, 0.0]
    # Start physical at 0, simulate physical jump after sim exits
    call_cnt = {"n": 0}
    def get_states_jump(**_kw):
        call_cnt["n"] += 1
        if call_cnt["n"] == 1:
            return (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
        return (0, [list(drift_after), [0.0] * 6, [0.0] * 6])
    arm_drift.get_joint_states.side_effect = get_states_jump
    arm_drift.set_servo_angle.return_value = 11
    _wire_fake_sdk_session(monkeypatch, arm_drift)
    with pytest.raises(RobotMotionError) as exc_drift:
        dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0", "--report", str(tmp_path / "drift_exc.csv"),
            ]
        )
    assert any("physical joint drift" in e for e in getattr(exc_drift.value, "cleanup_errors", []))

    # P2-14: _check_config_code rejects None
    from ufactory_mujoco.dynamics.session import _check_config_code
    with pytest.raises(RuntimeError, match="failed with code None"):
        _check_config_code("set_tcp_offset", None)


def test_h1_ensure_ready_requires_authorization_and_sim_checks(monkeypatch):
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    # 1) Read-only session cannot trigger motion_enable / set_mode / set_state via ensure_ready()
    ro_arm = _make_sim_session_mock_arm()
    ro_session = _init_manual_session(ro_arm)
    with pytest.raises(SafetyGateError, match="read-only"):
        ro_session.ensure_ready()
    ro_arm.motion_enable.assert_not_called()
    ro_arm.set_mode.assert_not_called()
    ro_arm.set_state.assert_not_called()

    # 2) Wrong-robot approval is rejected before enabling
    wrong_arm = _make_sim_session_mock_arm()
    wrong_arm.axis = 7
    wrong_arm.device_type = 7
    wrong_arm.get_robot_sn.return_value = (0, "XS130502F56A0C")
    wrong_session = _init_manual_session(wrong_arm, dof=6)
    wrong_app = authorize_dynamics_hardware_check(wrong_arm, robot="xarm7", confirm_real=True)
    with pytest.raises(SafetyGateError, match="does not match session"):
        wrong_session.unlock_motion(wrong_app)
    wrong_sim_app, _ = authorize_controller_sim(
        wrong_arm, robot="xarm7", confirm_controller_sim=True, stillness_window_s=0.0
    )
    with pytest.raises(SafetyGateError, match="does not match session"):
        wrong_session.unlock_controller_sim(wrong_sim_app)

    # 3) Simulation-only session requires active simulation mode on public ensure_ready()
    sim_arm = _make_sim_session_mock_arm()
    sim_arm.is_simulation_robot = False
    sim_session = _init_manual_session(sim_arm)
    sim_app, _ = authorize_controller_sim(
        sim_arm, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    sim_session.unlock_controller_sim(sim_app)
    with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
        sim_session.ensure_ready()
    sim_arm.motion_enable.assert_not_called()
    sim_arm.set_mode.assert_not_called()
    sim_arm.set_state.assert_not_called()

    # Authorized sim-collision lifecycle can transition into and out of simulation mode
    before = _make_sim_session_mock_arm()
    del before
    from ufactory_mujoco.dynamics.session import read_controller_settings

    snap_before = read_controller_settings(sim_arm)
    sim_session.configure_for_simulation_collision_check(simulation_timeout_s=0.0, self_collision_timeout_s=0.0)
    assert sim_arm.is_simulation_robot is True
    # Public ensure_ready succeeds while simulation is active, and fails if simulation drops
    sim_session.ensure_ready()
    sim_arm.is_simulation_robot = False
    with pytest.raises(SafetyGateError, match="not in confirmed simulation mode"):
        sim_session.ensure_ready()
    sim_arm.is_simulation_robot = True
    assert sim_session.finish_simulation_collision_check(snap_before, settle_timeout_s=0.0) == []

    # 4) STOP latch blocks re-enable unless allow_stop=True, and authorized recovery works
    hw_arm = _make_sim_session_mock_arm()
    hw_session = _init_manual_session(hw_arm)
    hw_session.unlock_motion(authorize_dynamics_hardware_check(hw_arm, robot="xarm6", confirm_real=True))
    hw_session.ensure_ready()
    hw_session.stop()
    with pytest.raises(SafetyGateError, match="STOP state"):
        hw_session.ensure_ready()
    hw_session._stopped = False
    hw_session.ensure_ready(allow_stop=True)
    assert hw_arm.state == 2


def test_h1_legacy_ab_scripts_pause_hardware_motion(monkeypatch, capsys, tmp_path):
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    tool_ab = root / "dev" / "dyn" / "run_s1_tool_ab.py"
    hw_ab = root / "dev" / "dyn" / "run_xarm6_s1_hardware_ab.py"
    if not (tool_ab.is_file() and hw_ab.is_file()):
        pytest.skip("dev/dyn legacy A/B scripts not present in clean checkout")

    monkeypatch.setattr(
        "ufactory_mujoco.dynamics.session.RealRobotSession",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not connect")),
    )

    def _load_mod(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    mod_tool = _load_mod("_test_run_s1_tool_ab", tool_ab)
    rc_tool = mod_tool.main(
        [
            "--robot", "xarm5",
            "--ip", "192.0.2.1",
            "--calibration", str(tmp_path / "xarm5_kinematics_TEST05.yaml"),
            "--confirm-real",
        ]
    )
    err_tool = capsys.readouterr().err
    assert rc_tool == 2
    assert "paused" in err_tool.lower()
    assert "dynamics-hardware-check" in err_tool

    mod_hw = _load_mod("_test_run_xarm6_s1_hw_ab", hw_ab)
    rc_hw = mod_hw.main(["--stage", "smoke", "--ip", "192.0.2.1", "--confirm-real"])
    err_hw = capsys.readouterr().err
    assert rc_hw == 2
    assert "paused" in err_hw.lower()
    assert "dynamics-hardware-check" in err_hw


def test_m3_hold_current_only_skips_sim_samples(monkeypatch):
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    monkeypatch.setattr(
        dyn_cli,
        "_run_sim_samples",
        lambda *_a, **_kw: pytest.fail("--hold-current-only must not call _run_sim_samples"),
    )
    fake_session = make_mock_real_session()
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.get_joints_torque.return_value = np.zeros(6)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **kw: fake_session)

    rc = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--nominal-model", "--poses", "0"]
    )
    assert rc == 0
    fake_session.disconnect.assert_called_once()


def test_m3_session_settings_and_snapshot_share_low_level_readers():
    from types import SimpleNamespace
    from ufactory_mujoco.dynamics.session import (
        _capture_controller_snapshot,
        read_controller_settings,
    )

    class _TrapArm:
        def __init__(self, *, tau_res):
            self.tcp_load = [1.0, [0.0, 0.0, 20.0]]
            self.tcp_offset = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0]
            self.gravity_direction = [0.0, 0.0, -1.0]
            self.self_collision_params = [1]
            self._tau_res = tau_res

        def get_report_tau_or_i(self):
            return self._tau_res

        @property
        def is_simulation_robot(self):
            raise AssertionError("_capture_controller_snapshot must not read is_simulation_robot")

    # _capture_controller_snapshot never touches is_simulation_robot and parses nested/list fields
    arm_trap = _TrapArm(tau_res=(0, 1))
    snap = _capture_controller_snapshot(arm_trap)
    assert snap.tcp_load == (1.0, [0.0, 0.0, 20.0])
    assert snap.tcp_offset == [1.0, 2.0, 3.0, 0.0, 0.0, 0.0]
    assert snap.gravity_direction == [0.0, 0.0, -1.0]
    assert snap.report_tau_or_i == 1
    assert snap.self_collision_detection is True

    # Both reject bool report_tau_or_i / unreadable values identically
    bad_tau = SimpleNamespace(
        tcp_load=[0.5, "bad"],
        tcp_offset=[0.0, 0.0],
        gravity_direction=[0.0, float("nan"), -1.0],
        self_collision_params=[True],
        is_simulation_robot=False,
        get_report_tau_or_i=lambda: (0, True),
    )
    settings_bad = read_controller_settings(bad_tau)
    snap_bad = _capture_controller_snapshot(bad_tau)
    assert settings_bad.report_tau_or_i is None and snap_bad.report_tau_or_i is None
    assert settings_bad.tcp_load is None and snap_bad.tcp_load is None
    assert settings_bad.tcp_offset == (0.0, 0.0) and snap_bad.tcp_offset is None
    assert settings_bad.gravity_direction is None and snap_bad.gravity_direction is None
    assert settings_bad.self_collision_detection is True and snap_bad.self_collision_detection is True
    assert settings_bad.simulation_robot is False

    # Normal flat vs nested comparison/restore representation
    good_arm = SimpleNamespace(
        tcp_load=[0.82, [1.0, 2.0, 3.0]],
        tcp_offset=[0.0, 0.0, 50.0, 0.0, 0.0, 0.0],
        gravity_direction=[0.0, 0.0, -1.0],
        self_collision_params=[0],
        is_simulation_robot=True,
        get_report_tau_or_i=lambda: (False, 1),
    )
    settings_good = read_controller_settings(good_arm)
    snap_good = _capture_controller_snapshot(good_arm)
    assert settings_good.tcp_load == (0.82, 1.0, 2.0, 3.0)
    assert snap_good.tcp_load == (0.82, [1.0, 2.0, 3.0])
    # Code False (bool) rejected strictly in _read_report_tau_or_i
    assert settings_good.report_tau_or_i is None and snap_good.report_tau_or_i is None
    assert settings_good.self_collision_detection is False and snap_good.self_collision_detection is False
    assert settings_good.simulation_robot is True


def test_uncertain_motion_outcome_stops_and_preserves_stop_without_restoring_config(
    monkeypatch, tmp_path
):
    """Issue 3: post-command uncertain failures stop and skip config restore; pre-motion failures still restore."""
    from ufactory_mujoco.dynamics.session import ControllerConfigSnapshot

    def _make_configured_arm():
        arm = make_mock_arm_api()
        arm.tcp_load = [0.82, [0.0, 0.0, 48.0]]
        arm.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
        arm.gravity_direction = [0.0, 0.0, -1.0]
        arm.self_collision_params = [False, 0, [0] * 6]
        arm.get_report_tau_or_i.return_value = (0, 1)
        arm.get_joints_torque.return_value = (0, [0.0] * 7)
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0
        arm.set_tcp_offset.return_value = 0
        arm.set_gravity_direction.return_value = 0
        arm.set_tcp_load.return_value = 0
        arm.set_report_tau_or_i.return_value = 0
        arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
        arm.get_joint_states.return_value = (0, [[0.0] * 7, [0.0] * 7, [0.0] * 7])
        arm.set_state.side_effect = lambda s=0, _a=arm: setattr(_a, "state", 2 if int(s) == 0 else int(s)) or 0
        arm.get_state.side_effect = lambda _a=arm: (0, _a.state)
        return arm

    # Pre-create all autospec arms before _wire_fake_sdk_session replaces xarm.wrapper.XArmAPI.
    mode_arms = {m: _make_configured_arm() for m in ("oserror", "runtimeerror", "ret_neg1")}
    arm_pre = _make_configured_arm()
    arm_rh = _make_configured_arm()
    arm_moving = _make_configured_arm()

    # 1) Sampling failures after issuing set_servo_angle (state=1): OSError, RuntimeError, return -1
    for mode, arm in mode_arms.items():

        def _fail_servo(*_a, _arm=arm, _m=mode, **_kw):
            _arm.state = 1
            if _m == "oserror":
                raise OSError("socket timeout during set_servo_angle")
            if _m == "runtimeerror":
                raise RuntimeError("sdk runtime error during set_servo_angle")
            return -1

        arm.set_servo_angle.side_effect = _fail_servo
        _wire_fake_sdk_session(monkeypatch, arm)
        monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda _ip: "XI130505L56A01")

        cli_args = [
            "--robot", "xarm6",
            "--ip", "192.0.2.1",
            "--confirm-real",
            "--nominal-model",
            "--clear-tcp-offset",
            "--clear-tcp-load",
            "--poses", "0",
            "--report", str(tmp_path / f"uncertain_{mode}.csv"),
        ]
        if mode == "oserror":
            with pytest.raises(OSError, match="socket timeout"):
                dyn_cli.cli_hardware_check(cli_args)
        else:
            rc = dyn_cli.cli_hardware_check(cli_args)
            assert rc == 1

        servo_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_servo_angle")
        post_calls = arm.mock_calls[servo_idx + 1 :]
        assert ("set_state", (4,)) in [(c[0], c[1]) for c in post_calls]
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        post_stop_names = [c[0] for c in arm.mock_calls[stop_idx + 1 :]]
        for forbidden in (
            "set_state",
            "motion_enable",
            "set_mode",
            "set_gravity_direction",
            "set_tcp_load",
            "set_tcp_offset",
            "set_report_tau_or_i",
        ):
            assert forbidden not in post_stop_names, f"{mode}: unexpected {forbidden} after STOP"
        assert arm.state == 4
        arm.disconnect.assert_called_once()

    # 2) Pre-motion drift before ensure_ready (step_index=None) still restores controller config
    reads_pre = {"n": 0}

    def _pre_drift(**_kw):
        reads_pre["n"] += 1
        # Drift between initial read and move_to pre-ready start check (before ensure_ready)
        if reads_pre["n"] >= 2:
            return (0, [[0.5, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0] * 6, [0.0] * 6])
        return (0, [[0.0] * 6, [0.0] * 6, [0.0] * 6])

    arm_pre.get_joint_states.side_effect = _pre_drift
    _wire_fake_sdk_session(monkeypatch, arm_pre)
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda _ip: "XI130505L56A01")
    rc_pre = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6",
            "--ip", "192.0.2.1",
            "--confirm-real",
            "--nominal-model",
            "--clear-tcp-offset",
            "--clear-tcp-load",
            "--poses", "0",
            "--report", str(tmp_path / "pre_motion_drift.csv"),
        ]
    )
    assert rc_pre == 1
    arm_pre.set_servo_angle.assert_not_called()
    assert not any(c[0] == "set_state" and c[1] == (4,) for c in arm_pre.mock_calls)
    arm_pre.set_tcp_offset.assert_any_call([0.0, 0.0, 172.0, 0.0, 0.0, 0.0])
    arm_pre.set_gravity_direction.assert_any_call([0.0, 0.0, -1.0])
    arm_pre.set_tcp_load.assert_any_call(0.82, [0.0, 0.0, 48.0])
    arm_pre.set_report_tau_or_i.assert_any_call(1)
    arm_pre.disconnect.assert_called_once()

    # 3) return_home motion failure stops and skips config restore
    rh_moves = {"n": 0}

    def _rh_fail(*_a, **_kw):
        rh_moves["n"] += 1
        if rh_moves["n"] >= 2:
            arm_rh.state = 1
            return -1
        return 0

    arm_rh.set_servo_angle.side_effect = _rh_fail
    _wire_fake_sdk_session(monkeypatch, arm_rh)
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda _ip: "XI130505L56A01")
    rc_rh = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6",
            "--ip", "192.0.2.1",
            "--confirm-real",
            "--nominal-model",
            "--clear-tcp-offset",
            "--clear-tcp-load",
            "--sample-duration", "0.05",
            "--poses", "0",
            "--report", str(tmp_path / "return_home_uncertain.csv"),
        ]
    )
    assert rc_rh == 1
    stop_rh_idx = max(i for i, c in enumerate(arm_rh.mock_calls) if c[0] == "set_state" and c[1] == (4,))
    assert not any(
        c[0] in ("set_state", "set_gravity_direction", "set_tcp_load", "set_tcp_offset", "set_report_tau_or_i")
        for c in arm_rh.mock_calls[stop_rh_idx + 1 :]
    )
    assert arm_rh.state == 4
    arm_rh.disconnect.assert_called_once()

    # 4) Direct restore_controller_config refuses when controller is still in motion (state=1)
    arm_moving.state = 1
    s_moving = _init_manual_session(arm_moving)
    s_moving._config_snapshot = ControllerConfigSnapshot(
        tcp_load=(0.82, [0.0, 0.0, 48.0]),
        tcp_offset=[0.0, 0.0, 172.0, 0.0, 0.0, 0.0],
        gravity_direction=[0.0, 0.0, -1.0],
        report_tau_or_i=1,
    )
    s_moving._modified_dynamics = True
    s_moving._modified_tcp_offset = True
    errs_moving = s_moving.restore_controller_config(preserve_stop=False)
    assert any("still in motion (state=1)" in e for e in errs_moving)
    assert any("unrestored tcp_offset" in e for e in errs_moving)
    arm_moving.set_tcp_offset.assert_not_called()
    arm_moving.set_gravity_direction.assert_not_called()
    arm_moving.set_tcp_load.assert_not_called()
    arm_moving.set_report_tau_or_i.assert_not_called()
    arm_moving.set_state.assert_not_called()


def test_h01_sim_collision_axis_sequential_and_return_to_physical_pose(monkeypatch, tmp_path):
    """H01: controller sim reads virtual servo angles (not stationary physical encoders)."""
    arm = _make_sim_session_mock_arm()
    arm2 = _make_sim_session_mock_arm()

    def _track_virtual(*_a, angle=None, _arm=arm, **_kw):
        if angle is not None:
            target = _arm._virtual_q if _arm.is_simulation_robot else _arm._physical_q
            target[: len(angle)] = list(angle)
        return 0

    arm.set_servo_angle.side_effect = _track_virtual
    with monkeypatch.context() as mp:
        _wire_fake_sdk_session(mp, arm)
        csv_path = tmp_path / "h01_axis_seq.csv"
        rc = dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0,1", "--move-strategy", "axis-sequential",
                "--report", str(csv_path),
            ]
        )
    assert rc == 0
    assert csv_path.is_file()
    configs = dict(dynamics_default_configs("xarm6"))
    q0 = np.asarray(configs["0"], dtype=np.float64)
    q1 = np.asarray(configs["1"], dtype=np.float64)
    sent_angles = [np.asarray(c.kwargs["angle"], dtype=np.float64) for c in arm.set_servo_angle.call_args_list]
    assert len(sent_angles) == 12
    # First waypoint of pose 1 must keep pose 0's J2..J6 instead of reverting to stationary physical [0]*6.
    np.testing.assert_allclose(sent_angles[6], [q1[0], q0[1], q0[2], q0[3], q0[4], q0[5]])
    np.testing.assert_allclose(arm._physical_q, [0.0] * 7)

    # Moving virtual arm away from physical pose and then back to physical pose must NOT skip as a no-op.
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)
    arm2.self_collision_params = [True, 0, [0] * 6]
    live_err2 = {"err": 0}
    arm2.get_err_warn_code.side_effect = lambda: (0, [live_err2["err"], 0])
    s2 = _init_manual_session(arm2)
    sim_app2, _ = authorize_controller_sim(
        arm2, robot="xarm6", confirm_controller_sim=True, stillness_window_s=0.0
    )
    s2.unlock_controller_sim(sim_app2)
    arm2.is_simulation_robot = True
    s2._sim_collision_active = True
    s2._sim_collision_sim_requested = True

    moves2 = {"n": 0}

    def on_move_back(*_a, angle=None, **_kw):
        moves2["n"] += 1
        if angle is not None:
            arm2._virtual_q[: len(angle)] = list(angle)
        if moves2["n"] == 2:
            live_err2["err"] = 22
            arm2.state = 4
            return 1
        return 0

    arm2.set_servo_angle.side_effect = on_move_back
    chain = dyn_cli.run_sim_collision_chain(
        s2,
        [
            ("away", np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0])),
            ("back_to_physical", np.zeros(6)),
            ("after_collision", np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])),
        ],
        speed_rad_s=0.5,
        move_strategy="axis-sequential",
    )
    assert moves2["n"] == 2
    assert [r.passed for r in chain] == [True, False, False]
    assert chain[1].error_code == 22
    assert chain[2].error_code == 22
    assert "skipped after self-collision" in chain[2].message


def test_h02_sim_collision_sdk_c22_error_codes_delayed_attr_and_pre_homing(monkeypatch, tmp_path, capsys):
    """H02: live get_err_warn_code resolves C22 even when SDK returns 1/-9 and arm.error_code lags."""
    import csv

    ret_arms = {sdk_ret: _make_sim_session_mock_arm() for sdk_ret in (1, -9)}
    arm_lag = _make_sim_session_mock_arm()
    arm_non_c22 = _make_sim_session_mock_arm()
    home_arms = {rv: _make_sim_session_mock_arm() for rv in (1, 0)}

    # 1) Pose collision returning APIState.HAS_ERROR=1 or EMERGENCY_STOP=-9 with lagging arm.error_code=0
    for sdk_ret, arm in ret_arms.items():
        live_err = {"err": 0}
        arm.get_err_warn_code.side_effect = lambda _le=live_err: (0, [_le["err"], 0])
        moves = {"n": 0}

        def on_move(*_a, angle=None, _arm=arm, _m=moves, _le=live_err, _ret=sdk_ret, **_kw):
            _m["n"] += 1
            if angle is not None and _arm.is_simulation_robot:
                _arm._virtual_q[: len(angle)] = list(angle)
            if _m["n"] == 3:
                _le["err"] = 22
                _arm.error_code = 0  # async port 30002 report cache not yet updated
                _arm.state = 4
                return _ret
            return 0

        arm.set_servo_angle.side_effect = on_move
        with monkeypatch.context() as mp:
            _wire_fake_sdk_session(mp, arm)
            csv_path = tmp_path / f"h02_ret_{sdk_ret}.csv"
            capsys.readouterr()
            rc = dyn_cli.cli_sim_collision_check(
                [
                    "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                    "--poses", "0,1,2", "--report", str(csv_path),
                ]
            )
        out = capsys.readouterr().out
        assert rc == 1
        assert "[CLEANUP ERROR]" not in out
        assert csv_path.is_file()
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert [r["pose"] for r in rows] == ["0", "1", "2"]
        assert rows[0]["passed"] == "True"
        assert rows[1]["passed"] == "False" and rows[1]["error_code"] == "22"
        assert rows[2]["passed"] == "False" and rows[2]["error_code"] == "22"
        assert "skipped after self-collision" in rows[2]["message"]
        assert arm.state == 4
        assert arm.is_simulation_robot is False
        stop_idx = max(i for i, c in enumerate(arm.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        assert [c for c in arm.mock_calls[stop_idx + 1 :] if c[0] in ("motion_enable", "set_state")] == []

    # 2) Direct return=0 + STOP(4) with lagging arm.error_code=0 while get_err_warn_code reports 22
    live_err_lag = {"err": 0}
    arm_lag.get_err_warn_code.side_effect = lambda: (0, [live_err_lag["err"], 0])
    moves_lag = {"n": 0}

    def on_move_lag(*_a, angle=None, **_kw):
        moves_lag["n"] += 1
        if angle is not None:
            arm_lag._virtual_q[: len(angle)] = list(angle)
        if moves_lag["n"] == 2:
            live_err_lag["err"] = 22
            arm_lag.error_code = 0
            arm_lag.state = 4
        return 0

    arm_lag.set_servo_angle.side_effect = on_move_lag
    with monkeypatch.context() as mp:
        _wire_fake_sdk_session(mp, arm_lag)
        csv_lag = tmp_path / "h02_lag.csv"
        capsys.readouterr()
        rc_lag = dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0,1", "--report", str(csv_lag),
            ]
        )
    assert rc_lag == 1
    assert "[CLEANUP ERROR]" not in capsys.readouterr().out
    with csv_lag.open("r", encoding="utf-8", newline="") as fh:
        rows_lag = list(csv.DictReader(fh))
    assert rows_lag[0]["error_code"] == "22"
    assert rows_lag[1]["error_code"] == "22"
    assert "skipped after self-collision" in rows_lag[1]["message"]

    # 3) Non-C22 RobotMotionError aborts chain cleanly and writes partial CSV
    live_non_c22 = {"err": 0}
    arm_non_c22.get_err_warn_code.side_effect = lambda: (0, [live_non_c22["err"], 0])
    moves_non = {"n": 0}

    def on_move_non_c22(*_a, angle=None, **_kw):
        moves_non["n"] += 1
        if angle is not None:
            arm_non_c22._virtual_q[: len(angle)] = list(angle)
        if moves_non["n"] == 3:
            live_non_c22["err"] = 19
            arm_non_c22.state = 4
            return 1
        return 0

    arm_non_c22.set_servo_angle.side_effect = on_move_non_c22
    with monkeypatch.context() as mp:
        _wire_fake_sdk_session(mp, arm_non_c22)
        csv_non = tmp_path / "h02_non_c22.csv"
        rc_non = dyn_cli.cli_sim_collision_check(
            [
                "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                "--poses", "0,1,2", "--report", str(csv_non),
            ]
        )
    assert rc_non == 1
    with csv_non.open("r", encoding="utf-8", newline="") as fh:
        rows_non = list(csv.DictReader(fh))
    assert [r["pose"] for r in rows_non] == ["0", "1"]
    assert rows_non[0]["passed"] == "True"
    assert rows_non[1]["passed"] == "False" and rows_non[1]["error_code"] == "19"

    # 4) Pre-homing C22 (both sdk_ret=1 and return=0+STOP) writes __home__ + skipped poses CSV without crashing
    for case_idx, (ret_val, arm_home) in enumerate(home_arms.items()):
        arm_home._physical_q[:6] = [0.2, 0.0, 0.0, 0.0, 0.0, 0.0]
        live_home = {"err": 0}
        arm_home.get_err_warn_code.side_effect = lambda _lh=live_home: (0, [_lh["err"], 0])

        def on_home_c22(*_a, _ah=arm_home, _lh=live_home, _rv=ret_val, **_kw):
            _lh["err"] = 22
            _ah.error_code = 0
            _ah.state = 4
            return _rv

        arm_home.set_servo_angle.side_effect = on_home_c22
        with monkeypatch.context() as mp:
            _wire_fake_sdk_session(mp, arm_home)
            csv_home = tmp_path / f"h02_prehome_{case_idx}.csv"
            capsys.readouterr()
            rc_home = dyn_cli.cli_sim_collision_check(
                [
                    "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-controller-sim",
                    "--poses", "0,1", "--report", str(csv_home),
                ]
            )
        assert rc_home == 1
        assert "[CLEANUP ERROR]" not in capsys.readouterr().out
        with csv_home.open("r", encoding="utf-8", newline="") as fh:
            rows_home = list(csv.DictReader(fh))
        assert [r["pose"] for r in rows_home] == ["__home__", "0", "1"]
        assert all(r["passed"] == "False" and r["error_code"] == "22" for r in rows_home)
        assert "pre-homing" in rows_home[1]["message"]
        assert arm_home.state == 4
        assert arm_home.is_simulation_robot is False
        stop_idx_h = max(i for i, c in enumerate(arm_home.mock_calls) if c[0] == "set_state" and c[1] == (4,))
        assert [c for c in arm_home.mock_calls[stop_idx_h + 1 :] if c[0] in ("motion_enable", "set_state")] == []


def test_h04_session_latches_stop_on_initial_enable_window_and_aborts_restore(monkeypatch):
    """H04: initial enable-window STOP latches _stopped; restore aborts without clearing STOP via gravity/load."""
    from ufactory_mujoco.dynamics.session import ControllerConfigSnapshot

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    # A1) Initial ensure_ready() failing during 0.5s ready settle window latches _stopped=True
    arm_win = make_mock_arm_api()
    arm_win.state = 4
    arm_win.motion_enable.return_value = 0
    arm_win.set_mode.return_value = 0
    arm_win.set_state.side_effect = lambda s=0: setattr(arm_win, "state", 4) or 0
    arm_win.get_state.side_effect = lambda: (0, arm_win.state)
    s_win = _init_manual_session(arm_win)
    s_win.unlock_motion(authorize_dynamics_hardware_check(arm_win, robot="xarm6", confirm_real=True))
    with pytest.raises(SafetyGateError, match="did not enter ready state"):
        s_win.ensure_ready()
    assert s_win._stopped is True
    arm_win.set_state.reset_mock()
    arm_win.motion_enable.reset_mock()
    with pytest.raises(SafetyGateError, match="STOP state"):
        s_win.ensure_ready()
    arm_win.set_state.assert_not_called()
    arm_win.motion_enable.assert_not_called()

    # A2) Initial ensure_ready() failing in set_mode() stops controller and latches _stopped=True
    arm_mode = make_mock_arm_api()
    arm_mode.state = 4
    arm_mode.motion_enable.return_value = 0
    arm_mode.set_mode.return_value = -1
    arm_mode.set_state.side_effect = lambda s=0: setattr(arm_mode, "state", int(s)) or 0
    arm_mode.get_state.side_effect = lambda: (0, arm_mode.state)
    s_mode = _init_manual_session(arm_mode)
    s_mode.unlock_motion(authorize_dynamics_hardware_check(arm_mode, robot="xarm6", confirm_real=True))
    with pytest.raises(SafetyGateError, match="set_mode\\(0\\) failed"):
        s_mode.ensure_ready()
    assert s_mode._stopped is True
    arm_mode.set_state.reset_mock()
    with pytest.raises(SafetyGateError, match="STOP state"):
        s_mode.ensure_ready()
    arm_mode.set_state.assert_not_called()

    # B) restore_controller_config() stops immediately if ensure_ready fails after set_tcp_offset
    arm_res = make_mock_arm_api()
    arm_res.state = 2
    arm_res.motion_enable.return_value = 0
    arm_res.set_mode.return_value = 0
    arm_res.set_tcp_offset.return_value = 0
    arm_res.set_gravity_direction.side_effect = lambda *_a, **_kw: setattr(arm_res, "state", 5) or 0
    arm_res.set_tcp_load.return_value = 0
    arm_res.set_report_tau_or_i.return_value = 0
    set_state_calls: list[int] = []

    def _res_set_state(s=0):
        set_state_calls.append(int(s))
        arm_res.state = 4  # firmware enters STOP when trying to re-ready after set_tcp_offset
        return 0

    arm_res.set_state.side_effect = _res_set_state
    arm_res.get_state.side_effect = lambda: (0, arm_res.state)

    s_res = _init_manual_session(arm_res)
    s_res.unlock_motion(authorize_dynamics_hardware_check(arm_res, robot="xarm6", confirm_real=True))
    s_res._config_snapshot = ControllerConfigSnapshot(
        tcp_load=(0.82, [0.0, 0.0, 48.0]),
        tcp_offset=[0.0, 0.0, 172.0, 0.0, 0.0, 0.0],
        gravity_direction=[0.0, 0.0, -1.0],
        report_tau_or_i=1,
    )
    s_res._modified_tcp_offset = True
    s_res._modified_dynamics = True
    errs = s_res.restore_controller_config(preserve_stop=False)
    assert s_res._stopped is True
    assert s_res._modified_dynamics is True
    assert any("ensure_ready after set_tcp_offset failed" in e for e in errs)
    assert any("aborted remaining controller config restore" in e for e in errs)
    assert any("unrestored gravity_direction" in e for e in errs)
    assert any("unrestored tcp_load" in e for e in errs)
    assert any("unrestored report_tau_or_i" in e for e in errs)
    arm_res.set_gravity_direction.assert_not_called()
    arm_res.set_tcp_load.assert_not_called()
    arm_res.set_report_tau_or_i.assert_not_called()
    assert set_state_calls[-1] == 4
    assert 0 not in set_state_calls[set_state_calls.index(4) :]


def test_dynamics_cli_no_calibration_alias_and_mutual_exclusion(monkeypatch, tmp_path):
    """dynamics-hardware-check and dynamics-sim-check accept --no-calibration and reject conflicts."""
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda _ip: SYNTHETIC_XARM6_SN)
    fake_session = make_mock_real_session()
    fake_session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    fake_session.arm.get_report_tau_or_i.return_value = (0, 0)
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    fake_session.get_joints_torque.return_value = np.zeros(6)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **kw: fake_session)

    rc_hw = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only", "--no-calibration", "--poses", "0"]
    )
    assert rc_hw == 0

    rc_sim = dyn_cli.cli_sim_check(
        ["--robot", "xarm6", "--no-calibration", "--random-count", "0"]
    )
    assert rc_sim == 0

    calib_yaml = write_synthetic_calibration_yaml(tmp_path, "xarm6", serial_number=SYNTHETIC_XARM6_SN)
    for bad_flag in ("--no-calibration", "--nominal-model"):
        for conflict_args in (["--kinematics-yaml", str(calib_yaml)], ["--kinematics-suffix", "TEST06"]):
            with pytest.raises(SystemExit) as exc_hw:
                dyn_cli.cli_hardware_check(
                    [
                        "--robot", "xarm6", "--ip", "192.0.2.1", "--hold-current-only",
                        bad_flag, *conflict_args, "--poses", "0",
                    ]
                )
            assert exc_hw.value.code == 2

            with pytest.raises(SystemExit) as exc_sim:
                dyn_cli.cli_sim_check(["--robot", "xarm6", bad_flag, *conflict_args, "--random-count", "0"])
            assert exc_sim.value.code == 2


def test_m02_waypoint1_drift_stops_and_restore_failure_fails_cli(monkeypatch, tmp_path, capsys):
    """M02: waypoint-1 drift stops with preserve_stop=True, partial restore keeps _modified_*, CLI exits 1."""
    from ufactory_mujoco.dynamics.report import DynamicsSample, make_run_config as _unused
    from ufactory_mujoco.dynamics.session import (
        ControllerConfigSnapshot,
        PreMotionCheckError,
        RealRobotSample,
        RealRobotSession,
    )

    del _unused
    arm = make_mock_arm_api()
    arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.side_effect = lambda s=0, _a=arm: setattr(_a, "state", 2 if int(s) == 0 else int(s)) or 0
    arm.get_state.side_effect = lambda _a=arm: (0, _a.state)
    q_reads = [
        (0, (np.zeros(6).tolist(), np.zeros(6).tolist(), np.zeros(6).tolist())),
        (0, ([0.2, 0.0, 0.0, 0.0, 0.0, 0.0], np.zeros(6).tolist(), np.zeros(6).tolist())),
    ]
    arm.get_joint_states.side_effect = lambda **kw: q_reads.pop(0) if len(q_reads) > 1 else q_reads[0]
    s = _init_manual_session(arm)
    s.unlock_motion(authorize_dynamics_hardware_check(arm, robot="xarm6", confirm_real=True))
    with pytest.raises(PreMotionCheckError) as exc_info:
        s.move_to(np.full(6, 0.3), speed_rad_s=0.1, expected_start_q=np.zeros(6))
    assert exc_info.value.step_index == 1
    assert s._stopped is True
    assert any(c.args == (4,) for c in arm.set_state.call_args_list)

    # _sample_hardware_poses + _finalize_hardware_session treat step_index=1 as stop/preserve_stop=True.
    fake_session = make_mock_real_session()
    ok_session = make_mock_real_session()
    fake_session._stopped = False
    fake_session.sample_at_hold.side_effect = PreMotionCheckError("drift wp1", step_index=1)
    fake_session.restore_controller_config.return_value = ["restore set_tcp_load returned 1"]
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **kw: fake_session)
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda _ip: SYNTHETIC_XARM6_SN)
    monkeypatch.setattr(dyn_cli, "DEFAULT_REPORT_ROOT", tmp_path / "reports")
    monkeypatch.setattr(dyn_cli, "_hardware_path_reasons_by_waypoint", lambda **kw: [])
    monkeypatch.setattr(dyn_cli, "_validate_hardware_preconditions", lambda *a, **kw: True)
    monkeypatch.setattr(
        dyn_cli,
        "authorize_dynamics_hardware_check",
        lambda *a, **kw: authorize_dynamics_hardware_check(fake_session.arm, robot="xarm6", confirm_real=True),
    )
    fake_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    rc_drift = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--no-calibration",
            "--poses", "0", "--sample-duration", "0.05", "--sample-poll", "0.05",
            "--no-return-home",
        ]
    )
    assert rc_drift == 1
    fake_session.stop.assert_called()
    fake_session.restore_controller_config.assert_called_once_with(preserve_stop=True)
    assert "CONFIG_RESTORE: FAIL" in capsys.readouterr().out

    # Partial restore failure must NOT clear _modified_tcp_offset / _modified_dynamics.
    arm_r = make_mock_arm_api()
    arm_r.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_r.set_tcp_offset.return_value = 9
    arm_r.set_tcp_load.return_value = 9
    s_r = _init_manual_session(arm_r)
    s_r.unlock_motion(authorize_dynamics_hardware_check(arm_r, robot="xarm6", confirm_real=True))
    s_r._config_snapshot = ControllerConfigSnapshot(
        tcp_load=(0.5, [0.0, 0.0, 20.0]),
        tcp_offset=[0.0, 0.0, 50.0, 0.0, 0.0, 0.0],
        gravity_direction=[0.0, 0.0, -1.0],
        report_tau_or_i=0,
    )
    s_r._modified_tcp_offset = True
    s_r._modified_dynamics = True
    errs = s_r.restore_controller_config(preserve_stop=False)
    assert errs
    assert s_r._modified_tcp_offset is True
    assert s_r._modified_dynamics is True

    # RealRobotSession.restore_controller_config failure alone turns PASS run into exit code 1.
    ok_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    ok_session.sample_at_hold.return_value = RealRobotSample(
        q=np.zeros(6), qvel=np.zeros(6), tau=np.zeros(6), settled=True, n_samples=1
    )
    ok_session.restore_controller_config.return_value = ["restore set_report_tau_or_i(1) returned 5"]
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *a, **kw: ok_session)
    monkeypatch.setattr(
        dyn_cli,
        "authorize_dynamics_hardware_check",
        lambda *a, **kw: authorize_dynamics_hardware_check(ok_session.arm, robot="xarm6", confirm_real=True),
    )
    monkeypatch.setattr(
        dyn_cli,
        "build_dynamics_sample",
        lambda pose, sim_sample, **kw: DynamicsSample(
            pose=pose.name, q=np.zeros(6), ee_z_mm=pose.ee_z_mm, settled=True,
            status=ValidationStatus.PASS, n_real_samples=1,
        ),
    )
    rc_restore = dyn_cli.cli_hardware_check(
        [
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--no-calibration",
            "--poses", "0", "--sample-duration", "0.05", "--sample-poll", "0.05",
            "--no-return-home",
        ]
    )
    assert rc_restore == 1
    assert "CONFIG_RESTORE: FAIL" in capsys.readouterr().out
    assert isinstance(RealRobotSession, type)


def test_m03_finish_sim_cleanup_isolates_property_errors_and_second_ctrl_c(monkeypatch):
    """M03: property errors and second KeyboardInterrupt do not skip self-collision restore or flag reset."""
    from ufactory_mujoco.dynamics._session_helpers import ControllerSettings

    class _ExplodingArm:
        axis, device_type, connected = 6, 6, True
        warn_code = 0
        state = 2
        mode = 0
        sn = SYNTHETIC_XARM6_SN
        tcp_offset = [0.0] * 6
        tcp_load = [0.0, [0.0, 0.0, 0.0]]
        gravity_direction = [0.0, 0.0, -1.0]

        def __init__(self) -> None:
            self.sc_calls: list[bool] = []
            self.sim_calls: list[bool] = []

        @property
        def error_code(self):
            raise RuntimeError("error_code read failed")

        @property
        def is_simulation_robot(self):
            raise RuntimeError("sim flag read failed")

        @property
        def self_collision_params(self):
            raise RuntimeError("sc read failed")

        def get_err_warn_code(self):
            raise RuntimeError("err/warn rpc failed")

        def get_state(self):
            return 0, 2

        def get_robot_sn(self):
            return 0, self.sn

        def get_report_tau_or_i(self):
            return 0, 0

        def set_state(self, _s):
            return 0

        def set_simulation_robot(self, on_off=False):
            self.sim_calls.append(bool(on_off))
            return 0

        def set_self_collision_detection(self, on_off):
            self.sc_calls.append(bool(on_off))
            return 0

    bad_arm = _ExplodingArm()
    bad_arm.set_state = lambda s: setattr(bad_arm, "state", 2 if s == 0 else s) or 0  # type: ignore[method-assign]
    bad_arm.get_state = lambda: (0, bad_arm.state)  # type: ignore[method-assign]
    s = _init_manual_session(bad_arm)
    # Bypass health check error_code property only for unlocking sim.
    ref_arm = make_mock_arm_api()
    ref_arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    s._sim_approval = authorize_controller_sim(ref_arm, robot="xarm6", confirm_controller_sim=True)[0]
    s._sim_collision_active = True
    s._sim_collision_sim_requested = True
    s._sim_collision_sc_requested = True
    before = ControllerSettings(
        tcp_offset=(0.0,) * 6,
        gravity_direction=(0.0, 0.0, -1.0),
        tcp_load=(0.0, 0.0, 0.0, 0.0),
        report_tau_or_i=0,
        self_collision_detection=False,
        simulation_robot=False,
    )
    probs = s.finish_simulation_collision_check(before, simulation_timeout_s=0.0, settle_timeout_s=0.0)
    assert bad_arm.sim_calls == [False]
    assert bad_arm.sc_calls == [False]
    assert any("error_code" in p for p in probs)
    assert any("simulation flag" in p for p in probs)
    # H01: because simulation exit could not be confirmed, pending flags stay set.
    assert s._sim_collision_sim_requested is True
    assert s._stopped is True

    # Secondary KeyboardInterrupt during wait_for_simulation_robot(False) still restores self-collision & resets flags.
    arm_ki = make_mock_arm_api()
    arm_ki.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_ki.set_state.side_effect = lambda st=0: setattr(arm_ki, "state", 2 if st == 0 else st) or 0
    arm_ki.get_state.side_effect = lambda: (0, arm_ki.state)
    arm_ki.set_simulation_robot.side_effect = (
        lambda on_off=False: setattr(arm_ki, "is_simulation_robot", bool(on_off)) or 0
    )
    arm_ki.set_self_collision_detection.return_value = 0
    arm_ki.is_simulation_robot = False
    arm_ki.self_collision_params = [1, 0]
    s_ki = _init_manual_session(arm_ki)
    s_ki.unlock_controller_sim(authorize_controller_sim(arm_ki, robot="xarm6", confirm_controller_sim=True)[0])
    arm_ki.is_simulation_robot = True
    s_ki._sim_collision_active = True
    s_ki._sim_collision_sim_requested = True
    s_ki._sim_collision_sc_requested = True

    def _raise_ki(*_a, **_kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(s_ki, "wait_for_simulation_robot", _raise_ki)
    with pytest.raises(KeyboardInterrupt):
        s_ki.finish_simulation_collision_check(before, simulation_timeout_s=1.0, settle_timeout_s=0.0)
    arm_ki.set_self_collision_detection.assert_called_once_with(False)
    assert s_ki._sim_collision_active is False
    assert s_ki._sim_collision_sim_requested is False
    assert s_ki._sim_collision_sc_requested is False


def test_h01_b10_h03_session_stop_confirm_and_config_restore(monkeypatch):
    """H01, B10, H03: STOP confirmation gate, STOP between state reads, and uncertain config write tracking."""
    from ufactory_mujoco.dynamics._session_helpers import ControllerConfigSnapshot, ControllerSettings

    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.safety.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)

    before = ControllerSettings(
        tcp_offset=(0.0,) * 6,
        gravity_direction=(0.0, 0.0, -1.0),
        tcp_load=(0.0, 0.0, 0.0, 0.0),
        report_tau_or_i=0,
        self_collision_detection=False,
        simulation_robot=False,
    )

    # H01: finish_simulation_collision_check & disable_simulation_robot refuse to exit sim if STOP unconfirmed.
    for fail_mode in ("ret_neg", "exc", "readback_2"):
        arm = make_mock_arm_api()
        arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
        arm.is_simulation_robot = False
        arm.self_collision_params = [0, 0]
        arm.set_simulation_robot.side_effect = (
            lambda on_off=False, _a=arm: setattr(_a, "is_simulation_robot", bool(on_off)) or 0
        )
        arm.set_self_collision_detection.side_effect = (
            lambda val, _a=arm: setattr(_a, "self_collision_params", [int(bool(val)), 0]) or 0
        )
        arm.set_state.side_effect = lambda st=0, _a=arm: setattr(_a, "state", 2 if st == 0 else st) or 0
        arm.get_state.side_effect = lambda _a=arm: (0, _a.state)
        arm.motion_enable.return_value = 0
        arm.set_mode.return_value = 0

        s = _init_manual_session(arm)
        s.unlock_controller_sim(authorize_controller_sim(arm, robot="xarm6", confirm_controller_sim=True)[0])
        s.configure_for_simulation_collision_check(simulation_timeout_s=0.0, self_collision_timeout_s=0.0)
        arm.set_simulation_robot.reset_mock()
        arm.set_self_collision_detection.reset_mock()
        arm.motion_enable.reset_mock()

        def _bad_stop(st=0, _m=fail_mode, _a=arm):
            if st == 4:
                if _m == "ret_neg":
                    return -1
                if _m == "exc":
                    raise RuntimeError("stop failed")
                _a.state = 2
                return 0
            return 0

        arm.set_state.side_effect = _bad_stop
        probs = s.finish_simulation_collision_check(before, simulation_timeout_s=0.0, settle_timeout_s=0.0)
        assert any("unrestored simulation_robot" in p for p in probs)
        assert any("unrestored self_collision_detection" in p for p in probs)
        arm.set_simulation_robot.assert_not_called()
        arm.set_self_collision_detection.assert_not_called()
        arm.motion_enable.assert_not_called()
        assert s._sim_collision_sim_requested is True
        assert s._sim_collision_sc_requested is True
        assert s._stopped is True

        d_errs = s.disable_simulation_robot(simulation_timeout_s=0.0)
        assert any("unrestored simulation_robot" in e for e in d_errs)
        arm.set_simulation_robot.assert_not_called()
        assert s._sim_collision_sim_requested is True

    # B10: STOP occurring before restore write aborts with zero writes and lists all unrestored fields.
    arm_b10 = make_mock_arm_api()
    arm_b10.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    states = iter([(0, 4)])
    arm_b10.get_state.side_effect = lambda: next(states, (0, 4))
    s_b10 = _init_manual_session(arm_b10)
    s_b10._config_snapshot = ControllerConfigSnapshot(
        tcp_load=(0.5, [0.0, 0.0, 20.0]),
        tcp_offset=[0.0, 0.0, 80.0, 0.0, 0.0, 0.0],
        gravity_direction=[0.0, 0.0, -1.0],
        report_tau_or_i=1,
    )
    s_b10._modified_tcp_offset = True
    s_b10._modified_dynamics = True
    b10_errs = s_b10.restore_controller_config(preserve_stop=False)
    assert any("STOP state" in e for e in b10_errs)
    assert any("unrestored tcp_offset" in e for e in b10_errs)
    arm_b10.set_tcp_offset.assert_not_called()
    arm_b10.set_gravity_direction.assert_not_called()
    assert s_b10._stopped is True

    # H03: timeout after controller actually applied tcp_offset=0 still marks uncertain & restores on cleanup.
    arm_h03 = make_mock_arm_api()
    arm_h03.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_h03.tcp_offset = [0.0, 0.0, 80.0, 0.0, 0.0, 0.0]
    arm_h03.tcp_load = [0.5, [0.0, 0.0, 20.0]]
    arm_h03.gravity_direction = [0.0, 0.0, 1.0]
    arm_h03.get_report_tau_or_i.return_value = (0, 1)
    arm_h03.motion_enable.return_value = 0
    arm_h03.set_mode.return_value = 0
    arm_h03.set_state.side_effect = lambda st=0: setattr(arm_h03, "state", 2 if st == 0 else st) or 0
    arm_h03.get_state.side_effect = lambda: (0, arm_h03.state)

    def _timeout_offset(vals, **_kw):
        arm_h03.tcp_offset = list(vals)
        raise TimeoutError("tcp_offset ack lost")

    arm_h03.set_tcp_offset.side_effect = _timeout_offset
    s_h03 = _init_manual_session(arm_h03)
    s_h03.unlock_motion(authorize_dynamics_hardware_check(arm_h03, robot="xarm6", confirm_real=True))
    with pytest.raises(TimeoutError):
        s_h03.configure_for_dynamics(clear_tcp_offset=True)
    assert s_h03._modified_tcp_offset is True
    assert "tcp_offset" in s_h03._uncertain_config_fields
    arm_h03.set_tcp_offset.side_effect = lambda vals, **_kw: setattr(arm_h03, "tcp_offset", list(vals)) or 0
    errs_h03 = s_h03.restore_controller_config(preserve_stop=False)
    assert errs_h03 == []
    assert arm_h03.tcp_offset == [0.0, 0.0, 80.0, 0.0, 0.0, 0.0]

    # H03: gravity_direction timeout with STOP state reports manual check instead of returning [].
    arm_h03g = make_mock_arm_api()
    arm_h03g.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    arm_h03g.gravity_direction = [0.0, 0.0, 1.0]
    arm_h03g.tcp_load = [0.5, [0.0, 0.0, 20.0]]
    arm_h03g.get_report_tau_or_i.return_value = (0, 1)
    arm_h03g.motion_enable.return_value = 0
    arm_h03g.set_mode.return_value = 0
    arm_h03g.set_state.side_effect = lambda st=0: setattr(arm_h03g, "state", 2 if st == 0 else st) or 0
    arm_h03g.get_state.side_effect = lambda: (0, arm_h03g.state)
    arm_h03g.set_gravity_direction.side_effect = TimeoutError("gravity ack lost")
    s_h03g = _init_manual_session(arm_h03g)
    s_h03g.unlock_motion(authorize_dynamics_hardware_check(arm_h03g, robot="xarm6", confirm_real=True))
    with pytest.raises(TimeoutError):
        s_h03g.configure_for_dynamics(clear_tcp_offset=False)
    arm_h03g.state = 4
    g_errs = s_h03g.restore_controller_config(preserve_stop=False)
    assert any("gravity_direction" in e for e in g_errs)


def test_m05_jsonable_and_jsonl_sanitize_numpy_non_finite(tmp_path):
    """M05: _jsonable recursively cleans np.ndarray/np.generic NaN/Inf and JSONL uses allow_nan=False."""
    from ufactory_mujoco.dynamics.report import DynamicsSample, _jsonable, make_run_config

    cleaned = _jsonable(
        {
            "arr1d": np.array([1.0, float("nan"), float("inf"), float("-inf")]),
            "arr2d": np.array([[0.5, np.float32("nan")], [np.float64("inf"), 2.0]]),
            "scalar_nan": np.float64("nan"),
            "scalar_inf": np.float32("-inf"),
            "scalar_ok": np.float64(3.5),
        }
    )
    assert cleaned["arr1d"] == [1.0, None, None, None]
    assert cleaned["arr2d"] == [[0.5, None], [None, 2.0]]
    assert cleaned["scalar_nan"] is None
    assert cleaned["scalar_inf"] is None
    assert cleaned["scalar_ok"] == 3.5

    out = tmp_path / "strict.jsonl"
    sample = DynamicsSample(
        pose="nan_pose",
        q=np.array([0.0, float("nan"), float("inf"), 0.0, 0.0, 0.0]),
        ee_z_mm=float("nan"),
        settled=True,
        status=ValidationStatus.PASS,
        n_real_samples=1,
    )
    run_cfg = make_run_config(robot_key="xarm6", model_path="xarm6.xml", mode="dry-run")
    write_jsonl_report([sample], out, run_config=run_cfg)
    raw_lines = out.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 2
    for line in raw_lines:
        assert "NaN" not in line and "Infinity" not in line
        json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"bad constant {c}")))


def test_m09_dry_run_skips_sn_and_monkeypatch_binds_and_l04_l05_session(monkeypatch, tmp_path):
    """M09-1/M09-4/L04/L05: dry-run skips SN fetch; monkeypatching cli globals works; init KI & print_config."""
    from ufactory_mujoco.dynamics.session import RealRobotSession

    # M09-1: --ip with --dry-run must NOT call _fetch_robot_sn_from_ip.
    monkeypatch.setattr(
        dyn_cli,
        "_fetch_robot_sn_from_ip",
        lambda _ip: (_ for _ in ()).throw(AssertionError("dry-run must not connect for SN")),
    )
    custom_root = tmp_path / "mp_reports"
    plot_calls: list[Path] = []
    monkeypatch.setattr(dyn_cli, "DEFAULT_REPORT_ROOT", custom_root)
    monkeypatch.setattr(dyn_cli, "write_torque_plot", lambda _res, p, **_kw: (plot_calls.append(Path(p)), True)[1])
    rc = dyn_cli.cli_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.99", "--dry-run", "--no-calibration", "--poses", "0"]
    )
    assert rc == 0
    assert plot_calls and custom_root in plot_calls[0].parents
    assert list(custom_root.rglob("*.csv"))
    assert list(custom_root.rglob("*.jsonl"))

    # L04: RealRobotSession.__init__ disconnects on KeyboardInterrupt.
    ki_arm = make_mock_arm_api()
    ki_arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.connect_xarm_sdk", lambda *a, **kw: ki_arm)
    monkeypatch.setattr(
        "ufactory_mujoco.safety.verify_controller_robot",
        lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    with pytest.raises(KeyboardInterrupt):
        RealRobotSession("192.0.2.1", dof=6, robot_key="xarm6")
    ki_arm.disconnect.assert_called_once()

    # L05: print_config safely formats None attributes without TypeError.
    none_arm = make_mock_arm_api()
    none_arm.get_robot_sn.return_value = (0, SYNTHETIC_XARM6_SN)
    none_arm.tcp_offset = None
    none_arm.gravity_direction = None
    none_arm.tcp_load = None
    s_none = _init_manual_session(none_arm)
    s_none.print_config()
