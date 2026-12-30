"""Dynamics profiles, static layers, reporting, RNEA, and inertial tests."""

from __future__ import annotations

import builtins
import json
import math
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import mujoco
import numpy as np
import pytest
import yaml
from _helpers import (
    body_inertia_tensor,
    load_jsonl_records as _load_jsonl,
    make_mock_real_session,
    make_sim_dynamics_sample as _sim_sample,
    make_sim_session_mock_arm as _make_sim_session_mock_arm,
    wire_fake_sdk_session as _wire_fake_sdk_session,
)

from ufactory_mujoco.dynamics import (
    ArmDynamics,
    DynamicsRunConfig,
    SafePose,
    SimDynamicsSample,
    ValidationStatus,
    attach_payload,
    cli as dyn_cli,
)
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
from ufactory_mujoco.dynamics.backends import (
    MujocoRneaReference,
    load_reference_backend,
)
from ufactory_mujoco.dynamics.cli import cli_sim_check, print_compare_table
from ufactory_mujoco.dynamics.plotting import torque_plot_layout, write_torque_plot
from ufactory_mujoco.dynamics.profiles import (
    DYNAMICS_VALIDATION_POSES_YAML,
    check_joint_limit_path,
    dynamics_default_configs,
    expand_round_trip,
    filter_safe_configs,
    get_robot_runtime_profile,
    load_dynamics_poses,
    parse_joint_limits,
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
from ufactory_mujoco.dynamics.session import RobotMotionError

ROOT = Path(__file__).resolve().parent.parent
ALL_ROBOTS = ("xarm5", "xarm6", "xarm7", "lite6", "uf850")


def test_package_exports():
    import ufactory_mujoco

    assert ufactory_mujoco.ArmDynamics is ArmDynamics
    assert ufactory_mujoco.attach_payload is attach_payload
    assert "REPORT_SCHEMA_VERSION" not in dir(ufactory_mujoco.dynamics)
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
    assert not hasattr(runtime.dynamics, "supports_hardware_validation")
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
    assert sample.l3b_l2_err is None and sample.reference_gravity_tau is None
    assert any("L3b" in warning for warning in sample.static_warnings)

    analysis = build_static_pose_analysis("0", np.zeros(6), _sim_sample(), runtime_profile=runtime, reference=None)
    assert [layer.layer for layer in analysis.layers] == [LAYER_L2A]


@pytest.mark.parametrize(
    ("measured", "band", "expected_l1", "expected_l3b"),
    [(10.7, None, 2.7, -0.7), (10.7, 1.0, 1.7, 0.0), (8.7, 1.0, 0.0, 0.3), (11.3, 1.0, 2.3, -0.3)],
)
def test_l3b_uses_recorded_hardware_gravity_and_raw_torque(measured, band, expected_l1, expected_l3b):
    # A replay can have G(q_real) but no recorded hardware angles.
    j2 = np.eye(6)[1]
    sim = _sim_sample(pd_hold=8.0 * j2)
    reference = create_autospec(MujocoRneaReference, instance=True)
    reference.gravity.return_value = 7.5 * j2
    reference.rnea.return_value = 7.5 * j2
    reference.mass_matrix.return_value = np.eye(6)
    sample = build_dynamics_sample(
        SafePose("0", np.zeros(6), 108.0),
        sim,
        tau_real=measured * j2,
        reference=reference,
        reference_gravity_tau=10.0 * j2,
        friction_band=None if band is None else np.full(6, band),
    )
    assert sample.l2_err == pytest.approx(expected_l1)
    np.testing.assert_allclose(sample.signed_err, (8.0 - measured) * j2)
    assert sample.l2b_l2_err == pytest.approx(0.5)
    assert sample.l3a_mass_rel_fro == 0.0
    assert sample.pin_G_l2 == 10.0
    assert sample.l3b_l2_err == pytest.approx(abs(expected_l3b))
    layer = next(layer for layer in sample.static_layers if layer.layer == LAYER_L3B)
    np.testing.assert_allclose(layer.signed_err, expected_l3b * j2, atol=1e-12)


def test_l3b_requires_settled_measurement_and_valid_gravity():
    reference = load_reference_backend("xarm6")
    q_real = np.linspace(0.1, 0.6, 6)
    pose = SafePose("0", np.zeros(6), 108.0)
    measured = reference.gravity(q_real)
    sample = build_dynamics_sample(pose, _sim_sample(), reference=reference, tau_real=measured, q_real=q_real)
    assert sample.l3b_l2_err == pytest.approx(0.0)
    np.testing.assert_allclose(sample.reference_gravity_tau, measured)
    for kwargs in (
        {"tau_real": measured, "q_real": q_real, "real_settled": False},
        {"tau_real": np.full(6, np.nan), "q_real": q_real},
        {"tau_real": measured, "q_real": np.full(6, np.nan)},
        {"tau_real": measured, "reference_gravity_tau": np.full(6, np.nan)},
        {"tau_real": measured, "reference_gravity_tau": np.ones(1)},
    ):
        sample = build_dynamics_sample(pose, _sim_sample(), reference=reference, **kwargs)
        assert sample.l3b_l2_err is None
        assert any("L3b skipped" in warning for warning in sample.static_warnings)
        assert [layer.layer for layer in sample.static_layers] == [LAYER_L2A, LAYER_L2B, LAYER_L3A]
    sim_only = build_dynamics_sample(pose, _sim_sample(), reference=reference)
    assert sim_only.l3b_l2_err is None
    np.testing.assert_allclose(sim_only.reference_gravity_tau, reference.gravity(sim_only.q_actual))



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



def test_report_jsonl_and_csv_roundtrip(tmp_path: Path):
    runtime = get_robot_runtime_profile("xarm6")
    pose = SafePose("0", np.zeros(6), 108.0)
    sample = build_dynamics_sample(pose, _sim_sample(), runtime_profile=runtime, tau_real=np.ones(6), n_real_samples=3)
    run_config = DynamicsRunConfig(robot_key="xarm6_1305", model_path="models/robots/xarm6/xarm6.xml", mode="unit")

    jsonl = tmp_path / "report.jsonl"
    csv_file = tmp_path / "report.csv"
    write_jsonl_report([sample], jsonl, run_config=run_config, runtime_profile=runtime)
    write_csv_report([sample], csv_file, runtime_profile=runtime)

    jsonl_recs = read_report_records(jsonl)
    assert jsonl_recs[0]["pose"] == "0"
    assert "schema_version" not in jsonl_recs[0]
    csv_recs = read_report_records(csv_file)
    assert csv_recs[0]["pose"] == "0"
    assert "schema_version" not in csv_recs[0]
    csv_text = csv_file.read_text(encoding="utf-8")
    assert csv_text.splitlines()[0].startswith("pose,")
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



def test_read_report_records_cross_repo_genesis_csv(tmp_path: Path):
    genesis_csv = tmp_path / "genesis_v4.csv"
    genesis_csv.write_text(
        "schema_version,pose,status,torque_l2_err_nm,q_cmd_J1_rad,genesis_tau_J1_nm,sdk_tau_mean_J1_nm,abs_err_J1_nm\n"
        "4,0,PASS,1.0,0.0,3.5,2.0,1.5\n",
        encoding="utf-8",
    )
    rec = read_report_records(genesis_csv)[0]
    assert rec["l2_err"] == 1.0
    assert rec["signed_err"] == [1.5]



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



def _quat_wxyz_to_rot(quat: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rpy_xyz_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _rodrigues_rot(axis: np.ndarray, angle: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _parse_mjcf_serial_chain(xml_path: Path, calibration=None) -> list[dict[str, object]]:
    """Parse link1..linkN kinematics and inertials directly from MJCF XML (independent of MuJoCo)."""
    import xml.etree.ElementTree as ET

    root = ET.parse(str(xml_path)).getroot()
    default_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for j_el in root.findall("./default//joint"):
        if j_el.get("axis"):
            default_axis = np.fromstring(j_el.get("axis", ""), sep=" ", dtype=np.float64)
            break

    worldbody = root.find("worldbody")
    assert worldbody is not None
    chain: list[dict[str, object]] = []

    def _walk(parent_el, base_pos: np.ndarray, base_rot: np.ndarray, started: bool) -> None:
        for body in parent_el.findall("body"):
            pos = np.fromstring(body.get("pos", "0 0 0"), sep=" ", dtype=np.float64)
            rot = _quat_wxyz_to_rot(np.fromstring(body.get("quat", "1 0 0 0"), sep=" ", dtype=np.float64))
            joint = body.find("joint")
            if joint is None:
                assert not started, f"{xml_path}: unexpected fixed child body {body.get('name')!r}"
                _walk(body, base_pos + base_rot @ pos, base_rot @ rot, False)
                continue

            jname = joint.get("name", "")
            if calibration is not None and jname in calibration.joints:
                cfg = calibration.joints[jname]
                pos = np.array([cfg["x"], cfg["y"], cfg["z"]], dtype=np.float64)
                rot = _rpy_xyz_to_rot(cfg["roll"], cfg["pitch"], cfg["yaw"])
            if not started:
                pos = base_pos + base_rot @ pos
                rot = base_rot @ rot

            axis_str = joint.get("axis")
            axis = np.fromstring(axis_str, sep=" ", dtype=np.float64) if axis_str else default_axis.copy()
            axis = axis / np.linalg.norm(axis)

            inert = body.find("inertial")
            assert inert is not None
            mass = float(inert.get("mass", "0"))
            com = np.fromstring(inert.get("pos", "0 0 0"), sep=" ", dtype=np.float64)
            if inert.get("fullinertia"):
                ixx, iyy, izz, ixy, ixz, iyz = np.fromstring(inert.get("fullinertia", ""), sep=" ", dtype=np.float64)
                inertia = np.array(
                    [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
                    dtype=np.float64,
                )
            else:
                diag = np.fromstring(inert.get("diaginertia", "0 0 0"), sep=" ", dtype=np.float64)
                r_inert = _quat_wxyz_to_rot(np.fromstring(inert.get("quat", "1 0 0 0"), sep=" ", dtype=np.float64))
                inertia = r_inert @ np.diag(diag) @ r_inert.T

            chain.append(
                {
                    "pos": pos,
                    "rot": rot,
                    "axis": axis,
                    "mass": mass,
                    "com": com,
                    "inertia": inertia,
                }
            )
            _walk(body, np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64), True)

    _walk(worldbody, np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64), False)
    return chain


def _numpy_rnea(
    chain: list[dict[str, object]],
    q: np.ndarray,
    qd: np.ndarray,
    qdd: np.ndarray,
    gravity_world: np.ndarray,
) -> np.ndarray:
    """Independent pure-NumPy Featherstone recursive Newton-Euler inverse dynamics."""
    n = len(chain)
    rot_parent_to_i: list[np.ndarray] = []
    f_body: list[np.ndarray] = []
    n_body: list[np.ndarray] = []

    omega_prev = np.zeros(3, dtype=np.float64)
    alpha_prev = np.zeros(3, dtype=np.float64)
    accel_prev = -np.asarray(gravity_world, dtype=np.float64)

    for i in range(n):
        link = chain[i]
        p_i = np.asarray(link["pos"], dtype=np.float64)
        r_static = np.asarray(link["rot"], dtype=np.float64)
        a_i = np.asarray(link["axis"], dtype=np.float64)
        r_p_i = r_static @ _rodrigues_rot(a_i, float(q[i]))
        r_i_p = r_p_i.T
        rot_parent_to_i.append(r_p_i)

        omega_p_in_i = r_i_p @ omega_prev
        omega_i = omega_p_in_i + a_i * float(qd[i])
        alpha_i = r_i_p @ alpha_prev + np.cross(omega_p_in_i, a_i * float(qd[i])) + a_i * float(qdd[i])
        accel_i = r_i_p @ (
            accel_prev + np.cross(alpha_prev, p_i) + np.cross(omega_prev, np.cross(omega_prev, p_i))
        )

        com_i = np.asarray(link["com"], dtype=np.float64)
        mass_i = float(link["mass"])
        inert_i = np.asarray(link["inertia"], dtype=np.float64)
        accel_c = accel_i + np.cross(alpha_i, com_i) + np.cross(omega_i, np.cross(omega_i, com_i))
        f_i = mass_i * accel_c
        n_i = inert_i @ alpha_i + np.cross(omega_i, inert_i @ omega_i)
        f_body.append(f_i)
        n_body.append(n_i)
        omega_prev, alpha_prev, accel_prev = omega_i, alpha_i, accel_i

    tau = np.zeros(n, dtype=np.float64)
    f_next = np.zeros(3, dtype=np.float64)
    n_next = np.zeros(3, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        link = chain[i]
        com_i = np.asarray(link["com"], dtype=np.float64)
        a_i = np.asarray(link["axis"], dtype=np.float64)
        if i + 1 < n:
            r_i_next = rot_parent_to_i[i + 1]
            p_next = np.asarray(chain[i + 1]["pos"], dtype=np.float64)
            f_child = r_i_next @ f_next
            n_child = r_i_next @ n_next + np.cross(p_next, f_child)
        else:
            f_child = np.zeros(3, dtype=np.float64)
            n_child = np.zeros(3, dtype=np.float64)
        f_total = f_body[i] + f_child
        n_total = n_body[i] + np.cross(com_i, f_body[i]) + n_child
        tau[i] = float(np.dot(a_i, n_total))
        f_next, n_next = f_total, n_total
    return tau


def _numpy_mass_matrix(chain: list[dict[str, object]], q: np.ndarray) -> np.ndarray:
    """Sum each link's mass and inertia contributions using geometric Jacobians."""
    n = len(chain)
    rot_w: list[np.ndarray] = []
    pos_w: list[np.ndarray] = []
    axis_w: list[np.ndarray] = []
    r_cur = np.eye(3, dtype=np.float64)
    p_cur = np.zeros(3, dtype=np.float64)
    for i in range(n):
        link = chain[i]
        p_cur = p_cur + r_cur @ np.asarray(link["pos"], dtype=np.float64)
        a_i = np.asarray(link["axis"], dtype=np.float64)
        r_cur = r_cur @ np.asarray(link["rot"], dtype=np.float64) @ _rodrigues_rot(a_i, float(q[i]))
        rot_w.append(r_cur)
        pos_w.append(p_cur)
        axis_w.append(r_cur @ a_i)

    mass_mat = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        link = chain[k]
        p_com = pos_w[k] + rot_w[k] @ np.asarray(link["com"], dtype=np.float64)
        jv = np.zeros((3, n), dtype=np.float64)
        jw = np.zeros((3, n), dtype=np.float64)
        for j in range(k + 1):
            jv[:, j] = np.cross(axis_w[j], p_com - pos_w[j])
            jw[:, j] = axis_w[j]
        inert_w = rot_w[k] @ np.asarray(link["inertia"], dtype=np.float64) @ rot_w[k].T
        mass_mat += float(link["mass"]) * (jv.T @ jv) + jw.T @ inert_w @ jw
    return mass_mat


@pytest.mark.parametrize("robot_key", ALL_ROBOTS)
def test_mujoco_rnea_and_crba_match_numpy_dynamics(robot_key: str):
    """Cross-check MuJoCo's algorithms with NumPy using the same MJCF parameters."""
    runtime = get_robot_runtime_profile(robot_key)
    chain = _parse_mjcf_serial_chain(runtime.model.model_path)
    assert len(chain) == runtime.model.dof
    mj_ref = load_reference_backend(robot_key, backend="mujoco-rnea", required=True)
    assert mj_ref is not None

    gravity_world = np.array([0.0, 0.0, -9.81], dtype=np.float64)
    rng = np.random.default_rng(100 + runtime.model.dof)
    zeros = np.zeros(runtime.model.dof, dtype=np.float64)
    for _pose_name, q in dynamics_default_configs(robot_key)[:6]:
        q_arr = np.asarray(q, dtype=np.float64)
        g_ref = _numpy_rnea(chain, q_arr, zeros, zeros, gravity_world)
        np.testing.assert_allclose(mj_ref.gravity(q_arr), g_ref, atol=1e-10, rtol=1e-10)

        m_mj = mj_ref.mass_matrix(q_arr)
        m_ref = _numpy_mass_matrix(chain, q_arr)
        rel_fro = float(np.linalg.norm(m_mj - m_ref) / np.linalg.norm(m_ref))
        assert rel_fro < 1e-11

        qd = rng.uniform(-1.2, 1.2, size=runtime.model.dof)
        qdd = rng.uniform(-2.0, 2.0, size=runtime.model.dof)
        tau_ref = _numpy_rnea(chain, q_arr, qd, qdd, gravity_world)
        np.testing.assert_allclose(mj_ref.rnea(q_arr, qd, qdd), tau_ref, atol=1e-10, rtol=1e-10)


def test_mujoco_rnea_calibrated_matches_independent_numpy_rnea(tmp_path: Path):
    """Cross-check calibrated joint origins with NumPy RNEA and a Jacobian-based mass matrix."""
    from _helpers import write_synthetic_calibration_yaml

    from ufactory_mujoco.calibration import load_kinematics_calibration

    calib_path = write_synthetic_calibration_yaml(tmp_path, "xarm6", serial_number="XI130500TEST06")
    calib = load_kinematics_calibration(calib_path, robot="xarm6")
    runtime = get_robot_runtime_profile("xarm6")
    chain = _parse_mjcf_serial_chain(runtime.model.model_path, calibration=calib)
    mj_ref = load_reference_backend("xarm6", backend="auto", calibration=calib, required=True)
    assert mj_ref is not None

    q = np.array([0.3, -0.7, -1.1, 0.5, 0.4, -0.6], dtype=np.float64)
    qd = np.array([0.2, -0.3, 0.4, -0.5, 0.6, -0.2], dtype=np.float64)
    qdd = np.array([-0.5, 0.8, -0.6, 0.4, -0.3, 0.7], dtype=np.float64)
    g_world = np.array([0.0, 0.0, -9.81], dtype=np.float64)
    np.testing.assert_allclose(mj_ref.gravity(q), _numpy_rnea(chain, q, np.zeros(6), np.zeros(6), g_world), atol=1e-10)
    np.testing.assert_allclose(mj_ref.rnea(q, qd, qdd), _numpy_rnea(chain, q, qd, qdd, g_world), atol=1e-10)
    m_mj = mj_ref.mass_matrix(q)
    m_ref = _numpy_mass_matrix(chain, q)
    assert float(np.linalg.norm(m_mj - m_ref) / np.linalg.norm(m_ref)) < 1e-11


def test_reference_backend_rejects_pinocchio_and_removed_symbols():
    """Pinocchio backend and URDF lookup helpers are completely removed from dynamics.backends."""
    from ufactory_mujoco.dynamics import backends

    for removed in ("PinocchioReference", "default_urdf_for_robot", "genesis_urdf_root"):
        assert not hasattr(backends, removed)
    assert load_reference_backend("xarm6", backend="none") is None
    with pytest.raises(ValueError, match="Unknown reference backend"):
        load_reference_backend("xarm6", backend="pinocchio")
    with pytest.raises(ValueError, match="required"):
        load_reference_backend("xarm6", backend="none", required=True)



@pytest.fixture(scope="module")
def arm_inertial_reference():
    path = ROOT / "tests" / "fixtures" / "arm_inertial_reference.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert set(data) == set(ALL_ROBOTS)
    return data


def _inertia_matrix(components: Sequence[float]) -> np.ndarray:
    ixx, iyy, izz, ixy, ixz, iyz = components
    return np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=np.float64)


def _assert_link_inertials(model: mujoco.MjModel, robot_key: str, links: dict) -> None:
    # Lite6 and UF850 encode rounded principal moments and quaternions in the MJCF.
    tolerance = 5e-6 if robot_key in {"lite6", "uf850"} else 1e-10
    assert set(links) == {f"link{i + 1}" for i in range(model.nv)}
    for name, expected in links.items():
        body = model.body(name)
        label = f"{robot_key}.{name}"
        assert body.mass[0] == pytest.approx(expected["mass"], rel=0.0, abs=1e-12), f"{label} mass"
        np.testing.assert_allclose(body.ipos, expected["com"], rtol=0.0, atol=1e-12, err_msg=f"{label} COM")
        tensor = _inertia_matrix(expected["inertia"])
        relative_error = np.linalg.norm(body_inertia_tensor(model, body.id) - tensor) / np.linalg.norm(tensor)
        assert relative_error < tolerance, f"{label} inertia relative Frobenius error {relative_error:.3e}"


@pytest.mark.parametrize(
    ("robot_key", "expected_total_mass"),
    [("xarm5", 8.527), ("xarm6", 9.671), ("xarm7", 11.7844), ("lite6", 5.922), ("uf850", 13.975)],
)
def test_arm_link_inertials(robot_key: str, expected_total_mass: float, arm_inertial_reference):
    runtime = get_robot_runtime_profile(robot_key)
    model = mujoco.MjModel.from_xml_path(str(runtime.model.model_path))
    links = arm_inertial_reference[robot_key]["links"]
    assert model.nv == runtime.model.dof
    _assert_link_inertials(model, robot_key, links)
    mass = sum(model.body(name).mass[0] for name in links)
    assert mass == pytest.approx(expected_total_mass, rel=0.0, abs=1e-9)
    issues = validate_mjcf_dynamics(model, dof=runtime.model.dof)
    assert [issue for issue in issues if issue.severity == "ERROR"] == []


@pytest.mark.parametrize("field", ["mass", "COM", "inertia", "inertia orientation"])
def test_link_inertial_reference_rejects_plausible_edits(field, arm_inertial_reference):
    runtime = get_robot_runtime_profile("xarm6")
    model = mujoco.MjModel.from_xml_path(str(runtime.model.model_path))
    body = model.body("link3")
    if field == "mass":
        body.mass[0] *= 1.1
    elif field == "COM":
        body.ipos[0] += 0.005
    elif field == "inertia":
        body.inertia[:] *= 2
    else:
        body.iquat[:] = [1, 0, 0, 0]
    assert not any(issue.severity == "ERROR" for issue in validate_mjcf_dynamics(model, dof=runtime.model.dof))
    with pytest.raises(AssertionError, match=f"xarm6[.]link3 {field.split()[0]}"):
        _assert_link_inertials(model, "xarm6", arm_inertial_reference["xarm6"]["links"])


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
    expected_mass, expected_com, fi, expected_principal = base_inertial
    expected_tensor = _inertia_matrix(fi)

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



def test_online_register8_export_is_rejected_without_creating_files(tmp_path: Path):
    from ufactory_mujoco.controller_fk import export_kinematics_calibration

    out_dir = tmp_path / "out_cal"
    with pytest.raises(ValueError, match="register8"):
        export_kinematics_calibration("192.0.2.76", out_dir, source="register8")
    assert not out_dir.exists() or list(out_dir.iterdir()) == []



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
        torque_source="estimated",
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


def test_legacy_csv_headers_are_rejected_while_sim_only_v4_csv_remains_readable(tmp_path: Path, capsys):
    """14: Legacy v1/v2 CSV headers fail closed with exit 2; pure-sim CSVs still parse."""
    old_a = tmp_path / "old_v2.csv"
    old_b = tmp_path / "new_v2.csv"
    old_a.write_text(
        "schema_version,pose,q1,tau_real1,pd_hold_tau1,abs_err1,passed\n2,P,0,1,3,2,1\n",
        encoding="utf-8",
    )
    old_b.write_text(
        "schema_version,pose,q1,tau_real1,pd_hold_tau1,abs_err1,passed\n2,P,0,1,2,1,1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported or unrecognized dynamics CSV header"):
        read_report_records(old_a)
    capsys.readouterr()
    assert dyn_cli.cli_report_compare([str(old_a), str(old_b)]) == 2
    assert "Report compare error" in capsys.readouterr().err

    # Pure simulation CSV (has q_cmd_J*_rad, empty sdk_tau_mean_J*_nm) remains readable.
    from ufactory_mujoco.dynamics.report import make_run_config

    sim_csv = tmp_path / "sim_v4.csv"
    sim_jsonl = tmp_path / "sim_v4.jsonl"
    s0 = build_dynamics_sample(
        SafePose(name="0", q=np.zeros(6), ee_z_mm=200.0),
        _sim_sample(6),
        runtime_profile=get_robot_runtime_profile("xarm6"),
        skip_reason="sim-only",
    )
    run_cfg = make_run_config(robot_key="xarm6", model_path="xarm6.xml", mode="sim")
    write_csv_report([s0], sim_csv)
    write_jsonl_report([s0], sim_jsonl, run_config=run_cfg)
    recs = read_report_records(sim_csv)
    assert len(recs) == 1 and recs[0]["signed_err"] == [None] * 6
    jsonl_recs = read_report_records(sim_jsonl)
    assert len(jsonl_recs) == 1 and jsonl_recs[0]["signed_err"] is None
    for left, right in (
        (sim_csv, sim_csv),
        (sim_jsonl, sim_jsonl),
        (sim_csv, sim_jsonl),
        (sim_jsonl, sim_csv),
    ):
        capsys.readouterr()
        assert dyn_cli.cli_report_compare([str(left), str(right)]) == 0
        out = capsys.readouterr().out
        assert "neither report contains measured per-joint torque residuals" in out

    # Measured residuals match identically across CSV and JSONL comparison.
    meas_csv = tmp_path / "meas_v4.csv"
    meas_jsonl = tmp_path / "meas_v4.jsonl"
    s_meas = build_dynamics_sample(
        SafePose(name="m0", q=np.zeros(6), ee_z_mm=200.0),
        _sim_sample(6, pd_hold=np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
        runtime_profile=get_robot_runtime_profile("xarm6"),
        tau_real=np.array([0.5, 2.0, 3.5, 4.0, 4.5, 6.0]),
        n_real_samples=10,
    )
    write_csv_report([s_meas], meas_csv)
    write_jsonl_report([s_meas], meas_jsonl, run_config=run_cfg)
    csv_stats = compare_report_records(read_report_records(meas_csv), read_report_records(meas_csv))
    cross_stats = compare_report_records(read_report_records(meas_csv), read_report_records(meas_jsonl))
    assert len(cross_stats) == 6
    for row_csv, row_cross in zip(csv_stats, cross_stats, strict=True):
        assert row_cross["old_bias"] == pytest.approx(row_csv["old_bias"], abs=1e-6)
        assert row_cross["new_bias"] == pytest.approx(row_csv["new_bias"], abs=1e-6)
        assert row_cross["bias_delta"] == pytest.approx(0.0, abs=1e-6)
    capsys.readouterr()
    assert dyn_cli.cli_report_compare([str(sim_csv), str(meas_jsonl)]) == 0
    assert "old report contains no measured per-joint torque residuals" in capsys.readouterr().out
    capsys.readouterr()
    assert dyn_cli.cli_report_compare([str(meas_jsonl), str(sim_csv)]) == 0
    assert "new report contains no measured per-joint torque residuals" in capsys.readouterr().out

    # Empty, header-only, config-only, and malformed reports fail closed with exit 2.
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    header_only_csv = tmp_path / "header_only.csv"
    header_only_csv.write_text(sim_csv.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("", encoding="utf-8")
    cfg_only_jsonl = tmp_path / "cfg_only.jsonl"
    cfg_only_jsonl.write_text(sim_jsonl.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text("{not valid json\n", encoding="utf-8")
    non_obj_jsonl = tmp_path / "non_obj.jsonl"
    non_obj_jsonl.write_text("[1, 2, 3]\n", encoding="utf-8")
    bad_sample_jsonl = tmp_path / "bad_sample.jsonl"
    bad_sample_jsonl.write_text('{"type": "sample", "data": [1, 2]}\n', encoding="utf-8")
    for bad_path in (
        empty_csv,
        header_only_csv,
        empty_jsonl,
        cfg_only_jsonl,
        bad_jsonl,
        non_obj_jsonl,
        bad_sample_jsonl,
    ):
        capsys.readouterr()
        assert dyn_cli.cli_report_compare([str(bad_path), str(sim_jsonl)]) == 2
        assert "Report compare error" in capsys.readouterr().err
