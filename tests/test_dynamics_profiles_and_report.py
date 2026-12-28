"""Dynamics profiles, static layers, Schema v4 reporting, RNEA, and inertial tests."""

from __future__ import annotations

import builtins
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import numpy as np
import pytest
from _helpers import (
    body_inertia_tensor,
    make_mock_real_session,
)
from _helpers import (
    load_jsonl_records as _load_jsonl,
)
from _helpers import (
    make_sim_dynamics_sample as _sim_sample,
)
from _helpers import (
    make_sim_session_mock_arm as _make_sim_session_mock_arm,
)
from _helpers import (
    wire_fake_sdk_session as _wire_fake_sdk_session,
)

from ufactory_mujoco.dynamics import (
    REPORT_SCHEMA_VERSION,
    ArmDynamics,
    DynamicsRunConfig,
    SafePose,
    SimDynamicsSample,
    ValidationStatus,
    attach_payload,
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
from ufactory_mujoco.dynamics.backends import (
    MujocoRneaReference,
    default_urdf_for_robot,
    genesis_urdf_root,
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



def test_uf850_default_validation_ready_pose_aligns_with_runtime():
    from ufactory_mujoco.kinematics_validation import default_validation_poses

    runtime = get_robot_runtime_profile("uf850")
    poses = dict(default_validation_poses("uf850"))
    np.testing.assert_allclose(poses["ready"], np.asarray(runtime.arm.default_qpos, dtype=np.float64))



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



def test_read_report_records_cross_repo_genesis_csv(tmp_path: Path):
    genesis_csv = tmp_path / "genesis_v4.csv"
    genesis_csv.write_text(
        "schema_version,pose,status,torque_l2_err_nm,q_cmd_J1_rad,genesis_tau_J1_nm,sdk_tau_mean_J1_nm,abs_err_J1_nm\n"
        "4,0,PASS,1.0,0.0,3.5,2.0,1.5\n",
        encoding="utf-8",
    )
    rec = read_report_records(genesis_csv)[0]
    assert rec["schema_version"] == "4"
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
    for i, (exp_m, exp_com) in enumerate(zip(expected_masses, expected_coms, strict=True), start=1):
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
    """14: Legacy v1/v2 CSV headers fail closed with exit 2; pure-sim Schema v4 CSVs still parse."""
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

    # Pure simulation Schema v4 CSV (has q_cmd_J*_rad, empty sdk_tau_mean_J*_nm) remains readable.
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
