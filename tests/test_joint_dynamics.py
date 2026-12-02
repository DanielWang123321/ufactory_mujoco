"""Runtime joint dynamics profiles, per-unit calibration, injection coverage and torque sources."""

from __future__ import annotations

import json
from pathlib import Path
import re
from unittest.mock import MagicMock

import mujoco
import numpy as np
import pytest
import yaml

from ufactory_mujoco import joint_dynamics as jd
from ufactory_mujoco.compose import compose_model, compose_spec, export_model, load_model
from ufactory_mujoco.dynamics import ArmDynamics
from ufactory_mujoco.dynamics import cli as dyn_cli
from ufactory_mujoco.dynamics.backends import (
    build_mujoco_scene,
    read_joint_armature,
    read_joint_damping,
    read_joint_frictionloss,
)
from ufactory_mujoco.linear_motor import RailSimulation
from ufactory_mujoco.robots import ARMS, MODELS_ROOT
from ufactory_mujoco.sim_robot import SimRobot
from ufactory_mujoco.tasks.pick_place import _load as pick_place_load

FIXTURES = Path(__file__).resolve().parent / "fixtures"
UNIT_FILE = FIXTURES / "dynamics_calibration_XS130510D43A04.yaml"

# ufactory_genesis 07b6d83, assets/configs/runtime/robots/*.yaml
GENESIS_07B6D83 = {
    "xarm5": {
        "kt": [6.7, 6.7, 5.73, 5.6, 5.6],
        "armature": [0.781, 0.756, 0.485, 0.295, 0.305],
        "damping": [15.24, 11.82, 5.22, 2.65, 3.41],
        "raw_frictionloss": [4.67, 4.58, 3.12, 1.55, 1.64],
    },
    "xarm6": {
        "kt": [6.7, 6.7, 5.73, 5.73, 5.6, 5.6],
        "armature": [0.781, 0.806, 0.434, 0.469, 0.293, 0.291],
        "damping": [13.31, 6.24, 3.83, 5.85, 1.99, 2.04],
        "raw_frictionloss": [4.53, 4.16, 3.17, 2.36, 1.40, 1.51],
    },
    "xarm7": {
        "kt": [6.7, 6.7, 5.73, 5.73, 5.73, 5.6, 5.6],
        "armature": [0.752, 0.785, 0.547, 0.529, 0.439, 0.325, 0.305],
        "damping": [10.39, 8.15, 6.24, 6.72, 5.96, 3.37, 2.39],
        "raw_frictionloss": [3.61, 4.03, 3.05, 3.44, 3.18, 1.75, 1.34],
    },
    "lite6": {
        "kt": [6.12, 6.12, 6.78165, 0.67, 1.608, 0.67],
        "armature": [0.17, 0.048, 0.111, 0.002, 0.001, 0.001],
        "damping": [1.8, 1.79, 1.7, 0.002, 0.01, 0.002],
        "raw_frictionloss": [2.43, 1.47, 1.79, 0.03, 0.19, 0.03],
    },
    "uf850": {
        "kt": [14.0, 14.0, 12.51, 10.4286, 10.887, 10.887],
        "armature": [1.382, 1.008, 0.354, 0.429, 0.368, 0.286],
        "damping": [16.48, 9.71, 6.23, 4.53, 2.48, 1.92],
        "raw_frictionloss": [5.67, 4.92, 4.81, 2.03, 1.78, 1.49],
    },
}


def _arm_values(model: mujoco.MjModel, robot: str) -> tuple[list[float], list[float], list[float]]:
    adr = [
        int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")])
        for i in range(1, ARMS[robot].dof + 1)
    ]
    return (
        [float(v) for v in model.dof_armature[adr]],
        [float(v) for v in model.dof_damping[adr]],
        [float(v) for v in model.dof_frictionloss[adr]],
    )


def _write_yaml(path: Path, data) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _unit_data() -> dict:
    return yaml.safe_load(UNIT_FILE.read_text(encoding="utf-8"))


# -- model-level configuration ---------------------------------------------


@pytest.mark.parametrize("robot", sorted(GENESIS_07B6D83))
def test_config_matches_genesis_07b6d83(robot):
    expected = GENESIS_07B6D83[robot]
    cfg = jd.load_joint_dynamics_config()
    assert cfg.source == "ufactory_genesis 07b6d83"
    arm = cfg.arms[robot]
    assert list(arm.kt_output_nm_per_a) == expected["kt"]
    np.testing.assert_array_equal(jd.kt_output(robot), expected["kt"])
    for profile in jd.PROFILES:
        values = arm.profiles[profile]
        assert list(values.armature) == expected["armature"]
        assert list(values.damping) == expected["damping"]
    assert list(arm.profiles["compensated"].frictionloss) == [0.0] * ARMS[robot].dof
    assert list(arm.profiles["raw"].frictionloss) == expected["raw_frictionloss"]


def test_firmware_variant_keys_resolve_to_arms():
    assert jd.profile_values("xarm6_1305") == jd.profile_values("xarm6")
    with pytest.raises(jd.JointDynamicsError):
        jd.profile_values("xarm9")
    with pytest.raises(jd.JointDynamicsError):
        jd.profile_values("xarm6", "stiff")


def _config_data() -> dict:
    return yaml.safe_load(jd.JOINT_DYNAMICS_YAML.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(extra=1),
        lambda d: d.update(schema_version=2),
        lambda d: d["arms"].pop("lite6"),
        lambda d: d["arms"]["xarm6"]["profiles"].pop("raw"),
        lambda d: d["arms"]["xarm6"]["profiles"]["raw"]["damping"].pop(),
        lambda d: d["arms"]["xarm6"]["profiles"]["raw"]["damping"].__setitem__(0, -1.0),
        lambda d: d["arms"]["xarm6"]["profiles"]["raw"]["damping"].__setitem__(0, True),
        lambda d: d["arms"]["xarm6"]["kt_output_nm_per_a"].__setitem__(0, 0.0),
    ],
)
def test_config_validation_rejects_bad_files(tmp_path, mutate):
    data = _config_data()
    mutate(data)
    with pytest.raises(jd.JointDynamicsError):
        jd.load_joint_dynamics_config(_write_yaml(tmp_path / "bad.yaml", data))


# -- per-unit calibration ----------------------------------------------------


def test_genesis_unit_file_loads_with_robot_and_serial_checks():
    calib = jd.load_dynamics_calibration(UNIT_FILE, robot="xarm7", serial_number="XS130510D43A04")
    assert calib.robot_key == "xarm7" and calib.raw_robot_key == "xarm7_1305"
    assert calib.serial_number == "XS130510D43A04"
    assert calib.source == "friction_sweep_4tier"
    assert calib.temperatures_c_ref == (30.0, 33.0, 34.0, 34.0, 33.0, 37.0, 37.0)
    assert calib.joints["joint1"] == jd.JointDynamicsOverride(damping=10.4697, frictionloss=3.7272)
    calib.validate_serial("XS130510D43A04")
    calib.validate_serial(None)
    with pytest.raises(jd.JointDynamicsError, match="SN"):
        calib.validate_serial("XS130502F56A0C")


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda d: d.update(schema_version=2), "schema_version"),
        (lambda d: d.update(units={}), "unknown top-level"),
        (lambda d: d.update(robot_key="xarm6_1305"), "robot_key mismatch"),
        (lambda d: d.update(serial_number="XS13"), "complete hardware serial"),
        (lambda d: d["joints"].pop("joint7"), "joint set mismatch"),
        (lambda d: d["joints"].update(joint8={"damping": 1.0}), "joint set mismatch"),
        (lambda d: d["joints"]["joint1"].update(stiffness=1.0), "unknown field"),
        (lambda d: d["joints"]["joint1"].update(damping=-1.0), "non-negative"),
        (lambda d: d["joints"]["joint1"].update(damping=float("nan")), "non-negative"),
        (lambda d: d["joints"]["joint1"].update(damping=True), "must be a number"),
        (lambda d: d.update(temperatures_c_ref=[30.0]), "temperatures_c_ref"),
    ],
)
def test_unit_file_rejections(tmp_path, mutate, match):
    data = _unit_data()
    mutate(data)
    with pytest.raises(jd.JointDynamicsError, match=match):
        jd.load_dynamics_calibration(_write_yaml(tmp_path / "unit.yaml", data), robot="xarm7")


def test_unit_file_serial_and_robot_mismatch():
    with pytest.raises(jd.JointDynamicsError, match="serial_number mismatch"):
        jd.load_dynamics_calibration(UNIT_FILE, robot="xarm7", serial_number="XS130502F56A0C")
    with pytest.raises(jd.JointDynamicsError, match="robot_key mismatch"):
        jd.load_dynamics_calibration(UNIT_FILE, robot="xarm6")
    with pytest.raises(jd.JointDynamicsError, match="cannot read"):
        jd.load_dynamics_calibration(UNIT_FILE.with_name("missing.yaml"), robot="xarm7")


def test_calibration_overrides_damping_always_and_friction_only_raw(tmp_path):
    data = _unit_data()
    data["joints"]["joint2"]["armature"] = 0.9
    calib = jd.load_dynamics_calibration(_write_yaml(tmp_path / "unit.yaml", data), robot="xarm7")
    nominal = jd.profile_values("xarm7", "compensated")
    comp = jd.resolve_joint_dynamics("xarm7", "compensated", calib)
    raw = jd.resolve_joint_dynamics("xarm7", "raw", calib)
    assert comp.damping[0] == pytest.approx(10.4697) and raw.damping[0] == pytest.approx(10.4697)
    assert comp.armature[1] == pytest.approx(0.9) and comp.armature[0] == nominal.armature[0]
    assert comp.frictionloss == (0.0,) * 7
    assert raw.frictionloss[0] == pytest.approx(3.7272)
    zeroed = jd.resolve_joint_dynamics("xarm7", "raw", calib, zero_frictionloss=True)
    assert zeroed.frictionloss == (0.0,) * 7 and zeroed.damping == raw.damping
    with pytest.raises(jd.JointDynamicsError):
        jd.resolve_joint_dynamics("xarm6", "raw", calib)
    selection = jd.JointDynamicsSelection(calibration=calib)
    assert selection.physical_values("xarm7") == raw
    record = selection.record("xarm7")
    assert record["calibration"]["serial_number"] == "XS130510D43A04"
    assert record["values"]["frictionloss"] == [0.0] * 7
    json.dumps(record)


def test_selection_from_args_needs_robot_for_a_calibration():
    assert jd.selection_from_args(None, None, robot=None) == jd.DEFAULT_JOINT_DYNAMICS
    assert jd.selection_from_args("raw", None, robot=None).profile == "raw"
    with pytest.raises(jd.JointDynamicsError):
        jd.selection_from_args(None, UNIT_FILE, robot=None)
    with pytest.raises(jd.JointDynamicsError):
        jd.JointDynamicsSelection(profile="stiff")


# -- arm inference and injection coverage ------------------------------------


@pytest.mark.parametrize(
    "name, arm",
    [
        ("xarm6", "xarm6"),
        ("lite6 scene", "lite6"),
        ("xarm6_with_gripper scene", "xarm6"),
        ("xarm7_with_gripper pick_place scene", "xarm7"),
        ("uf850_with_ft_sensor_and_gripper_g2_and_d435 scene", "uf850"),
        ("xarm6_with_al0700", "xarm6"),
        ("camera_stand_with_d435 scene", None),
        ("al0700 scene", None),
        ("planar_arm", None),
        ("", None),
    ],
)
def test_arm_for_model_name(name, arm):
    assert jd.arm_for_model_name(name) == arm


def test_load_paths_inject_the_compensated_default():
    nominal = jd.profile_values("xarm6")
    expected = (list(nominal.armature), list(nominal.damping), [0.0] * 6)
    assert _arm_values(load_model("xarm6"), "xarm6") == expected
    assert _arm_values(load_model(MODELS_ROOT / "xarm6" / "xarm6.xml"), "xarm6") == expected
    assert _arm_values(load_model(compose_spec("xarm6_with_gripper")), "xarm6") == expected
    assert _arm_values(compose_model("xarm6_with_gripper"), "xarm6") == expected
    assert _arm_values(compose_model(arm="xarm6", gripper="gripper_g2", camera="d435"), "xarm6") == expected
    task_spec = pick_place_load("xarm6", None, None, None).scene_spec()
    assert jd.model_name(task_spec).endswith("pick_place scene")
    assert _arm_values(load_model(task_spec), "xarm6") == expected


def test_none_keeps_mjcf_values_and_mjmodel_is_never_modified():
    legacy = load_model("xarm6", joint_dynamics=None)
    assert _arm_values(legacy, "xarm6") == ([0.1] * 6, [10.0, 10.0, 5.0, 5.0, 5.0, 2.0], [1.0] * 6)
    raw_model = mujoco.MjModel.from_xml_path(str(MODELS_ROOT / "xarm6" / "scene.xml"))
    assert load_model(raw_model) is raw_model
    assert _arm_values(raw_model, "xarm6")[0] == [0.1] * 6
    with pytest.raises(ValueError, match="compiled MjModel"):
        load_model(raw_model, joint_dynamics=jd.JointDynamicsSelection(profile="raw"))
    with pytest.raises(ValueError, match="compiled MjModel"):
        SimRobot(raw_model, joint_dynamics=jd.JointDynamicsSelection(profile="raw"))


def test_unknown_models_are_left_alone_unless_a_selection_is_requested():
    path = FIXTURES / "planar_arm.xml"
    model = load_model(path)
    reference = mujoco.MjModel.from_xml_path(str(path))
    np.testing.assert_array_equal(model.dof_armature, reference.dof_armature)
    with pytest.raises(jd.JointDynamicsError, match="cannot identify the arm"):
        load_model(path, joint_dynamics=jd.JointDynamicsSelection(profile="raw"))


def test_calibration_must_match_the_model_arm():
    calib = jd.load_dynamics_calibration(UNIT_FILE, robot="xarm7")
    with pytest.raises(jd.JointDynamicsError, match="model arm"):
        load_model("xarm6", joint_dynamics=jd.JointDynamicsSelection(calibration=calib))
    model = load_model("xarm7", joint_dynamics=jd.JointDynamicsSelection(profile="raw", calibration=calib))
    assert _arm_values(model, "xarm7")[1][0] == pytest.approx(10.4697)
    assert _arm_values(model, "xarm7")[2][0] == pytest.approx(3.7272)


def test_runtime_injection_equals_compiling_the_values():
    selection = jd.JointDynamicsSelection(profile="raw")
    for name in ("xarm5_with_gripper", "lite6_with_gripper", "uf850"):
        spec = compose_spec(name)
        jd.inject_joint_dynamics_into_spec(spec, selection)
        compiled = spec.compile()
        runtime = compose_model(name, joint_dynamics=selection)
        for field in ("dof_armature", "dof_damping", "dof_frictionloss", "dof_invweight0",
                      "body_invweight0", "actuator_acc0", "dof_M0"):
            np.testing.assert_array_equal(getattr(compiled, field), getattr(runtime, field), err_msg=f"{name} {field}")


def test_export_writes_the_selected_values(tmp_path):
    scene = export_model("xarm5_with_gripper", tmp_path, joint_dynamics=jd.JointDynamicsSelection(profile="raw"))
    xml = (tmp_path / "xarm5_with_gripper.xml").read_text(encoding="utf-8")
    joint1 = re.search(r'<joint name="joint1"[^>]*>', xml).group(0)
    assert 'armature="0.781"' in joint1 and 'damping="15.24"' in joint1 and 'frictionloss="4.67"' in joint1
    assert _arm_values(mujoco.MjModel.from_xml_path(str(scene)), "xarm5")[2] == GENESIS_07B6D83["xarm5"][
        "raw_frictionloss"
    ]
    legacy_dir = tmp_path / "legacy"
    export_model("xarm5_with_gripper", legacy_dir, joint_dynamics=None)
    legacy = mujoco.MjModel.from_xml_path(str(legacy_dir / "scene.xml"))
    assert _arm_values(legacy, "xarm5")[0] == [0.1] * 5


def test_sim_robot_dynamics_payload_and_rail_paths():
    with SimRobot(compose_spec("xarm7_with_gripper"), viewer=False) as robot:
        record = robot.joint_dynamics_record
        assert record["robot"] == "xarm7" and record["profile"] == "compensated"
        assert record["values"]["armature"] == GENESIS_07B6D83["xarm7"]["armature"]
    with SimRobot(mujoco.MjModel.from_xml_path(str(MODELS_ROOT / "xarm6" / "scene.xml"))) as robot:
        assert robot.joint_dynamics_record is None
    dyn = ArmDynamics("xarm6", payload=(1.0, [0.0, 0.0, 0.05]))
    assert dyn.robot == "xarm6"
    assert _arm_values(dyn.model, "xarm6")[0] == GENESIS_07B6D83["xarm6"]["armature"]
    rail = RailSimulation(arm="xarm6")
    assert _arm_values(rail.model, "xarm6")[0] == GENESIS_07B6D83["xarm6"]["armature"]


def test_probe_scene_profile_and_zero_friction_override():
    ctx = build_mujoco_scene("uf850")
    assert read_joint_armature(ctx).tolist() == GENESIS_07B6D83["uf850"]["armature"]
    assert read_joint_damping(ctx).tolist() == GENESIS_07B6D83["uf850"]["damping"]
    assert read_joint_frictionloss(ctx).tolist() == [0.0] * 6
    raw = build_mujoco_scene("uf850", joint_dynamics=jd.JointDynamicsSelection(profile="raw"))
    assert read_joint_frictionloss(raw).tolist() == GENESIS_07B6D83["uf850"]["raw_frictionloss"]
    zeroed = build_mujoco_scene(
        "uf850", joint_dynamics=jd.JointDynamicsSelection(profile="raw"), zero_joint_frictionloss=True
    )
    assert read_joint_frictionloss(zeroed).tolist() == [0.0] * 6
    legacy = build_mujoco_scene("uf850", joint_dynamics=None)
    assert read_joint_frictionloss(legacy).tolist() == [2.0] * 6


def _step_and_hold(robot: str, selection: jd.JointDynamicsSelection | None) -> tuple[np.ndarray, np.ndarray]:
    model = load_model(robot, joint_dynamics=selection)
    data = mujoco.MjData(model)
    dof = ARMS[robot].dof
    lo, hi = model.jnt_range[:dof, 0], model.jnt_range[:dof, 1]
    target = np.clip(np.full(dof, 0.4), lo + 0.1, hi - 0.1)
    data.ctrl[:dof] = target
    for _ in range(int(round(2.0 / model.opt.timestep))):
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))
    return data.qpos[:dof] - target, data.qvel[:dof].copy()


@pytest.mark.slow
@pytest.mark.parametrize("profile", jd.PROFILES)
@pytest.mark.parametrize("robot", sorted(ARMS))
def test_position_servos_settle_with_injected_values(robot, profile):
    # The PD servos sag under gravity (up to ~75 mrad on xArm 6 here) with any joint values;
    # the injected profiles must settle and hold like the MJCF baseline, including the Lite 6
    # wrist joints whose armature drops from 0.05 to 0.001-0.002.
    error, qvel = _step_and_hold(robot, jd.JointDynamicsSelection(profile=profile))
    legacy_error, _ = _step_and_hold(robot, None)
    assert float(np.max(np.abs(qvel))) < 1e-2
    assert float(np.max(np.abs(np.abs(error) - np.abs(legacy_error)))) < 1.5e-3


# -- torque sources ------------------------------------------------------------


def test_measured_torque_model_and_band_excess():
    values = jd.JointDynamicsValues((0.5, 0.5), (10.0, 2.0), (4.0, 1.0))
    center, band = jd.measured_torque_model([1.0, -2.0], [0.2, 0.0], source="estimated")
    assert center.tolist() == [1.0, -2.0] and band.tolist() == [0.0, 0.0]
    center, band = jd.measured_torque_model([1.0, -2.0], [0.2, 0.0], source="current", values=values)
    assert center.tolist() == pytest.approx([1.0 + 2.0 + 4.0, -2.0])
    assert band.tolist() == [0.0, 1.0]
    excess = jd.band_excess([7.5, -2.5], center, band)
    assert excess.tolist() == pytest.approx([0.5, 0.0])
    assert jd.band_excess([7.0, -3.5], center, band).tolist() == pytest.approx([0.0, -0.5])
    with pytest.raises(jd.JointDynamicsError):
        jd.measured_torque_model([1.0], [0.0], source="current")
    with pytest.raises(jd.JointDynamicsError):
        jd.measured_torque_model([1.0], [0.0], source="voltage")


def test_arm_dynamics_expected_torque_sources():
    dyn = ArmDynamics("xarm6")
    q = np.array([0.0, -0.5, -0.5, 0.0, 1.0, 0.0])
    qd = np.array([0.3, 0.0, 0.0, 0.0, 0.0, -0.2])
    qdd = np.array([0.0, 0.5, 0.0, 0.0, 0.0, 0.0])
    est, est_band = dyn.expected_torque(q, qd, qdd)
    rigid = dyn.mass_matrix(q) @ qdd + dyn.gravity(q) + dyn.coriolis(q, qd)
    np.testing.assert_allclose(est, rigid, atol=1e-9)
    assert not est_band.any()
    damping = np.array(GENESIS_07B6D83["xarm6"]["damping"])
    np.testing.assert_allclose(est, dyn.inverse_dynamics(q, qd, qdd) - damping * qd, atol=1e-9)
    cur, cur_band = dyn.expected_torque(q, qd, qdd, source="current")
    raw = GENESIS_07B6D83["xarm6"]["raw_frictionloss"]
    assert cur[0] - est[0] == pytest.approx(13.31 * 0.3 + raw[0])
    assert cur[5] - est[5] == pytest.approx(2.04 * -0.2 - raw[5])
    assert cur_band.tolist() == [0.0, raw[1], raw[2], raw[3], raw[4], 0.0]
    unknown = ArmDynamics(FIXTURES / "planar_arm.xml")
    with pytest.raises(ValueError, match="pass values"):
        unknown.expected_torque(np.zeros(unknown.n_arm), np.zeros(unknown.n_arm), np.zeros(unknown.n_arm),
                                source="current")


def _fake_hardware_session(currents_for_pose):
    from ufactory_mujoco.dynamics.session import RealRobotSample

    session = MagicMock()
    session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    session.arm.tcp_offset = [0.0] * 6
    session.arm.get_robot_sn.return_value = (0, "XI130505L56A01")
    session.arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    session.restore_controller_config.return_value = []

    def sample_at_hold(q, **kwargs):
        del kwargs
        q = np.asarray(q, dtype=float)
        return RealRobotSample(q=q, qvel=np.zeros(6), tau=np.zeros(6), settled=True, n_samples=5,
                               current=currents_for_pose(q), current_std=np.full(6, 0.01))

    session.sample_at_hold.side_effect = sample_at_hold
    return session


@pytest.mark.slow
@pytest.mark.parametrize("offset_nm, expect_rc", [(2.0, 0), (60.0, 1)])
def test_hardware_check_current_source_uses_the_friction_band(monkeypatch, tmp_path, offset_nm, expect_rc):
    gravity = ArmDynamics("xarm6")
    kt = jd.kt_output("xarm6")

    def currents(q):
        tau = gravity.gravity(q)
        tau[1] += offset_nm  # inside J2's 4.16 Nm band, or far outside it
        return tau / kt

    session = _fake_hardware_session(currents)
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda ip: "XI130505L56A01")
    monkeypatch.setattr(
        dyn_cli,
        "_start_rt30000_stream",
        lambda ip: (_ for _ in ()).throw(OSError("no port-30000 stream in test")),
    )
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *args, **kwargs: session)
    jsonl = tmp_path / "check.jsonl"
    rc = dyn_cli.cli_hardware_check([
        "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--nominal-model", "--poses", "0,1",
        "--torque-source", "current", "--report", str(tmp_path / "check.csv"), "--jsonl-report", str(jsonl),
    ])
    assert rc == expect_rc
    records = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]
    run_config = next(r["data"] for r in records if r["type"] == "run_config")
    assert run_config["torque_source"] == "current"
    assert run_config["kt_output_nm_per_a"] == GENESIS_07B6D83["xarm6"]["kt"]
    assert run_config["dynamics_profile"] == "compensated"
    assert run_config["joint_armature"] == GENESIS_07B6D83["xarm6"]["armature"]
    assert run_config["joint_frictionloss"] == [0.0] * 6
    samples = [r["data"] for r in records if r["type"] == "sample"]
    assert samples and all(s["tau_current"] is not None for s in samples)
    band = GENESIS_07B6D83["xarm6"]["raw_frictionloss"]
    assert samples[0]["friction_band_nm"] == band
    for s in samples:
        # the reports keep the measured kt_out * current; only the verdict uses the band
        assert s["tau_real"] == pytest.approx(s["tau_current"])
        assert s["torque_compare"]["source_sdk"] == "kt_output_x_motor_current_mean"
        j2 = s["torque_compare"]["joints"][1]
        residual = s["tau_current"][1] - s["pd_hold_tau"][1]
        assert residual == pytest.approx(offset_nm, abs=0.2)
        assert s["signed_err"][1] == pytest.approx(-residual)
        assert j2["band_use"] == pytest.approx(abs(residual) / band[1])
        assert j2["outside_band_nm"] == pytest.approx(max(abs(residual) - band[1], 0.0))
        assert s["abs_err"][1] == pytest.approx(j2["outside_band_nm"])
        assert s["max_band_use"] >= j2["band_use"]
    import csv

    rows = list(csv.DictReader((tmp_path / "check.csv").open(encoding="utf-8")))
    assert rows and {"max_band_use", "friction_band_J6_nm", "band_use_J6", "outside_band_J6_nm"} <= set(rows[0])
    assert float(rows[0]["sdk_tau_mean_J2_nm"]) == pytest.approx(samples[0]["tau_current"][1], abs=1e-5)
    assert float(rows[0]["friction_band_J2_nm"]) == pytest.approx(band[1])


def test_report_compare_refuses_mixed_torque_sources(tmp_path):
    from ufactory_mujoco.dynamics.report import DynamicsSample, ValidationStatus, write_csv_report

    def jsonl(name, run_config):
        path = tmp_path / name
        lines = [{"type": "run_config", "data": run_config}, {"type": "sample", "data": {"signed_err": [0.1] * 6}}]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        return str(path)

    estimated = jsonl("est.jsonl", {"version": "4"})
    current = jsonl("cur.jsonl", {"version": "4", "torque_source": "current"})
    assert dyn_cli.cli_report_compare([estimated, current]) == 2
    assert dyn_cli.cli_report_compare([current, current]) == 0

    def csv_report(name, band):
        sample = DynamicsSample(pose="0", q=np.zeros(6), ee_z_mm=200.0, status=ValidationStatus.PASS,
                                pd_hold_tau=np.zeros(6), tau_real=np.full(6, 0.5), abs_err=np.zeros(6),
                                rel_err=np.zeros(6), friction_band_nm=band)
        path = tmp_path / name
        write_csv_report([sample], path)
        return path

    est_csv = csv_report("est.csv", None)
    cur_csv = csv_report("cur.csv", np.ones(6))
    assert "friction_band_J1_nm" not in est_csv.read_text(encoding="utf-8").splitlines()[0]
    assert dyn_cli.cli_report_compare([str(est_csv), str(cur_csv)]) == 2
    assert dyn_cli.cli_report_compare([str(cur_csv), current]) == 0


def test_hardware_check_rejects_a_calibration_for_another_unit(monkeypatch, tmp_path):
    data = _unit_data()
    data.update(robot_key="xarm6_1305", serial_number="XI130505L56A01")
    data["joints"].pop("joint7")
    good = _write_yaml(tmp_path / "unit_xarm6.yaml", data)
    session = _fake_hardware_session(lambda q: np.zeros(6))
    session.arm.get_robot_sn.return_value = (0, "XI130505L56A99")
    monkeypatch.setattr(dyn_cli, "_fetch_robot_sn_from_ip", lambda ip: "XI130505L56A99")
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.RealRobotSession", lambda *args, **kwargs: session)
    with pytest.raises(jd.JointDynamicsError, match="SN|serial_number"):
        dyn_cli.cli_hardware_check([
            "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--nominal-model", "--poses", "0",
            "--dynamics-calibration", str(good), "--report", str(tmp_path / "c.csv"),
            "--jsonl-report", str(tmp_path / "c.jsonl"),
        ])
    session.sample_at_hold.assert_not_called()


def test_hold_current_only_prints_the_current_based_torque(capsys):
    reference = ArmDynamics("xarm6", joint_dynamics=None)
    session = MagicMock()
    session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    q = np.array([0.0, -0.5, -0.5, 0.0, 1.0, 0.0])
    session.get_joint_states.return_value = (q, np.zeros(6), reference.gravity(q))
    session.get_joints_torque.return_value = None
    session.read_joint_currents.return_value = reference.gravity(q) / jd.kt_output("xarm6")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dyn_cli, "is_hardware_ft_sensor_enabled", lambda arm: False)
        rc = dyn_cli._run_hold_current_only(session, reference, torque_source="current", robot="xarm6")
    out = capsys.readouterr().out
    assert rc == 0 and "kt_out * current" in out and "L2(beyond band)    : 0.0000 Nm" in out
    session.read_joint_currents.return_value = None
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dyn_cli, "is_hardware_ft_sensor_enabled", lambda arm: False)
        assert dyn_cli._run_hold_current_only(session, reference, torque_source="current", robot="xarm6") == 1


# -- CLI surfaces ------------------------------------------------------------------


def test_export_model_cli_profile_and_calibration(tmp_path):
    from ufactory_mujoco.cli import main

    out = tmp_path / "x7"
    assert main(["export-model", "xarm7_with_gripper", "--out-dir", str(out), "--dynamics-profile", "raw",
                 "--dynamics-calibration", str(UNIT_FILE)]) == 0
    model = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    assert _arm_values(model, "xarm7")[1][0] == pytest.approx(10.4697)
    assert _arm_values(model, "xarm7")[2][0] == pytest.approx(3.7272)
    assert main(["export-model", "xarm6_with_gripper", "--out-dir", str(tmp_path / "x6"),
                 "--dynamics-calibration", str(UNIT_FILE)]) == 2


def test_task_cli_rejects_dynamics_options_on_the_controller(tmp_path):
    from ufactory_mujoco.tasks._common import manipulation_main

    report = tmp_path / "r.json"
    rc = manipulation_main("pick-place", ["--robot", "xarm6", "--mode", "real", "--dynamics-profile", "raw",
                                          "--headless", "--report", str(report)])
    assert rc == 2
    assert "runs on the controller" in json.loads(report.read_text(encoding="utf-8"))["error"]
