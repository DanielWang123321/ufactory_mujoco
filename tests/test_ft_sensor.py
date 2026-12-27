"""Tests for the 13 public ft_sensor models, AI1500Reader, SimRobot integration, and Example 11."""

from __future__ import annotations

import importlib
import io
import itertools
import subprocess
import sys
import xml.etree.ElementTree as ET
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from ufactory_mujoco import (
    AI1500Reader,
    FTSensorReader,
    SafetyGateError,
    SimRobot,
    apply_ft_sensor_wrench,
    is_hardware_ft_sensor_enabled,
    model_dir,
    read_hardware_ft_sensor,
    read_hardware_ft_sensor_config,
    resolve_model_path,
)
from ufactory_mujoco.compose import initial_keyframe
from ufactory_mujoco.ft_sensor import EXT_NOISE_STD, RAW_NOISE_STD
from ufactory_mujoco.robots import FT_SENSOR_TOOLS

REPO_ROOT = Path(__file__).resolve().parent.parent
ROBOTS = ("xarm5", "xarm6", "xarm7", "uf850")
COMBO_SUFFIX = {
    "none": "_with_ft_sensor",
    "gripper": "_with_ft_sensor_and_gripper",
    "vacuum_gripper": "_with_ft_sensor_and_vacuum_gripper",
}
FLANGE_BODY = {"xarm5": "link5", "xarm6": "link6", "xarm7": "link7", "uf850": "link6"}
ALL_FT_MODELS = ("ft_sensor",) + tuple(
    f"{arm}{suffix}" for arm, suffix in itertools.product(ROBOTS, COMBO_SUFFIX.values())
)


def _name_id(model: mujoco.MjModel, kind: int, name: str) -> int:
    idx = mujoco.mj_name2id(model, kind, name)
    assert idx >= 0, f"Missing {kind}: {name}"
    return idx


def _key_data(model: mujoco.MjModel, key_name: str | None = None) -> mujoco.MjData:
    """Data at keyframe ``key_name``; ``None`` is the model's initial keyframe."""
    data = mujoco.MjData(model)
    if key_name is None:
        key = initial_keyframe(model)
    else:
        key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key_name)
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    return data


def _standalone() -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_path(str(resolve_model_path("ft_sensor")))
    data = _key_data(model)
    return model, data


def test_mjcf_authoring_and_scene_step_contracts():
    """Verify shell inertia on all 13 F/T models, and 1 ms timestep / inertials / clean step on samples.

    Full compile/step sweep of all models lives in test_all_models.py.
    """
    for name in ALL_FT_MODELS:
        root = ET.parse(resolve_model_path(name, scene=False)).getroot()
        for mesh_el in root.findall("./asset/mesh"):
            file_attr = mesh_el.get("file", "")
            if file_attr.endswith(".msh") and "ft_sensor/visual/" in file_attr:
                assert mesh_el.get("inertia") == "shell", name

    for name in ("ft_sensor", "xarm6_with_ft_sensor_and_gripper"):
        model = mujoco.MjModel.from_xml_path(str(resolve_model_path(name)))
        assert model.opt.timestep == pytest.approx(0.001)
        sensor_base = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "ft_sensor_base")
        sensor_out = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "ft_sensor_output")
        m_base = float(model.body_mass[sensor_base])
        m_out = float(model.body_mass[sensor_out])
        assert m_base == pytest.approx(0.45)
        assert m_out == pytest.approx(0.15)
        assert m_base + m_out == pytest.approx(0.6)
        np.testing.assert_allclose(model.body_ipos[sensor_out], [0.0, 0.0, -0.01166], atol=1e-12)
        com_combined_z = (
            m_base * model.body_ipos[sensor_base, 2] + m_out * (0.0586 + model.body_ipos[sensor_out, 2])
        ) / 0.6
        assert com_combined_z == pytest.approx(0.022, abs=1e-12)
        site_id = _name_id(model, mujoco.mjtObj.mjOBJ_SITE, "ft_sensor_site")
        np.testing.assert_allclose(model.site_pos[site_id], [0.0, 0.0, -0.01585], atol=1e-12)
        assert int(model.site_group[site_id]) == 4

        data = _key_data(model)
        assert data.ncon == 0
        reader = FTSensorReader(model, data)
        reader.update()
        for _ in range(50):
            mujoco.mj_step(model, data)
            reading = reader.update()
        assert np.isfinite(data.qpos).all()
        assert np.isfinite(reading.raw).all()
        assert not any(w.number for w in data.warning)


TOOL_CAMERA = tuple(
    (tool, camera)
    for tool, camera in itertools.product((None, *FT_SENSOR_TOOLS), (None, "d435"))
    if not (tool == "bio_gripper_g2" and camera)
)
# xArm 5/6/7 start every stack from the same ready pose, so each tool/camera pair runs on one
# of them in turn. UF850 starts most stacks from the all-zero home, close to the floor, so it
# runs every tool with the camera where the tool takes one.
STACK_CASES = tuple(
    (robot, tool, camera) for robot, (tool, camera) in zip(itertools.cycle(("xarm5", "xarm6", "xarm7")), TOOL_CAMERA)
) + tuple(("uf850", tool, None if tool == "bio_gripper_g2" else "d435") for tool in (None, *FT_SENSOR_TOOLS))


@pytest.mark.slow
@pytest.mark.parametrize("robot,tool,camera", STACK_CASES)
def test_ft_sensor_stacks_stand_adapter_and_every_xarm_tool(robot, tool, camera):
    """Flange -> AI1500 (+58.6) -> [stand (+3) + camera] -> [Robotiq adapter (+11)] -> tool (genesis schema 6)."""
    from ufactory_mujoco.compose import compose_model

    # Scenes include the floor, so the contact checks below cover the floor as well as the arm.
    plain = compose_model(arm=robot, gripper=tool, camera=camera, scene=True)
    stacked = compose_model(arm=robot, ft_sensor=True, gripper=tool, camera=camera, scene=True)

    assert (stacked.nq, stacked.nv, stacked.nu, stacked.njnt, stacked.neq) == (
        plain.nq,
        plain.nv,
        plain.nu,
        plain.njnt,
        plain.neq,
    )
    assert stacked.nsensor == plain.nsensor + 2
    for attr in (
        "jnt_type",
        "jnt_range",
        "actuator_ctrlrange",
        "actuator_forcerange",
        "actuator_gainprm",
        "actuator_biasprm",
        "eq_data",
    ):
        np.testing.assert_allclose(getattr(stacked, attr), getattr(plain, attr), atol=1e-12, rtol=0)
    for i in range(plain.nbody):
        body_name = mujoco.mj_id2name(plain, mujoco.mjtObj.mjOBJ_BODY, i)
        if body_name is None:
            continue
        new_id = _name_id(stacked, mujoco.mjtObj.mjOBJ_BODY, body_name)
        assert stacked.body_mass[new_id] == pytest.approx(plain.body_mass[i], abs=1e-12)

    assert float(stacked.body_subtreemass[0] - plain.body_subtreemass[0]) == pytest.approx(0.6, abs=1e-9)
    if camera:
        stand = _name_id(stacked, mujoco.mjtObj.mjOBJ_BODY, "camera_stand")
        assert stacked.body(int(stacked.body_parentid[stand])).name == "ft_sensor_output"

    plain_data, stacked_data = _key_data(plain, "ready"), _key_data(stacked, "ready")
    flange = _name_id(stacked, mujoco.mjtObj.mjOBJ_BODY, FLANGE_BODY[robot])
    rot = stacked_data.xmat[flange].reshape(3, 3)

    def tcp_in_flange(model, data):
        site = _name_id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        return rot.T @ (data.site_xpos[site] - data.xpos[flange])

    np.testing.assert_allclose(tcp_in_flange(stacked, stacked_data),
                               tcp_in_flange(plain, plain_data) + [0.0, 0.0, 0.0586], atol=1e-6)
    assert stacked_data.ncon == 0
    init = _key_data(stacked)  # init keyframe when the tool would reach the floor at home
    assert init.ncon == 0


@pytest.mark.parametrize("robot", ROBOTS)
def test_mounted_g2_actuator_remains_movable(robot):
    name = f"{robot}_with_ft_sensor_and_gripper"
    model = mujoco.MjModel.from_xml_path(str(resolve_model_path(name)))
    data = _key_data(model)
    actuator = _name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
    joint = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_driver_joint")
    adr = int(model.jnt_qposadr[joint])
    initial = float(data.qpos[adr])
    data.ctrl[actuator] = float(model.actuator_ctrlrange[actuator, 1])
    for _ in range(400):
        mujoco.mj_step(model, data)
    assert abs(float(data.qpos[adr]) - initial) > 0.02
    assert np.isfinite(data.qpos).all()
    assert not any(w.number for w in data.warning)


@pytest.mark.parametrize("axis,sign", tuple(itertools.product(range(6), (-1.0, 1.0))))
def test_each_applied_axis_and_direction(axis, sign):
    model, data = _standalone()
    wrench = np.zeros(6)
    wrench[axis] = sign * (4.0 if axis < 3 else 2.0)
    apply_ft_sensor_wrench(model, data, wrench[:3], wrench[3:])
    reading = AI1500Reader(model, data).update()
    expected_grav = np.array([0.0, 0.0, -0.15 * 9.81, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(reading.ext, wrench, atol=1e-8, rtol=0)
    np.testing.assert_allclose(reading.raw, wrench + expected_grav, atol=1e-8, rtol=0)


def test_output_load_gravity_offset_and_rotated_frame():
    spec = mujoco.MjSpec.from_file(str(model_dir("ft_sensor") / "ft_sensor.xml"))
    payload_body = spec.body("ft_sensor_output").add_body(name="payload", pos=[0.1, 0.0, 0.0])
    payload_body.add_geom(
        name="payload",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.01, 0.0, 0.0],
        mass=1.0,
        contype=0,
        conaffinity=0,
    )
    model = spec.compile()
    data = _key_data(model)
    reading = AI1500Reader(model, data).update()
    np.testing.assert_allclose(reading.raw, [0.0, 0.0, -1.15 * 9.81, 0.0, 0.981, 0.0], atol=1e-8, rtol=0)
    np.testing.assert_allclose(reading.ext, np.zeros(6), atol=1e-8, rtol=0)

    # Rotate 90 deg about +X so sensor +Z points along -Y world and +Y points along +Z world (gravity along -Y_local)
    spec_rot = mujoco.MjSpec.from_file(str(model_dir("ft_sensor") / "ft_sensor.xml"))
    spec_rot.body("ft_sensor_base").quat = [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]
    rot_model = spec_rot.compile()
    rot_data = _key_data(rot_model)
    unloaded = AI1500Reader(rot_model, rot_data).update()
    np.testing.assert_allclose(unloaded.ext, np.zeros(6), atol=1e-8, rtol=0)
    np.testing.assert_allclose(unloaded.raw[:3], [0.0, -0.15 * 9.81, 0.0], atol=1e-8, rtol=0)

    local = np.array([2.0, 3.0, 4.0, 0.5, -0.7, 0.9])
    apply_ft_sensor_wrench(rot_model, rot_data, local[:3], local[3:])
    loaded = AI1500Reader(rot_model, rot_data).update()
    np.testing.assert_allclose(loaded.ext, local, atol=1e-8, rtol=0)

    # Force applied at +58.6 mm output face (+15.85 mm ahead of the +42.75 mm sensing site) induces r x F torque
    clear_model, clear_data = _standalone()
    apply_ft_sensor_wrench(clear_model, clear_data, [10.0, 0.0, 0.0], [0.0, 0.0, 0.0], at_output_face=True)
    face_reading = AI1500Reader(clear_model, clear_data).update()
    np.testing.assert_allclose(face_reading.ext, [10.0, 0.0, 0.0, 0.0, 0.1585, 0.0], atol=1e-8, rtol=0)


def test_200hz_sample_hold_and_reset():
    model, data = _standalone()
    reader = AI1500Reader(model, data)
    assert reader.update().sample_time_s == 0.0
    apply_ft_sensor_wrench(model, data, [2.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    same_time = reader.update()
    assert same_time.raw[0] == pytest.approx(2.0)
    assert same_time.ext[0] == pytest.approx(2.0)
    assert same_time.sampled[0] == 0.0
    for _ in range(4):
        mujoco.mj_step(model, data)
        sample = reader.update()
        assert sample.sample_time_s == 0.0
        assert sample.sampled[0] == 0.0
    mujoco.mj_step(model, data)
    sample = reader.update()
    assert sample.sample_time_s == pytest.approx(0.005)
    assert sample.sampled[0] == pytest.approx(2.0)

    mujoco.mj_step(model, data)
    mujoco.mj_step(model, data)
    with pytest.raises(ValueError, match="each 1 ms step"):
        reader.update()
    reader.reset()
    assert reader.update().sample_time_s == pytest.approx(0.007)

    mujoco.mj_resetData(model, data)
    with pytest.raises(ValueError, match="reset"):
        reader.update()
    reader.reset()
    assert reader.update().sample_time_s == 0.0


@pytest.mark.parametrize("axis,limit,overload", [(0, 400.0, 600.0), (3, 20.0, 30.0)])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_range_overload_and_quantization(axis, limit, overload, sign):
    model, data = _standalone()
    reader = AI1500Reader(model, data)
    for value, expected_range, expected_overload in (
        (limit, False, False),
        (limit + 0.001, True, False),
        (overload - 0.001, True, False),
        (overload, True, True),
    ):
        wrench = np.zeros(6)
        wrench[axis] = sign * value
        apply_ft_sensor_wrench(model, data, wrench[:3], wrench[3:])
        reader.reset()
        reading = reader.update()
        assert bool(reading.overrange[axis]) is expected_range
        assert bool(reading.overload[axis]) is expected_overload
        assert reading.raw[axis] == pytest.approx(sign * value)
        assert reading.sampled[axis] == float(np.float32(reading.raw[axis]))


def test_invalid_timestep_rejected_by_reader_and_sim_robot():
    model, data = _standalone()
    model.opt.timestep = 0.002
    with pytest.raises(ValueError, match="AI1500Reader requires a 0.001 s") as reader_exc:
        AI1500Reader(model, data)

    with pytest.raises(ValueError, match="AI1500Reader requires a 0.001 s") as sim_exc:
        SimRobot(resolve_model_path("ft_sensor"), timestep=0.002)
    assert str(reader_exc.value) == str(sim_exc.value)


def test_downstream_contact_reaches_sensor():
    spec = mujoco.MjSpec.from_file(str(model_dir("ft_sensor") / "ft_sensor.xml"))
    spec.body("ft_sensor_output").add_geom(
        name="plate",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.02],
        size=[0.025, 0.025, 0.005],
        mass=0.0,
        contype=1,
        conaffinity=1,
    )
    ball = spec.worldbody.add_body(name="ball", pos=[0.0, 0.0, 0.21])
    ball.add_freejoint()
    ball.add_geom(
        name="ball_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.01, 0.0, 0.0],
        mass=0.1,
        friction=[0.8, 0.01, 0.001],
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    reader = AI1500Reader(model, data)
    reader.update()
    peak = 0.0
    for _ in range(400):
        mujoco.mj_step(model, data)
        peak = max(peak, abs(float(reader.update().raw[2])))
    assert peak > 1.0
    assert data.ncon > 0
    rest_reading = reader.update()
    assert rest_reading.raw[2] == pytest.approx(-(0.15 + 0.1) * 9.81, abs=0.02)
    assert rest_reading.ext[2] == pytest.approx(-0.981, abs=0.02)
    assert not any(w.number for w in data.warning)


def test_sim_robot_auto_attaches_reader_and_g2_works():
    with SimRobot(resolve_model_path("xarm6")) as bare:
        assert not bare.has_ft_sensor
        assert bare.ft_sensor is None
        assert bare.ft_sensor_reading is None
        with pytest.raises(NotImplementedError, match="no force/torque sensor"):
            bare.get_ft_sensor_reading()

    with SimRobot(resolve_model_path("xarm6_with_ft_sensor_and_gripper")) as robot:
        assert robot.has_ft_sensor
        assert isinstance(robot.ft_sensor, AI1500Reader)
        assert robot.ft_sensor_reading is not None
        assert robot.has_gripper
        robot.close_gripper(wait=True)
        closed_gap_mm = robot.get_gripper_gap(measured=True) * 1000.0
        robot.open_gripper(wait=True)
        open_gap_mm = robot.get_gripper_gap(measured=True) * 1000.0
        assert closed_gap_mm < 5.0
        assert abs(open_gap_mm - 84.0) < 2.0

        reading = robot.get_ft_sensor_reading()
        assert np.isfinite(reading.sampled).all()
        assert reading.sample_time_s > 0.0
        assert reading.source == "sim"
        # At ready (tool pointing vertically down), static raw equals G2 + floating head weight (+8.84 N along +Z).
        np.testing.assert_allclose(reading.raw[:3], [0.0, 0.0, 8.8429], atol=0.05, rtol=0)
        np.testing.assert_allclose(reading.ext, np.zeros(6), atol=0.02, rtol=0)
        apply_ft_sensor_wrench(robot.model, robot.data, [3.0, -2.0, 0.0], [0.0, 0.0, 0.0])
        tared = robot.zero_ft_sensor()
        np.testing.assert_allclose(tared.ext, np.zeros(6), atol=1e-6, rtol=0)
        robot.data.xfrc_applied[:] = 0.0
        reset_reading = robot.reset_ft_sensor()
        assert reset_reading.sample_time_s == pytest.approx(robot.data.time)


def test_example_11_headless_and_non_sensor_rejection():
    script = REPO_ROOT / "examples" / "simulation" / "11_force_torque_sensor.py"
    ex11 = importlib.import_module("examples.simulation.11_force_torque_sensor")

    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--model",
            "xarm6_with_ft_sensor_and_gripper",
            "--duration",
            "0.2",
            "--headless",
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert "PASS" in res.stdout

    out_buf = io.StringIO()
    with (
        patch.object(
            sys, "argv", ["11_force_torque_sensor.py", "--model", "ft_sensor", "--duration", "0.2", "--headless"]
        ),
        redirect_stdout(out_buf),
    ):
        ex11.main()
    assert "PASS" in out_buf.getvalue()

    err_buf = io.StringIO()
    with (
        patch.object(sys, "argv", ["11_force_torque_sensor.py", "--model", "xarm6", "--headless"]),
        redirect_stderr(err_buf),
        pytest.raises(SystemExit) as rejected,
    ):
        ex11.main()
    assert rejected.value.code == 2
    assert "no force/torque sensor" in err_buf.getvalue()


def test_clear_ft_sensor_wrench_zeros_applied_load():
    from ufactory_mujoco import apply_ft_sensor_wrench, clear_ft_sensor_wrench

    with SimRobot(model_dir("ft_sensor") / "scene.xml", viewer=False) as robot:
        base = robot.get_ft_sensor_reading().raw.copy()
        apply_ft_sensor_wrench(robot.model, robot.data, [2.0, -3.0, -5.0], [0.1, -0.1, 0.05])
        loaded = robot.get_ft_sensor_reading().raw.copy()
        assert np.linalg.norm(loaded - base) > 5.0
        clear_ft_sensor_wrench(robot.model, robot.data)
        cleared = robot.get_ft_sensor_reading().raw.copy()
        np.testing.assert_allclose(cleared, base, atol=1e-9)


def test_two_body_split_preserves_mass_matrix_and_gravity_bias():
    xml_path = resolve_model_path("xarm6_with_ft_sensor", scene=False)
    m_split = mujoco.MjModel.from_xml_path(str(xml_path))
    d_split = mujoco.MjData(m_split)

    # Merge the two sensor inertials back into ft_sensor_base to verify dynamics equivalence
    spec = mujoco.MjSpec.from_file(str(xml_path))
    base_b = spec.body("ft_sensor_base")
    out_b = spec.body("ft_sensor_output")
    radius, height = 0.0388, 0.0636
    base_b.mass = 0.6
    base_b.ipos = [0.0, 0.0, 0.022]
    base_b.inertia = [
        0.6 * (3 * radius**2 + height**2) / 12,
        0.6 * (3 * radius**2 + height**2) / 12,
        0.6 * radius**2 / 2,
    ]
    out_b.mass = 0.0
    out_b.inertia = [0.0, 0.0, 0.0]
    m_single = spec.compile()
    d_single = mujoco.MjData(m_single)

    rng = np.random.default_rng(7)
    for _ in range(5):
        q = rng.uniform(-1.0, 1.0, m_split.nq)
        qd = rng.uniform(-1.0, 1.0, m_split.nv)
        for m, d in ((m_split, d_split), (m_single, d_single)):
            d.qpos[:] = q
            d.qvel[:] = qd
            mujoco.mj_forward(m, d)
        m_a = np.zeros((m_split.nv, m_split.nv))
        m_b = np.zeros((m_single.nv, m_single.nv))
        mujoco.mj_fullM(m_split, d_split, m_a)
        mujoco.mj_fullM(m_single, d_single, m_b)
        np.testing.assert_allclose(m_a, m_b, atol=1e-14, rtol=0)
        np.testing.assert_allclose(d_split.qfrc_bias, d_single.qfrc_bias, atol=1e-14, rtol=0)


def test_calibrated_noise_and_hardware_ft_helpers():
    model, data = _standalone()
    reader = AI1500Reader(model, data, noise_std="calibrated", seed=0)
    samples_raw = []
    samples_ext = []
    for _ in range(500):
        mujoco.mj_step(model, data)
        rd = reader.update()
        samples_raw.append(rd.raw)
        samples_ext.append(rd.ext)
    np.testing.assert_allclose(np.std(samples_raw, axis=0), RAW_NOISE_STD, rtol=0.18, atol=1e-4)
    np.testing.assert_allclose(np.std(samples_ext, axis=0), EXT_NOISE_STD, rtol=0.18, atol=1e-4)

    class _FakeHW:
        def __init__(self) -> None:
            self.ft_sensor_is_enable = True
            self.err_calls = 0
            self.error_code = 0

        def get_err_warn_code(self):
            return 0, (self.error_code, 0)

        def get_ft_sensor_config(self):
            return 0, [0, 1, 1, 1, 200, 0.17, 0.0, [0.0, 0.0, 0.0042], [0.0] * 6]

        def get_ft_sensor_data(self, is_raw: bool = False):
            return 0, ([1.0, 2.0, 3.0, 0.1, 0.2, 0.3] if is_raw else [0.1, 0.0, -0.2, 0.0, 0.01, 0.0])

        def get_ft_sensor_error(self):
            self.err_calls += 1
            return 0, 0

    hw = _FakeHW()
    assert is_hardware_ft_sensor_enabled(hw) is True
    cfg = read_hardware_ft_sensor_config(hw)
    assert cfg["ft_freq_hz"] == 200 and cfg["ft_mass_kg"] == pytest.approx(0.17)
    rd = read_hardware_ft_sensor(hw)
    assert rd.source == "hardware"
    np.testing.assert_allclose(rd.raw, [1.0, 2.0, 3.0, 0.1, 0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(rd.ext, [0.1, 0.0, -0.2, 0.0, 0.01, 0.0], atol=1e-6)
    assert hw.err_calls == 0

    hw.error_code = 11
    with pytest.raises(SafetyGateError, match="controller error"):
        read_hardware_ft_sensor(hw)


def test_read_hardware_ft_sensor_uses_raw_for_overrange_and_overload():
    class _RawOverloadHW:
        ft_sensor_is_enable = True
        error_code = 0

        def get_err_warn_code(self):
            return 0, (0, 0)

        def get_ft_sensor_data(self, is_raw: bool = False):
            # Heavy tared bias: raw exceeds 600 N overload while tared ext stays well below 400 N range
            return 0, ([605.0, 0.0, 0.0, 0.0, 0.0, 0.0] if is_raw else [50.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    rd = read_hardware_ft_sensor(_RawOverloadHW())
    assert bool(rd.overrange[0]) is True
    assert bool(rd.overload[0]) is True
    assert not bool(np.any(rd.overrange[1:]))
    assert not bool(np.any(rd.overload[1:]))


def test_p2_25_latches_1khz_transient_overrange_and_overload():
    """P2-25: 1 kHz transient spike between 200 Hz sample boundaries latches into next committed sample."""
    from ufactory_mujoco import load_model

    model = load_model("xarm6_with_ft_sensor")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    reader = AI1500Reader(model, data)

    spike = np.array([700.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    zero = np.zeros(6)
    step_idx = {"i": 0}

    def _fake_wrench():
        return (spike.copy() if step_idx["i"] == 2 else zero.copy()), zero.copy()

    with patch.object(reader, "_raw_ideal_and_gravity", side_effect=_fake_wrench):
        # t=0.0 (initial sample_due): zero
        r0 = reader.update()
        assert not bool(r0.overrange[0]) and not bool(r0.overload[0])
        for i in range(1, 5):
            step_idx["i"] = i
            data.time = i * 0.001
            reader.update()
        # t=0.005 (sample_due): instantaneous wrench is zero, but t=0.002 transient spike was latched!
        step_idx["i"] = 5
        data.time = 0.005
        r5 = reader.update()
        assert bool(r5.overrange[0]) is True
        assert bool(r5.overload[0]) is True
        # Subsequent clean window clears the latch on the next commit (t=0.010).
        for i in range(6, 11):
            step_idx["i"] = i
            data.time = i * 0.001
            r_cur = reader.update()
        assert not bool(r_cur.overrange[0]) and not bool(r_cur.overload[0])


def test_f4_legacy_resolution_alias_removed():
    from ufactory_mujoco import ft_sensor

    assert hasattr(ft_sensor, "ACCURACY_SPEC")
    assert not hasattr(ft_sensor, "RESOLUTION")
    assert FTSensorReader is AI1500Reader
