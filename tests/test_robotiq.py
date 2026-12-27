"""Robotiq 2F-85, Robotiq 2F-140, and 11 mm robotiq_mounting adapter tests."""

from __future__ import annotations

import dataclasses
import importlib
import io
import sys
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
from _helpers import SYNTHETIC_XARM6_SN, read_binary_stl, synthetic_calibration_path

from ufactory_mujoco import (
    RobotiqController,
    SimRobot,
    XArmRobot,
    compose_model,
    compose_spec,
    model_dir,
    resolve_arm_scene,
    resolve_model_path,
)
from ufactory_mujoco.config import ConfigError
from ufactory_mujoco.grippers import (
    gripper_object_contact_forces_n,
    identify_gripper,
    measured_robotiq_pad_gap_mm,
)
from ufactory_mujoco.robotiq import (
    ROBOTIQ_2F_85_JOINT_NAMES,
    ROBOTIQ_2F_140_JOINT_NAMES,
    ROBOTIQ_ADAPTERS,
    ROBOTIQ_ARMATURE,
    ROBOTIQ_DAMPING,
    RobotiqModel,
    get_robotiq_spec,
    robotiq_gap_m_to_register,
    robotiq_gap_m_to_sim_drive,
    robotiq_percent_to_register,
    robotiq_register_to_gap_m,
    robotiq_sim_drive_to_gap_m,
    robotiq_speed_mm_s,
)
from ufactory_mujoco.robots import ConfigError as RobotsConfigError
from ufactory_mujoco.safety import SafetyGateError, authorize_real_motion

gripper_demo = importlib.import_module("examples.simulation.04_gripper_control")

SN = SYNTHETIC_XARM6_SN
CALIB_PATH = synthetic_calibration_path("xarm6", serial_number=SN)


class _StubXArmAPI:
    """Minimal connected xArm SDK stub with the Robotiq Modbus helpers XArmRobot uses."""

    def __init__(self, *, dof: int = 6, sn: str = SN) -> None:
        self.connected = True
        self.axis = dof
        self.sn = sn
        self.state = 5
        self.mode = 0
        self.error_code = 0
        self.warn_code = 0
        self.tcp_offset = [0.0] * 6
        self.tcp_load = [0.0, [0.0, 0.0, 0.0]]
        self.ft_sensor_is_enable = False
        self.physical_q = np.zeros(dof, dtype=float)
        self.robotiq_is_activated = True
        self.robotiq_status = {"gFLT": 0, "gSTA": 3, "gPO": 0}
        self.robotiq_commands: list[tuple[int, dict]] = []

    def robotiq_get_status(self, number_of_registers: int = 3):
        del number_of_registers
        return 0, []

    def robotiq_set_position(self, pos, **kwargs):
        self.robotiq_commands.append((int(pos), kwargs))
        return 0, []

    def get_robot_sn(self):
        return 0, self.sn

    def get_err_warn_code(self):
        return 0, (self.error_code, self.warn_code)

    def get_state(self):
        return 0, self.state

    def get_servo_angle(self, is_radian: bool = True, is_real: bool = False):
        del is_radian, is_real
        return 0, self.physical_q.tolist()

    def set_state(self, state: int = 0):
        self.state = int(state)
        return 0

    def disconnect(self):
        self.connected = False
        return 0


def test_robotiq_mounting_inertials_sites_hulls_and_appearance():
    """Verify measured 0.118 kg inertial, 12 CAD sites, 2 STL hulls, and frosted aluminum appearance."""
    mounting_dir = model_dir("robotiq_mounting")
    col_dir = mounting_dir / "assets" / "robotiq_mounting" / "collision"

    for col_name, z_lo_mm, z_hi_mm in (
        ("robotiq_mounting_col_00.stl", 0.0, 13.9),
        ("robotiq_mounting_col_01.stl", -5.6, 0.0),
    ):
        tris = read_binary_stl(col_dir / col_name, max_triangles=2000)
        assert len(tris) > 0
        verts_mm = tris.reshape(-1, 3) * 1000.0
        assert float(verts_mm[:, 2].min()) == pytest.approx(z_lo_mm, abs=0.05)
        assert float(verts_mm[:, 2].max()) == pytest.approx(z_hi_mm, abs=0.05)

    for scene in (False, True):
        m = mujoco.MjModel.from_xml_path(str(resolve_model_path("robotiq_mounting", scene=scene)))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        assert d.ncon == 0
        np.testing.assert_allclose(d.body("robotiq_mounting").xpos, [0.0, 0.0, 0.0056], atol=1e-12)

        body = m.body("robotiq_mounting")
        assert float(body.mass[0]) == pytest.approx(0.118, abs=1e-12)
        np.testing.assert_allclose(body.ipos, [0.0, -0.0007996449433, 0.004455899167], atol=1e-12)

        # Rotate diag inertia back into the body frame using body.iquat.
        r_mat = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(r_mat, body.iquat)
        r = r_mat.reshape(3, 3)
        tensor = r @ np.diag(body.inertia) @ r.T
        expected = np.array([
            [4.427070717e-05, 0.0, 0.0],
            [0.0, 4.997953153e-05, 7.208106518e-08],
            [0.0, 7.208106518e-08, 9.018403314e-05],
        ])
        np.testing.assert_allclose(tensor, expected, atol=1e-11)

        expected_sites = {
            "robotiq_mounting_flange_mount": [0.0, 0.0, 0.0],
            "robotiq_mounting_tool_mount": [0.0, 0.0, 0.011],
            "robotiq_mounting_xarm_pin": [0.0, -0.025, 0.0],
            "robotiq_mounting_robotiq_pin": [0.0, -0.0305, 0.011],
            "robotiq_mounting_xarm_hole_0": [0.01767766953, 0.01767766953, 0.0],
            "robotiq_mounting_xarm_hole_1": [-0.01767766953, 0.01767766953, 0.0],
            "robotiq_mounting_xarm_hole_2": [-0.01767766953, -0.01767766953, 0.0],
            "robotiq_mounting_xarm_hole_3": [0.01767766953, -0.01767766953, 0.0],
            "robotiq_mounting_robotiq_hole_0": [0.016, 0.027, 0.011],
            "robotiq_mounting_robotiq_hole_1": [-0.016, 0.027, 0.011],
            "robotiq_mounting_robotiq_hole_2": [-0.016, -0.027, 0.011],
            "robotiq_mounting_robotiq_hole_3": [0.016, -0.027, 0.011],
        }
        for s_name, s_pos in expected_sites.items():
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s_name)
            assert sid >= 0, f"Missing site {s_name}"
            assert int(m.site_group[sid]) == 4
            np.testing.assert_allclose(m.site_pos[sid], s_pos, atol=1e-9)

        alu_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "robotiq_mounting_aluminum")
        assert alu_id >= 0
        np.testing.assert_allclose(m.mat_rgba[alu_id], [0.60, 0.62, 0.64, 1.0], atol=1e-6)
        assert float(m.mat_metallic[alu_id]) == pytest.approx(0.8, abs=1e-6)
        assert float(m.mat_roughness[alu_id]) == pytest.approx(0.64, abs=1e-6)
        if scene:
            np.testing.assert_allclose(m.vis.headlight.specular, [0.35, 0.35, 0.38], atol=1e-6)


@pytest.mark.parametrize(
    "variant,base_z,tcp_z,expected_mass,joint_names",
    [
        ("robotiq_2f_85", 0.22, 0.162253, 0.92086427, ROBOTIQ_2F_85_JOINT_NAMES),
        ("robotiq_2f_140", 0.29, 0.234466, 1.000000, ROBOTIQ_2F_140_JOINT_NAMES),
    ],
)
def test_robotiq_grippers_standalone_specs_and_geometry(variant, base_z, tcp_z, expected_mass, joint_names):
    """Verify standalone pose, masses, linkage/pad match, stiff equalities, and SDK registers."""
    spec_info = get_robotiq_spec(variant)
    assert len(joint_names) == 6
    col_dir = model_dir(variant) / "assets" / variant / "collision"
    assert 1 <= len(list(col_dir.glob("*.stl"))) <= 20

    for scene in (False, True):
        m = mujoco.MjModel.from_xml_path(str(resolve_model_path(variant, scene=scene)))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        assert d.ncon == 0
        base = d.body(f"{variant}_base_link")
        np.testing.assert_allclose(base.xpos, [0.0, 0.0, base_z], atol=1e-12)
        np.testing.assert_allclose(base.xmat.reshape(3, 3), np.diag([1.0, -1.0, -1.0]), atol=1e-12)
        np.testing.assert_allclose(d.site("link_tcp").xpos, [0.0, 0.0, base_z - tcp_z], atol=1e-12)
        if scene:
            np.testing.assert_allclose(m.vis.headlight.specular, [0.35, 0.35, 0.38], atol=1e-6)

        total_mass = float(m.body_mass[1:].sum())
        assert total_mass == pytest.approx(expected_mass, abs=1e-6)
        assert m.neq == 5
        for eq_i in range(m.neq):
            np.testing.assert_allclose(m.eq_solref[eq_i], [0.004, 1.0], atol=1e-9)
            np.testing.assert_allclose(m.eq_solimp[eq_i][:2], [0.9999, 0.9999], atol=1e-9)

        for jname in joint_names:
            j_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            assert j_id >= 0
            assert float(m.dof_armature[int(m.jnt_dofadr[j_id])]) == pytest.approx(ROBOTIQ_ARMATURE, abs=1e-9)
            assert float(m.dof_damping[int(m.jnt_dofadr[j_id])]) == pytest.approx(ROBOTIQ_DAMPING, abs=1e-9)

        for side in ("left", "right"):
            pad_gid = mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_MESH, f"{variant}_{side}_finger_pad"
            )
            assert pad_gid >= 0
            geom_ids = [i for i in range(m.ngeom) if m.geom_dataid[i] == pad_gid]
            assert len(geom_ids) == 1
            assert int(m.geom_priority[geom_ids[0]]) == 1

    # Verify pad STL surface separation agrees with linkage pad_gap_m across the full stroke.
    m = mujoco.MjModel.from_xml_path(str(resolve_model_path(variant, scene=False)))
    d = mujoco.MjData(m)
    pad_verts = {
        side: read_binary_stl(col_dir / f"{variant}_{side}_finger_pad.stl").reshape(-1, 3)
        for side in ("left", "right")
    }
    linkage = spec_info.linkage
    for gap_mm in (0.0, 20.0, spec_info.open_gap_mm * 0.5, spec_info.open_gap_mm):
        q = linkage.drive_for_gap_m(gap_mm / 1000.0)
        # Robotiq 2F-85 URDF 8-digit joint origins yield 84.999989 mm at q=0 (11 nm below 85.0).
        assert linkage.pad_gap_m(q) * 1000.0 == pytest.approx(gap_mm, abs=2e-5)
        assert robotiq_gap_m_to_sim_drive(variant, gap_mm / 1000.0) == pytest.approx(q, abs=1e-12)
        assert robotiq_sim_drive_to_gap_m(variant, q) * 1000.0 == pytest.approx(gap_mm, abs=2e-5)
        step = 1e-6
        num_jac = (linkage.pad_gap_m(q - step) - linkage.pad_gap_m(q + step)) / (2.0 * step)
        assert linkage.gap_jacobian_m_per_rad(q) == pytest.approx(num_jac, rel=1e-7)

        for jname in joint_names:
            d.joint(jname).qpos[0] = q
        mujoco.mj_forward(m, d)
        assert measured_robotiq_pad_gap_mm(m, d, variant) == pytest.approx(gap_mm, abs=0.01)

        base = d.body(f"{variant}_base_link")
        b_pos, b_mat = base.xpos, base.xmat.reshape(3, 3)
        pad_y = {}
        for side in ("left", "right"):
            fb = d.body(f"{variant}_{side}_finger")
            world = pad_verts[side] @ fb.xmat.reshape(3, 3).T + fb.xpos
            pad_y[side] = (world - b_pos) @ b_mat
        stl_gap_mm = float((pad_y["left"][:, 1].min() - pad_y["right"][:, 1].max()) * 1000.0)
        assert stl_gap_mm == pytest.approx(gap_mm, abs=0.01)

    assert robotiq_gap_m_to_register(variant, spec_info.open_gap_m) == 0
    assert robotiq_gap_m_to_register(variant, 0.0) == 255
    assert robotiq_register_to_gap_m(variant, 0) == pytest.approx(spec_info.open_gap_m, abs=1e-9)
    assert robotiq_register_to_gap_m(variant, 255) == pytest.approx(0.0, abs=1e-9)
    assert robotiq_percent_to_register(0.0) == 0
    assert robotiq_percent_to_register(100.0) == 255


@pytest.mark.parametrize("variant", ["robotiq_2f_85", "robotiq_2f_140"])
def test_robotiq_controller_unit(variant):
    """Verify RobotiqModel, batched float64/float32 RobotiqController, pause preload, reversal, and validation."""
    rmodel = RobotiqModel.load(variant)
    spec = rmodel.spec
    assert robotiq_speed_mm_s(spec, 0.0) == 0.0
    assert robotiq_speed_mm_s(spec, 100.0) == pytest.approx(spec.speed_max_mm_s)

    low_lookup = rmodel.curve.lookup(spec.speed_min_mm_s, 1.0)
    high_lookup = rmodel.curve.lookup(spec.speed_max_mm_s, 100.0)
    assert low_lookup.force_n == pytest.approx(spec.force_min_n)
    assert high_lookup.force_n == pytest.approx(spec.force_max_n)
    assert rmodel.torque_limit_nm(high_lookup) == pytest.approx(spec.force_max_n * rmodel.reference_jacobian_m_rad)
    assert rmodel.torque_utilization(rmodel.torque_limit_nm(high_lookup)) == pytest.approx(1.0)
    assert not hasattr(rmodel, "motor_torque_estimate_nm")

    for dtype, atol in ((np.float64, 1e-10), (np.float32, 2e-4)):
        batch = RobotiqController(rmodel, num_envs=4, dtype=dtype)
        single = [RobotiqController(rmodel, dtype=dtype) for _ in range(4)]
        mid_mm = spec.open_gap_mm * 0.5
        q = np.full(4, rmodel.linkage.drive_for_gap_m(mid_mm / 1000.0), dtype=dtype)
        vel = np.array([0.0, 0.5, -0.3, 0.01], dtype=dtype)

        for pos, spd, frc in (
            ([0.0, 10.0, 20.0, 30.0], [10.0, 50.0, 90.0, 100.0], [10.0, 30.0, 50.0, 100.0]),
            ([0.0, 10.0, 20.0, 30.0], [0.0, 0.0, 0.0, 0.0], [10.0, 30.0, 80.0, 100.0]),
            ([spec.open_gap_mm] * 2 + [0.0, 0.0], [0.0, 50.0, 90.0, 100.0], [80.0, 30.0, 50.0, 10.0]),
        ):
            batch.command(pos, spd, frc)
            for i, c in enumerate(single):
                c.command(pos[i], spd[i], frc[i])
            for _ in range(8):
                actual = batch.update(q, vel, 0.02)
                expected = [c.update(q[i : i + 1], vel[i : i + 1], 0.02) for i, c in enumerate(single)]
                for f in dataclasses.fields(actual):
                    np.testing.assert_allclose(
                        getattr(actual, f.name),
                        np.concatenate([getattr(out, f.name) for out in expected]),
                        rtol=0,
                        atol=atol,
                    )

    # Pause holds saturated preload & adapts to lowered force limit, then resumes cleanly.
    c = RobotiqController(rmodel, initial_position_mm=spec.open_gap_mm * 0.5)
    q_mid = rmodel.linkage.drive_for_gap_m(spec.open_gap_mm * 0.5 / 1000.0)
    c.command(0.0, 80.0, 80.0)
    for _ in range(15):
        c.update(q_mid, 0.0, 0.02)
    c.command(0.0, 0.0, 80.0)
    paused = c.update(q_mid, 0.0, 0.02)
    assert float(paused.velocity_rad_s[0]) == 0.0
    assert float(paused.integral_torque_nm[0]) == pytest.approx(float(paused.torque_limit_nm[0]))

    c.command(0.0, 0.0, 20.0)
    lowered = c.update(q_mid, 0.0, 0.02)
    assert float(lowered.torque_limit_nm[0]) < float(paused.torque_limit_nm[0])
    assert float(lowered.integral_torque_nm[0]) == pytest.approx(float(lowered.torque_limit_nm[0]))

    c.command(0.0, 80.0, 20.0)
    resumed = c.update(q_mid, 0.0, 0.02)
    assert float(resumed.velocity_rad_s[0]) > 0.0

    # Prime reset and atomic validation on invalid inputs.
    batch = RobotiqController(rmodel, num_envs=2)
    batch.reset([1], position_mm=40.0, target_mm=10.0, prime=True)
    assert float(batch.integral_torque_nm[1]) == pytest.approx(float(batch.torque_limit_nm[1]))
    before = batch.position_mm.copy()
    with pytest.raises(ValueError):
        batch.command([10.0, spec.open_gap_mm + 1.0], 50.0, 50.0)
    np.testing.assert_array_equal(before, batch.position_mm)


@pytest.mark.parametrize("variant", ["robotiq_2f_85", "robotiq_2f_140"])
def test_robotiq_scalar_fast_path_matches_vectorized_and_validates(variant):
    """Verify RobotiqController's num_envs=1 float64 scalar path matches the vectorized path and rejects bad inputs."""
    rmodel = RobotiqModel.load(variant)
    spec = rmodel.spec
    single = RobotiqController(rmodel, num_envs=1, dtype=np.float64)
    batch = RobotiqController(rmodel, num_envs=2, dtype=np.float64)

    def assert_step_matches(q_in, vel_in, dt=0.02, measured=None):
        s_in_q = q_in
        s_in_v = vel_in
        b_q = np.array([float(np.asarray(q_in).reshape(-1)[0]), 0.3], dtype=np.float64)
        b_v = np.array([float(np.asarray(vel_in).reshape(-1)[0]), -0.1], dtype=np.float64)
        if measured is None:
            out_s = single.update(s_in_q, s_in_v, dt)
            out_b = batch.update(b_q, b_v, dt)
        else:
            b_m = np.array([float(np.asarray(measured).reshape(-1)[0]), spec.open_gap_mm * 0.5], dtype=np.float64)
            out_s = single.update(s_in_q, s_in_v, dt, measured_gap_mm=measured)
            out_b = batch.update(b_q, b_v, dt, measured_gap_mm=b_m)
        for f in dataclasses.fields(out_s):
            np.testing.assert_allclose(getattr(out_s, f.name), getattr(out_b, f.name)[:1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(single.reference_gap_mm, batch.reference_gap_mm[:1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(single.integral_torque_nm, batch.integral_torque_nm[:1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(single._paused_hold_sign, batch._paused_hold_sign[:1], rtol=0, atol=1e-12)

    def issue_cmd(pos, spd, frc):
        single.command(pos, spd, frc)
        batch.command([pos, spec.open_gap_mm * 0.25], [spd, 40.0], [frc, 60.0])

    rng = np.random.default_rng(42)
    q_open = spec.linkage.drive_for_gap_m(spec.open_gap_mm / 1000.0)
    q_mid = spec.linkage.drive_for_gap_m(spec.open_gap_mm * 0.5 / 1000.0)
    q_closed = spec.linkage.drive_for_gap_m(0.0)

    # 1. Normal closing, mid-stroke reversal (_reverse_pending), scalar vs (1,) inputs & measured_gap_mm
    issue_cmd(0.0, 90.0, 70.0)
    for step_idx in range(10):
        q_cur = q_open + 0.03 * step_idx
        q_arg = float(q_cur) if step_idx % 2 == 0 else np.array([q_cur], dtype=np.float64)
        v_arg = 0.4 if step_idx % 2 == 0 else np.array([0.4], dtype=np.float64)
        m_arg = None if step_idx % 3 == 0 else (spec.open_gap_mm * 0.6)
        assert_step_matches(q_arg, v_arg, 0.02, m_arg)

    issue_cmd(spec.open_gap_mm, 80.0, 60.0)  # triggers _reverse_pending
    for _ in range(6):
        q_cur = float(rng.uniform(q_open, q_closed))
        assert_step_matches(q_cur, -0.35, 0.02, np.array([spec.open_gap_mm * 0.7]))

    # 2. High-speed pause (abs(vel) > 0.02), then stalled pause (abs(vel) <= 0.02) & force reduction while paused
    issue_cmd(0.0, 0.0, 60.0)  # pause while moving fast -> preload & _paused_hold_sign == 0
    assert_step_matches(q_mid, 0.3, 0.02, spec.open_gap_mm * 0.5)

    issue_cmd(0.0, 100.0, 90.0)
    for _ in range(25):  # saturate integral torque while stalled against object
        assert_step_matches(q_mid, 0.0, 0.02)

    issue_cmd(0.0, 0.0, 90.0)  # stalled pause -> _paused_hold_sign != 0
    assert_step_matches(q_mid, 0.005, 0.02)
    assert float(single._paused_hold_sign[0]) != 0.0

    issue_cmd(0.0, 0.0, 15.0)  # lower force_percent while paused
    assert_step_matches(q_mid, 0.0, 0.02)

    # 3. Same-cycle reverse + pause (consecutive command() calls before update())
    issue_cmd(spec.open_gap_mm, 75.0, 80.0)
    issue_cmd(spec.open_gap_mm, 0.0, 80.0)
    assert bool(single._reverse_pending[0]) and bool(single._pause_pending[0])
    assert_step_matches(np.array([q_mid]), np.array([0.0]), 0.02, spec.open_gap_mm * 0.45)

    # 4. Random fuzzy steps with scalar & (1,) inputs
    for _ in range(30):
        if rng.random() < 0.35:
            issue_cmd(
                float(rng.uniform(0.0, spec.open_gap_mm)),
                float(rng.choice([0.0, 10.0, 55.0, 100.0])),
                float(rng.uniform(1.0, 100.0)),
            )
        q_cur = float(rng.uniform(q_open, q_closed))
        v_cur = float(rng.uniform(-1.0, 1.0))
        meas = None if rng.random() < 0.5 else float(rng.uniform(-5.0, spec.open_gap_mm + 5.0))
        assert_step_matches(q_cur, v_cur, 0.01, meas)

    # 5. Scalar fast-path input validation
    with pytest.raises(ValueError, match="position_rad"):
        single.update(np.nan, 0.0, 0.02)
    with pytest.raises(ValueError, match="velocity_rad_s"):
        single.update(q_mid, np.inf, 0.02)
    with pytest.raises(ValueError, match="position_rad"):
        single.update([0.1, 0.2], 0.0, 0.02)
    with pytest.raises(ValueError, match="measured_gap_mm"):
        single.update(q_mid, 0.0, 0.02, measured_gap_mm=[10.0, 20.0])
    with pytest.raises(ValueError, match="dt"):
        single.update(q_mid, 0.0, 0.0)


@pytest.mark.slow
def test_robotiq_mounted_arm_assemblies_and_guards():
    """Verify xArm6 and UF850 Robotiq assemblies, init keyframe rules, lite6/ft_sensor guards, and XArmRobot."""
    flange_links = {"xarm6": "link6", "uf850": "link6"}
    for arm, flange_link in flange_links.items():
        for variant, tcp_z in (("robotiq_2f_85", 0.162253), ("robotiq_2f_140", 0.234466)):
            combo = f"{arm}_with_{variant}"
            spec = compose_spec(combo, scene=True)
            m = spec.compile()
            d = mujoco.MjData(m)
            key_name = "init" if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "init") >= 0 else "home"
            if arm == "uf850":
                assert (key_name == "init") == (variant == "robotiq_2f_140")
            else:
                assert key_name == "init"

            mujoco.mj_resetDataKeyframe(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, key_name))
            mujoco.mj_forward(m, d)
            assert d.ncon == 0

            # Auto-inserted 11 mm robotiq_mounting adapter preserves its 12 CAD sites.
            flange = d.body(flange_link)
            flange_pos, flange_rot = flange.xpos, flange.xmat.reshape(3, 3)
            adapter = d.body("robotiq_mounting")
            tool = d.body(f"{variant}_base_link")
            np.testing.assert_allclose(flange_rot.T @ (adapter.xpos - flange_pos), [0.0, 0.0, 0.0], atol=1e-12)
            np.testing.assert_allclose(flange_rot.T @ (tool.xpos - flange_pos), [0.0, 0.0, 0.011], atol=1e-12)
            np.testing.assert_allclose(
                flange_rot.T @ (d.site("attachment_site").xpos - flange_pos),
                [0.0, 0.0, 0.011 + tcp_z],
                atol=1e-12,
            )
            assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "robotiq_mounting_tool_mount") >= 0
            assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "robotiq_mounting_robotiq_hole_3") >= 0

            # Sweep the full gripper stroke at ready without self-collision.
            spec_info = get_robotiq_spec(variant)
            ready_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "ready")
            mujoco.mj_resetDataKeyframe(m, d, ready_id)
            for frac in (0.0, 0.5, 1.0):
                q = spec_info.linkage.drive_for_gap_m(frac * spec_info.open_gap_m)
                for jname in spec_info.joint_names:
                    d.joint(jname).qpos[0] = q
                mujoco.mj_forward(m, d)
                assert d.ncon == 0

    # Unsupported compositions and no Hand-E support.
    for variant in ROBOTIQ_ADAPTERS:
        with pytest.raises((ConfigError, RobotsConfigError)):
            resolve_arm_scene("lite6", variant, "scene")
        with pytest.raises(ValueError):
            compose_model(arm="lite6", gripper=variant)
        # The 11 mm adapter and gripper stack on the AI1500 output face (genesis schema 6).
        ft_model = compose_model(arm="xarm6", ft_sensor=True, gripper=variant)
        adapter = ft_model.body("robotiq_mounting").id
        assert ft_model.body(int(ft_model.body_parentid[adapter])).name == "ft_sensor_output"
    with pytest.raises(ValueError):
        compose_model(arm="xarm6", gripper="robotiq_hand_e")
    with pytest.raises(FileNotFoundError):
        resolve_model_path("robotiq_hand_e")

    # XArmRobot reads gPO and drives the Robotiq through the SDK (open = register 0, closed = 255);
    # commands need an unlocked session.
    for variant in ("robotiq_2f_85", "robotiq_2f_140"):
        stub = _StubXArmAPI()
        robot = XArmRobot(robot="xarm6", gripper=variant, read_only=True, arm_api=stub)
        try:
            assert robot.has_gripper
            assert robot.gripper_kind == "jaw"
            stub.robotiq_status["gPO"] = 255
            assert robot.get_gripper_position() == pytest.approx(1.0)
            assert robot.get_gripper_gap() == pytest.approx(0.0)
            stub.robotiq_status["gPO"] = 0
            assert robot.get_gripper_position() == pytest.approx(0.0)
            assert robot.get_gripper_gap() == pytest.approx(get_robotiq_spec(variant).register_to_gap_m(0))
            with pytest.raises(SafetyGateError, match="read-only"):
                robot.set_gripper(0.5)
            assert stub.robotiq_commands == []
            rw_stub = _StubXArmAPI()
            robot_rw = XArmRobot(
                robot="xarm6",
                gripper=variant,
                calibration=CALIB_PATH,
                read_only=True,
                arm_api=rw_stub,
            )
            try:
                approval = authorize_real_motion(
                    robot_rw._arm,
                    robot="xarm6",
                    calibration=CALIB_PATH,
                    preflight_ok=True,
                    confirm_real=True,
                )
                robot_rw.unlock_motion(approval)
                robot_rw.set_gripper(1.0)
                robot_rw.set_gripper(0.0)
                assert [cmd[0] for cmd in rw_stub.robotiq_commands] == [255, 0]
                assert all(cmd[1]["wait"] is True and cmd[1]["auto_enable"] is False
                           for cmd in rw_stub.robotiq_commands)
            finally:
                robot_rw.close()
        finally:
            robot.close()


@pytest.mark.slow
def test_robotiq_camera_stand_and_four_cameras():
    """Verify xarm6 + camera_stand + all 4 depth cameras + Robotiq 2F-85 / 2F-140 stacking and clearances."""
    for variant, tcp_z in (("robotiq_2f_85", 0.162253), ("robotiq_2f_140", 0.234466)):
        for cam in ("d405", "d435", "gemini_305", "zed_x_nano"):
            m = compose_model(arm="xarm6", gripper=variant, camera=cam, scene=True)
            d = mujoco.MjData(m)
            ready_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "ready")
            mujoco.mj_resetDataKeyframe(m, d, ready_id)
            mujoco.mj_forward(m, d)
            assert d.ncon == 0

            flange = d.body("link6")
            flange_pos, flange_rot = flange.xpos, flange.xmat.reshape(3, 3)
            adapter = d.body("robotiq_mounting")
            tool = d.body(f"{variant}_base_link")
            # 3 mm camera_stand + 11 mm robotiq_mounting = 14 mm tool lift.
            np.testing.assert_allclose(flange_rot.T @ (adapter.xpos - flange_pos), [0.0, 0.0, 0.003], atol=1e-12)
            np.testing.assert_allclose(flange_rot.T @ (tool.xpos - flange_pos), [0.0, 0.0, 0.014], atol=1e-12)
            np.testing.assert_allclose(
                flange_rot.T @ (d.site("attachment_site").xpos - flange_pos),
                [0.0, 0.0, 0.014 + tcp_z],
                atol=1e-12,
            )

            cam_geoms = [
                i for i in range(m.ngeom) if m.geom_group[i] == 3 and m.geom_bodyid[i] == m.body(f"{cam}_body").id
            ]
            rq_geoms = [
                i
                for i in range(m.ngeom)
                if m.geom_group[i] == 3
                and "robotiq" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[i])) or "")
            ]
            min_clear_mm = min(
                mujoco.mj_geomDistance(m, d, a, b, 0.5, None) for a in cam_geoms for b in rq_geoms
            ) * 1000.0
            assert min_clear_mm > 8.0


@pytest.mark.parametrize(
    "name,variant,loadcell_z",
    [
        ("robotiq_2f_85", "robotiq_2f_85", 0.145),
        ("xarm6_with_robotiq_2f_85", "robotiq_2f_85", 0.145),
        ("robotiq_2f_140", "robotiq_2f_140", 0.215),
        ("xarm6_with_robotiq_2f_140", "robotiq_2f_140", 0.215),
    ],
)
def test_robotiq_closed_loop_open_close_and_loadcell_force(name, variant, loadcell_z):
    """Verify full-stroke closed-loop tracking and monotonic force-limited loadcell grasps on SimRobot."""
    open_gap_m = get_robotiq_spec(variant).open_gap_m
    with SimRobot(compose_spec(name, scene=False)) as robot:
        assert robot.robotiq_controller is not None
        robot.set_gripper_gap(0.0, speed_percent=100.0, force_percent=80.0)
        robot.settle(robot.gripper_wait_duration() + 0.3)
        assert robot.get_gripper_gap(measured=True) < 0.003

        robot.set_gripper_gap(open_gap_m, speed_percent=100.0, force_percent=80.0)
        robot.settle(robot.gripper_wait_duration() + 0.3)
        assert robot.get_gripper_gap(measured=True) > open_gap_m - 0.003

        robot.set_gripper_gap(open_gap_m * 0.5, speed_percent=80.0, force_percent=80.0)
        robot.settle(robot.gripper_wait_duration() + 0.3)
        assert robot.get_gripper_gap(measured=True) == pytest.approx(open_gap_m * 0.5, abs=0.003)

    spec = compose_spec(name, scene=False)
    loadcell = spec.body(f"{variant}_base_link").add_body(name="loadcell", pos=[0, 0, loadcell_z])
    loadcell.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.015, 0.020, 0.015], friction=[1.0, 1.0, 0.005])
    forces, limits = [], []
    with SimRobot(spec) as robot:
        gripper_spec = identify_gripper(robot.model)
        assert gripper_spec is not None and gripper_spec.name == variant
        for percent in (10.0, 50.0, 100.0):
            robot.set_gripper_gap(open_gap_m, speed_percent=100.0, force_percent=percent)
            robot.settle(robot.gripper_wait_duration() + 0.2)
            robot.set_gripper_gap(0.0, speed_percent=80.0, force_percent=percent)
            robot.settle(robot.gripper_wait_duration() + 0.3)

            assert robot.bilateral_finger_contact("loadcell")
            assert robot.get_gripper_gap(measured=True) == pytest.approx(0.040, abs=0.0015)
            left, right = gripper_object_contact_forces_n(robot.model, robot.data, gripper_spec, "loadcell")
            assert min(left, right) > 5.0
            forces.append((left + right) / 2.0)
            out = robot.gripper_control_output
            assert out is not None
            limits.append(float(out.torque_limit_nm[0]))

    assert forces[0] < forces[1] < forces[2]
    assert limits[0] < limits[1] < limits[2]


def test_robotiq_04_example_headless_smoke():
    """Run example 04 headless on xarm6_with_robotiq_2f_85 / robotiq_2f_140 and reject robotiq_mounting."""
    for model_name in ("xarm6_with_robotiq_2f_85", "robotiq_2f_140"):
        argv = [
            "04_gripper_control.py",
            "--model",
            model_name,
            "--headless",
            "--cycles",
            "1",
            "--speed-percent",
            "100",
            "--force-percent",
            "80",
        ]
        buf = io.StringIO()
        with patch.object(sys, "argv", argv), redirect_stdout(buf):
            gripper_demo.main()
        assert "Gripper demonstration PASS" in buf.getvalue()

    with patch.object(sys, "argv", ["04_gripper_control.py", "--model", "robotiq_mounting", "--headless"]):
        with redirect_stderr(io.StringIO()), pytest.raises(SystemExit) as caught:
            gripper_demo.main()
        assert caught.value.code == 2


@pytest.mark.parametrize("variant", ["robotiq_2f_85", "robotiq_2f_140"])
def test_robotiq_pause_cancel_reset_and_batch_reverse_pause(variant):
    rmodel = RobotiqModel.load(variant)
    spec = rmodel.spec
    mid = spec.open_gap_mm * 0.5
    q = float(rmodel.linkage.drive_for_gap_m(mid / 1000.0))

    c = RobotiqController(rmodel, initial_position_mm=mid)
    c.command(0.0, 50.0, 80.0)
    for _ in range(10):
        c.update(q, 0.0, 0.02)
    c.command(0.0, 0.0, 80.0)
    c.command(spec.open_gap_mm, 50.0, 80.0)
    opened = c.update(q, 0.0, 0.02)
    assert float(opened.integral_torque_nm[0]) <= 0.0
    assert float(opened.reference_gap_mm[0]) > mid

    c.command(0.0, 0.0, 80.0)
    c.reset(position_mm=mid, target_mm=spec.open_gap_mm)
    assert float(c.speed_percent[0]) > 0.0
    after_reset = c.update(q, 0.0, 0.02)
    assert float(after_reset.reference_gap_mm[0]) > mid

    # Batch (num_envs=2): reverse then pause before update() computes preload from rebased measured gap.
    batch = RobotiqController(rmodel, num_envs=2, initial_position_mm=mid * 0.5)
    batch.command(0.0, 50.0, 80.0)
    for _ in range(2):
        batch.update([q, q], [0.0, 0.0], 0.02)
    batch.command(spec.open_gap_mm, 50.0, 80.0)
    batch.command(spec.open_gap_mm, 0.0, 80.0)
    out = batch.update([q, q], [0.0, 0.0], 0.02)
    np.testing.assert_allclose(out.integral_torque_nm, 0.0, atol=1e-9)


def test_p2_26_robotiq_validation_zero_speed_and_torque_utilization():
    """P2-26: Robotiq scalar helpers reject bool/non-finite, 0% speed -> 0 mm/s, torque_utilization alias."""
    from ufactory_mujoco.robotiq import ROBOTIQ_2F_85_SPEC, RobotiqModel, robotiq_percent_to_register

    spec = ROBOTIQ_2F_85_SPEC
    assert spec.speed_percent_to_mm_s(0.0) == 0.0
    assert spec.speed_percent_to_mm_s(-5.0) == 0.0

    for bad in (True, False, float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError):
            spec.clamp_gap_m(bad)
        with pytest.raises(ValueError):
            spec.sim_drive_to_gap_m(bad)
        with pytest.raises(ValueError):
            spec.register_to_gap_m(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            spec.speed_percent_to_mm_s(bad)
        with pytest.raises(ValueError):
            spec.force_percent_to_n(bad)
        with pytest.raises(ValueError):
            robotiq_percent_to_register(bad)

    rmodel = RobotiqModel.load("robotiq_2f_85")
    for bad in (True, False, float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError):
            rmodel.linkage.pad_gap_m(bad)
        with pytest.raises(ValueError):
            rmodel.linkage.gap_jacobian_m_per_rad(bad)
        with pytest.raises(ValueError):
            rmodel.linkage.drive_for_gap_m(bad)
    high = rmodel.curve.lookup(spec.speed_max_mm_s, 100.0)
    t_lim = rmodel.torque_limit_nm(high)
    assert rmodel.torque_utilization(t_lim) == pytest.approx(1.0)
    assert not hasattr(rmodel, "motor_torque_estimate_nm")
    for bad in (True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            rmodel.torque_utilization(bad)


def test_robotiq_drive_joint_static_force_and_force_lookup() -> None:
    """Z07: verify Robotiq drive_joint_name, static_force_n, and controller force_lookup telemetry."""
    import math

    for variant in ("robotiq_2f_85", "robotiq_2f_140"):
        spec = get_robotiq_spec(variant)
        assert spec.drive_joint_name == f"{variant}_drive_joint"

        rmodel = RobotiqModel.load(variant)
        lookup = rmodel.curve.lookup(spec.speed_max_mm_s, 100.0)
        assert rmodel.static_force_n(lookup, rmodel.reference_gap_mm) == pytest.approx(lookup.force_n)

        for gap_mm in (0.0, 0.25 * spec.open_gap_mm, 0.75 * spec.open_gap_mm, spec.open_gap_mm):
            q_drv = rmodel.linkage.drive_for_gap_m(gap_mm / 1000.0)
            expected = rmodel.torque_limit_nm(lookup) / rmodel.linkage.gap_jacobian_m_per_rad(q_drv)
            actual = rmodel.static_force_n(lookup, gap_mm)
            assert math.isfinite(actual) and actual > 0.0
            assert actual == pytest.approx(expected)

        for bad in (-1.0, spec.open_gap_mm + 1.0, float("nan"), float("inf"), True, False):
            with pytest.raises(ValueError):
                rmodel.static_force_n(lookup, bad)

        ctrl = RobotiqController(rmodel, num_envs=2, dtype=np.float64)
        ctrl.command(
            np.array([0.2 * spec.open_gap_mm, 0.6 * spec.open_gap_mm]),
            speed_percent=np.array([40.0, 80.0]),
            force_percent=np.array([25.0, 90.0]),
        )
        for env_idx, (spd_pct, frc_pct) in enumerate(((40.0, 25.0), (80.0, 90.0))):
            expected_lu = rmodel.curve.lookup(spec.speed_percent_to_mm_s(spd_pct), frc_pct)
            actual_lu = ctrl.force_lookup(env=env_idx)
            assert actual_lu.requested_speed_mm_s == pytest.approx(expected_lu.requested_speed_mm_s)
            assert actual_lu.force_percent == pytest.approx(expected_lu.force_percent)
            assert actual_lu.force_n == pytest.approx(expected_lu.force_n)

        # Pausing with speed_percent=0 preserves last_nonzero_speed_percent for force_lookup.
        ctrl.command(spec.open_gap_mm * 0.5, speed_percent=0.0, force_percent=60.0, envs_idx=[0])
        paused_lu = ctrl.force_lookup(env=0)
        expected_paused = rmodel.curve.lookup(spec.speed_percent_to_mm_s(40.0), 60.0)
        assert paused_lu.requested_speed_mm_s == pytest.approx(expected_paused.requested_speed_mm_s)
        assert paused_lu.force_n == pytest.approx(expected_paused.force_n)


@pytest.mark.parametrize("variant", ["robotiq_2f_85", "robotiq_2f_140"])
@pytest.mark.parametrize("num_envs", [1, 3])
@pytest.mark.parametrize("scalar_idx", [0, np.int64(0), -1, np.array(0)])
def test_m07_robotiq_scalar_envs_idx_numpy2(variant, num_envs, scalar_idx):
    """M07: RobotiqController command()/reset() accept scalar integer envs_idx on NumPy 2.x."""
    rmodel = RobotiqModel.load(variant)
    target_i = int(np.asarray(scalar_idx).item()) % num_envs
    ctrl_scalar = RobotiqController(rmodel, num_envs=num_envs)
    ctrl_list = RobotiqController(rmodel, num_envs=num_envs)

    ctrl_scalar.command(20.0, speed_percent=60.0, force_percent=40.0, envs_idx=scalar_idx)
    ctrl_list.command(20.0, speed_percent=60.0, force_percent=40.0, envs_idx=[target_i])
    np.testing.assert_array_equal(ctrl_scalar.position_mm, ctrl_list.position_mm)
    np.testing.assert_array_equal(ctrl_scalar.speed_percent, ctrl_list.speed_percent)
    np.testing.assert_array_equal(ctrl_scalar.force_percent, ctrl_list.force_percent)

    for prime in (False, True):
        ctrl_scalar.reset(envs_idx=scalar_idx, position_mm=50.0, target_mm=10.0, prime=prime)
        ctrl_list.reset(envs_idx=[target_i], position_mm=50.0, target_mm=10.0, prime=prime)
        np.testing.assert_array_equal(ctrl_scalar.reference_gap_mm, ctrl_list.reference_gap_mm)
        np.testing.assert_array_equal(ctrl_scalar.position_mm, ctrl_list.position_mm)
        np.testing.assert_array_equal(ctrl_scalar.integral_torque_nm, ctrl_list.integral_torque_nm)


@pytest.mark.parametrize("variant", ["robotiq_2f_85", "robotiq_2f_140"])
def test_l06_robotiq_force_percent_zero_clamps_to_min_force(variant):
    """L06-1: Robotiq accepts force_percent=0.0 matching force_min_n while G2 still rejects 0.0."""
    rmodel = RobotiqModel.load(variant)
    spec = rmodel.spec
    lu0 = rmodel.curve.lookup(spec.speed_max_mm_s, 0.0)
    lu1 = rmodel.curve.lookup(spec.speed_max_mm_s, 1.0)
    assert lu0.force_percent == 0.0
    assert lu0.force_n == pytest.approx(spec.force_min_n)
    assert lu0.force_n == pytest.approx(lu1.force_n)

    ctrl = RobotiqController(rmodel, num_envs=1)
    ctrl.command(spec.open_gap_mm * 0.5, speed_percent=50.0, force_percent=0.0)
    assert float(ctrl.force_n()[0]) == pytest.approx(spec.force_min_n)
    out0 = ctrl.update(0.2, 0.0, 0.02)
    assert float(out0.torque_limit_nm[0]) == pytest.approx(rmodel.torque_limit_nm(lu1))

    with SimRobot(compose_spec(variant, scene=False)) as robot:
        robot.set_gripper(0.5, speed_percent=50.0, force_percent=0.0)
        assert float(robot.robotiq_controller.force_percent[0]) == 0.0
        assert float(robot.robotiq_controller.force_n()[0]) == pytest.approx(spec.force_min_n)
        robot.set_gripper_gap(spec.open_gap_m * 0.5, speed_percent=50.0, force_percent=0.0)
        assert float(robot.robotiq_controller.force_n()[0]) == pytest.approx(spec.force_min_n)

    with SimRobot(compose_spec("gripper_g2", scene=False)) as g2_bot:
        with pytest.raises(ValueError, match="force_percent"):
            g2_bot.set_gripper(0.5, force_percent=0.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
