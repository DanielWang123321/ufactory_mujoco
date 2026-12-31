"""Calibration export: joint origins identified from (synthetic) controller forward kinematics."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
from _helpers import SYNTHETIC_XARM6_SN, write_synthetic_calibration_yaml

from ufactory_mujoco import load_kinematics_calibration
from ufactory_mujoco._rotations import pose_to_se3
from ufactory_mujoco.calibration import (
    apply_calibration_to_model,
    matrix_to_rpy,
    quat_wxyz_to_rpy,
    rpy_to_matrix,
    rpy_to_quat_wxyz,
)
from ufactory_mujoco.controller_fk import (
    CalibrationIdentificationError,
    axis_angle_matrix,
    chain_pose,
    controller_flange_fk,
    export_controller_fk_calibration,
    export_kinematics_calibration,
    identify_from_controller_fk,
    load_nominal_chain,
    rotation_angle,
    rotation_vector,
    sweep_angles,
)
from ufactory_mujoco.kinematics import fk_pose
from ufactory_mujoco.robots import model_dir

ROBOTS = ("xarm5", "xarm6", "xarm7", "uf850", "lite6")


def _flange(offset_m: float, tilt_rad: float) -> np.ndarray:
    flange = np.eye(4)
    flange[:3, :3] = rpy_to_matrix(tilt_rad, 0.5 * tilt_rad, 0.25 * tilt_rad)
    flange[:3, 3] = (0.6 * offset_m, -0.8 * offset_m, 0.0)
    return flange


_DEFAULT_TILT_RAD = math.radians(0.02)


def _controller(chain, *, seed=1, offset_m=200e-6, tilt_rad=_DEFAULT_TILT_RAD, perturb=True):
    """Rigid controller chain: perturbed joint origins and a flange off the last axis."""
    rng = np.random.default_rng(seed)
    origins = chain.origins.copy()
    if perturb:
        origins[:, :3] += rng.uniform(-1e-3, 1e-3, size=(len(origins), 3))
        origins[:, 3:] += rng.uniform(-math.radians(0.2), math.radians(0.2), size=(len(origins), 3))
    flange = _flange(offset_m, tilt_rad)
    return lambda q: chain_pose(origins, chain.axes, q) @ flange


@pytest.mark.parametrize("robot", ROBOTS)
def test_nominal_chain_matches_the_mjcf_forward_kinematics(robot):
    chain = load_nominal_chain(robot)
    model = mujoco.MjModel.from_xml_path(str(model_dir(robot) / f"{robot}.xml"))
    data = mujoco.MjData(model)
    q = np.random.default_rng(3).uniform(-1.0, 1.0, size=len(chain.joint_names))
    q = np.clip(q, chain.lower, chain.upper)
    pos, quat = fk_pose(model, data, "attachment_site", q)
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, quat)
    pose = chain_pose(chain.origins, chain.axes, q)
    np.testing.assert_allclose(pose[:3, 3], pos, atol=1e-12)
    assert rotation_angle(pose[:3, :3], rot.reshape(3, 3)) < 1e-9
    assert chain.ee_body == f"link{len(chain.joint_names)}"


@pytest.mark.parametrize("robot", ROBOTS)
def test_identified_origins_reproduce_the_controller(robot):
    chain = load_nominal_chain(robot)
    controller = _controller(chain)
    result = identify_from_controller_fk(controller, chain, verification_samples=40)

    assert result.rigid_chain_error_m < 1e-9
    assert result.flange_axis_offset_m == pytest.approx(200e-6, abs=1e-9)
    assert result.flange_axis_tilt_rad == pytest.approx(math.hypot(1.0, 0.5) * math.radians(0.02), rel=1e-3)
    # Exact whenever the last joint is at 0; otherwise within twice the flange offset.
    rng = np.random.default_rng(7)
    for q in rng.uniform(-1.0, 1.0, size=(20, len(chain.joint_names))):
        q[-1] = 0.0
        model, reference = chain_pose(result.origins, chain.axes, q), controller(q)
        assert np.linalg.norm(model[:3, 3] - reference[:3, 3]) < 1e-9
        assert rotation_angle(model[:3, :3], reference[:3, :3]) < 1e-9
    assert result.max_position_error_m <= 2 * 200e-6 + 1e-9


@pytest.mark.parametrize("robot", ROBOTS)
def test_nominal_controller_gives_the_nominal_origins(robot):
    chain = load_nominal_chain(robot)
    result = identify_from_controller_fk(
        _controller(chain, perturb=False, offset_m=0.0, tilt_rad=0.0), chain, verification_samples=10
    )
    assert result.max_position_error_m < 1e-9
    np.testing.assert_allclose(result.origins[:, :3], chain.origins[:, :3], atol=1e-9)
    for identified, nominal in zip(result.origins, chain.origins, strict=True):
        assert rotation_angle(rpy_to_matrix(*identified[3:]), rpy_to_matrix(*nominal[3:])) < 1e-9


def test_compensated_joint1_tilt_is_identified_where_register8_misses_millimetres():
    """Controllers undo the joint-1 tilt in joint 2; the UF850 / Lite 6 register-8 export drops that."""
    chain = load_nominal_chain("uf850")
    tilt = axis_angle_matrix(np.array([0.0, 1.0, 0.0]), math.radians(0.18))
    controller_origins = chain.origins.copy()
    controller_origins[0, 3:] = tuple(float(v) for v in matrix_to_rpy(tilt @ rpy_to_matrix(*chain.origins[0, 3:])))
    controller_origins[1, :3] = tilt.T @ chain.origins[1, :3]
    controller_origins[1, 3:] = tuple(float(v) for v in matrix_to_rpy(tilt.T @ rpy_to_matrix(*chain.origins[1, 3:])))
    register8_like = controller_origins.copy()
    register8_like[1] = chain.origins[1]  # joint 2 copied without the compensation

    def controller(q):
        return chain_pose(controller_origins, chain.axes, q)

    qs = np.random.default_rng(5).uniform(-1.0, 1.0, size=(30, 6))
    register8_error = max(
        float(np.linalg.norm(chain_pose(register8_like, chain.axes, q)[:3, 3] - controller(q)[:3, 3])) for q in qs
    )
    assert register8_error > 1e-3
    result = identify_from_controller_fk(controller, chain, verification_samples=30)
    assert result.max_position_error_m < 1e-9
    np.testing.assert_allclose(result.origins[1, :3], controller_origins[1, :3], atol=1e-9)


def test_non_rigid_controller_wrong_model_and_large_flange_offset_are_refused():
    chain = load_nominal_chain("xarm6")
    rigid = _controller(chain)

    def sagging(q):
        pose = rigid(q)
        pose[2, 3] -= 1e-4 * q[1] * q[2]
        return pose

    with pytest.raises(CalibrationIdentificationError, match="not a rigid chain"):
        identify_from_controller_fk(sagging, chain, verification_samples=20)
    with pytest.raises(CalibrationIdentificationError, match="nominal model"):
        identify_from_controller_fk(_controller(load_nominal_chain("uf850")), chain, verification_samples=20)
    with pytest.raises(CalibrationIdentificationError, match="miss controller FK"):
        identify_from_controller_fk(_controller(chain, offset_m=0.8e-3), chain, verification_samples=40)


def test_sweep_angles_cover_one_sided_joints_and_reject_tiny_ranges():
    chain = load_nominal_chain("xarm5")
    lower, upper = float(chain.lower[2]), float(chain.upper[2])
    angles = sweep_angles(lower, upper)
    assert len(angles) >= 4 and all(lower <= a <= upper and abs(a) > 0.04 for a in angles)
    assert sweep_angles(-3.0, 3.0) == (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5)
    with pytest.raises(CalibrationIdentificationError):
        sweep_angles(-0.01, 0.01)


@pytest.mark.parametrize("rpy", [(0.3, -0.2, 1.1), (1.2, math.pi / 2, 0.4), (-0.7, -math.pi / 2, 0.0)])
def test_matrix_to_rpy_round_trips_including_gimbal_lock(rpy):
    rotation = rpy_to_matrix(*rpy)
    assert rotation_angle(rpy_to_matrix(*matrix_to_rpy(rotation)), rotation) < 1e-12


class FakeArm:
    """Controller double: SDK FK returns the TCP pose (mm, rad) of a synthetic xArm 6."""

    axis, device_type, connected = 6, 6, True

    def __init__(self, *, world_offset=(0.0,) * 6, fail=False, device_type=6, sn="XI130505TEST01", seed=1):
        self.flange = _controller(load_nominal_chain("xarm6"), seed=seed)
        self.tcp_offset = [1.0, -2.0, 174.0, 0.0, 0.01, 0.0]
        self.world_offset = list(world_offset)
        self.fail = fail
        self.device_type = device_type
        self.sn = sn
        self.calls = 0

    def get_robot_sn(self):
        return 0, self.sn

    def get_forward_kinematics(self, angles, input_is_radian=None, return_is_radian=None):
        assert input_is_radian and return_is_radian
        self.calls += 1
        if self.fail:
            return 1, []
        flange = self.flange(np.asarray(angles))
        flange[:3, 3] *= 1000.0
        tcp = pose_to_se3(self.world_offset) @ flange @ pose_to_se3(self.tcp_offset)
        return 0, [*tcp[:3, 3], *(float(v) for v in matrix_to_rpy(tcp[:3, :3]))]


def test_controller_flange_fk_removes_tcp_and_world_offsets():
    arm = FakeArm(world_offset=(120.0, -45.0, 30.0, 0.15, -0.25, 0.4))
    q = np.asarray([0.1, -0.2, 0.3, 0.4, -0.5, 0.6])
    np.testing.assert_allclose(
        controller_flange_fk(arm, arm.tcp_offset, world_offset=arm.world_offset)(q),
        arm.flange(q),
        atol=1e-12,
    )
    with pytest.raises(RuntimeError, match="controller FK failed"):
        controller_flange_fk(FakeArm(fail=True), arm.tcp_offset)(q)


def test_export_writes_a_loadable_calibration_that_reproduces_the_controller(tmp_path: Path):
    arm = FakeArm()
    assert export_controller_fk_calibration(None, tmp_path, arm=arm, settle_timeout_s=0.0) == 0
    path = tmp_path / "xarm6_kinematics_XI130505TEST01.yaml"
    assert path.read_text(encoding="utf-8").startswith("# Identified from controller forward kinematics")
    calibration = load_kinematics_calibration(path, robot="xarm6", serial_number="XI130505TEST01")
    model = mujoco.MjModel.from_xml_path(str(model_dir("xarm6") / "xarm6.xml"))
    data = mujoco.MjData(model)
    apply_calibration_to_model(model, calibration, data)
    q = np.asarray([0.2, -0.4, 0.3, 1.0, -0.6, 0.0])
    pos, _ = fk_pose(model, data, "attachment_site", q)
    np.testing.assert_allclose(pos, arm.flange(q)[:3, 3], atol=1e-9)
    assert arm.calls == 1 + 6 * 6 + 100


def test_export_handles_world_offset_and_refuses_unknown_models_and_old_sns(tmp_path: Path, capsys):
    zero_dir = tmp_path / "zero"
    wo_dir = tmp_path / "wo"
    arm_zero = FakeArm(world_offset=(0.0,) * 6)
    arm_wo = FakeArm(world_offset=(100.0, -50.0, 30.0, 0.2, -0.3, 0.4))
    assert export_controller_fk_calibration(None, zero_dir, arm=arm_zero, settle_timeout_s=0.0) == 0
    assert export_controller_fk_calibration(None, wo_dir, arm=arm_wo, settle_timeout_s=0.0) == 0
    c_zero = load_kinematics_calibration(zero_dir / "xarm6_kinematics_XI130505TEST01.yaml")
    c_wo = load_kinematics_calibration(wo_dir / "xarm6_kinematics_XI130505TEST01.yaml")
    for jname in c_zero.joints:
        for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
            assert c_wo.joints[jname][axis] == pytest.approx(c_zero.joints[jname][axis], abs=1e-6)

    unknown = FakeArm(device_type=99)
    assert export_controller_fk_calibration(None, tmp_path / "bad_model", arm=unknown, settle_timeout_s=0.0) == 1
    assert "unknown controller model" in capsys.readouterr().err
    assert unknown.calls == 0

    old_xarm = FakeArm(sn="XI130405TEST01")
    assert export_controller_fk_calibration(None, tmp_path / "old_xarm", arm=old_xarm, settle_timeout_s=0.0) == 1
    assert "1305" in capsys.readouterr().err
    assert old_xarm.calls == 0

    old_lite6 = FakeArm(device_type=9, sn="LI100509TEST01")
    assert export_controller_fk_calibration(None, tmp_path / "old_lite6", arm=old_lite6, settle_timeout_s=0.0) == 1
    assert "1006" in capsys.readouterr().err
    assert old_lite6.calls == 0


def test_sync_compare_overwrite_and_model_loading_guards(tmp_path: Path):
    import hashlib
    import os

    from ufactory_mujoco.calibration import CalibrationError
    from ufactory_mujoco.compose import compose_model, load_model
    from ufactory_mujoco.controller_fk import sync_controller_calibration
    from ufactory_mujoco.sim_robot import SimRobot

    arm = FakeArm(seed=1)
    sn, calib1, status1 = sync_controller_calibration(
        arm, robot="xarm6", calibrations_dir=tmp_path, settle_timeout_s=0.0
    )
    assert sn == "XI130505TEST01" and status1 == "created"
    out_file = tmp_path / "xarm6_kinematics_XI130505TEST01.yaml"
    assert calib1.source_path == out_file.resolve()
    sha1 = hashlib.sha256(out_file.read_bytes()).hexdigest()
    mtime_ns1 = out_file.stat().st_mtime_ns

    # Second identical sync returns "unchanged" and does not rewrite file.
    os.utime(out_file, ns=(mtime_ns1 - 10_000_000_000, mtime_ns1 - 10_000_000_000))
    mtime_before = out_file.stat().st_mtime_ns
    _, calib2, status2 = sync_controller_calibration(
        arm, robot="xarm6", calibrations_dir=tmp_path, settle_timeout_s=0.0
    )
    assert status2 == "unchanged"
    assert out_file.stat().st_mtime_ns == mtime_before
    assert hashlib.sha256(out_file.read_bytes()).hexdigest() == sha1
    assert calib2.sha256 == calib1.sha256

    # Changed controller FK triggers atomic overwrite ("updated").
    arm_changed = FakeArm(seed=2)
    _, calib3, status3 = sync_controller_calibration(
        arm_changed, robot="xarm6", calibrations_dir=tmp_path, settle_timeout_s=0.0
    )
    assert status3 == "updated"
    assert calib3.sha256 != calib1.sha256

    # Corrupt existing file triggers atomic overwrite ("updated").
    out_file.write_text("not: [valid", encoding="utf-8")
    _, calib4, status4 = sync_controller_calibration(
        arm_changed, robot="xarm6", calibrations_dir=tmp_path, settle_timeout_s=0.0
    )
    assert status4 == "updated"
    assert calib4.sha256 == calib3.sha256

    # apply_calibration_to_model refuses cross-robot models without mutating arrays.
    xarm7_model = mujoco.MjModel.from_xml_path(str(model_dir("xarm7") / "xarm7.xml"))
    orig_pos = xarm7_model.body_pos.copy()
    orig_quat = xarm7_model.body_quat.copy()
    with pytest.raises(CalibrationError, match="does not match"):
        apply_calibration_to_model(xarm7_model, calib4)
    np.testing.assert_array_equal(xarm7_model.body_pos, orig_pos)
    np.testing.assert_array_equal(xarm7_model.body_quat, orig_quat)

    # load_model / compose_model / SimRobot accept calibration=, and reject compiled MjModel.
    m_loaded = load_model("xarm6", calibration=out_file)
    m_composed = compose_model("xarm6_with_gripper", calibration=calib4)
    j1_body = int(m_loaded.jnt_bodyid[m_loaded.joint("joint1").id])
    assert m_loaded.body_pos[j1_body, 0] == pytest.approx(calib4.joints["joint1"]["x"], abs=1e-12)
    j1_body_c = int(m_composed.jnt_bodyid[m_composed.joint("joint1").id])
    assert m_composed.body_pos[j1_body_c, 0] == pytest.approx(calib4.joints["joint1"]["x"], abs=1e-12)
    with SimRobot("xarm6", calibration=calib4) as sim:
        j1_s = int(sim.model.jnt_bodyid[sim.model.joint("joint1").id])
        assert sim.model.body_pos[j1_s, 0] == pytest.approx(calib4.joints["joint1"]["x"], abs=1e-12)
    with pytest.raises(ValueError, match="compiled MjModel"):
        load_model(m_loaded, calibration=calib4)

    # load_kinematics_calibration refuses NOMINAL and unsupported SN batches.
    bad_nominal = tmp_path / "nominal.yaml"
    bad_nominal.write_text(out_file.read_text(encoding="utf-8").replace("XI130505TEST01", "NOMINAL"), encoding="utf-8")
    with pytest.raises(CalibrationError):
        load_kinematics_calibration(bad_nominal)
    bad_old = tmp_path / "old.yaml"
    bad_old.write_text(
        out_file.read_text(encoding="utf-8").replace("XI130505TEST01", "XI130405TEST01"),
        encoding="utf-8",
    )
    with pytest.raises(CalibrationError, match="1305"):
        load_kinematics_calibration(bad_old)


def test_register8_online_source_is_rejected_without_fallback():
    from ufactory_mujoco.dynamics import cli as dyn_cli

    with pytest.raises(ValueError, match="register8"):
        export_kinematics_calibration("192.0.2.1", "unused", source="register8")
    with pytest.raises(ValueError, match="source"):
        export_kinematics_calibration("192.0.2.1", "unused", source="bogus")
    with pytest.raises(SystemExit) as exc:
        dyn_cli.cli_export_calibration(["192.0.2.1", "--source", "register8"])
    assert exc.value.code == 2


def test_calibration_rpy_gimbal_lock_and_rotation_vector_pi():
    for roll, pitch, yaw in (
        (1.2, math.pi * 0.5, -0.5),
        (-0.7, -math.pi * 0.5, 0.9),
        (0.3, math.pi * 0.5 - 1e-12, 1.1),
    ):
        rot = rpy_to_matrix(roll, pitch, yaw)
        np.testing.assert_allclose(rpy_to_matrix(*matrix_to_rpy(rot)), rot, atol=1e-8)
        quat = rpy_to_quat_wxyz(roll, pitch, yaw)
        np.testing.assert_allclose(rpy_to_matrix(*quat_wxyz_to_rpy(quat)), rot, atol=1e-8)
        np.testing.assert_allclose(rpy_to_matrix(*quat_wxyz_to_rpy(-quat)), rot, atol=1e-8)

    np.testing.assert_allclose(rotation_vector(np.eye(3)), np.zeros(3), atol=1e-15)
    for raw_axis in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, -2.0, 3.0]):
        axis = np.asarray(raw_axis, dtype=float)
        axis /= np.linalg.norm(axis)
        rot = axis_angle_matrix(axis, math.pi)
        assert rotation_angle(np.eye(3), rot) == pytest.approx(math.pi, abs=1e-12)
        rv = rotation_vector(rot)
        norm = float(np.linalg.norm(rv))
        assert norm == pytest.approx(math.pi, abs=1e-12)
        np.testing.assert_allclose(axis_angle_matrix(rv / norm, norm), rot, atol=1e-12)


def test_p2_20_export_timeout_forwarding_and_setconst_preserves_qpos(tmp_path):
    from unittest.mock import patch

    # export_kinematics_calibration(..., source="fk", timeout=...) forwards settle_timeout_s when given
    with patch("ufactory_mujoco.controller_fk.export_controller_fk_calibration", return_value=0) as exp_spy:
        assert export_kinematics_calibration("192.0.2.1", tmp_path, source="fk", timeout=0.75) == 0
        assert exp_spy.call_args.kwargs["settle_timeout_s"] == 0.75
        assert export_kinematics_calibration("192.0.2.1", tmp_path, source="fk") == 0
        assert "settle_timeout_s" not in exp_spy.call_args.kwargs

    # apply_calibration_to_model refreshes model constants without overwriting caller data.qpos
    calib_file = write_synthetic_calibration_yaml(tmp_path, "xarm6", serial_number=SYNTHETIC_XARM6_SN)
    calib = load_kinematics_calibration(calib_file, robot="xarm6", serial_number=SYNTHETIC_XARM6_SN)
    model = mujoco.MjModel.from_xml_path(str(model_dir("xarm6") / "xarm6.xml"))
    data = mujoco.MjData(model)
    custom_q = np.array([0.2, -0.3, -0.4, 0.1, 0.5, -0.2])
    data.qpos[:] = custom_q
    mujoco.mj_forward(model, data)
    with patch("ufactory_mujoco.calibration.mujoco.mj_setConst", wraps=mujoco.mj_setConst) as const_spy:
        apply_calibration_to_model(model, calib, data)
        assert const_spy.call_count == 1
        assert const_spy.call_args.args[1] is not data
    np.testing.assert_allclose(data.qpos, custom_q, atol=1e-12)


def test_m04_read_world_offset_unreported_error_guard(monkeypatch, tmp_path, capsys):
    """W2: read_world_offset fails closed under servo error 10..17 (SDK 1.18.20 base.py:1906) and RPC errors."""
    import sys
    import types

    from ufactory_mujoco.calibration import CalibrationError
    from ufactory_mujoco.controller_fk import read_world_offset

    class _WorldArm:
        def __init__(self, err: int, *, cached_err: int | None = None):
            self.error_code = err if cached_err is None else cached_err
            self._rpc_err = err
            self.world_offset = [0.0] * 6

        def get_err_warn_code(self):
            return 0, (self._rpc_err, 0)

    # Servo errors 10..17 (cached or RPC-reported) fail closed.
    for err in (10, 14, 17):
        with pytest.raises(CalibrationError, match="world_offset"):
            read_world_offset(_WorldArm(err), timeout_s=0.0)
        with pytest.raises(CalibrationError, match="world_offset"):
            read_world_offset(_WorldArm(err, cached_err=0), timeout_s=0.0)

    # E-stop (1..3), 0, and errors >= 18 are not frozen in SDK 1.18.20.
    for err in (0, 1, 2, 3, 18, 22):
        vals = read_world_offset(_WorldArm(err), timeout_s=0.0)
        np.testing.assert_allclose(vals, np.zeros(6))

    # RPC error or non-int error_code fails closed.
    class _BrokenRpcArm:
        error_code = 0
        world_offset = [0.0] * 6

        def get_err_warn_code(self):
            raise RuntimeError("link lost")

    with pytest.raises(CalibrationError, match="world_offset"):
        read_world_offset(_BrokenRpcArm(), timeout_s=0.0)

    bad_attr_arm = _WorldArm(0)
    bad_attr_arm.error_code = True  # type: ignore[assignment]
    with pytest.raises(CalibrationError, match="unreadable controller error_code"):
        read_world_offset(bad_attr_arm, timeout_s=0.0)

    # export_controller_fk_calibration rejects xarm-python-sdk < 1.18.20 before opening XArmAPI.
    wrapper_mod = types.ModuleType("xarm.wrapper")
    wrapper_mod.XArmAPI = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not connect"))  # type: ignore[attr-defined]
    xarm_mod = types.ModuleType("xarm")
    xarm_mod.__version__ = "1.18.19"  # type: ignore[attr-defined]
    xarm_mod.wrapper = wrapper_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "xarm", xarm_mod)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", wrapper_mod)
    assert export_controller_fk_calibration("192.0.2.1", tmp_path, settle_timeout_s=0.0) == 1
    assert "1.18.20" in capsys.readouterr().err


def test_read_world_offset_rejects_missing_field_normal_and_short_rich_packets():
    """07: read_world_offset rejects missing world_offset, normal streams, and <312-byte rich packets."""
    import contextlib
    import io
    import struct
    from types import SimpleNamespace

    from ufactory_mujoco.calibration import CalibrationError
    from ufactory_mujoco.controller_fk import read_world_offset

    # 1) Missing world_offset attribute or 'normal' report stream on generic handle fails closed.
    class _MissingWorldArm:
        error_code = 0

        def get_err_warn_code(self):
            return 0, [0, 0]

    with pytest.raises(CalibrationError, match="world_offset"):
        read_world_offset(_MissingWorldArm(), timeout_s=0.0)

    class _NormalReportArm(_MissingWorldArm):
        _report_type = "normal"
        world_offset = [0.0] * 6

    with pytest.raises(CalibrationError, match="'normal' does not include world_offset"):
        read_world_offset(_NormalReportArm(), timeout_s=0.0)

    # 2) Real XArmAPI synthetic packet decoding: 145B normal and 245B/288B rich fail; 312B rich succeeds.
    with contextlib.redirect_stdout(io.StringIO()):
        xarm_wrapper = pytest.importorskip("xarm.wrapper")
        XArmAPI = xarm_wrapper.XArmAPI

    for kind, size in (("normal", 145), ("rich", 245), ("rich", 288)):
        with contextlib.redirect_stdout(io.StringIO()):
            arm_short = XArmAPI(do_not_open=True, report_type=kind, is_radian=True)
            inner = arm_short._arm
            inner.arm_cmd = SimpleNamespace()
            inner._stream_report = SimpleNamespace(connected=True, close=lambda: None)
            inner._is_sync = True
            inner._version_number = [2, 8, 0]
            inner._is_old_protocol = False
            arm_short.get_err_warn_code = lambda: (0, [0, 0])
            pkt = bytearray(size)
            struct.pack_into(">IB", pkt, 0, size, 2)
            struct.pack_into("<f", pkt, 99, 75.0)
            inner._handle_report_data(bytes(pkt))
            with pytest.raises(CalibrationError, match="world_offset"):
                read_world_offset(arm_short, timeout_s=0.0)

    for world_x in (0.0, 5.0):
        with contextlib.redirect_stdout(io.StringIO()):
            arm_full = XArmAPI(do_not_open=True, report_type="rich", is_radian=True)
            inner_full = arm_full._arm
            inner_full.arm_cmd = SimpleNamespace()
            inner_full._stream_report = SimpleNamespace(connected=True, close=lambda: None)
            inner_full._is_sync = True
            inner_full._version_number = [2, 8, 0]
            inner_full._is_old_protocol = False
            arm_full.get_err_warn_code = lambda: (0, [0, 0])
            pkt_full = bytearray(312)
            struct.pack_into(">IB", pkt_full, 0, 312, 2)
            struct.pack_into("<f", pkt_full, 288, world_x)
            inner_full._handle_report_data(bytes(pkt_full))
            np.testing.assert_allclose(
                read_world_offset(arm_full, timeout_s=0.0),
                [world_x, 0.0, 0.0, 0.0, 0.0, 0.0],
                atol=1e-6,
            )
