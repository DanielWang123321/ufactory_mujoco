"""Calibration export: joint origins identified from (synthetic) controller forward kinematics."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
from _helpers import SYNTHETIC_XARM6_SN, write_synthetic_calibration_yaml

from ufactory_mujoco import load_kinematics_calibration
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
    matrix_rpy,
    pose_mm_rad_to_matrix,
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
    controller_origins[0, 3:] = matrix_rpy(tilt @ rpy_to_matrix(*chain.origins[0, 3:]))
    controller_origins[1, :3] = tilt.T @ chain.origins[1, :3]
    controller_origins[1, 3:] = matrix_rpy(tilt.T @ rpy_to_matrix(*chain.origins[1, 3:]))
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
def test_matrix_rpy_round_trips_including_gimbal_lock(rpy):
    rotation = rpy_to_matrix(*rpy)
    assert rotation_angle(rpy_to_matrix(*matrix_rpy(rotation)), rotation) < 1e-12


class FakeArm:
    """Controller double: SDK FK returns the TCP pose (mm, rad) of a synthetic xArm 6."""

    axis, device_type, connected = 6, 6, True

    def __init__(self, *, world_offset=(0.0,) * 6, fail=False, device_type=6):
        self.flange = _controller(load_nominal_chain("xarm6"))
        self.tcp_offset = [1.0, -2.0, 174.0, 0.0, 0.01, 0.0]
        self.world_offset = list(world_offset)
        self.fail = fail
        self.device_type = device_type
        self.calls = 0

    def get_robot_sn(self):
        return 0, "XI130505TEST01"

    def get_forward_kinematics(self, angles, input_is_radian=None, return_is_radian=None):
        assert input_is_radian and return_is_radian
        self.calls += 1
        if self.fail:
            return 1, []
        flange = self.flange(np.asarray(angles))
        flange[:3, 3] *= 1000.0
        tcp = flange @ pose_mm_rad_to_matrix(self.tcp_offset)
        return 0, [*tcp[:3, 3], *matrix_rpy(tcp[:3, :3])]


def test_controller_flange_fk_removes_the_tcp_offset():
    arm = FakeArm()
    q = np.asarray([0.1, -0.2, 0.3, 0.4, -0.5, 0.6])
    np.testing.assert_allclose(controller_flange_fk(arm, arm.tcp_offset)(q), arm.flange(q), atol=1e-12)
    with pytest.raises(RuntimeError, match="controller FK failed"):
        controller_flange_fk(FakeArm(fail=True), arm.tcp_offset)(q)


def test_export_writes_a_loadable_calibration_that_reproduces_the_controller(tmp_path: Path):
    arm = FakeArm()
    assert export_controller_fk_calibration(None, tmp_path, arm=arm, settle_timeout_s=0.0) == 0
    path = tmp_path / "xarm6_kinematics_TEST01.yaml"
    assert path.read_text(encoding="utf-8").startswith("# Identified from controller forward kinematics")
    calibration = load_kinematics_calibration(path, robot="xarm6", serial_number="XI130505TEST01")
    model = mujoco.MjModel.from_xml_path(str(model_dir("xarm6") / "xarm6.xml"))
    data = mujoco.MjData(model)
    apply_calibration_to_model(model, calibration, data)
    q = np.asarray([0.2, -0.4, 0.3, 1.0, -0.6, 0.0])
    pos, _ = fk_pose(model, data, "attachment_site", q)
    np.testing.assert_allclose(pos, arm.flange(q)[:3, 3], atol=1e-9)
    assert arm.calls == 1 + 6 * 6 + 100


def test_export_refuses_world_offset_and_unknown_models_without_fk_queries(tmp_path: Path, capsys):
    arm = FakeArm(world_offset=(10.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert export_controller_fk_calibration(None, tmp_path, arm=arm, settle_timeout_s=0.0) == 1
    assert "world_offset" in capsys.readouterr().err
    assert arm.calls == 0 and not list(tmp_path.iterdir())

    unknown = FakeArm(device_type=99)
    assert export_controller_fk_calibration(None, tmp_path, arm=unknown, settle_timeout_s=0.0) == 1
    assert "unknown controller model" in capsys.readouterr().err
    assert unknown.calls == 0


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
        np.testing.assert_allclose(rpy_to_matrix(*matrix_rpy(rot)), rot, atol=1e-8)
        assert tuple(float(v) for v in matrix_to_rpy(rot)) == matrix_rpy(rot)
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
