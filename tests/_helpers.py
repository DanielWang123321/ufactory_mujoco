"""Helpers shared by several test files; ``pyproject.toml`` puts this folder on the pytest path."""

from __future__ import annotations

import atexit
from pathlib import Path
import shutil
import struct
import tempfile
from typing import Any
from unittest.mock import create_autospec

import mujoco
import numpy as np
import yaml

STL_TRIANGLE = np.dtype([("normal", "<f4", (3,)), ("points", "<f4", (3, 3)), ("attribute", "<u2")])


def read_binary_stl(path: Path, max_triangles: int | None = None) -> np.ndarray:
    """Triangles of a binary STL as a float64 ``(n, 3, 3)`` array, after checking the header and length."""
    raw = Path(path).read_bytes()
    assert len(raw) >= 84, f"Binary STL too short: {path}"
    count = int.from_bytes(raw[80:84], "little")
    assert len(raw) == 84 + 50 * count, f"STL byte length {len(raw)} does not match {count} faces in {path}"
    assert count > 0 and (max_triangles is None or count <= max_triangles), f"STL face count {count} in {path}"
    return np.frombuffer(raw, dtype=STL_TRIANGLE, offset=84, count=count)["points"].astype(np.float64)


def read_msh(path: Path, max_triangles: int | None = None) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Read a MuJoCo binary ``.msh`` into ``(verts_f64, normals_f64_or_None, faces_i64)`` after header/size checks."""
    raw = Path(path).read_bytes()
    assert len(raw) >= 16, f"MSH file too short: {path}"
    nvert, nnormal, ntexcoord, nface = struct.unpack_from("<4i", raw, 0)
    assert nvert >= 4, f"MSH vertex count {nvert} in {path}"
    assert nnormal in (0, nvert), f"MSH normal count {nnormal} != 0 or {nvert} in {path}"
    assert ntexcoord >= 0 and nface > 0, f"Invalid MSH counts {(nvert, nnormal, ntexcoord, nface)} in {path}"
    assert max_triangles is None or nface <= max_triangles, f"MSH face count {nface} > {max_triangles} in {path}"
    expected_bytes = 16 + 4 * (3 * nvert + 3 * nnormal + 2 * ntexcoord + 3 * nface)
    assert len(raw) == expected_bytes, f"MSH byte length {len(raw)} != {expected_bytes} in {path}"

    offset = 16
    verts = np.frombuffer(raw, dtype="<f4", count=3 * nvert, offset=offset).reshape(nvert, 3).astype(np.float64)
    offset += 12 * nvert
    normals: np.ndarray | None = None
    if nnormal:
        normals = (
            np.frombuffer(raw, dtype="<f4", count=3 * nnormal, offset=offset).reshape(nnormal, 3).astype(np.float64)
        )
        offset += 12 * nnormal
    if ntexcoord:
        offset += 8 * ntexcoord
    faces = np.frombuffer(raw, dtype="<i4", count=3 * nface, offset=offset).reshape(nface, 3).astype(np.int64)
    assert int(faces.min()) >= 0 and int(faces.max()) < nvert, f"Out-of-range face index in {path}"
    return verts, normals, faces


def body_inertia_tensor(model: mujoco.MjModel, body_id: int) -> np.ndarray:
    """3x3 inertia tensor of a body about its CoM in the body frame, from ``body_iquat`` and ``body_inertia``."""
    w, x, y, z = (float(v) for v in model.body_iquat[body_id])
    rot = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    return rot @ np.diag(model.body_inertia[body_id]) @ rot.T


class _XArmAPISpec:
    """Signature mirror of ``xarm.wrapper.XArmAPI`` public methods used across tests (SDK-free CI fallback)."""

    def clean_error(self):
        pass

    def connect(self, port=None, baudrate=None, timeout=None, axis=None, **kwargs):
        pass

    def disconnect(self):
        pass

    def get_bio_gripper_error(self):
        pass

    def get_bio_gripper_g2_position(self, **kwargs):
        pass

    def get_err_warn_code(self, show=False, lang="en"):
        pass

    def get_forward_kinematics(self, angles, input_is_radian=None, return_is_radian=None):
        pass

    def get_ft_sensor_config(self):
        pass

    def get_ft_sensor_data(self, is_raw=False):
        pass

    def get_ft_sensor_error(self):
        pass

    def get_ft_sensor_mode(self):
        pass

    def get_gripper_position(self, **kwargs):
        pass

    def get_inverse_kinematics(
        self, pose, input_is_radian=None, return_is_radian=None, limited=True, ref_angles=None
    ):
        pass

    def get_joint_states(self, is_radian=None, num=3):
        pass

    def get_joints_torque(self):
        pass

    def get_position(self, is_radian=None):
        pass

    def get_report_tau_or_i(self):
        pass

    def get_robot_sn(self):
        pass

    def get_servo_angle(self, servo_id=None, is_radian=None, is_real=False):
        pass

    def get_state(self):
        pass

    def get_tgpio_output_digital(self, ionum=None):
        pass

    def iden_ft_sensor_load_offset(self):
        pass

    def motion_enable(self, enable=True, servo_id=None):
        pass

    def reset(self, speed=None, mvacc=None, mvtime=None, is_radian=None, wait=False, timeout=None):
        pass

    def robotiq_get_status(self, number_of_registers=3, **kwargs):
        pass

    def robotiq_reset(self, **kwargs):
        pass

    def robotiq_set_activate(self, wait=True, timeout=3, **kwargs):
        pass

    def robotiq_set_position(self, pos, speed=255, force=255, wait=True, timeout=5, **kwargs):
        pass

    def set_bio_gripper_enable(self, enable=True, wait=True, timeout=3, **kwargs):
        pass

    def set_bio_gripper_g2_position(self, pos, speed=2000, force=100, wait=True, timeout=5, **kwargs):
        pass

    def set_ft_admittance_ctrl_threshold(self, thresholds):
        pass

    def set_ft_collision_detection(self, on_off):
        pass

    def set_ft_collision_reb_distance(self, distances, is_radian=None):
        pass

    def set_ft_collision_rebound(self, on_off):
        pass

    def set_ft_collision_threshold(self, thresholds):
        pass

    def set_ft_sensor_admittance_parameters(self, coord=None, c_axis=None, M=None, K=None, B=None, **kwargs):
        pass

    def set_ft_sensor_enable(self, on_off):
        pass

    def set_ft_sensor_force_parameters(
        self, coord=None, c_axis=None, f_ref=None, limits=None, kp=None, ki=None, kd=None, xe_limit=None, **kwargs
    ):
        pass

    def set_ft_sensor_load_offset(self, iden_result_list, association_setting_tcp_load=False, **kwargs):
        pass

    def set_ft_sensor_mode(self, mode, **kwargs):
        pass

    def set_ft_sensor_zero(self):
        pass

    def set_gravity_direction(self, direction, wait=True):
        pass

    def set_gripper_enable(self, enable, **kwargs):
        pass

    def set_gripper_position(self, pos, wait=False, speed=None, auto_enable=False, timeout=None, **kwargs):
        pass

    def set_mode(self, mode=0, detection_param=0):
        pass

    def set_report_tau_or_i(self, tau_or_i=0):
        pass

    def set_self_collision_detection(self, on_off):
        pass

    def set_servo_angle(
        self,
        servo_id=None,
        angle=None,
        speed=None,
        mvacc=None,
        mvtime=None,
        relative=False,
        is_radian=None,
        wait=False,
        timeout=None,
        radius=None,
        **kwargs,
    ):
        pass

    def set_servo_angle_j(self, angles, speed=None, mvacc=None, mvtime=None, is_radian=None, **kwargs):
        pass

    def set_simulation_robot(self, on_off):
        pass

    def set_state(self, state=0):
        pass

    def set_tcp_load(self, weight, center_of_gravity, wait=False, **kwargs):
        pass

    def set_tcp_offset(self, offset, is_radian=None, wait=True, **kwargs):
        pass

    def set_vacuum_gripper(self, on, wait=False, timeout=3, delay_sec=None, sync=True, hardware_version=1):
        pass


def make_mock_arm_api() -> Any:
    """Create a signature-enforced ``XArmAPI`` mock (falling back to ``_XArmAPISpec`` when SDK is absent)."""
    try:
        from xarm.wrapper import XArmAPI

        spec_cls: type = XArmAPI
    except ImportError:
        spec_cls = _XArmAPISpec

    arm = create_autospec(spec_cls, instance=True)
    arm.connected = True
    arm.axis = 6
    arm.device_type = 6
    arm.error_code = 0
    arm.warn_code = 0
    arm.state = 2
    arm.mode = 0
    arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    arm.tcp_offset = [0.0] * 6
    arm.gravity_direction = [0.0, 0.0, -1.0]
    arm.self_collision_params = [False, 0, [0] * 6]
    arm.is_simulation_robot = False
    arm.ft_sensor_is_enable = False
    arm.currents = [0.0] * 7
    arm.version = "2.8.2"
    arm.robotiq_is_activated = False
    arm.robotiq_status = {}
    arm.get_err_warn_code.return_value = (0, [0, 0])
    arm.get_state.return_value = (0, 2)
    arm.get_robot_sn.return_value = (0, "XI130505L56A01")
    arm.get_servo_angle.return_value = (0, [0.0] * 7)
    return arm


def make_mock_real_session() -> Any:
    """Create a signature-enforced ``RealRobotSession`` mock with an autospec ``arm``."""
    from ufactory_mujoco.dynamics.session import RealRobotSession

    session = create_autospec(RealRobotSession, instance=True)
    session.arm = make_mock_arm_api()
    return session


def fake_hardware_session(currents_for_pose, tau_for_pose=None) -> Any:
    """Stand-in for a real xArm 6 ``RealRobotSession`` (SN XI130505L56A01, TCP at 300/0/300 mm).

    Each hold returns ``currents_for_pose(q)`` as motor current and ``tau_for_pose(q)`` as the
    controller's estimated torque (zeros when ``tau_for_pose`` is None).
    """
    from ufactory_mujoco.dynamics.session import RealRobotSample

    session = make_mock_real_session()
    session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    session.arm.tcp_offset = [0.0] * 6
    session.arm.get_robot_sn.return_value = (0, "XI130505L56A01")
    session.arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 300.0, 3.14, 0.0, 0.0])
    session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    session.restore_controller_config.return_value = []

    def sample_at_hold(q, **kwargs):
        del kwargs
        q_arr = np.asarray(q, dtype=float)
        tau = np.zeros(6) if tau_for_pose is None else np.asarray(tau_for_pose(q_arr), dtype=float)
        return RealRobotSample(
            q=q_arr,
            qvel=np.zeros(6),
            tau=tau,
            settled=True,
            n_samples=5,
            current=currents_for_pose(q_arr),
            current_std=np.full(6, 0.01),
        )

    session.sample_at_hold.side_effect = sample_at_hold
    return session


SYNTHETIC_XARM5_SN = "XF130500TEST05"
SYNTHETIC_XARM6_SN = "XI130500TEST06"
SYNTHETIC_XARM7_SN = "XS130500TEST07"
SYNTHETIC_LITE6_SN = "LI100600TEST06"
SYNTHETIC_UF850_SN = "FX851000TEST50"

_SYNTHETIC_SNS = {
    "xarm5": SYNTHETIC_XARM5_SN,
    "xarm6": SYNTHETIC_XARM6_SN,
    "xarm7": SYNTHETIC_XARM7_SN,
    "lite6": SYNTHETIC_LITE6_SN,
    "uf850": SYNTHETIC_UF850_SN,
}
_SYNTHETIC_CALIB_DIR: Path | None = None
_SYNTHETIC_CALIB_CACHE: dict[tuple[str, str, bool], Path] = {}


def write_synthetic_calibration_yaml(
    dest_dir: Path,
    robot: str = "xarm6",
    *,
    serial_number: str | None = None,
    perturb: bool = True,
) -> Path:
    """Write a deterministic schema-v1 calibration YAML derived from the nominal MJCF chain."""
    from ufactory_mujoco.controller_fk import load_nominal_chain

    chain = load_nominal_chain(robot)
    sn = serial_number or _SYNTHETIC_SNS[robot]
    origins = chain.origins.copy()
    if perturb:
        origins[0, 0] += 0.0012
        origins[0, 1] -= 0.0006
        origins[0, 4] += 0.0015
    joints: dict[str, dict[str, float]] = {}
    for idx, row in enumerate(origins, start=1):
        joints[f"joint{idx}"] = {
            axis: float(val)
            for axis, val in zip(("x", "y", "z", "roll", "pitch", "yaw"), row, strict=True)
        }
    payload = {
        "schema_version": 1,
        "robot_key": f"{robot}_1305" if robot.startswith("xarm") else robot,
        "serial_number": sn,
        "units": {"position": "m", "angle": "rad"},
        "joints": joints,
    }
    dest_dir.mkdir(parents=True, exist_ok=True)
    suffix = sn[-6:] if len(sn) >= 6 else sn
    out_path = dest_dir / f"{robot}_kinematics_{suffix}.yaml"
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out_path


def synthetic_calibration_path(
    robot: str = "xarm6",
    *,
    serial_number: str | None = None,
    perturb: bool = True,
) -> Path:
    """Return a cached synthetic schema-v1 calibration YAML inside an auto-cleaned temp directory."""
    global _SYNTHETIC_CALIB_DIR
    sn = serial_number or _SYNTHETIC_SNS[robot]
    key = (robot, sn, bool(perturb))
    cached = _SYNTHETIC_CALIB_CACHE.get(key)
    if cached is not None and cached.is_file():
        return cached
    if _SYNTHETIC_CALIB_DIR is None:
        _SYNTHETIC_CALIB_DIR = Path(tempfile.mkdtemp(prefix="ufactory_mujoco_test_calibs_"))
        atexit.register(shutil.rmtree, _SYNTHETIC_CALIB_DIR, ignore_errors=True)
    path = write_synthetic_calibration_yaml(_SYNTHETIC_CALIB_DIR, robot, serial_number=sn, perturb=perturb)
    _SYNTHETIC_CALIB_CACHE[key] = path
    return path
