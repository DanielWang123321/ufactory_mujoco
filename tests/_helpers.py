"""Helpers shared by several test files; ``pyproject.toml`` puts this folder on the pytest path."""

from __future__ import annotations

import atexit
import json
import shutil
import struct
import sys
import tempfile
import types
from pathlib import Path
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
HARDWARE_START_Q6 = [-0.006983, -0.553272, -0.448553, 0.00349, 1.001816, -0.003488]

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


_SYNTHETIC_DYN_CALIB_CACHE: dict[tuple[str, str, bool], Path] = {}


def write_synthetic_dynamics_calibration_yaml(
    dest_dir: Path,
    robot: str = "xarm7",
    *,
    serial_number: str | None = None,
    filename: str | None = None,
    include_armature: bool = False,
) -> Path:
    """Write a deterministic synthetic schema-v1 per-unit dynamics calibration YAML."""
    from ufactory_mujoco.joint_dynamics import profile_values

    raw = profile_values(robot, "raw")
    sn = serial_number or _SYNTHETIC_SNS[robot]
    joints: dict[str, dict[str, float]] = {}
    for idx in range(raw.dof):
        scale = 0.94 + 0.03 * ((idx + 1) % 3)
        entry: dict[str, float] = {
            "damping": round(float(raw.damping[idx]) * scale, 4),
            "frictionloss": round(float(raw.frictionloss[idx]) * (1.06 - 0.02 * (idx % 3)), 4),
        }
        if include_armature:
            entry["armature"] = round(float(raw.armature[idx]) * 1.05, 4)
        joints[f"joint{idx + 1}"] = entry
    payload = {
        "schema_version": 1,
        "robot_key": f"{robot}_1305" if robot.startswith("xarm") else robot,
        "serial_number": sn,
        "source": "synthetic_unit_test",
        "temperatures_c_ref": [30.0 + float(idx) for idx in range(raw.dof)],
        "joints": joints,
    }
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / (filename or f"dynamics_calibration_{sn}.yaml")
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out_path


def synthetic_dynamics_calibration_path(
    robot: str = "xarm7",
    *,
    serial_number: str | None = None,
    include_armature: bool = False,
) -> Path:
    """Return a cached synthetic schema-v1 dynamics calibration YAML in an auto-cleaned temp dir."""
    global _SYNTHETIC_CALIB_DIR
    sn = serial_number or _SYNTHETIC_SNS[robot]
    key = (robot, sn, bool(include_armature))
    cached = _SYNTHETIC_DYN_CALIB_CACHE.get(key)
    if cached is not None and cached.is_file():
        return cached
    if _SYNTHETIC_CALIB_DIR is None:
        _SYNTHETIC_CALIB_DIR = Path(tempfile.mkdtemp(prefix="ufactory_mujoco_test_calibs_"))
        atexit.register(shutil.rmtree, _SYNTHETIC_CALIB_DIR, ignore_errors=True)
    path = write_synthetic_dynamics_calibration_yaml(
        _SYNTHETIC_CALIB_DIR, robot, serial_number=sn, include_armature=include_armature
    )
    _SYNTHETIC_DYN_CALIB_CACHE[key] = path
    return path


def instant_tcp_offset_settled(arm, **_kw):
    """Zero-wait ``read_tcp_offset_settled`` stand-in for offline hardware tests."""
    from ufactory_mujoco.calibration import read_controller_offset_settled

    return read_controller_offset_settled(arm, field_name="tcp_offset", timeout_s=0.0, confirm_nonzero=True)


def write_nominal_calibration_yaml(robot: str, robot_key: str, sn: str, path: Path) -> Path:
    """Write a schema-v1 calibration YAML holding the nominal joint origins of ``robot``."""
    from ufactory_mujoco.calibration import quat_wxyz_to_rpy
    from ufactory_mujoco.robots import ARMS, model_dir

    model = mujoco.MjModel.from_xml_path(str(model_dir(robot) / f"{robot}.xml"))
    joints = {}
    for idx in range(1, ARMS[robot].dof + 1):
        body = int(model.jnt_bodyid[model.joint(f"joint{idx}").id])
        roll, pitch, yaw = (float(v) for v in quat_wxyz_to_rpy(model.body_quat[body]))
        x, y, z = (float(v) for v in model.body_pos[body])
        joints[f"joint{idx}"] = {"x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw}
    payload = {
        "schema_version": 1,
        "robot_key": robot_key,
        "serial_number": sn,
        "units": {"position": "m", "angle": "rad"},
        "joints": joints,
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


class FakeClock:
    """Deterministic monotonic/sleep virtual clock for timing-gate unit tests."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)

    def monotonic(self) -> float:
        return self.now

    def sleep(self, dt: float) -> None:
        self.now += float(dt)


class FakeXArmAPI:
    """Deterministic fake xArm SDK controller for offline safety and sdk-sim tests."""

    _CACHED_MODEL: mujoco.MjModel | None = None

    @classmethod
    def clear_shared_model_cache(cls) -> None:
        cls._CACHED_MODEL = None

    @classmethod
    def _shared_model(cls) -> mujoco.MjModel:
        if cls._CACHED_MODEL is None:
            from ufactory_mujoco.calibration import apply_calibration_to_model, load_kinematics_calibration
            from ufactory_mujoco.robots import model_dir

            calib_path = synthetic_calibration_path("xarm6", serial_number=SYNTHETIC_XARM6_SN)
            model = mujoco.MjModel.from_xml_path(str(model_dir("xarm6") / "xarm6.xml"))
            if calib_path.is_file():
                calib = load_kinematics_calibration(calib_path, robot="xarm6", serial_number=SYNTHETIC_XARM6_SN)
                apply_calibration_to_model(model, calib, mujoco.MjData(model))
            cls._CACHED_MODEL = model
        return cls._CACHED_MODEL

    def __init__(self, ip: str = "192.168.1.60", *, dof: int = 6, sn: str = SYNTHETIC_XARM6_SN):
        self.ip = ip
        self.axis = dof
        self.device_type = {5: 5, 6: 6, 7: 7}.get(dof)
        self.sn = sn
        self.connected = True
        self.state = 5
        self.mode = 0
        self.error_code = 0
        self.warn_code = 0
        self.is_simulation_robot = False
        self.tcp_load = [0.82, [0.0, 0.0, 48.0]]
        self.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
        self.ft_sensor_is_enable = False
        self.ft_sensor_config = [0, 0, 1, 1, 200, 0.17, 0.0, [0.0, 0.0, 0.0042], [0.0] * 6]
        self.ft_raw = [0.0, 0.0, 1.4715, 0.0, 0.0, 0.0]
        self.ft_ext = [0.0] * 6

        self.physical_q = np.array([0.0, -0.5, -0.4, 0.0, 0.9, 0.0, 0.0], dtype=float)
        self.virtual_q = self.physical_q.copy()
        self.tau = np.array([0.0, -8.1, -15.6, -0.15, -1.59, 0.0, 0.0], dtype=float)
        self.gripper_pos = 850.0
        self.robotiq_commands: list[tuple[int, dict[str, Any]]] = []
        self.calls: list[tuple[str, tuple]] = []

        self._model = self._shared_model()
        self._data = mujoco.MjData(self._model)

    @property
    def motion_calls(self) -> list[tuple[str, tuple]]:
        motion_names = {
            "motion_enable",
            "set_mode",
            "set_state",
            "set_servo_angle",
            "set_servo_angle_j",
            "set_servo_cartesian",
            "set_position",
            "set_gripper_enable",
            "set_gripper_position",
            "clean_error",
            "clean_warn",
            "set_vacuum_gripper",
            "tgpio_set_digital",
            "robotiq_set_position",
            "robotiq_set_activate",
            "robotiq_reset",
            "set_bio_gripper_enable",
            "set_bio_gripper_g2_position",
        }
        return [c for c in self.calls if c[0] in motion_names]

    def get_robot_sn(self):
        self.calls.append(("get_robot_sn", ()))
        return 0, self.sn

    def get_err_warn_code(self):
        self.calls.append(("get_err_warn_code", ()))
        return 0, (self.error_code, self.warn_code)

    def get_state(self):
        self.calls.append(("get_state", ()))
        return 0, self.state

    def get_servo_angle(self, is_radian: bool = True, is_real: bool = False):
        del is_radian
        self.calls.append(("get_servo_angle", ()))
        q = self.physical_q if (is_real or not self.is_simulation_robot) else self.virtual_q
        return 0, q.tolist()

    def get_joint_states(self, is_radian: bool = True, num: int = 3):
        del is_radian, num
        self.calls.append(("get_joint_states", ()))
        return 0, (self.physical_q.tolist(), [0.0] * 7, self.tau.tolist())

    def get_joints_torque(self):
        self.calls.append(("get_joints_torque", ()))
        return 0, self.tau.tolist()

    def get_forward_kinematics(self, angles, input_is_radian: bool = True, return_is_radian: bool = True):
        from ufactory_mujoco.calibration import flange_m_quat_to_tcp_mm_rpy
        from ufactory_mujoco.kinematics import fk_pose

        del input_is_radian, return_is_radian
        self.calls.append(("get_forward_kinematics", (tuple(angles),)))
        q = np.asarray(angles[:6], dtype=float)
        pos_m, quat = fk_pose(self._model, self._data, "attachment_site", q)
        tcp_pose = flange_m_quat_to_tcp_mm_rpy(pos_m, quat, self.tcp_offset)
        return 0, tcp_pose.tolist()

    def get_inverse_kinematics(self, pose, input_is_radian: bool = True, return_is_radian: bool = True):
        del input_is_radian, return_is_radian
        self.calls.append(("get_inverse_kinematics", (tuple(pose),)))
        return 0, self.physical_q.tolist()

    def get_position(self, is_radian: bool = True):
        del is_radian
        self.calls.append(("get_position", ()))
        q = (self.virtual_q if self.is_simulation_robot else self.physical_q)[:6]
        _, tcp_pose = self.get_forward_kinematics(q)
        return 0, tcp_pose

    def motion_enable(self, enable: bool = True):
        self.calls.append(("motion_enable", (bool(enable),)))
        return 0

    def set_mode(self, mode: int = 0):
        self.calls.append(("set_mode", (int(mode),)))
        self.mode = int(mode)
        return 0

    def set_state(self, state: int = 0):
        self.calls.append(("set_state", (int(state),)))
        self.state = 2 if int(state) == 0 else int(state)
        return 0

    def set_simulation_robot(self, on_off: bool):
        self.calls.append(("set_simulation_robot", (bool(on_off),)))
        self.is_simulation_robot = bool(on_off)
        if on_off:
            self.virtual_q = self.physical_q.copy()
        return 0

    def set_servo_angle(
        self,
        servo_id=None,
        angle=None,
        speed=None,
        mvacc=None,
        mvtime=None,
        is_radian=True,
        wait=True,
        radius=None,
        **kwargs,
    ):
        del servo_id, speed, mvacc, mvtime, is_radian, wait, radius, kwargs
        q = np.asarray(angle, dtype=float)
        self.calls.append(("set_servo_angle", (tuple(q.tolist()),)))
        if self.is_simulation_robot:
            self.virtual_q[: len(q)] = q
        else:
            self.physical_q[: len(q)] = q
        return 0

    servo_j_hook = None
    physical_servo_j = 0

    def set_servo_angle_j(self, angles, speed=0, mvacc=0, mvtime=0, is_radian=True):
        del speed, mvacc, mvtime, is_radian
        q = np.asarray(angles, dtype=float)
        self.calls.append(("set_servo_angle_j", (tuple(q.tolist()),)))
        if self.is_simulation_robot:
            self.virtual_q[: len(q)] = q
        else:
            self.physical_q[: len(q)] = q
            self.physical_servo_j += 1
            if self.servo_j_hook is not None:
                self.servo_j_hook(self, self.physical_servo_j)
        return 0

    def get_gripper_position(self, **kwargs):
        self.calls.append(("get_gripper_position", tuple(sorted(kwargs.items()))))
        return 0, self.gripper_pos

    def set_gripper_enable(self, enable: bool):
        self.calls.append(("set_gripper_enable", (bool(enable),)))
        return 0

    def set_gripper_position(self, pos: float, wait: bool = True):
        del wait
        self.calls.append(("set_gripper_position", (float(pos),)))
        self.gripper_pos = float(pos)
        return 0

    def get_ft_sensor_config(self):
        self.calls.append(("get_ft_sensor_config", ()))
        return 0, list(self.ft_sensor_config)

    def get_ft_sensor_data(self, is_raw: bool = False):
        self.calls.append(("get_ft_sensor_data", (bool(is_raw),)))
        return 0, list(self.ft_raw if is_raw else self.ft_ext)

    def get_ft_sensor_error(self):
        self.calls.append(("get_ft_sensor_error", ()))
        # Emulate v2.8.0 SERVO_R16B quirk: drops ready controller state to 5.
        self.state = 5
        return 0, 0

    tgpio_outputs = [0, 1, 0, 0, 1]

    def set_vacuum_gripper(self, on, wait=False, timeout=3, delay_sec=None, sync=True, hardware_version=1):
        del wait, timeout, delay_sec
        self.calls.append(("set_vacuum_gripper", (bool(on), int(hardware_version), bool(sync))))
        suction, release = {1: (0, 1), 2: (3, 4)}[hardware_version]
        self.tgpio_outputs = list(self.tgpio_outputs)
        self.tgpio_outputs[suction], self.tgpio_outputs[release] = (1, 0) if on else (0, 1)
        return 0

    def get_tgpio_output_digital(self):
        self.calls.append(("get_tgpio_output_digital", ()))
        return 0, list(self.tgpio_outputs)

    robotiq_faults: list[int] = []
    robotiq_is_activated = True
    robotiq_object_register: int | None = None
    robotiq_drop_after_reads: int | None = None

    def robotiq_get_status(self, number_of_registers=3, **kwargs):
        self.calls.append(("robotiq_get_status", (int(number_of_registers), tuple(sorted(kwargs.items())))))
        fault = self.robotiq_faults.pop(0) if self.robotiq_faults else 0
        obj = getattr(self, "_robotiq_obj", 3)
        if obj == 2 and self.robotiq_drop_after_reads is not None:
            self._robotiq_held_reads = getattr(self, "_robotiq_held_reads", 0) + 1
            if self._robotiq_held_reads > self.robotiq_drop_after_reads:
                obj = self._robotiq_obj = 3
                self._robotiq_pos = getattr(self, "_robotiq_req", 0)
        self.robotiq_status = {
            "gACT": 1,
            "gGTO": 1,
            "gFLT": fault,
            "gSTA": 3 if self.robotiq_is_activated else 0,
            "gOBJ": obj,
            "gPR": getattr(self, "_robotiq_req", 0),
            "gPO": getattr(self, "_robotiq_pos", 0),
            "gCU": 30 if obj == 2 else 0,
        }
        return 0, [0, 0, 0]

    def robotiq_set_position(self, pos, speed=255, force=255, wait=True, **kwargs):
        self.robotiq_commands.append((int(pos), {"speed": speed, "force": force, "wait": wait, **kwargs}))
        self.calls.append(("robotiq_set_position", (int(pos), int(speed), int(force), bool(wait))))
        self._robotiq_req = int(pos)
        if self.robotiq_object_register is not None and int(pos) > self.robotiq_object_register:
            self._robotiq_pos, self._robotiq_obj = self.robotiq_object_register, 2
        else:
            self._robotiq_pos, self._robotiq_obj = int(pos), 3
        return 0, [0]

    def robotiq_set_activate(self, wait=True):
        self.calls.append(("robotiq_set_activate", (bool(wait),)))
        self.robotiq_is_activated = True
        return 0, [0]

    def robotiq_reset(self):
        self.calls.append(("robotiq_reset", ()))
        return 0

    def get_bio_gripper_error(self):
        self.calls.append(("get_bio_gripper_error", ()))
        return 0, 0

    def set_bio_gripper_enable(self, enable=True):
        self.calls.append(("set_bio_gripper_enable", (bool(enable),)))
        return 0

    def set_baud_checkset_enable(self, enable: bool):
        self._baud_checkset = bool(enable)
        self.calls.append(("set_baud_checkset_enable", (bool(enable),)))
        return 0

    def get_bio_gripper_g2_position(self, **kwargs):
        self.calls.append(("get_bio_gripper_g2_position", tuple(sorted(kwargs.items()))))
        return 0, getattr(self, "_bio_pos_mm", 150.0)

    def set_bio_gripper_g2_position(self, pos, speed=2000, force=50, wait=True, **kwargs):
        del wait, kwargs
        self.calls.append(("set_bio_gripper_g2_position", (int(pos), int(speed), int(force))))
        self._bio_pos_mm = float(pos)
        return 0

    def disconnect(self):
        self.calls.append(("disconnect", ()))
        self.connected = False


def make_sim_dynamics_sample(
    dof: int = 6,
    *,
    pd_hold: np.ndarray | None = None,
    dof_force: np.ndarray | None = None,
    settled: bool = True,
):
    """Construct a synthetic ``SimDynamicsSample`` for unit tests."""
    from ufactory_mujoco.dynamics import SimDynamicsSample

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


def load_jsonl_records(path: Path) -> list[Any]:
    """Read Schema v4 JSONL records as sample dicts and ``('run_config', dict)`` tuples."""
    out: list[Any] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item.get("type") == "sample":
                out.append(item["data"])
            elif item.get("type") == "run_config":
                out.append(("run_config", item["data"]))
    return out


def wire_fake_sdk_session(monkeypatch, arm):
    """Patch ``XArmAPI`` and sleeps so ``RealRobotSession`` runs offline against ``arm``."""
    monkeypatch.setattr("ufactory_mujoco.safety.READY_SETTLE_S", 0.0)
    monkeypatch.setattr("ufactory_mujoco.calibration.time.sleep", lambda *_a: None)
    monkeypatch.setattr("ufactory_mujoco.dynamics.session.time.sleep", lambda *_a: None)
    from ufactory_mujoco._sdk import MIN_XARM_SDK_VERSION_STR

    wrapper_mod = types.ModuleType("xarm.wrapper")
    wrapper_mod.XArmAPI = lambda ip, is_radian=True: arm  # type: ignore[attr-defined]
    xarm_mod = types.ModuleType("xarm")
    xarm_mod.__version__ = MIN_XARM_SDK_VERSION_STR  # type: ignore[attr-defined]
    xarm_mod.wrapper = wrapper_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "xarm", xarm_mod)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", wrapper_mod)
    return arm


def make_sim_session_mock_arm():
    """Create a stateful autospec mock ``XArmAPI`` for sim-collision and session safety tests."""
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


_REAL_ROBOT_SESSION_CLS: type | None = None


def init_manual_real_session(
    arm,
    *,
    dof: int = 6,
    home_qpos: np.ndarray | None = None,
    unlock_dynamics: bool = False,
    unlock_sim: bool = False,
):
    """Construct a bare ``RealRobotSession`` bound to ``arm`` without connecting over TCP."""
    global _REAL_ROBOT_SESSION_CLS
    if _REAL_ROBOT_SESSION_CLS is None:
        from ufactory_mujoco.dynamics.session import RealRobotSession

        _REAL_ROBOT_SESSION_CLS = RealRobotSession
    s = object.__new__(_REAL_ROBOT_SESSION_CLS)
    s.arm = arm
    s.dof = dof
    s.home_qpos = np.zeros(dof) if home_qpos is None else np.asarray(home_qpos, dtype=float)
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
    if unlock_dynamics:
        from ufactory_mujoco.safety import authorize_dynamics_hardware_check

        s.unlock_motion(authorize_dynamics_hardware_check(arm, robot=s._robot_key, confirm_real=True))
    if unlock_sim:
        from ufactory_mujoco.safety import authorize_controller_sim

        sim_app, _ = authorize_controller_sim(
            arm, robot=s._robot_key, confirm_controller_sim=True, stillness_window_s=0.0
        )
        s.unlock_controller_sim(sim_app)
    return s
