"""Helpers shared by several test files; ``pyproject.toml`` puts this folder on the pytest path."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import mujoco
import numpy as np

STL_TRIANGLE = np.dtype([("normal", "<f4", (3,)), ("points", "<f4", (3, 3)), ("attribute", "<u2")])


def read_binary_stl(path: Path, max_triangles: int | None = None) -> np.ndarray:
    """Triangles of a binary STL as a float64 ``(n, 3, 3)`` array, after checking the header and length."""
    raw = Path(path).read_bytes()
    assert len(raw) >= 84, f"Binary STL too short: {path}"
    count = int.from_bytes(raw[80:84], "little")
    assert len(raw) == 84 + 50 * count, f"STL byte length {len(raw)} does not match {count} faces in {path}"
    assert count > 0 and (max_triangles is None or count <= max_triangles), f"STL face count {count} in {path}"
    return np.frombuffer(raw, dtype=STL_TRIANGLE, offset=84, count=count)["points"].astype(np.float64)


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


def fake_hardware_session(currents_for_pose, tau_for_pose=None) -> MagicMock:
    """Stand-in for a real xArm 6 ``RealRobotSession`` (SN XI130505L56A01, TCP at 300/0/300 mm).

    Each hold returns ``currents_for_pose(q)`` as motor current and ``tau_for_pose(q)`` as the
    controller's estimated torque (zeros when ``tau_for_pose`` is None).
    """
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
