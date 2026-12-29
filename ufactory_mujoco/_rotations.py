"""Shared SO(3) rotation helpers backed by MuJoCo and NumPy."""

from __future__ import annotations

import math
from collections.abc import Sequence

import mujoco
import numpy as np


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert roll-pitch-yaw (rad) to a 3x3 rotation matrix ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    q = np.empty(4, dtype=np.float64)
    mat = np.empty(9, dtype=np.float64)
    mujoco.mju_euler2Quat(q, np.array([float(roll), float(pitch), float(yaw)], dtype=np.float64), "XYZ")
    mujoco.mju_quat2Mat(mat, q)
    return mat.reshape(3, 3)


def matrix_to_rpy(rot: np.ndarray) -> np.ndarray:
    """Extract extrinsic XYZ roll-pitch-yaw (rad) from a 3x3 rotation matrix, exact at gimbal lock."""
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    cos_pitch = math.hypot(float(r[0, 0]), float(r[1, 0]))
    pitch = math.atan2(-float(r[2, 0]), cos_pitch)
    if cos_pitch > 1e-9:
        roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
        yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
        return np.array([roll, pitch, yaw], dtype=np.float64)
    # pitch = +-pi/2: only roll - yaw (or roll + yaw) is defined; take yaw = 0.
    roll = math.atan2(-float(r[1, 2]), float(r[1, 1]))
    return np.array([roll, pitch, 0.0], dtype=np.float64)


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation by ``angle`` about the unit vector ``axis`` (Rodrigues)."""
    q = np.empty(4, dtype=np.float64)
    mat = np.empty(9, dtype=np.float64)
    ax = np.ascontiguousarray(axis, dtype=np.float64).reshape(3)
    mujoco.mju_axisAngle2Quat(q, ax, float(angle))
    mujoco.mju_quat2Mat(mat, q)
    return mat.reshape(3, 3)


def rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """Inverse of ``axis_angle_matrix`` (including pi rotations)."""
    r = np.ascontiguousarray(rotation, dtype=np.float64).reshape(9)
    q = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, r)
    if q[0] < 0.0:
        q = -q
    vel = np.empty(3, dtype=np.float64)
    mujoco.mju_quat2Vel(vel, q, 1.0)
    return vel


def rotation_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Angle (rad) of the rotation taking ``a`` to ``b``."""
    return float(np.linalg.norm(rotation_vector(np.asarray(a).T @ np.asarray(b))))


def quat_angle(q_a: Sequence[float] | np.ndarray, q_b: Sequence[float] | np.ndarray) -> float:
    """Shortest geodesic angle (rad) between two quaternions (sign-invariant)."""
    a = np.asarray(q_a, dtype=np.float64).reshape(4)
    b = np.asarray(q_b, dtype=np.float64).reshape(4)
    dot = float(np.clip(abs(float(np.dot(a, b))), 0.0, 1.0))
    return 2.0 * math.acos(dot)


def pose_to_se3(pose_xyz_rpy: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert ``[x, y, z, roll, pitch, yaw]`` (units preserved, angles rad) to a 4x4 SE(3) matrix."""
    arr = np.asarray(pose_xyz_rpy, dtype=np.float64).reshape(6)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rpy_to_matrix(float(arr[3]), float(arr[4]), float(arr[5]))
    mat[:3, 3] = arr[:3]
    return mat


def se3_to_pose(mat: np.ndarray) -> np.ndarray:
    """Convert a 4x4 SE(3) matrix to ``[x, y, z, roll, pitch, yaw]`` (angles rad)."""
    rpy = matrix_to_rpy(mat[:3, :3])
    return np.array([mat[0, 3], mat[1, 3], mat[2, 3], rpy[0], rpy[1], rpy[2]], dtype=np.float64)
