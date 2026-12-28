"""Shared SO(3) rotation helpers (zero package dependencies)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = (float(v) for v in vector)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert roll-pitch-yaw (rad) to a 3x3 rotation matrix ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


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
    k = _skew(np.asarray(axis, dtype=np.float64))
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """Inverse of ``axis_angle_matrix`` (including pi rotations)."""
    r = np.asarray(rotation, dtype=np.float64)
    vee = 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    sin_angle = float(np.linalg.norm(vee))
    cos_angle = (float(np.trace(r)) - 1.0) / 2.0
    angle = math.atan2(sin_angle, cos_angle)
    if sin_angle < 1e-12:
        if cos_angle >= 0.0:
            return np.zeros(3)
        sym = 0.5 * (r + r.T) + np.eye(3)
        col = sym[:, int(np.argmax(np.diag(sym)))]
        norm = float(np.linalg.norm(col))
        if norm <= 0.0:
            return np.array([angle, 0.0, 0.0])
        return (col / norm) * angle
    return vee / sin_angle * angle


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
