"""Shared SO(3) rotation helpers (zero package dependencies)."""

from __future__ import annotations

import math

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
