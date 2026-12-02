"""Helpers shared by several test files; ``pyproject.toml`` puts this folder on the pytest path."""

from __future__ import annotations

from pathlib import Path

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
