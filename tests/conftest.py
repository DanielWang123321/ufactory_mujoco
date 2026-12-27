"""Pytest session hooks for predictable memory footprint across MuJoCo test modules.

Phase-0 RSS profiling showed that holding multiple ``MjModel`` instances across
test modules inflates peak memory rather than reducing it, while glibc arenas
retain 600-1300 MB of freed C++ buffers between modules unless trimmed. We do
NOT cache compiled models across modules; instead, we collect cycles and call
``malloc_trim(0)`` at each module boundary.
"""

from __future__ import annotations

import ctypes
import gc
import os

import mujoco

try:
    _LIBC = ctypes.CDLL("libc.so.6")
    _MALLOC_TRIM = _LIBC.malloc_trim
    _MALLOC_TRIM.argtypes = [ctypes.c_size_t]
    _MALLOC_TRIM.restype = ctypes.c_int
except OSError:
    _MALLOC_TRIM = None


def _default_cache_mib() -> int:
    override = os.environ.get("UFACTORY_MUJOCO_CACHE_MIB")
    if override:
        mib = int(override)
        if mib <= 0:
            raise ValueError(f"UFACTORY_MUJOCO_CACHE_MIB must be positive, got {override!r}")
        return mib
    ver = tuple(int(part) for part in mujoco.__version__.split(".")[:2])
    base_mib = 1536 if ver >= (4, 1) else 2560
    raw_workers = os.environ.get("PYTEST_XDIST_WORKER_COUNT")
    if raw_workers:
        try:
            workers = max(1, int(raw_workers))
        except ValueError:
            workers = 1
        if workers > 1:
            return max(256, base_mib // workers)
    return base_mib


def pytest_configure(config) -> None:
    """Size MuJoCo's asset cache above the working set of the model suite to avoid eviction thrashing."""
    del config
    if hasattr(mujoco, "mj_getCache") and hasattr(mujoco, "mj_setCacheCapacity"):
        mujoco.mj_setCacheCapacity(mujoco.mj_getCache(), _default_cache_mib() * 1024 * 1024)


def pytest_runtest_teardown(item, nextitem) -> None:
    """Release cyclical garbage and trim glibc arenas when leaving a test module."""
    current_mod = getattr(item, "module", None)
    next_mod = getattr(nextitem, "module", None) if nextitem is not None else None
    if nextitem is None or next_mod is not current_mod:
        gc.collect()
        if _MALLOC_TRIM is not None:
            _MALLOC_TRIM(0)
