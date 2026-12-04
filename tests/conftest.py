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

try:
    _LIBC = ctypes.CDLL("libc.so.6")
    _MALLOC_TRIM = _LIBC.malloc_trim
    _MALLOC_TRIM.argtypes = [ctypes.c_size_t]
    _MALLOC_TRIM.restype = ctypes.c_int
except OSError:
    _MALLOC_TRIM = None


def pytest_runtest_teardown(item, nextitem) -> None:
    """Release cyclical garbage and trim glibc arenas when leaving a test module."""
    current_mod = getattr(item, "module", None)
    next_mod = getattr(nextitem, "module", None) if nextitem is not None else None
    if nextitem is None or next_mod is not current_mod:
        gc.collect()
        if _MALLOC_TRIM is not None:
            _MALLOC_TRIM(0)
