"""Unified lazy xArm-Python-SDK connection, strict reply parsing, and safe cleanup helpers."""

from __future__ import annotations

import math
import re
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib import metadata
from typing import Any

import numpy as np

REPORT_STATE_STOPPING = 4

MIN_XARM_SDK_VERSION: tuple[int, int, int] = (1, 18, 20)
MIN_XARM_SDK_VERSION_STR: str = "1.18.20"

_SDK_VERSION_RE = re.compile(
    r"^\s*[vV]?"
    r"(?P<major>\d+)\.(?P<minor>\d+)(?:\.(?P<patch>\d+))?"
    r"(?:\.\d+)*"
    r"(?P<pre>(?:[.-]?(?:a|b|rc|alpha|beta|dev))\d*)?"
    r"(?:\.post\d+)?"
    r"(?:\+[0-9A-Za-z._-]+)?"
    r"\s*$",
    re.IGNORECASE,
)


def _parse_sdk_version_key(version_str: str | None) -> tuple[tuple[int, int, int], int] | None:
    """Parse version string into ``((major, minor, patch), release_rank)`` (0=pre/dev, 1=final/post)."""
    if not version_str:
        return None
    match = _SDK_VERSION_RE.match(str(version_str))
    if match is None:
        return None
    triple = (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch") or 0),
    )
    release_rank = 0 if match.group("pre") else 1
    return triple, release_rank


def parse_sdk_version(version_str: str | None) -> tuple[int, int, int] | None:
    """Parse an ``xarm-python-sdk`` version string into ``(major, minor, patch)``, or ``None``."""
    parsed = _parse_sdk_version_key(version_str)
    return None if parsed is None else parsed[0]


def installed_xarm_sdk_version() -> str | None:
    """Resolve installed ``xarm-python-sdk`` version from loaded ``xarm`` module or package metadata."""
    mod = sys.modules.get("xarm")
    if mod is not None:
        ver = getattr(mod, "__version__", None)
        if isinstance(ver, str) and ver.strip():
            return ver.strip()
        if getattr(mod, "__file__", None) is None:
            return None
    for dist_name in ("xarm-python-sdk", "xArm-Python-SDK"):
        try:
            return metadata.version(dist_name)
        except metadata.PackageNotFoundError:
            continue
    return None


def is_xarm_sdk_instance(arm: Any) -> bool:
    """Return True when ``arm`` (or its wrapped ``_arm``) is an ``xarm`` SDK instance or subclass."""
    if arm is None:
        return False
    arm_mods = tuple(getattr(cls, "__module__", "") or "" for cls in type(arm).__mro__)
    if any(mod == "unittest.mock" or mod.startswith("unittest.mock.") for mod in arm_mods):
        return False
    if any(mod == "xarm" or mod.startswith("xarm.") for mod in arm_mods):
        return True
    inner = getattr(arm, "_arm", None)
    if inner is None:
        return False
    inner_mods = tuple(getattr(cls, "__module__", "") or "" for cls in type(inner).__mro__)
    if any(mod == "unittest.mock" or mod.startswith("unittest.mock.") for mod in inner_mods):
        return False
    return any(mod == "xarm" or mod.startswith("xarm.") for mod in inner_mods)


def ensure_xarm_sdk_version(
    *,
    error_cls: type[Exception] = RuntimeError,
    sdk_version: str | None = None,
) -> str:
    """Verify installed ``xarm-python-sdk >= 1.18.20`` (fail-closed on older or unreadable versions)."""
    resolved = sdk_version if sdk_version is not None else installed_xarm_sdk_version()
    key = _parse_sdk_version_key(resolved)
    if key is None or resolved is None:
        raise error_cls(
            f"unable to determine installed xarm-python-sdk version ({resolved!r}); "
            f"xarm-python-sdk >= {MIN_XARM_SDK_VERSION_STR} is required "
            f'(run: pip install -U "xarm-python-sdk>={MIN_XARM_SDK_VERSION_STR}")'
        )
    if key < (MIN_XARM_SDK_VERSION, 1):
        raise error_cls(
            f"xarm-python-sdk {resolved} is unsupported; "
            f"xarm-python-sdk >= {MIN_XARM_SDK_VERSION_STR} is required "
            f'(run: pip install -U "xarm-python-sdk>={MIN_XARM_SDK_VERSION_STR}")'
        )
    return resolved.strip()


def strict_int(value: Any) -> int | None:
    """Return ``int(value)`` for genuine integers only (rejects ``bool``/``np.bool_``)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        return None
    return int(value)


def strict_bool_flag(value: Any) -> bool | None:
    """Return ``bool(value)`` only for explicit bools or integer 0/1 flags."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    parsed = strict_int(value)
    if parsed in (0, 1):
        return bool(parsed)
    return None


def extract_sdk_code(result: Any) -> tuple[int | None, Any]:
    """Extract strict integer SDK status code (or ``None`` if malformed) and optional return data."""
    if isinstance(result, (tuple, list)):
        if not result:
            return None, None
        return strict_int(result[0]), (result[1] if len(result) > 1 else None)
    return strict_int(result), None


def read_err_warn_code(
    arm: Any,
    *,
    label: str = "get_err_warn_code()",
    error_cls: type[Exception] = RuntimeError,
) -> tuple[int, int]:
    """Read ``(error_code, warn_code)`` fail-closed from the SDK getter or integer attributes."""
    getter = getattr(arm, "get_err_warn_code", None)
    if callable(getter):
        res = getter()
        if not isinstance(res, tuple) or len(res) != 2:
            raise error_cls(f"{label} returned invalid response {res!r}")
        code = strict_int(res[0])
        if code is None or code != 0:
            raise error_cls(f"{label} failed with SDK code {res[0]!r}; refusing to continue")
        pair = res[1]
        if not isinstance(pair, (tuple, list)) or len(pair) < 2:
            raise error_cls(f"{label} returned invalid data {res!r}")
        err_code = strict_int(pair[0])
        warn_code = strict_int(pair[1])
        if err_code is None or warn_code is None:
            raise error_cls(f"{label} returned non-integer codes {res!r}")
        return err_code, warn_code
    raw_err = getattr(arm, "error_code", 0)
    raw_warn = getattr(arm, "warn_code", 0)
    err_code = 0 if raw_err is None else strict_int(raw_err)
    warn_code = 0 if raw_warn is None else strict_int(raw_warn)
    if err_code is None or warn_code is None:
        raise error_cls(
            f"controller error/warn attributes are invalid (error_code={raw_err!r}, warn_code={raw_warn!r})"
        )
    return err_code, warn_code


def require_sdk_reply(
    reply: Any,
    *,
    label: str = "SDK call",
    error_cls: type[Exception] = RuntimeError,
) -> tuple[int, Any]:
    """Strictly parse ``code`` or ``(code, reply_data)`` from an SDK call; raises on malformed replies."""
    if isinstance(reply, (tuple, list)) and len(reply) > 2:
        raise error_cls(f"{label} returned malformed reply {reply!r}")
    code, reply_data = extract_sdk_code(reply)
    if code is None:
        raise error_cls(f"{label} returned non-integer code {reply!r}")
    return code, reply_data


def read_controller_state(
    arm: Any,
    *,
    label: str = "get_state()",
    allow_attr_fallback: bool = True,
    catch_exc: bool = True,
) -> tuple[int | None, str | None]:
    """Single strict controller-state read; returns ``(state, None)`` or ``(None, reason)``."""
    getter = getattr(arm, "get_state", None)
    if callable(getter):
        try:
            res = getter()
        except Exception as exc:
            if not catch_exc:
                raise
            return None, f"{label} raised {type(exc).__name__}: {exc}"
        if not isinstance(res, tuple) or len(res) != 2:
            return None, f"{label} returned invalid response {res!r}"
        code = strict_int(res[0])
        state = strict_int(res[1])
        if code is None or state is None:
            return None, f"{label} returned invalid response {res!r}"
        if code != 0:
            return None, f"{label} failed with SDK code {code}"
        return state, None
    if not allow_attr_fallback:
        return None, f"{label} is unavailable"
    try:
        raw_state = getattr(arm, "state", None)
    except Exception as exc:
        if not catch_exc:
            raise
        return None, f"reading state raised {type(exc).__name__}: {exc}"
    state = strict_int(raw_state)
    if state is None:
        return None, f"controller state is unreadable (state={raw_state!r})"
    return state, None


def require_controller_state(
    arm: Any,
    *,
    label: str = "get_state()",
    error_cls: type[Exception] = RuntimeError,
    allow_attr_fallback: bool = True,
    suffix: str = "",
) -> int:
    """Read controller state strictly, raising ``error_cls`` on any failure."""
    state, reason = read_controller_state(arm, label=label, allow_attr_fallback=allow_attr_fallback)
    if state is None:
        raise error_cls(f"{reason or f'{label} returned unreadable state'}{suffix}")
    return state


def parse_tcp_load(
    raw_load: Any,
    *,
    require_non_negative: bool = False,
) -> tuple[float, list[float]] | None:
    """Strictly parse SDK ``tcp_load`` ``[mass_kg, [cx_mm, cy_mm, cz_mm]]``; returns ``None`` if invalid."""
    if not isinstance(raw_load, (list, tuple)) or len(raw_load) < 2:
        return None
    raw_mass, raw_com = raw_load[0], raw_load[1]
    if isinstance(raw_mass, (bool, np.bool_)) or not isinstance(raw_mass, (int, float, np.number)):
        return None
    mass_kg = float(raw_mass)
    if not math.isfinite(mass_kg) or (require_non_negative and mass_kg < 0.0):
        return None
    if not isinstance(raw_com, (list, tuple, np.ndarray)) or len(raw_com) < 3:
        return None
    com_slice = raw_com[:3]
    if any(isinstance(v, (bool, np.bool_)) for v in com_slice):
        return None
    try:
        com_vals = [float(v) for v in com_slice]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in com_vals):
        return None
    return mass_kg, com_vals


def safe_stop_controller(
    arm: Any,
    *,
    primary_exc: BaseException | None = None,
    label: str = "set_state(4)",
) -> bool:
    """Best-effort controller STOP (state=4), checking return code without masking ``primary_exc``."""
    try:
        ret = arm.set_state(REPORT_STATE_STOPPING)
    except Exception as exc:
        if primary_exc is not None:
            primary_exc.add_note(f"cleanup {label} failed: {exc}")
        return False
    code = strict_int(ret)
    if code != 0:
        if primary_exc is not None:
            primary_exc.add_note(f"cleanup {label} returned non-zero/invalid code: {ret!r}")
        return False
    return True


def disconnect_xarm_sdk(arm: Any) -> None:
    """Safely call ``arm.disconnect()`` if callable, swallowing cleanup errors."""
    disconnect_fn = getattr(arm, "disconnect", None)
    if callable(disconnect_fn):
        try:
            disconnect_fn()
        except Exception:
            pass


def connect_xarm_sdk(
    ip: str,
    *,
    is_radian: bool = True,
    retry_connect: bool = True,
    pre_check_sleep_s: float = 0.0,
    post_check_sleep_s: float = 0.0,
    sleep_fn: Callable[[float], Any] = time.sleep,
    import_error_cls: type[Exception] = RuntimeError,
    connect_error_cls: type[Exception] = ConnectionError,
    import_error_msg: str = (
        f"xarm-python-sdk>={MIN_XARM_SDK_VERSION_STR} ('xarm') is required to connect to an xArm controller"
    ),
    connect_error_msg: str | None = None,
    arm_factory: Callable[..., Any] | None = None,
) -> Any:
    """Connect to an xArm controller via ``XArmAPI`` (or ``arm_factory``) with safe failure cleanup."""
    if arm_factory is None:
        try:
            from xarm.wrapper import XArmAPI
        except ImportError as exc:
            raise import_error_cls(import_error_msg) from exc
        version_error_cls: type[Exception] = (
            import_error_cls if issubclass(import_error_cls, RuntimeError) else RuntimeError
        )
        ensure_xarm_sdk_version(error_cls=version_error_cls)
        factory: Callable[..., Any] = XArmAPI
    else:
        factory = arm_factory

    arm = factory(ip, is_radian=is_radian)
    try:
        if pre_check_sleep_s > 0.0:
            sleep_fn(pre_check_sleep_s)
        if retry_connect and not bool(getattr(arm, "connected", False)):
            connect_fn = getattr(arm, "connect", None)
            if callable(connect_fn):
                connect_fn()
        if not bool(getattr(arm, "connected", False)):
            msg = connect_error_msg if connect_error_msg is not None else f"cannot connect to xArm controller at {ip}"
            raise connect_error_cls(msg)
        if post_check_sleep_s > 0.0:
            sleep_fn(post_check_sleep_s)
    except BaseException:
        disconnect_xarm_sdk(arm)
        raise
    return arm


@contextmanager
def open_xarm_sdk(ip: str, **kwargs: Any) -> Iterator[Any]:
    """Context manager wrapping :func:`connect_xarm_sdk` and :func:`disconnect_xarm_sdk`."""
    arm = connect_xarm_sdk(ip, **kwargs)
    try:
        yield arm
    finally:
        disconnect_xarm_sdk(arm)
