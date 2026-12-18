"""Unified lazy xArm-Python-SDK connection and safe cleanup helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import time
from typing import Any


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
    import_error_msg: str = "xarm-python-sdk ('xarm') is required to connect to an xArm controller",
    connect_error_msg: str | None = None,
    arm_factory: Callable[..., Any] | None = None,
) -> Any:
    """Connect to an xArm controller via ``XArmAPI`` (or ``arm_factory``) with safe failure cleanup."""
    if arm_factory is None:
        try:
            from xarm.wrapper import XArmAPI
        except ImportError as exc:
            raise import_error_cls(import_error_msg) from exc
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
