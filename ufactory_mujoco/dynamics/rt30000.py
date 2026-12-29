"""Read-only TCP port-30000 (250 Hz) real-time telemetry stream client for xArm controllers."""

from __future__ import annotations

import socket
import struct
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RT30000_PORT = 30000
RT30000_MIN_PACKET_SIZE = 256
RT30000_MAX_PACKET_SIZE = 4096
RT30000_JOINT_SLOTS = 7

_HEADER_STRUCT = struct.Struct(">IQBH")
_JOINT_BLOCK_STRUCT = struct.Struct("<56f")
_JOINT_BLOCK_OFFSET = 32
_ARRAY_KEYS = (
    "target_q",
    "target_qd",
    "target_qdd",
    "actual_q",
    "actual_qd",
    "actual_qdd",
    "actual_current",
    "estimated_tau",
)


@dataclass(frozen=True)
class RT30000Frame:
    """One decoded frame from the xArm port-30000 real-time telemetry stream."""

    timestamp_us: int
    host_mono_s: float
    state: int
    mode: int
    cmd_num: int
    target_q: np.ndarray
    target_qd: np.ndarray
    target_qdd: np.ndarray
    actual_q: np.ndarray
    actual_qd: np.ndarray
    actual_qdd: np.ndarray
    actual_current: np.ndarray
    estimated_tau: np.ndarray


def _unpack_packet(
    raw: bytes | bytearray | memoryview,
    offset: int = 0,
) -> tuple[int, int, int, tuple[float, ...]]:
    """Unpack header fields and raw 56-float joint block from a framed port-30000 packet."""
    _sz, timestamp_us, state_mode, cmd_num = _HEADER_STRUCT.unpack_from(raw, offset)
    block = _JOINT_BLOCK_STRUCT.unpack_from(raw, offset + _JOINT_BLOCK_OFFSET)
    return int(timestamp_us), int(state_mode), int(cmd_num), block


def decode_rt30000_frame(raw: bytes | bytearray | memoryview, *, host_mono_s: float = 0.0) -> RT30000Frame:
    """Decode a single raw port-30000 binary packet into an :class:`RT30000Frame`."""
    if len(raw) < RT30000_MIN_PACKET_SIZE:
        raise ValueError(f"RT30000 frame too short: {len(raw)} < {RT30000_MIN_PACKET_SIZE}")
    timestamp_us, state_mode, cmd_num, block = _unpack_packet(raw, 0)
    vecs = np.asarray(block, dtype=np.float64).reshape(8, RT30000_JOINT_SLOTS)
    return RT30000Frame(
        timestamp_us=timestamp_us,
        host_mono_s=float(host_mono_s),
        state=state_mode & 0x0F,
        mode=state_mode >> 4,
        cmd_num=cmd_num,
        target_q=vecs[0].copy(),
        target_qd=vecs[1].copy(),
        target_qdd=vecs[2].copy(),
        actual_q=vecs[3].copy(),
        actual_qd=vecs[4].copy(),
        actual_qdd=vecs[5].copy(),
        actual_current=vecs[6].copy(),
        estimated_tau=vecs[7].copy(),
    )


@dataclass(frozen=True)
class RT30000Recording:
    """Columnar recording of port-30000 250 Hz telemetry frames."""

    timestamp_us: np.ndarray
    host_mono_s: np.ndarray
    state: np.ndarray
    mode: np.ndarray
    target_q: np.ndarray
    target_qd: np.ndarray
    target_qdd: np.ndarray
    actual_q: np.ndarray
    actual_qd: np.ndarray
    actual_qdd: np.ndarray
    actual_current: np.ndarray
    estimated_tau: np.ndarray
    cmd_num: np.ndarray | None = None

    def __len__(self) -> int:
        return int(len(self.timestamp_us))

    @classmethod
    def empty(cls) -> RT30000Recording:
        """Return an empty recording with standard array dtypes and shapes."""
        empty_joints = np.empty((0, RT30000_JOINT_SLOTS), dtype=np.float64)
        return cls(
            timestamp_us=np.empty(0, dtype=np.uint64),
            host_mono_s=np.empty(0, dtype=np.float64),
            state=np.empty(0, dtype=np.uint8),
            mode=np.empty(0, dtype=np.uint8),
            target_q=empty_joints.copy(),
            target_qd=empty_joints.copy(),
            target_qdd=empty_joints.copy(),
            actual_q=empty_joints.copy(),
            actual_qd=empty_joints.copy(),
            actual_qdd=empty_joints.copy(),
            actual_current=empty_joints.copy(),
            estimated_tau=empty_joints.copy(),
            cmd_num=np.empty(0, dtype=np.uint16),
        )

    @classmethod
    def from_frames(cls, frames: Sequence[RT30000Frame]) -> RT30000Recording:
        """Assemble a columnar recording from decoded :class:`RT30000Frame` instances."""
        if not frames:
            return cls.empty()
        n = len(frames)
        arrays = {
            key: np.vstack([np.asarray(getattr(frame, key), dtype=np.float64) for frame in frames])
            for key in _ARRAY_KEYS
        }
        return cls(
            timestamp_us=np.fromiter((frame.timestamp_us for frame in frames), dtype=np.uint64, count=n),
            host_mono_s=np.fromiter((frame.host_mono_s for frame in frames), dtype=np.float64, count=n),
            state=np.fromiter((frame.state for frame in frames), dtype=np.uint8, count=n),
            mode=np.fromiter((frame.mode for frame in frames), dtype=np.uint8, count=n),
            cmd_num=np.fromiter((frame.cmd_num for frame in frames), dtype=np.uint16, count=n),
            **arrays,
        )

    @classmethod
    def from_npz(cls, path: str | Path) -> RT30000Recording:
        """Load a recording saved by :meth:`save_npz` or ``rt30000_record.py``."""
        with np.load(Path(path)) as data:
            cmd_num = np.asarray(data["cmd_num"], dtype=np.uint16) if "cmd_num" in data.files else None
            return cls(
                timestamp_us=np.asarray(data["timestamp_us"], dtype=np.uint64),
                host_mono_s=np.asarray(data["host_mono_s"], dtype=np.float64),
                state=np.asarray(data["state"], dtype=np.uint8),
                mode=np.asarray(data["mode"], dtype=np.uint8),
                target_q=np.asarray(data["target_q"]),
                target_qd=np.asarray(data["target_qd"]),
                target_qdd=np.asarray(data["target_qdd"]),
                actual_q=np.asarray(data["actual_q"]),
                actual_qd=np.asarray(data["actual_qd"]),
                actual_qdd=np.asarray(data["actual_qdd"]),
                actual_current=np.asarray(data["actual_current"]),
                estimated_tau=np.asarray(data["estimated_tau"]),
                cmd_num=cmd_num,
            )

    def save_npz(self, path: str | Path) -> Path:
        """Write this recording to a compressed ``.npz`` archive and return the resolved path."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp_us": self.timestamp_us,
            "host_mono_s": self.host_mono_s,
            "state": self.state,
            "mode": self.mode,
            "target_q": self.target_q,
            "target_qd": self.target_qd,
            "target_qdd": self.target_qdd,
            "actual_q": self.actual_q,
            "actual_qd": self.actual_qd,
            "actual_qdd": self.actual_qdd,
            "actual_current": self.actual_current,
            "estimated_tau": self.estimated_tau,
        }
        if self.cmd_num is not None:
            payload["cmd_num"] = self.cmd_num
        with out_path.open("wb") as fh:
            np.savez_compressed(fh, **payload)  # type: ignore[arg-type]
        return out_path


class RT30000Client:
    """Strictly read-only background receiver for the xArm TCP port-30000 250 Hz stream."""

    def __init__(
        self,
        ip: str,
        *,
        port: int = RT30000_PORT,
        timeout_s: float = 2.0,
        recv_timeout_s: float = 0.25,
    ) -> None:
        self.ip = str(ip)
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.recv_timeout_s = float(recv_timeout_s)
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._first = threading.Event()
        self._lock = threading.Lock()
        self._raw_records: list[tuple[int, float, int, int, tuple[float, ...]]] = []
        self._error: Exception | None = None

    @property
    def error(self) -> Exception | None:
        """Asynchronous receive/framing error captured by the background thread, if any."""
        with self._lock:
            return self._error

    def start(self) -> None:
        """Connect to port 30000 and wait for the first telemetry packet."""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("RT30000Client is already running")
        sock = socket.create_connection((self.ip, self.port), timeout=self.timeout_s)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(self.recv_timeout_s)
        except Exception:
            sock.close()
            raise

        with self._lock:
            self._sock = sock
            self._raw_records = []
            self._error = None
        self._stop.clear()
        self._first.clear()

        thread = threading.Thread(target=self._loop, name=f"rt30000-{self.ip}", daemon=True)
        self._thread = thread
        thread.start()

        arrived = self._first.wait(timeout=self.timeout_s)
        err = self.error
        if err is not None:
            self.stop()
            raise err
        if not arrived:
            self.stop()
            raise TimeoutError(f"No TCP {self.port} packets from {self.ip} within {self.timeout_s:.1f} s")

    def _loop(self) -> None:
        buf = bytearray()
        sock = self._sock
        if sock is None:
            self._first.set()
            return
        try:
            while not self._stop.is_set():
                try:
                    chunk = sock.recv(8192)
                except socket.timeout:
                    continue
                except OSError:
                    if self._stop.is_set():
                        break
                    raise
                if not chunk:
                    if not self._stop.is_set():
                        raise ConnectionError(f"TCP {self.port} stream closed by {self.ip}")
                    break
                now = time.monotonic()
                buf.extend(chunk)
                off = 0
                blen = len(buf)
                parsed: list[tuple[int, float, int, int, tuple[float, ...]]] = []
                while blen - off >= 4:
                    psz = struct.unpack_from(">I", buf, off)[0]
                    if psz < RT30000_MIN_PACKET_SIZE or psz > RT30000_MAX_PACKET_SIZE:
                        raise RuntimeError(f"RT30000 framing lost sync: packet size {psz}")
                    if blen - off < psz:
                        break
                    ts_us, state_mode, cmd_num, block = _unpack_packet(buf, off)
                    parsed.append((ts_us, now, state_mode, cmd_num, block))
                    off += psz
                if off:
                    del buf[:off]
                if parsed:
                    with self._lock:
                        self._raw_records.extend(parsed)
                    self._first.set()
        except Exception as exc:
            if not self._stop.is_set():
                with self._lock:
                    self._error = exc
        finally:
            self._first.set()

    def recording(self) -> RT30000Recording:
        """Return a columnar snapshot of all packets received so far."""
        with self._lock:
            records = list(self._raw_records)
        if not records:
            return RT30000Recording.empty()
        n = len(records)
        ts = np.fromiter((r[0] for r in records), dtype=np.uint64, count=n)
        host = np.fromiter((r[1] for r in records), dtype=np.float64, count=n)
        sm = np.fromiter((r[2] for r in records), dtype=np.uint8, count=n)
        cmd = np.fromiter((r[3] for r in records), dtype=np.uint16, count=n)
        blocks = np.asarray([r[4] for r in records], dtype=np.float64).reshape(n, 8, RT30000_JOINT_SLOTS)
        return RT30000Recording(
            timestamp_us=ts,
            host_mono_s=host,
            state=sm & 0x0F,
            mode=sm >> 4,
            target_q=blocks[:, 0].copy(),
            target_qd=blocks[:, 1].copy(),
            target_qdd=blocks[:, 2].copy(),
            actual_q=blocks[:, 3].copy(),
            actual_qd=blocks[:, 4].copy(),
            actual_qdd=blocks[:, 5].copy(),
            actual_current=blocks[:, 6].copy(),
            estimated_tau=blocks[:, 7].copy(),
            cmd_num=cmd,
        )

    def stop(self) -> RT30000Recording:
        """Stop receiving, close the TCP socket cleanly, and return the recorded frames."""
        self._stop.set()
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        return self.recording()

    def __enter__(self) -> RT30000Client:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()
