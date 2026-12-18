"""Offline subprocess tests for dev/tcp_load watchdog process management (H2)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "dev" / "tcp_load" / "run_with_watchdog.py"
IDEN_SCRIPT = ROOT / "dev" / "tcp_load" / "iden_tcp_load.py"

pytestmark = pytest.mark.skipif(
    not WRAPPER.is_file(),
    reason="dev/tcp_load/run_with_watchdog.py not present in clean checkout",
)


def _write_fake_watchdog(path: Path) -> None:
    path.write_text(
        """\
import argparse, json, os, signal, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("ip")
ap.add_argument("--robot", default="xarm7")
ap.add_argument("--calibration", type=Path)
ap.add_argument("--log", type=Path, required=True)
ap.add_argument("--floor-mm", type=float, default=20.0)
ap.add_argument("--max-seconds", type=float, default=600.0)
ap.add_argument("--tool", default=None)
ap.add_argument("--record-only", action="store_true")
args, _ = ap.parse_known_args()

mode = os.environ.get("FAKE_WD_MODE", "healthy")
pid_file = os.environ.get("FAKE_WD_PID_FILE")
if pid_file:
    Path(pid_file).write_text(str(os.getpid()), encoding="utf-8")

stop = False

def _on_sig(*_a):
    global stop
    stop = True

signal.signal(signal.SIGTERM, _on_sig)
signal.signal(signal.SIGINT, _on_sig)

if mode == "fail_ready":
    print("refused at start", flush=True)
    sys.exit(4)

print("READY", flush=True)

if mode == "early_exit_ok":
    time.sleep(0.05)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps({"frames": 5, "violation": None, "error": None, "refused": None}), encoding="utf-8")
    sys.exit(0)

if mode == "early_crash_no_log":
    time.sleep(0.05)
    sys.exit(1)

while not stop:
    time.sleep(0.02)

if mode == "healthy":
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps({"frames": 10, "violation": None, "error": None, "refused": None}), encoding="utf-8")
elif mode == "zero_frames_log":
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps({"frames": 0, "violation": None, "error": None, "refused": None}), encoding="utf-8")
elif mode == "no_log":
    pass

sys.exit(0)
""",
        encoding="utf-8",
    )


def _write_fake_cmd(path: Path) -> None:
    path.write_text(
        """\
import os, signal, sys, time
from pathlib import Path

pid_file = os.environ.get("FAKE_CMD_PID_FILE")
if pid_file:
    Path(pid_file).write_text(str(os.getpid()), encoding="utf-8")
ready_file = os.environ.get("FAKE_CMD_READY_FILE")
if ready_file:
    Path(ready_file).write_text("started", encoding="utf-8")

stop = False

def _on_sig(*_a):
    global stop
    stop = True

signal.signal(signal.SIGTERM, _on_sig)
signal.signal(signal.SIGINT, _on_sig)

sleep_s = float(os.environ.get("FAKE_CMD_SLEEP_S", "0.05"))
t_end = time.monotonic() + sleep_s
while not stop and time.monotonic() < t_end:
    time.sleep(0.01)

print("CMD_STDOUT_OK", flush=True)
sys.exit(int(os.environ.get("FAKE_CMD_EXIT", "0")))
""",
        encoding="utf-8",
    )


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _run_wrapper(
    tmp_path: Path,
    fake_wd: Path,
    json_out: Path,
    cmd: list[str],
    *,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [
            sys.executable,
            str(WRAPPER),
            "192.0.2.1",
            "--watchdog-script",
            str(fake_wd),
            "--json",
            str(json_out),
            "--",
            *cmd,
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=20.0,
    )


def test_h2_wrapper_healthy_and_nested_dir_and_reaped(tmp_path: Path) -> None:
    fake_wd = tmp_path / "wd.py"
    fake_cmd = tmp_path / "cmd.py"
    wd_pid_file = tmp_path / "wd.pid"
    _write_fake_watchdog(fake_wd)
    _write_fake_cmd(fake_cmd)

    json_out = tmp_path / "nested" / "sub" / "summary.json"
    res = _run_wrapper(
        tmp_path,
        fake_wd,
        json_out,
        [sys.executable, str(fake_cmd)],
        env_extra={"FAKE_WD_MODE": "healthy", "FAKE_WD_PID_FILE": str(wd_pid_file), "FAKE_CMD_SLEEP_S": "0.1"},
    )
    assert res.returncode == 0, res.stdout + res.stderr
    summary = json.loads(json_out.read_text(encoding="utf-8"))
    assert summary["exit_code"] == 0
    assert summary["monitoring_active_full_run"] is True
    assert summary["protection_mode"] == "active_stop"
    assert summary["process_exit_proves_arm_stopped"] is False
    assert summary["watchdog_alive_after_command"] is True
    assert summary["watchdog_died_during_command"] is False
    assert Path(summary["command_stdout_file"]).read_text(encoding="utf-8").strip() == "CMD_STDOUT_OK"
    assert not _is_pid_alive(int(wd_pid_file.read_text(encoding="utf-8")))


def test_h2_early_watchdog_exit_zero_fails_successful_command(tmp_path: Path) -> None:
    fake_wd = tmp_path / "wd.py"
    fake_cmd = tmp_path / "cmd.py"
    wd_pid_file = tmp_path / "wd.pid"
    _write_fake_watchdog(fake_wd)
    _write_fake_cmd(fake_cmd)

    json_out = tmp_path / "early_ok.json"
    res = _run_wrapper(
        tmp_path,
        fake_wd,
        json_out,
        [sys.executable, str(fake_cmd)],
        env_extra={
            "FAKE_WD_MODE": "early_exit_ok",
            "FAKE_WD_PID_FILE": str(wd_pid_file),
            "FAKE_CMD_SLEEP_S": "0.35",
            "FAKE_CMD_EXIT": "0",
        },
    )
    assert res.returncode == 3
    summary = json.loads(json_out.read_text(encoding="utf-8"))
    assert summary["command_exit"] == 0
    assert summary["watchdog_exit"] == 0
    assert summary["watchdog_alive_after_command"] is False
    assert summary["watchdog_died_during_command"] is True
    assert summary["monitoring_active_full_run"] is False
    assert not _is_pid_alive(int(wd_pid_file.read_text(encoding="utf-8")))


def test_h2_early_crash_missing_and_invalid_logs_fail_closed(tmp_path: Path) -> None:
    fake_wd = tmp_path / "wd.py"
    fake_cmd = tmp_path / "cmd.py"
    _write_fake_watchdog(fake_wd)
    _write_fake_cmd(fake_cmd)

    for mode in ("early_crash_no_log", "no_log", "zero_frames_log"):
        json_out = tmp_path / f"{mode}.json"
        res = _run_wrapper(
            tmp_path,
            fake_wd,
            json_out,
            [sys.executable, str(fake_cmd)],
            env_extra={"FAKE_WD_MODE": mode, "FAKE_CMD_SLEEP_S": "0.25"},
        )
        assert res.returncode == 3, f"mode={mode}: {res.stdout}"
        summary = json.loads(json_out.read_text(encoding="utf-8"))
        assert summary["monitoring_active_full_run"] is False
        assert summary["failure_reasons"]


def test_h2_command_launch_failure_still_reaps_watchdog_and_writes_summary(tmp_path: Path) -> None:
    fake_wd = tmp_path / "wd.py"
    wd_pid_file = tmp_path / "wd.pid"
    _write_fake_watchdog(fake_wd)

    json_out = tmp_path / "launch_fail" / "summary.json"
    res = _run_wrapper(
        tmp_path,
        fake_wd,
        json_out,
        ["/nonexistent_binary_for_watchdog_test_xyz"],
        env_extra={"FAKE_WD_MODE": "healthy", "FAKE_WD_PID_FILE": str(wd_pid_file)},
    )
    assert res.returncode == 1
    summary = json.loads(json_out.read_text(encoding="utf-8"))
    assert summary["command_launch_error"] is not None
    assert summary["watchdog_exit"] == 0
    assert not _is_pid_alive(int(wd_pid_file.read_text(encoding="utf-8")))


def test_h2_sigterm_reaps_both_child_and_watchdog_and_iden_import(tmp_path: Path) -> None:
    fake_wd = tmp_path / "wd.py"
    fake_cmd = tmp_path / "cmd.py"
    wd_pid_file = tmp_path / "wd.pid"
    cmd_pid_file = tmp_path / "cmd.pid"
    cmd_ready_file = tmp_path / "cmd.ready"
    _write_fake_watchdog(fake_wd)
    _write_fake_cmd(fake_cmd)

    json_out = tmp_path / "sigterm.json"
    env = os.environ.copy()
    env.update(
        {
            "FAKE_WD_MODE": "healthy",
            "FAKE_WD_PID_FILE": str(wd_pid_file),
            "FAKE_CMD_PID_FILE": str(cmd_pid_file),
            "FAKE_CMD_READY_FILE": str(cmd_ready_file),
            "FAKE_CMD_SLEEP_S": "10.0",
        }
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            str(WRAPPER),
            "192.0.2.1",
            "--watchdog-script",
            str(fake_wd),
            "--json",
            str(json_out),
            "--",
            sys.executable,
            str(fake_cmd),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    deadline = time.monotonic() + 10.0
    while not cmd_ready_file.is_file() and time.monotonic() < deadline:
        assert proc.poll() is None
        time.sleep(0.02)
    assert cmd_ready_file.is_file()
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=10.0)
    assert proc.returncode != 0
    summary = json.loads(json_out.read_text(encoding="utf-8"))
    assert summary["command_interrupted"] is True
    assert not _is_pid_alive(int(wd_pid_file.read_text(encoding="utf-8")))
    assert not _is_pid_alive(int(cmd_pid_file.read_text(encoding="utf-8")))

    # Verify iden_tcp_load.py cleanly shares WatchdogProcess
    spec = importlib.util.spec_from_file_location("_test_iden_tcp_load", IDEN_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "WatchdogProcess")
