"""Tests for port-30000 telemetry client and motion-segment motor-current analysis."""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from unittest.mock import create_autospec

import numpy as np
import pytest
from _helpers import fake_hardware_session, synthetic_dynamics_calibration_path

from ufactory_mujoco import joint_dynamics as jd
from ufactory_mujoco.dynamics import ArmDynamics, cli as dyn_cli
from ufactory_mujoco.dynamics.backends import build_mujoco_scene
from ufactory_mujoco.dynamics.motion import (
    analyze_motion_current,
    filter_joint_acceleration,
)
from ufactory_mujoco.dynamics.rt30000 import (
    RT30000_JOINT_SLOTS,
    RT30000_MIN_PACKET_SIZE,
    RT30000Client,
    RT30000Frame,
    RT30000Recording,
    decode_rt30000_frame,
)

_HDR = struct.Struct(">IQBH")
_JB = struct.Struct("<56f")


def _pack_rt30000_packet(
    *,
    timestamp_us: int,
    state: int = 1,
    mode: int = 0,
    cmd_num: int = 7,
    block: np.ndarray | None = None,
    packet_size: int = RT30000_MIN_PACKET_SIZE,
) -> bytes:
    buf = bytearray(packet_size)
    state_mode = ((mode & 0x0F) << 4) | (state & 0x0F)
    _HDR.pack_into(buf, 0, packet_size, timestamp_us, state_mode, cmd_num)
    arr = np.zeros((8, RT30000_JOINT_SLOTS), dtype=np.float32) if block is None else np.asarray(block, dtype=np.float32)
    _JB.pack_into(buf, 32, *arr.reshape(56).tolist())
    return bytes(buf)


def _synthetic_motion_recording(
    robot: str,
    *,
    duration_s: float = 4.0,
    fs_hz: float = 250.0,
    lead_ms: float = 20.0,
    coulomb_scale: float = 1.0,
    bias_nm: np.ndarray | None = None,
    single_direction: bool = False,
    joint_dynamics: jd.JointDynamicsSelection | None = None,
    zero_timestamps: bool = False,
) -> RT30000Recording:
    selection = joint_dynamics or jd.DEFAULT_JOINT_DYNAMICS
    dyn = ArmDynamics(robot, joint_dynamics=selection)
    dof = dyn.n_arm
    kt = jd.kt_output(robot)[:dof]
    phys = selection.physical_values(robot)
    damp = np.asarray(phys.damping[:dof], dtype=np.float64)
    fric = np.asarray(phys.frictionloss[:dof], dtype=np.float64)

    n = int(round(duration_s * fs_hz))
    t = np.arange(n, dtype=np.float64) / fs_hz
    phase = np.arange(dof, dtype=np.float64) * 0.45

    def eval_traj(t_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_col = t_eval[:, None]
        if single_direction:
            # Smooth monotonic ramp with stationary endpoints padded before/after
            u = np.clip((t_col - 0.5) / (duration_s - 1.0), 0.0, 1.0)
            s = 0.5 - 0.5 * np.cos(np.pi * u)
            active = (t_col > 0.5) & (t_col < duration_s - 0.5)
            sd = np.where(active, 0.5 * np.pi / (duration_s - 1.0) * np.sin(np.pi * u), 0.0)
            sdd = np.where(
                active,
                0.5 * (np.pi / (duration_s - 1.0)) ** 2 * np.cos(np.pi * u),
                0.0,
            )
            amp = 0.65
            q_val = -0.35 + amp * s + 0.0 * phase[None, :]
            qd_val = amp * sd * np.ones((1, dof))
            qdd_val = amp * sdd * np.ones((1, dof))
        else:
            w1 = 2.0 * np.pi * 0.5
            w2 = 2.0 * np.pi * 2.0
            a1, a2 = 0.30, 0.08
            q0 = np.zeros(dof, dtype=np.float64)
            if dof >= 2:
                q0[1] = -0.4
            if dof >= 3:
                q0[2] = -0.5
            q_val = (
                q0[None, :]
                + a1 * np.sin(w1 * t_col + phase[None, :])
                + a2 * np.sin(w2 * t_col + 2.0 * phase[None, :])
            )
            qd_val = (
                a1 * w1 * np.cos(w1 * t_col + phase[None, :])
                + a2 * w2 * np.cos(w2 * t_col + 2.0 * phase[None, :])
            )
            qdd_val = (
                -a1 * (w1**2) * np.sin(w1 * t_col + phase[None, :])
                - a2 * (w2**2) * np.sin(w2 * t_col + 2.0 * phase[None, :])
            )
        return q_val, qd_val, qdd_val

    q, qd, qdd = eval_traj(t)
    # Current leads q/qd by lead_ms -> current(t) equals true torque at t + lead_ms.
    q_c, qd_c, qdd_c = eval_traj(t + lead_ms * 1e-3)

    cur = np.zeros((n, RT30000_JOINT_SLOTS), dtype=np.float64)
    est = np.zeros((n, RT30000_JOINT_SLOTS), dtype=np.float64)
    bias = np.zeros(dof, dtype=np.float64) if bias_nm is None else np.asarray(bias_nm, dtype=np.float64)
    for i in range(n):
        rigid_c, _ = dyn.expected_torque(q_c[i], qd_c[i], qdd_c[i])
        moving = np.abs(qd_c[i]) > 1e-4
        tau_c = rigid_c + damp * qd_c[i] + np.where(moving, coulomb_scale * fric * np.sign(qd_c[i]), 0.0) + bias
        cur[i, :dof] = tau_c / kt
        est[i, :dof], _ = dyn.expected_torque(q[i], qd[i], qdd[i])

    def pad(arr: np.ndarray) -> np.ndarray:
        out = np.zeros((n, RT30000_JOINT_SLOTS), dtype=np.float64)
        out[:, :dof] = arr
        return out

    q_pad, qd_pad, qdd_pad = pad(q), pad(qd), pad(qdd)
    ts_us = np.zeros(n, dtype=np.uint64) if zero_timestamps else (1_000_000 + np.round(t * 1e6).astype(np.uint64))
    return RT30000Recording(
        timestamp_us=ts_us,
        host_mono_s=100.0 + t,
        state=np.ones(n, dtype=np.uint8),
        mode=np.zeros(n, dtype=np.uint8),
        target_q=q_pad,
        target_qd=qd_pad,
        target_qdd=qdd_pad,
        actual_q=q_pad,
        actual_qd=qd_pad,
        actual_qdd=qdd_pad,
        actual_current=cur,
        estimated_tau=est,
        cmd_num=np.arange(n, dtype=np.uint16),
    )


# ---------------------------------------------------------------------------
# Binary decoding, TCP client, and recording serialization
# ---------------------------------------------------------------------------


def test_decode_rt30000_frame_layout_and_short_packet():
    block = np.arange(56, dtype=np.float32).reshape(8, 7) * 0.1
    raw = _pack_rt30000_packet(
        timestamp_us=123_456_789,
        state=3,
        mode=2,
        cmd_num=42,
        block=block,
        packet_size=280,
    )
    frame = decode_rt30000_frame(raw, host_mono_s=9.5)
    assert frame.timestamp_us == 123_456_789
    assert frame.host_mono_s == pytest.approx(9.5)
    assert frame.state == 3 and frame.mode == 2 and frame.cmd_num == 42
    np.testing.assert_allclose(frame.target_q, block[0], atol=1e-6)
    np.testing.assert_allclose(frame.actual_q, block[3], atol=1e-6)
    np.testing.assert_allclose(frame.actual_current, block[6], atol=1e-6)
    np.testing.assert_allclose(frame.estimated_tau, block[7], atol=1e-6)

    with pytest.raises(ValueError, match="too short"):
        decode_rt30000_frame(b"\x00" * 100)


def test_rt30000_client_loopback_fragmented_readonly_and_errors():
    packets = []
    for k in range(5):
        blk = np.zeros((8, 7), dtype=np.float32)
        blk[3, 0] = 0.1 * k
        blk[6, 0] = 0.5 * k
        packets.append(_pack_rt30000_packet(timestamp_us=1000 + k * 4000, state=1, mode=0, cmd_num=k, block=blk))

    received_from_client = bytearray()
    server_done = threading.Event()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def _serve() -> None:
        conn, _ = srv.accept()
        try:
            conn.settimeout(0.05)
            # Packet 0 fragmented across 3 chunks, packets 1..2 batched, then 3..4
            conn.sendall(packets[0][:50])
            time.sleep(0.01)
            conn.sendall(packets[0][50:190])
            time.sleep(0.01)
            conn.sendall(packets[0][190:] + packets[1] + packets[2])
            time.sleep(0.01)
            conn.sendall(packets[3] + packets[4])
            deadline = time.monotonic() + 0.5
            while not server_done.is_set() and time.monotonic() < deadline:
                try:
                    data = conn.recv(1024)
                except socket.timeout:
                    continue
                if not data:
                    break
                received_from_client.extend(data)
        finally:
            conn.close()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    try:
        with RT30000Client("127.0.0.1", port=port, timeout_s=2.0) as client:
            deadline = time.monotonic() + 2.0
            while len(client.recording()) < 5 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert client.error is None
            rec = client.recording()
        server_done.set()
        t.join(timeout=1.0)
    finally:
        srv.close()

    assert len(rec) == 5
    assert bytes(received_from_client) == b""  # strictly read-only
    np.testing.assert_array_equal(rec.timestamp_us, [1000 + k * 4000 for k in range(5)])
    np.testing.assert_allclose(rec.actual_q[:, 0], [0.1 * k for k in range(5)], atol=1e-6)
    np.testing.assert_allclose(rec.actual_current[:, 0], [0.5 * k for k in range(5)], atol=1e-6)
    assert rec.cmd_num is not None and rec.cmd_num.tolist() == [0, 1, 2, 3, 4]


def test_rt30000_client_framing_error_and_connection_refused():
    # Unused port -> connection refused
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    unused_port = probe.getsockname()[1]
    probe.close()
    with pytest.raises(OSError):
        RT30000Client("127.0.0.1", port=unused_port, timeout_s=0.5).start()

    # Bad packet size in first packet -> framing error raised from start()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def _serve_bad() -> None:
        conn, _ = srv.accept()
        try:
            conn.sendall(struct.pack(">I", 12) + b"\x00" * 16)
        finally:
            conn.close()

    t = threading.Thread(target=_serve_bad, daemon=True)
    t.start()
    try:
        with pytest.raises(RuntimeError, match="framing lost sync"):
            RT30000Client("127.0.0.1", port=port, timeout_s=1.0).start()
        t.join(timeout=1.0)
    finally:
        srv.close()


def test_rt30000_recording_npz_roundtrip_and_missing_cmd_num(tmp_path):
    frames = [
        RT30000Frame(
            timestamp_us=100 + i * 4000,
            host_mono_s=1.0 + i * 0.004,
            state=1,
            mode=0,
            cmd_num=i,
            target_q=np.full(7, float(i)),
            target_qd=np.zeros(7),
            target_qdd=np.zeros(7),
            actual_q=np.full(7, float(i) + 0.1),
            actual_qd=np.full(7, 0.2),
            actual_qdd=np.zeros(7),
            actual_current=np.full(7, 0.3),
            estimated_tau=np.full(7, 0.4),
        )
        for i in range(3)
    ]
    rec = RT30000Recording.from_frames(frames)
    out = rec.save_npz(tmp_path / "sub" / "stream.npz")
    loaded = RT30000Recording.from_npz(out)
    assert len(loaded) == 3
    np.testing.assert_array_equal(loaded.timestamp_us, rec.timestamp_us)
    np.testing.assert_allclose(loaded.actual_q, rec.actual_q)
    np.testing.assert_array_equal(loaded.cmd_num, rec.cmd_num)

    # Legacy archive without cmd_num
    legacy = tmp_path / "legacy.npz"
    np.savez_compressed(
        legacy,
        timestamp_us=rec.timestamp_us,
        host_mono_s=rec.host_mono_s,
        state=rec.state,
        mode=rec.mode,
        target_q=rec.target_q,
        target_qd=rec.target_qd,
        target_qdd=rec.target_qdd,
        actual_q=rec.actual_q,
        actual_qd=rec.actual_qd,
        actual_qdd=rec.actual_qdd,
        actual_current=rec.actual_current,
        estimated_tau=rec.estimated_tau,
    )
    loaded_legacy = RT30000Recording.from_npz(legacy)
    assert loaded_legacy.cmd_num is None and len(loaded_legacy) == 3


# ---------------------------------------------------------------------------
# Filtering and motion-segment analysis
# ---------------------------------------------------------------------------


def test_filter_joint_acceleration_behavior_and_guards():
    fs = 250.0
    t = np.arange(500, dtype=np.float64) / fs
    clean = np.column_stack([2.0 * np.sin(2.0 * np.pi * 1.0 * t), np.cos(2.0 * np.pi * 1.5 * t)])
    noisy = clean + np.column_stack([1.2 * np.sin(2.0 * np.pi * 70.0 * t), 1.2 * np.cos(2.0 * np.pi * 80.0 * t)])
    filtered, did_filter = filter_joint_acceleration(noisy, fs, cutoff_hz=20.0)
    assert did_filter
    assert float(np.sqrt(np.mean((filtered[25:-25] - clean[25:-25]) ** 2))) < 0.08

    # Guards: short array, low sample rate, disabled cutoff, non-finite input, invalid order
    short, ok_short = filter_joint_acceleration(noisy[:10], fs)
    assert not ok_short and short.shape == (10, 2)
    low_fs, ok_fs = filter_joint_acceleration(noisy, 30.0, cutoff_hz=20.0)
    assert not ok_fs and np.array_equal(low_fs, noisy)
    off, ok_off = filter_joint_acceleration(noisy, fs, cutoff_hz=None)
    assert not ok_off and np.array_equal(off, noisy)
    with_nan = noisy.copy()
    with_nan[10, 0] = np.nan
    nan_out, ok_nan = filter_joint_acceleration(with_nan, fs)
    assert not ok_nan and nan_out.shape == noisy.shape
    for bad_order in (0, -2, True):
        bad_out, ok_bad = filter_joint_acceleration(noisy, fs, order=bad_order)
        assert not ok_bad and np.array_equal(bad_out, noisy)

    # Odd/even orders preserve passband with zero phase lag; boundary min_len succeeds without slice errors
    for order in (1, 2, 4, 6, 8):
        out, ok = filter_joint_acceleration(noisy, fs, cutoff_hz=20.0, order=order)
        assert ok and out.shape == noisy.shape and out.flags["C_CONTIGUOUS"]
        rms_err = float(np.sqrt(np.mean((out[40:-40] - clean[40:-40]) ** 2)))
        assert rms_err < (0.35 if order == 1 else 0.08)
        # Zero-phase check: cross-correlation peak between filtered and clean lies at lag 0
        c_slice = clean[60:-60, 0]
        f_slice = out[60:-60, 0]
        lags = range(-10, 11)
        corrs = [float(np.dot(c_slice[10:-10], f_slice[10 + lag : len(f_slice) - 10 + lag])) for lag in lags]
        assert list(lags)[int(np.argmax(corrs))] == 0
        min_len = max(32, 3 * (order + 1) + 1)
        edge_out, ok_edge = filter_joint_acceleration(noisy[:min_len], fs, cutoff_hz=20.0, order=order)
        assert ok_edge and edge_out.shape == (min_len, 2) and np.all(np.isfinite(edge_out))

    # High sample rate + low cutoff + high order remains numerically stable (SOS advantage over direct ba)
    fs_hi = 2000.0
    t_hi = np.arange(2000, dtype=np.float64) / fs_hi
    clean_hi = np.column_stack([np.sin(2.0 * np.pi * 1.0 * t_hi), np.cos(2.0 * np.pi * 1.0 * t_hi)])
    noisy_hi = clean_hi + 0.8 * np.sin(2.0 * np.pi * 80.0 * t_hi)[:, None]
    out_hi, ok_hi = filter_joint_acceleration(noisy_hi, fs_hi, cutoff_hz=5.0, order=8)
    assert ok_hi and np.all(np.isfinite(out_hi))
    assert float(np.sqrt(np.mean((out_hi[400:-400] - clean_hi[400:-400]) ** 2))) < 0.05


def test_analyze_motion_current_recovers_lag_coulomb_and_bias():
    clean = _synthetic_motion_recording("xarm6", lead_ms=20.0, coulomb_scale=1.0, bias_nm=None)
    clean_res = analyze_motion_current(clean, "xarm6")
    assert clean_res.status == "ok" and clean_res.best_lag_ms == pytest.approx(-20.0, abs=1e-6)
    assert all(jm.rms_full_nm is not None and jm.rms_full_nm < 0.03 for jm in clean_res.joints)

    bias = np.array([0.0, 0.0, -0.40, 0.15, 0.0, 0.0])
    rec = _synthetic_motion_recording("xarm6", lead_ms=20.0, coulomb_scale=1.12, bias_nm=bias)
    analysis = analyze_motion_current(rec, "xarm6")

    assert analysis.status == "ok" and analysis.informational is True
    assert analysis.lag_alignment_mode == "timestamp"
    assert analysis.qdd_filtered is True
    assert abs(analysis.best_lag_ms - (-20.0)) <= 2.0
    assert analysis.frames_moving > 500
    for j, jm in enumerate(analysis.joints):
        assert jm.rms_full_nm is not None and jm.rms_rigid_nm is not None and jm.rms_rigid_damping_nm is not None
        assert jm.rms_full_nm < jm.rms_rigid_damping_nm < jm.rms_rigid_nm
        assert jm.coulomb_to_frictionloss_ratio == pytest.approx(1.12, abs=0.08)
        assert jm.model_bias_nm == pytest.approx(bias[j], abs=0.08)

    # J3 unshifted error must be noticeably worse than aligned error
    assert analysis.joints[2].rms_full_nm < 0.65
    assert analysis.joints[2].rms_full_lag0_nm > analysis.joints[2].rms_full_nm


@pytest.mark.slow
@pytest.mark.parametrize("robot", ["xarm5", "xarm6", "xarm7", "lite6", "uf850"])
def test_analyze_motion_current_all_arms(robot):
    rec = _synthetic_motion_recording(robot, duration_s=3.0, lead_ms=16.0, coulomb_scale=1.0)
    analysis = analyze_motion_current(rec, robot)
    assert analysis.status == "ok"
    assert len(analysis.joints) == ArmDynamics(robot).n_arm
    assert abs(analysis.best_lag_ms - (-16.0)) <= 2.0
    assert all(jm.rms_full_nm is not None and jm.rms_full_nm < 0.1 for jm in analysis.joints)


def test_analyze_motion_current_honors_per_unit_dynamics_calibration():
    unit_file = synthetic_dynamics_calibration_path("xarm7")
    calib = jd.load_dynamics_calibration(unit_file, robot="xarm7")
    selection = jd.JointDynamicsSelection(calibration=calib)
    rec = _synthetic_motion_recording("xarm7", duration_s=3.0, lead_ms=12.0, joint_dynamics=selection)
    ctx = build_mujoco_scene("xarm7", joint_dynamics=selection)
    analysis = analyze_motion_current(
        rec,
        "xarm7",
        dynamics=ArmDynamics(ctx.model, joint_dynamics=None),
        joint_dynamics=ctx.joint_dynamics,
    )
    assert analysis.status == "ok"
    assert analysis.joints[0].damping_model_nm_s_rad == pytest.approx(calib.joints["joint1"].damping)
    assert analysis.joints[0].frictionloss_model_nm == pytest.approx(calib.joints["joint1"].frictionloss)
    assert all(jm.rms_full_nm is not None and jm.rms_full_nm < 0.08 for jm in analysis.joints)


def test_analyze_motion_current_edge_cases():
    # Single-direction motion -> Coulomb amplitude/ratio/bias are None, RMS still finite
    uni = _synthetic_motion_recording("xarm6", duration_s=4.0, lead_ms=8.0, single_direction=True)
    uni_res = analyze_motion_current(uni, "xarm6")
    assert uni_res.status == "ok"
    assert all(jm.pos_frames > 0 and jm.neg_frames == 0 for jm in uni_res.joints)
    assert all(jm.coulomb_pos_mean_nm is not None and jm.coulomb_neg_mean_nm is None for jm in uni_res.joints)
    assert all(jm.coulomb_amp_nm is None and jm.coulomb_to_frictionloss_ratio is None for jm in uni_res.joints)
    assert all(jm.model_bias_nm is None and jm.rms_full_nm is not None for jm in uni_res.joints)

    # Zero/non-monotonic timestamps -> frame-index fallback
    zero_ts = _synthetic_motion_recording("xarm6", duration_s=3.0, lead_ms=20.0, zero_timestamps=True)
    frame_res = analyze_motion_current(zero_ts, "xarm6")
    assert frame_res.status == "ok"
    assert frame_res.lag_alignment_mode == "frame"
    assert frame_res.best_lag_frames == pytest.approx(-5.0, abs=1.0)
    assert any("frame-index" in n for n in frame_res.notes)

    # Motionless recording -> insufficient_data
    still = RT30000Recording.empty()
    assert analyze_motion_current(still, "xarm6").status == "insufficient_data"
    quiet = _synthetic_motion_recording("xarm6", duration_s=1.0, lead_ms=0.0)
    quiet_zero = RT30000Recording(
        timestamp_us=quiet.timestamp_us,
        host_mono_s=quiet.host_mono_s,
        state=quiet.state,
        mode=quiet.mode,
        target_q=quiet.target_q,
        target_qd=np.zeros_like(quiet.target_qd),
        target_qdd=np.zeros_like(quiet.target_qdd),
        actual_q=quiet.actual_q,
        actual_qd=np.zeros_like(quiet.actual_qd),
        actual_qdd=np.zeros_like(quiet.actual_qdd),
        actual_current=quiet.actual_current,
        estimated_tau=quiet.estimated_tau,
    )
    assert analyze_motion_current(quiet_zero, "xarm6").status == "insufficient_data"


# ---------------------------------------------------------------------------
# CLI integration
# ---------------------------------------------------------------------------


def test_cli_hardware_check_current_runs_motion_check_and_is_informational(monkeypatch, tmp_path, capsys):
    gravity = ArmDynamics("xarm6")
    kt = jd.kt_output("xarm6")
    session = fake_hardware_session(lambda q: gravity.gravity(q) / kt)

    # Inject a huge +25 Nm motion bias: the motion report sees it, yet Overall stays PASS (informational only).
    rec = _synthetic_motion_recording("xarm6", duration_s=3.0, lead_ms=16.0, bias_nm=np.full(6, 25.0))
    stream = create_autospec(RT30000Client, instance=True)
    stream.error = None
    stream.stop.return_value = rec

    from _helpers import synthetic_calibration_path

    calib_path = synthetic_calibration_path("xarm6", serial_number="XI130505L56A01", perturb=False)
    monkeypatch.setattr(dyn_cli, "RT30000Client", lambda ip: stream)
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, **k: session)

    csv_out = tmp_path / "out.csv"
    jsonl_out = tmp_path / "out.jsonl"
    npz_out = tmp_path / "stream.npz"
    rc = dyn_cli.cli_hardware_check([
        "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--calibration", str(calib_path), "--poses", "0,1",
        "--torque-source", "current", "--save-rt30000", str(npz_out),
        "--report", str(csv_out), "--jsonl-report", str(jsonl_out),
    ])
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "Motor-current motion check" in out_text
    assert "informational only" in out_text
    assert "Overall: PASS" in out_text
    stream.start.assert_called_once()
    stream.stop.assert_called_once()
    assert npz_out.is_file() and len(RT30000Recording.from_npz(npz_out)) == len(rec)

    rows = [json.loads(line) for line in jsonl_out.read_text(encoding="utf-8").splitlines()]
    motion_rows = [r["data"] for r in rows if r["type"] == "motion_current_check"]
    assert len(motion_rows) == 1
    assert motion_rows[0]["status"] == "ok" and motion_rows[0]["informational"] is True
    assert motion_rows[0]["joints"][0]["model_bias_nm"] == pytest.approx(25.0, abs=0.2)

    # report-compare still works on JSONL files containing motion_current_check
    assert dyn_cli.cli_report_compare([str(jsonl_out), str(jsonl_out)]) == 0


def test_cli_hardware_check_current_warns_when_stream_unavailable_and_estimated_skips(monkeypatch, tmp_path, capsys):
    gravity = ArmDynamics("xarm6")
    kt = jd.kt_output("xarm6")
    session = fake_hardware_session(lambda q: gravity.gravity(q) / kt, tau_for_pose=gravity.gravity)

    from _helpers import synthetic_calibration_path

    calib_path = synthetic_calibration_path("xarm6", serial_number="XI130505L56A01", perturb=False)
    monkeypatch.setattr("ufactory_mujoco.dynamics.connection.XArmConnection", lambda *a, **k: session)

    def _refuse(_ip):
        raise ConnectionRefusedError("port 30000 closed")

    monkeypatch.setattr(dyn_cli, "RT30000Client", _refuse)
    jsonl_cur = tmp_path / "cur.jsonl"
    rc = dyn_cli.cli_hardware_check([
        "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--calibration", str(calib_path), "--poses", "0",
        "--torque-source", "current", "--report", str(tmp_path / "cur.csv"), "--jsonl-report", str(jsonl_cur),
    ])
    assert rc == 0
    out_cur = capsys.readouterr().out
    assert "Port 30000 stream unavailable" in out_cur
    assert "skipped (unavailable)" in out_cur
    cur_rows = [json.loads(line) for line in jsonl_cur.read_text(encoding="utf-8").splitlines()]
    mc = [r["data"] for r in cur_rows if r["type"] == "motion_current_check"]
    assert len(mc) == 1 and mc[0]["status"] == "unavailable"

    # estimated mode never touches RT30000Client and writes no motion_current_check
    monkeypatch.setattr(
        dyn_cli,
        "RT30000Client",
        lambda _ip: pytest.fail("RT30000Client should not run in estimated mode"),
    )
    jsonl_est = tmp_path / "est.jsonl"
    rc_est = dyn_cli.cli_hardware_check([
        "--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--calibration", str(calib_path), "--poses", "0",
        "--torque-source", "estimated", "--report", str(tmp_path / "est.csv"), "--jsonl-report", str(jsonl_est),
    ])
    assert rc_est == 0
    est_rows = [json.loads(line) for line in jsonl_est.read_text(encoding="utf-8").splitlines()]
    assert not any(r["type"] == "motion_current_check" for r in est_rows)


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--torque-source", "estimated"],
        ["--torque-source", "current", "--dry-run"],
        ["--torque-source", "current", "--ip", "192.0.2.1", "--hold-current-only"],
    ],
)
def test_save_rt30000_arg_validation(tmp_path, extra_args):
    base = ["--robot", "xarm6", "--save-rt30000", str(tmp_path / "x.npz")]
    if "--dry-run" not in extra_args and "--hold-current-only" not in extra_args:
        base.extend(["--ip", "192.0.2.1", "--confirm-real"])
    with pytest.raises(SystemExit) as exc:
        dyn_cli.cli_hardware_check([*base, *extra_args])
    assert exc.value.code == 2


def test_analyze_motion_current_applies_custom_physical_values_armature():
    """P2-11: custom physical_values.armature changes rigid-body prediction when dynamics is None or external."""
    rec = _synthetic_motion_recording("xarm6", lead_ms=0.0)
    base_phys = jd.DEFAULT_JOINT_DYNAMICS.physical_values("xarm6")
    heavy_phys = jd.JointDynamicsValues(
        armature=tuple(a + 0.5 for a in base_phys.armature),
        damping=base_phys.damping,
        frictionloss=base_phys.frictionloss,
    )
    res_base = analyze_motion_current(rec, "xarm6", physical_values=base_phys)
    res_heavy = analyze_motion_current(rec, "xarm6", physical_values=heavy_phys)
    assert res_heavy.joints[1].rms_full_nm is not None and res_base.joints[1].rms_full_nm is not None
    assert res_heavy.joints[1].rms_full_nm > res_base.joints[1].rms_full_nm + 0.1

    ext_dyn = ArmDynamics("xarm6")
    orig_armature = ext_dyn.model.dof_armature.copy()
    res_ext_heavy = analyze_motion_current(rec, "xarm6", dynamics=ext_dyn, physical_values=heavy_phys)
    np.testing.assert_allclose(ext_dyn.model.dof_armature, orig_armature)
    assert res_ext_heavy.joints[1].rms_full_nm == pytest.approx(res_heavy.joints[1].rms_full_nm, abs=1e-6)
