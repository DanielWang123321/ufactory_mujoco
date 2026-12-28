"""Pure-NumPy unit tests for firmware-aligned C31 current-and-dynamics collision detection."""

from __future__ import annotations

import numpy as np
import pytest

from ufactory_mujoco import (
    ERROR_COLLISION,
    BatchedCurrentCollisionDetector,
    CurrentCollisionDetector,
    kt_output,
)
from ufactory_mujoco.collision_detection import (
    C31_CREDIT_GOAL,
    C31_MIN_JOINT_SPEED_RAD_S,
    C31_REFERENCE_FREQ_HZ,
    C31_ROBOT_COEFFICIENTS,
    C31_SENSITIVITY_TABLE,
    C31_THEORY_TORQUE_RATIO,
    DEFAULT_COLLISION_SENSITIVITY,
    MAX_COLLISION_SENSITIVITY,
    MIN_COLLISION_SENSITIVITY,
    CollisionJointCoefficients,
    resolve_joint_coefficients,
)


def test_c31_constants_and_sensitivity_table_match_spec() -> None:
    assert ERROR_COLLISION == 31
    assert C31_CREDIT_GOAL == pytest.approx(30.0)
    assert C31_REFERENCE_FREQ_HZ == pytest.approx(250.0)
    assert C31_MIN_JOINT_SPEED_RAD_S == pytest.approx(0.01)
    assert C31_THEORY_TORQUE_RATIO == pytest.approx(2.5)
    assert (MIN_COLLISION_SENSITIVITY, MAX_COLLISION_SENSITIVITY, DEFAULT_COLLISION_SENSITIVITY) == (0, 5, 3)

    expected = {
        1: (30.0, 20.0, 0.20, 0.40, 1.50),
        2: (20.0, 15.0, 0.20, 0.40, 1.50),
        3: (15.0, 10.0, 0.15, 0.30, 1.50),
        4: (10.0, 6.0, 0.15, 0.30, 1.00),
        5: (6.0, 4.0, 0.15, 0.30, 1.00),
    }
    assert set(C31_SENSITIVITY_TABLE.keys()) == set(expected.keys())
    for level, (lv1, lv2, d1, d2, d3) in expected.items():
        p = C31_SENSITIVITY_TABLE[level]
        assert (p.tau_lv1_nm, p.tau_lv2_nm, p.duration_lv1_s, p.duration_lv2_s, p.duration_lv3_s) == (
            lv1,
            lv2,
            d1,
            d2,
            d3,
        )


@pytest.mark.parametrize(
    ("robot_key", "dof", "large_t", "small_t"),
    [
        ("xarm5", 5, 1.0, 0.5),
        ("xarm6", 6, 1.0, 0.5),
        ("xarm6_1305", 6, 1.0, 0.5),
        ("xarm7", 7, 1.0, 0.5),
        ("uf850", 6, 1.1, 0.55),
        ("lite6", 6, 1.0, 0.15),
        ("LITE6", 6, 1.0, 0.15),
    ],
)
def test_joint_coefficients_large_small_scaling(robot_key: str, dof: int, large_t: float, small_t: float) -> None:
    coeffs = resolve_joint_coefficients(robot_key, dof)
    assert coeffs.torque_scale.shape == (dof,)
    assert coeffs.time_scale.shape == (dof,)
    assert coeffs.is_small_joint.shape == (dof,)
    np.testing.assert_allclose(coeffs.torque_scale[: dof - 2], large_t)
    np.testing.assert_allclose(coeffs.torque_scale[dof - 2 :], small_t)
    np.testing.assert_allclose(coeffs.time_scale, 1.0)
    assert not np.any(coeffs.is_small_joint[: dof - 2])
    assert np.all(coeffs.is_small_joint[dof - 2 :])


def test_sensitivity_zero_never_triggers_and_clears_credits() -> None:
    det = CurrentCollisionDetector("xarm6", 6, sensitivity=3)
    qd = np.full(6, 0.5)
    tau_theory = np.zeros(6)
    tau_meas = np.full(6, 50.0)
    res1 = det.update(tau_theory, qd_rad_s=qd, dt_s=0.05, tau_measured_nm=tau_meas)
    assert not res1.triggered
    assert np.all(det.credits > 0.0)

    det.set_sensitivity(0)
    assert det.sensitivity == 0
    assert np.all(det.credits == 0.0)
    for _ in range(100):
        res = det.update(tau_theory, qd_rad_s=qd, dt_s=0.05, tau_measured_nm=tau_meas)
        assert not res.triggered
        assert res.error_code == 0
        assert res.active_levels == (0,) * 6


@pytest.mark.parametrize("level", [1, 2, 3, 4, 5])
def test_lv1_lv2_lv3_exact_trigger_steps_at_250hz(level: int) -> None:
    p = C31_SENSITIVITY_TABLE[level]
    dt = 1.0 / C31_REFERENCE_FREQ_HZ
    qd = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Lv1: |diff| > tau_lv1 -> triggers in exact duration_lv1_s
    det1 = CurrentCollisionDetector("xarm6", 6, sensitivity=level)
    n1 = int(round(p.duration_lv1_s / dt))
    tau_th = np.zeros(6)
    tau_ms = np.array([p.tau_lv1_nm + 0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    for step in range(1, n1 + 1):
        res = det1.update(tau_th, qd_rad_s=qd, dt_s=dt, tau_measured_nm=tau_ms)
        assert res.active_levels[0] == 1
        assert res.triggered == (step == n1)

    # Lv2: tau_lv2 < |diff| <= tau_lv1 AND |diff| > 2.5 * |tau_theory|
    det2 = CurrentCollisionDetector("xarm6", 6, sensitivity=level)
    n2 = int(round(p.duration_lv2_s / dt))
    diff2 = 0.5 * (p.tau_lv1_nm + p.tau_lv2_nm)
    tau_th2 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # 2.5 * 1.0 = 2.5 < diff2
    tau_ms2 = np.array([1.0 + diff2, 0.0, 0.0, 0.0, 0.0, 0.0])
    for step in range(1, n2 + 1):
        res = det2.update(tau_th2, qd_rad_s=qd, dt_s=dt, tau_measured_nm=tau_ms2)
        assert res.active_levels[0] == 2
        assert res.triggered == (step == n2)

    # Lv3: tau_lv2 < |diff| <= tau_lv1 AND |diff| <= 2.5 * |tau_theory|
    det3 = CurrentCollisionDetector("xarm6", 6, sensitivity=level)
    n3 = int(round(p.duration_lv3_s / dt))
    tau_th3 = np.array([diff2 / C31_THEORY_TORQUE_RATIO, 0.0, 0.0, 0.0, 0.0, 0.0])  # exact boundary -> Lv3
    tau_ms3 = np.array([tau_th3[0] + diff2, 0.0, 0.0, 0.0, 0.0, 0.0])
    for step in range(1, n3 + 1):
        res = det3.update(tau_th3, qd_rad_s=qd, dt_s=dt, tau_measured_nm=tau_ms3)
        assert res.active_levels[0] == 3
        assert res.triggered == (step == n3)


def test_threshold_eps_suppresses_exact_equality() -> None:
    p = C31_SENSITIVITY_TABLE[3]
    det = CurrentCollisionDetector("xarm6", 6, sensitivity=3)
    res = det.update(
        np.zeros(6),
        qd_rad_s=np.full(6, 0.5),
        dt_s=0.01,
        tau_measured_nm=np.array([p.tau_lv2_nm, 0.0, 0.0, 0.0, 0.0, 0.0]),
    )
    assert res.active_levels[0] == 0
    assert res.credits[0] == 0.0


@pytest.mark.parametrize("freq_hz", [200.0, 250.0, 500.0])
def test_frequency_invariance_lv1(freq_hz: float) -> None:
    det = CurrentCollisionDetector("xarm6", 6, sensitivity=3)
    dt = 1.0 / freq_hz
    expected_steps = int(round(C31_SENSITIVITY_TABLE[3].duration_lv1_s * freq_hz))
    tau_th = np.zeros(6)
    tau_ms = np.array([20.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    qd = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    for step in range(1, expected_steps + 1):
        res = det.update(tau_th, qd_rad_s=qd, dt_s=dt, tau_measured_nm=tau_ms)
        assert res.triggered == (step == expected_steps)


def test_low_speed_gate_clears_credits() -> None:
    det = CurrentCollisionDetector("xarm6", 6, sensitivity=3)
    tau_th = np.zeros(6)
    tau_ms = np.array([30.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # Accumulate credit while moving fast
    res_move = det.update(tau_th, qd_rad_s=np.array([0.2, 0, 0, 0, 0, 0]), dt_s=0.05, tau_measured_nm=tau_ms)
    assert res_move.credits[0] > 0.0
    # Drop to exact speed gate 0.01 rad/s -> clears to 0
    res_slow = det.update(
        tau_th, qd_rad_s=np.array([C31_MIN_JOINT_SPEED_RAD_S, 0, 0, 0, 0, 0]), dt_s=0.05, tau_measured_nm=tau_ms
    )
    assert res_slow.credits[0] == 0.0
    assert res_slow.active_levels[0] == 0
    assert not res_slow.triggered


def test_rebound_switches_from_small_joint_to_large_joint_and_direction_signs() -> None:
    # Lite6 small joints have torque_scale=0.15 -> Lv1 = 15 * 0.15 = 2.25 Nm at sensitivity=3.
    # Joint 5 (small, idx=4) exceeds Lv1 (dur=0.15s) while Joint 2 (large, idx=1) carries larger |tau_diff|
    # in Lv3 (dur=1.50s), so joint 5 hits GOAL first and rebound_joint must switch to joint 2.
    det = CurrentCollisionDetector("lite6", 6, sensitivity=3)
    tau_th = np.array([0.0, 6.0, 0.0, 0.0, 0.0, 0.0])
    # J2 residual = 6 - (-6) = +12.0 Nm (> 10 Lv2, <= 15 Lv1, <= 2.5*6=15 -> Lv3, dir=+1)
    # J5 residual = 0 - 3.0 = -3.0 Nm (> 2.25 Lv1 -> Lv1)
    tau_ms = np.array([0.0, -6.0, 0.0, 0.0, 3.0, 0.0])
    qd = np.full(6, 0.3)

    triggered_res = None
    for _ in range(40):
        res = det.update(tau_th, qd_rad_s=qd, dt_s=0.004, tau_measured_nm=tau_ms)
        if res.triggered:
            triggered_res = res
            break
    assert triggered_res is not None
    assert triggered_res.error_code == ERROR_COLLISION
    assert triggered_res.trigger_joint == 4
    assert triggered_res.max_tau_diff_joint == 1
    assert triggered_res.rebound_joint == 1
    assert triggered_res.rebound_direction == pytest.approx(1.0)

    # Opposite residual sign on J2 -> dir=-1
    det.reset()
    tau_th_neg = np.array([0.0, -6.0, 0.0, 0.0, 0.0, 0.0])
    tau_ms_neg = np.array([0.0, 6.0, 0.0, 0.0, 3.0, 0.0])
    for _ in range(40):
        res = det.update(tau_th_neg, qd_rad_s=qd, dt_s=0.004, tau_measured_nm=tau_ms_neg)
        if res.triggered:
            assert res.rebound_joint == 1
            assert res.rebound_direction == pytest.approx(-1.0)
            break
    else:
        pytest.fail("expected collision trigger")


def test_currents_a_matches_tau_measured_nm_and_validation() -> None:
    kt = kt_output("xarm6")
    det_cur = CurrentCollisionDetector("xarm6", 6, sensitivity=3, kt_output_nm_per_a=kt)
    det_tau = CurrentCollisionDetector("xarm6", 6, sensitivity=3)
    tau_th = np.array([1.0, -2.0, 3.0, 0.5, -0.2, 0.1])
    tau_ms = np.array([25.0, -2.0, 3.0, 5.0, -0.2, 0.1])
    qd = np.full(6, 0.4)

    r1 = det_cur.update(tau_th, qd_rad_s=qd, dt_s=0.004, currents_a=tau_ms / kt)
    r2 = det_tau.update(tau_th, qd_rad_s=qd, dt_s=0.004, tau_measured_nm=tau_ms)
    np.testing.assert_allclose(r1.tau_measured_nm, r2.tau_measured_nm, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(r1.credits, r2.credits, rtol=0.0, atol=1e-12)
    assert r1.active_levels == r2.active_levels

    with pytest.raises(ValueError, match="exactly one"):
        det_cur.update(tau_th, qd_rad_s=qd, dt_s=0.004)
    with pytest.raises(ValueError, match="exactly one"):
        det_cur.update(tau_th, qd_rad_s=qd, dt_s=0.004, currents_a=np.zeros(6), tau_measured_nm=np.zeros(6))
    with pytest.raises(RuntimeError, match="kt_output_nm_per_a"):
        det_tau.update(tau_th, qd_rad_s=qd, dt_s=0.004, currents_a=np.zeros(6))
    with pytest.raises(TypeError):
        CurrentCollisionDetector("xarm6", 6, sensitivity=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CurrentCollisionDetector("xarm6", 6, sensitivity=6)
    with pytest.raises(ValueError):
        det_tau.update(tau_th, qd_rad_s=qd, dt_s=0.0, tau_measured_nm=tau_ms)
    with pytest.raises(ValueError):
        det_tau.update(tau_th, qd_rad_s=np.array([np.nan] * 6), dt_s=0.004, tau_measured_nm=tau_ms)


def test_batched_detector_parity_with_single_and_partial_reset() -> None:
    rng = np.random.default_rng(42)
    num_envs = 8
    dof = 6
    kt = kt_output("lite6")
    batched = BatchedCurrentCollisionDetector(num_envs, "lite6", dof, sensitivity=4, kt_output_nm_per_a=kt)
    singles = [
        CurrentCollisionDetector("lite6", dof, sensitivity=4, kt_output_nm_per_a=kt)
        for _ in range(num_envs)
    ]

    for step in range(60):
        tau_th = rng.normal(0.0, 4.0, size=(num_envs, dof))
        tau_ms = tau_th + rng.normal(0.0, 10.0, size=(num_envs, dof))
        qd = rng.uniform(-0.5, 0.5, size=(num_envs, dof))
        # Force env 0 low speed on step 20 and env 3 reset on step 30
        if step == 20:
            qd[0] = 0.005
        if step == 30:
            batched.reset([1, 3])
            singles[1].reset()
            singles[3].reset()
        if step == 45:
            mask = np.zeros(num_envs, dtype=bool)
            mask[5] = True
            batched.reset(mask)
            singles[5].reset()

        bres = batched.update(tau_th, qd_rad_s=qd, dt_s=0.004, currents_a=tau_ms / kt[None, :])
        for e in range(num_envs):
            sres = singles[e].update(tau_th[e], qd_rad_s=qd[e], dt_s=0.004, currents_a=tau_ms[e] / kt)
            assert bool(bres.triggered[e]) == sres.triggered
            assert int(bres.error_code[e]) == sres.error_code
            np.testing.assert_allclose(bres.credits[e], sres.credits, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(bres.tau_diff_nm[e], sres.tau_diff_nm, rtol=0.0, atol=1e-12)
            assert tuple(int(v) for v in bres.active_levels[e]) == sres.active_levels
            assert int(bres.max_tau_diff_joint[e]) == sres.max_tau_diff_joint
            assert int(bres.max_credit_joint[e]) == sres.max_credit_joint
            if sres.triggered:
                assert int(bres.trigger_joint[e]) == sres.trigger_joint
                assert int(bres.rebound_joint[e]) == sres.rebound_joint
                assert float(bres.rebound_direction[e]) == pytest.approx(sres.rebound_direction)
            else:
                assert int(bres.trigger_joint[e]) == -1
                assert int(bres.rebound_joint[e]) == -1
                assert float(bres.rebound_direction[e]) == 0.0

    # Custom coefficients sanity check
    custom = CollisionJointCoefficients(
        torque_scale=np.ones(dof),
        time_scale=np.full(dof, 2.0),
        is_small_joint=np.zeros(dof, dtype=bool),
    )
    b_custom = BatchedCurrentCollisionDetector(2, "unknown_arm", dof, sensitivity=3, joint_coefficients=custom)
    assert C31_ROBOT_COEFFICIENTS["xarm6"].large_torque_scale == 1.0
    out = b_custom.update(
        np.zeros((2, dof)),
        qd_rad_s=np.full((2, dof), 0.5),
        dt_s=0.15,
        tau_measured_nm=np.full((2, dof), 20.0),
    )
    # time_scale=2.0 -> reaches half credit (15.0) in 0.15 s
    np.testing.assert_allclose(out.credits, 15.0, rtol=0.0, atol=1e-12)
    assert not np.any(out.triggered)


def test_batched_detector_state_dict_roundtrip_and_validation() -> None:
    det = BatchedCurrentCollisionDetector(2, "xarm6", 6, sensitivity=5)
    det.update(np.zeros((2, 6)), qd_rad_s=np.full((2, 6), 0.2), dt_s=0.04, tau_measured_nm=np.full((2, 6), 20.0))
    snap = det.state_dict()
    assert det.last_result is not None
    saved_credits = snap["credits"].copy()
    assert float(np.max(saved_credits)) > 0.0

    # Mutate further, then restore and verify exact credit equality and cleared last_result.
    det.update(np.zeros((2, 6)), qd_rad_s=np.full((2, 6), 0.2), dt_s=0.04, tau_measured_nm=np.full((2, 6), 20.0))
    det.load_state_dict(snap)
    assert det.last_result is None
    np.testing.assert_allclose(det.credits, saved_credits, rtol=0.0, atol=0.0)

    for bad in (
        {},
        {"credits": np.zeros((3, 6))},
        {"credits": np.full((2, 6), -1.0)},
        {"credits": np.full((2, 6), np.nan)},
    ):
        with pytest.raises(ValueError):
            det.load_state_dict(bad)
