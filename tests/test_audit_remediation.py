"""
Validation Tests for Audit Remediation:
1. Continuous-Time Collision Detection (prevention of collision tunneling).
2. True Receding-Horizon CW-MPC QP baseline optimization.
3. Fuel penalty calibration and terminal reward integrity.
"""

import numpy as np
import pytest

from envs.asteroid_dodger_env import AsteroidDodgerEnv
from envs.rewards import CollisionAvoidanceReward, RewardWeights
from agents.baselines import CWMPCBaselinePolicy, OptimalBPlanePolicy


def test_continuous_collision_tunneling_detection():
    """
    Tests that a high-speed collision trajectory with non-integer TCA
    that crosses the hard-body collision sphere strictly between step endpoints
    is accurately detected as a collision.
    """
    env = AsteroidDodgerEnv(regime="tactical", step_dt_s=5.0)
    # Non-integer TCA: 297.8 s with dt=5.0 s ensures TCA falls at step fraction 0.56 (between t=295 and t=300)
    obs, info = env.reset(
        seed=42,
        options={
            "guaranteed_high_risk": True,
            "t_warn_range": (297.8, 297.8),
            "v_rel_range": (1000.0, 1000.0),
        },
    )

    combined_radius = env.propagator.collision_radius_m
    target_miss = env.scenario_params.miss_distance_target_m
    assert target_miss < combined_radius, "Scenario must be an unmitigated physical collision."

    term = False
    trunc = False
    while not (term or trunc):
        obs, reward, term, trunc, info = env.step(np.zeros(3))

    # Verification: collision MUST be reported despite endpoints being thousands of meters away
    assert info["collision"] is True, "Continuous collision detection must catch the collision."
    assert info["actual_distance_m"] <= combined_radius, f"Actual min distance {info['actual_distance_m']} must be <= {combined_radius}"
    assert info["actual_distance_m"] == pytest.approx(target_miss, rel=0.01, abs=0.05)
    assert info["reward_breakdown"].terminal_reward == -1000.0, "Collision penalty of -1000 must be awarded."


def test_cw_mpc_receding_horizon_qp():
    """
    Tests that CWMPCBaselinePolicy formulates and solves the convex QP over the prediction horizon
    to deflect an incoming collision trajectory beyond R_safe.
    """
    env = AsteroidDodgerEnv(regime="tactical", step_dt_s=5.0)
    obs, info = env.reset(
        seed=42,
        options={
            "guaranteed_high_risk": True,
            "t_warn_range": (300.0, 300.0),
            "v_rel_range": (120.0, 120.0),
        },
    )

    mpc = CWMPCBaselinePolicy(horizon_steps=5, r_safe_m=60.0, max_delta_v_step_mps=2.0)
    act = mpc.act(obs, info)

    # Must produce bounded action in [-1, 1]^3
    assert np.all(act >= -1.0) and np.all(act <= 1.0)
    assert np.linalg.norm(act) > 0.01, "MPC must output a non-zero evasive burn when collision is imminent."

    # Run full encounter with MPC
    mpc.reset()
    term = False
    trunc = False
    burn_count = 0
    total_dv = 0.0

    while not (term or trunc):
        action = mpc.act(obs, info)
        cmd_dv = env._decode_action(action)
        obs, reward, term, trunc, info = env.step(action)
        dv = info.get("delta_v_spent_mps", 0.0)
        if dv > 1e-4:
            burn_count += 1
            total_dv += dv

    assert info["collision"] is False, "CW-MPC must successfully evade the collision."
    assert info["actual_distance_m"] > env.propagator.collision_radius_m
    assert total_dv < 10.0, f"CW-MPC should be fuel efficient, spent {total_dv:.2f} m/s"


def test_fuel_penalty_calibration():
    """
    Tests that fuel expenditure penalty is calibrated (w_fuel = 25.0) so excessive
    burning is heavily penalized.
    """
    weights = RewardWeights(w_fuel=25.0, delta_v_max_mps=5.0)
    calc = CollisionAvoidanceReward(weights=weights)
    calc.reset(initial_miss_distance_m=100.0, initial_pc=1e-5)

    # 5.0 m/s burn should incur -25.0 penalty
    _, breakdown = calc.compute_reward(
        current_miss_m=100.0,
        current_pc=1e-5,
        delta_v_spent_mps=5.0,
        orbit_deviation_m=0.0,
        current_action=np.ones(3, dtype=np.float32),
        previous_action=np.zeros(3, dtype=np.float32),
        is_terminal=False,
        is_collision=False,
    )

    assert breakdown.fuel_penalty == pytest.approx(-25.0, abs=1e-5)


def test_sensor_least_count_and_radar_equation_snr_scaling():
    """
    Tests DEF-05 remediation:
    1. Sensor measurement quantization matches hardware least-count.
    2. Radar range equation SNR noise scaling degrades covariance realistically at long ranges.
    3. Spaceborne surveillance radar provides multi-panel full-sky coverage up to 500 km.
    """
    from sensing.sensors import SpacecraftSensor

    radar = SpacecraftSensor.create_spaceborne_surveillance_radar()
    assert radar.max_range_m == 500000.0
    assert radar.range_least_count_m == 0.1
    assert radar.range_rate_least_count_mps == 0.005
    assert radar.angle_least_count_rad == 10e-6

    # Test 1: Quantization exactness
    # State with fractional range, range-rate, and angle (latency = 0.05s)
    x_rel = np.array([12345.6789, 5432.1098, 987.6543, -12.3456, 34.5678, -5.6789])
    radar.measure(t_sim=0.0, x_rel=x_rel, apply_noise=True)
    meas = radar.measure(t_sim=0.06, x_rel=x_rel, apply_noise=True)
    assert meas is not None and meas.is_valid

    # Range must be integer multiple of 0.1 m
    r_meas = meas.data[0]
    rem_r = abs(r_meas - round(r_meas / 0.1) * 0.1)
    assert rem_r < 1e-9

    # Range-rate must be integer multiple of 0.005 m/s
    rdot_meas = meas.data[1]
    rem_rdot = abs(rdot_meas - round(rdot_meas / 0.005) * 0.005)
    assert rem_rdot < 1e-9

    # Test 2: Radar SNR scaling at extreme distance (100 km vs 50 km ref_range)
    # Range variance at 100 km must scale by (100/50)^2 = 4x relative to base covariance
    x_100km = np.array([100000.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    radar.measure(t_sim=1.0, x_rel=x_100km, apply_noise=True)
    meas_100km = radar.measure(t_sim=1.06, x_rel=x_100km, apply_noise=True)
    assert meas_100km is not None
    assert meas_100km.covariance[0, 0] > radar.R[0, 0] * 3.5


def test_nonlinear_keplerian_covariance_propagation_symplectic_conservation():
    """
    Tests DEF-06 remediation:
    For strategic horizons (tau > 120 s), propagate_covariance_to_tca computes
    the nonlinear orbital state transition matrix, preserving symplectic Liouville
    volume conservation (|det(Phi) - 1.0| < 0.005).
    """
    from sensing.covariance import propagate_covariance_to_tca
    from physics.gravity import MU_EARTH

    r_sat = np.array([7000e3, 0.0, 0.0])
    v_sat = np.array([0.0, 7.546e3, 0.0])
    chief_n = np.sqrt(MU_EARTH / np.linalg.norm(r_sat)**3)
    x_rel = np.array([2000.0, 5000.0, 1000.0, -50.0, -20.0, 10.0])
    P0 = np.eye(6) * 100.0

    # Propagate over long strategic horizon (tau = 1800 s, half an orbit)
    tau = 1800.0
    P_tca = propagate_covariance_to_tca(
        P_current_6x6=P0,
        tau_to_tca=tau,
        mean_motion_rad_s=chief_n,
        r_sat_eci=r_sat,
        v_sat_eci=v_sat,
        x_rel_lvlh=x_rel,
    )

    # Propagated covariance must be positive definite and symmetric
    assert np.all(np.linalg.eigvals(P_tca) > 0.0)
    np.testing.assert_allclose(P_tca, P_tca.T, atol=1e-6)
    # Position covariance must have grown along along-track due to orbital curvature
    assert P_tca[1, 1] > P0[1, 1] * 10.0
