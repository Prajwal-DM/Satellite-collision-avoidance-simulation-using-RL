"""
Unit Tests for Spacecraft Thruster Model, Tsiolkovsky Depletion, and Actuator Uncertainty.
"""

import numpy as np
import pytest

from physics.constants import G0
from physics.thruster import ThrusterModel


def test_tsiolkovsky_impulsive_mass_depletion():
    """
    Verify exact analytical agreement with Tsiolkovsky rocket equation for impulsive burns:
    Delta_m = m_0 * (1 - exp(-Delta_v / (Isp * g0)))
    """
    m_dry = 400.0
    m_fuel = 100.0
    m_0 = m_dry + m_fuel
    isp = 220.0
    dv_target = 25.0  # 25 m/s burn

    thruster = ThrusterModel(
        max_thrust_n=20.0,
        isp_s=isp,
        dry_mass_kg=m_dry,
        initial_fuel_mass_kg=m_fuel,
    )

    r_dummy = np.array([7000e3, 0.0, 0.0])
    v_dummy = np.array([0.0, 7500.0, 0.0])
    cmd_dv = np.array([0.0, dv_target, 0.0])

    dv_lvlh, dv_eci, consumed_fuel = thruster.apply_impulsive_delta_v(
        commanded_delta_v_lvlh=cmd_dv,
        r_sat_eci=r_dummy,
        v_sat_eci=v_dummy,
        apply_noise=False,
    )

    expected_consumed = m_0 * (1.0 - np.exp(-dv_target / (isp * G0)))
    np.testing.assert_allclose(consumed_fuel, expected_consumed, rtol=1e-12)

    # Remaining fuel mass
    expected_remaining_fuel = m_fuel - expected_consumed
    np.testing.assert_allclose(thruster.fuel_mass_kg, expected_remaining_fuel, rtol=1e-12)

    # Remaining Delta-v budget
    m_final = thruster.current_mass_kg
    expected_remaining_dv = isp * G0 * np.log(m_final / m_dry)
    np.testing.assert_allclose(thruster.remaining_delta_v, expected_remaining_dv, rtol=1e-12)


def test_continuous_thrust_mass_flow_rate():
    """Verify continuous thrust mass flow rate: dm/dt = ||T|| / (Isp * g0)."""
    isp = 220.0
    thrust_n = 15.0  # 15 N thrust

    thruster = ThrusterModel(max_thrust_n=20.0, isp_s=isp)
    r_dummy = np.array([7000e3, 0.0, 0.0])
    v_dummy = np.array([0.0, 7500.0, 0.0])

    cmd_t = np.array([thrust_n, 0.0, 0.0])
    t_lvlh, t_eci, mdot = thruster.compute_continuous_thrust(
        commanded_thrust_lvlh=cmd_t,
        r_sat_eci=r_dummy,
        v_sat_eci=v_dummy,
        apply_noise=False,
    )

    expected_mdot = thrust_n / (isp * G0)
    np.testing.assert_allclose(mdot, expected_mdot, rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(t_lvlh), thrust_n, rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(t_eci), thrust_n, rtol=1e-12)


def test_fuel_exhaustion_cutoff():
    """Verify that when fuel is depleted, no further Delta-v can be executed."""
    thruster = ThrusterModel(
        dry_mass_kg=400.0,
        initial_fuel_mass_kg=0.5,  # Only 0.5 kg of fuel left
        isp_s=220.0,
    )

    r_dummy = np.array([7000e3, 0.0, 0.0])
    v_dummy = np.array([0.0, 7500.0, 0.0])

    # Request huge burn
    cmd_dv = np.array([0.0, 500.0, 0.0])
    dv_lvlh, _, consumed = thruster.apply_impulsive_delta_v(
        commanded_delta_v_lvlh=cmd_dv,
        r_sat_eci=r_dummy,
        v_sat_eci=v_dummy,
        apply_noise=False,
    )

    # Should consume exactly the remaining 0.5 kg
    np.testing.assert_allclose(consumed, 0.5, atol=1e-12)
    np.testing.assert_allclose(thruster.fuel_mass_kg, 0.0, atol=1e-12)
    np.testing.assert_allclose(thruster.remaining_delta_v, 0.0, atol=1e-12)

    # Subsequent burn command should produce zero Delta-v
    dv_lvlh2, _, consumed2 = thruster.apply_impulsive_delta_v(
        commanded_delta_v_lvlh=cmd_dv,
        r_sat_eci=r_dummy,
        v_sat_eci=v_dummy,
        apply_noise=False,
    )
    np.testing.assert_allclose(dv_lvlh2, np.zeros(3), atol=1e-15)
    np.testing.assert_allclose(consumed2, 0.0, atol=1e-15)


def test_actuator_uncertainty_statistics():
    """
    Verify Monte Carlo statistics of actuator noise:
    - Magnitude scale has mean 1.0 and variance std^2
    - Pointing jitter standard deviation matches pointing_error_std_rad
    """
    pointing_std = 0.01  # ~0.57 deg
    mag_std = 0.03  # 3%
    thruster = ThrusterModel(
        pointing_error_std_rad=pointing_std,
        thrust_magnitude_error_std=mag_std,
        initial_fuel_mass_kg=10000.0,  # Large fuel to avoid depletion
    )

    rng = np.random.default_rng(seed=42)
    r_dummy = np.array([7000e3, 0.0, 0.0])
    v_dummy = np.array([0.0, 7500.0, 0.0])
    cmd_dv = np.array([0.0, 10.0, 0.0])

    n_samples = 2000
    mags = []
    angles = []

    unit_cmd = cmd_dv / np.linalg.norm(cmd_dv)

    for _ in range(n_samples):
        # Reset fuel so mass remains constant
        thruster.reset(10000.0)
        dv_lvlh, _, _ = thruster.apply_impulsive_delta_v(
            commanded_delta_v_lvlh=cmd_dv,
            r_sat_eci=r_dummy,
            v_sat_eci=v_dummy,
            rng=rng,
            apply_noise=True,
        )
        mag = np.linalg.norm(dv_lvlh)
        mags.append(mag)

        unit_actual = dv_lvlh / mag
        cos_theta = np.clip(np.dot(unit_cmd, unit_actual), -1.0, 1.0)
        theta = np.arccos(cos_theta)
        angles.append(theta)

    mags = np.array(mags)
    angles = np.array(angles)

    # Check magnitude mean and std
    assert np.isclose(np.mean(mags), 10.0, atol=0.05)
    assert np.isclose(np.std(mags), 10.0 * mag_std, atol=0.05)

    # Check pointing angle root mean square (for Rayleigh distribution, RMS is sqrt(2) * sigma)
    rms_angle = np.sqrt(np.mean(angles**2))
    expected_rms = np.sqrt(2.0) * pointing_std
    assert np.isclose(rms_angle, expected_rms, atol=0.003)
