"""
Unit Tests for Spacecraft Sensor Suite: Observation Models, Jacobians, FOV, and Latency.
"""

import numpy as np
import pytest

from sensing.sensors import SpacecraftSensor


def test_radar_observation_model():
    """Verify radar observation function h(x) produces exact spherical coordinates."""
    sensor = SpacecraftSensor(sensor_type="radar")

    # Relative state in LVLH: 1000 m X, 2000 m Y, 500 m Z
    # Velocity: 10 m/s X, -20 m/s Y, 5 m/s Z
    r_vec = np.array([1000.0, 2000.0, 500.0])
    v_vec = np.array([10.0, -20.0, 5.0])
    x_rel = np.concatenate([r_vec, v_vec])

    z = sensor.observation_function(x_rel)
    # Expected range
    r_exp = np.linalg.norm(r_vec)
    # Expected range rate
    r_dot_exp = np.dot(r_vec, v_vec) / r_exp
    # Expected azimuth
    az_exp = np.arctan2(r_vec[1], r_vec[0])
    # Expected elevation
    el_exp = np.arcsin(r_vec[2] / r_exp)

    np.testing.assert_allclose(z[0], r_exp, rtol=1e-12)
    np.testing.assert_allclose(z[1], r_dot_exp, rtol=1e-12)
    np.testing.assert_allclose(z[2], az_exp, rtol=1e-12)
    np.testing.assert_allclose(z[3], el_exp, rtol=1e-12)


def test_radar_observation_jacobian_finite_difference():
    """
    Verify analytical radar observation Jacobian H = dh/dx against central finite differences.
    """
    sensor = SpacecraftSensor(sensor_type="radar")

    r_vec = np.array([3000.0, -4000.0, 1500.0])
    v_vec = np.array([25.0, 50.0, -10.0])
    x_rel = np.concatenate([r_vec, v_vec])

    H_analytical = sensor.observation_jacobian(x_rel)

    # Compute numerical Jacobian via central differences
    H_fd = np.zeros((4, 6))
    dx = 1e-4

    for i in range(6):
        x_plus = x_rel.copy()
        x_plus[i] += dx
        x_minus = x_rel.copy()
        x_minus[i] -= dx

        z_plus = sensor.observation_function(x_plus)
        z_minus = sensor.observation_function(x_minus)

        H_fd[:, i] = (z_plus - z_minus) / (2.0 * dx)

    np.testing.assert_allclose(H_analytical, H_fd, rtol=1e-6, atol=1e-9)


def test_optical_observation_jacobian_finite_difference():
    """Verify analytical optical observation Jacobian against central differences."""
    sensor = SpacecraftSensor(sensor_type="optical")

    r_vec = np.array([2500.0, 3500.0, -1200.0])
    v_vec = np.array([15.0, -30.0, 20.0])
    x_rel = np.concatenate([r_vec, v_vec])

    H_analytical = sensor.observation_jacobian(x_rel)

    H_fd = np.zeros((2, 6))
    dx = 1e-4

    for i in range(6):
        x_plus = x_rel.copy()
        x_plus[i] += dx
        x_minus = x_rel.copy()
        x_minus[i] -= dx

        z_plus = sensor.observation_function(x_plus)
        z_minus = sensor.observation_function(x_minus)

        H_fd[:, i] = (z_plus - z_minus) / (2.0 * dx)

    np.testing.assert_allclose(H_analytical, H_fd, rtol=1e-6, atol=1e-9)


def test_sensor_fov_and_range_gating():
    """Verify target outside field-of-view or range limit is rejected."""
    sensor = SpacecraftSensor(
        sensor_type="radar",
        max_range_m=10000.0,  # 10 km limit
        fov_azimuth_rad=np.radians(60.0),  # +/- 30 deg limit
    )

    # 1. Target out of range (15 km)
    x_out_range = np.array([15000.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    meas = sensor.measure(0.0, x_out_range, apply_noise=False)
    assert meas is None or not meas.is_valid

    # 2. Target out of azimuth FOV (45 deg azimuth > 30 deg limit)
    r_45deg = np.array([5000.0, 5000.0, 0.0, 0.0, 0.0, 0.0])  # az = 45 deg
    meas2 = sensor.measure(0.0, r_45deg, apply_noise=False)
    assert meas2 is None or not meas2.is_valid


def test_sensor_latency_queue():
    """Verify measurement latency delay queue behavior."""
    latency = 0.5  # 500 ms delay
    sensor = SpacecraftSensor(latency_s=latency)

    x_rel = np.array([5000.0, 0.0, 0.0, -50.0, 0.0, 0.0])

    # Measurement at t = 10.0 s
    m1 = sensor.measure(t_sim=10.0, x_rel=x_rel, apply_noise=False)
    # At t = 10.0 s, measurement should still be in latency pipeline
    assert m1 is None

    # Step at t = 10.3 s (still within latency window 10.0 + 0.5 = 10.5)
    m2 = sensor.measure(t_sim=10.3, x_rel=x_rel, apply_noise=False)
    assert m2 is None

    # Step at t = 10.5 s (latency elapsed)
    m3 = sensor.measure(t_sim=10.5, x_rel=x_rel, apply_noise=False)
    assert m3 is not None
    assert m3.is_valid
    np.testing.assert_allclose(m3.timestamp, 10.0)  # Original timestamp preserved
