"""
Unit Tests for 2D Collision Probability: Foster Quadrature, Chan Series, and Monte Carlo Benchmarks.
"""

import numpy as np
import pytest

from sensing.collision_prob import (
    collision_probability_foster,
    collision_probability_chan,
    collision_probability_monte_carlo,
)


def test_circular_covariance_analytical_conjunction():
    """
    Test Case 1: Circular covariance with centered conjunction b = 0.
    In the special case of b = 0 and sigma_x = sigma_y = sigma,
    the integral simplifies analytically to:
        Pc_exact = 1 - exp(- R_A^2 / (2 * sigma^2))
    """
    sigma = 50.0  # 50 m
    R_A = 10.0  # 10 m hard-body radius
    b_vec = np.array([0.0, 0.0])
    C_B = np.diag([sigma**2, sigma**2])

    expected_pc = 1.0 - np.exp(-(R_A**2) / (2.0 * sigma**2))

    pc_foster = collision_probability_foster(b_vec, C_B, R_A)
    pc_chan = collision_probability_chan(b_vec, C_B, R_A)

    np.testing.assert_allclose(pc_foster, expected_pc, rtol=1e-5)
    np.testing.assert_allclose(pc_chan, expected_pc, rtol=1e-5)


def test_foster_vs_chan_vs_monte_carlo_circular():
    """
    Test Case 2: Offset conjunction with circular covariance:
    - miss vector b = [80 m, 60 m] (||b|| = 100 m)
    - covariance sigma = 60 m
    - hard-body radius R_A = 15 m
    Verifies agreement between Foster, Chan, and 300,000 Monte Carlo samples.
    """
    b_vec = np.array([80.0, 60.0])
    sigma = 60.0
    C_B = np.diag([sigma**2, sigma**2])
    R_A = 15.0

    pc_foster = collision_probability_foster(b_vec, C_B, R_A)
    pc_chan = collision_probability_chan(b_vec, C_B, R_A)

    # Foster and Chan must agree closely
    np.testing.assert_allclose(pc_foster, pc_chan, rtol=1e-4)

    # Monte Carlo simulation with N = 300,000 samples
    rng = np.random.default_rng(seed=101)
    pc_mc, (ci_low, ci_high) = collision_probability_monte_carlo(
        miss_vector_b=b_vec,
        covariance_2x2=C_B,
        hard_body_radius_m=R_A,
        num_samples=300000,
        rng=rng,
    )

    # Analytical value must lie within the 95% Wilson confidence interval
    assert ci_low <= pc_foster <= ci_high, (
        f"Foster Pc ({pc_foster:.6f}) outside MC 95% CI [{ci_low:.6f}, {ci_high:.6f}]"
    )


def test_anisotropic_covariance_monte_carlo():
    """
    Test Case 3: Anisotropic elongated covariance (aspect ratio 4:1):
    - sigma_x = 200 m, sigma_y = 50 m
    - miss vector b = [100 m, 30 m]
    - R_A = 18 m
    """
    sigma_x = 200.0
    sigma_y = 50.0
    C_B = np.diag([sigma_x**2, sigma_y**2])
    b_vec = np.array([100.0, 30.0])
    R_A = 18.0

    pc_foster = collision_probability_foster(b_vec, C_B, R_A)

    rng = np.random.default_rng(seed=202)
    pc_mc, (ci_low, ci_high) = collision_probability_monte_carlo(
        miss_vector_b=b_vec,
        covariance_2x2=C_B,
        hard_body_radius_m=R_A,
        num_samples=300000,
        rng=rng,
    )

    # Foster result must fall inside the 95% binomial confidence interval of Monte Carlo
    assert ci_low <= pc_foster <= ci_high, (
        f"Foster Pc ({pc_foster:.6f}) outside MC 95% CI [{ci_low:.6f}, {ci_high:.6f}]"
    )


def test_far_field_negligible_risk():
    """
    Test Case 4: Miss distance far outside the covariance ellipse (b >> 10 sigma).
    Pc must evaluate to zero.
    """
    b_vec = np.array([50000.0, 50000.0])  # 70 km away
    C_B = np.diag([100.0**2, 100.0**2])  # 100 m 1-sigma
    R_A = 10.0

    pc_foster = collision_probability_foster(b_vec, C_B, R_A)
    pc_chan = collision_probability_chan(b_vec, C_B, R_A)

    assert pc_foster == 0.0
    assert pc_chan == 0.0
