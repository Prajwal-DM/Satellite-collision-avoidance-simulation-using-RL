"""
Unit Tests for Linearized Relative Motion Models (CW / Hill and Yamanaka-Ankersen).
Validates analytical models against high-order nonlinear numerical orbit integration.
"""

import numpy as np
import pytest

from physics.constants import MU_EARTH
from physics.frames import lvlh_to_eci, eci_to_lvlh
from physics.relative_motion import (
    cw_state_transition_matrix,
    cw_propagate,
    ya_state_transition_matrix,
)
from physics.integrators import integrate_orbit_adaptive
from physics.gravity import point_mass_acceleration


def test_cw_matrix_algebraic_properties():
    """
    Verify fundamental algebraic properties of the Clohessy-Wiltshire state transition matrix:
    1. Identity at tau = 0: Phi(0) = I_6x6
    2. Group composition: Phi(t1 + t2) = Phi(t2) @ Phi(t1)
    3. Inverse property: Phi(-t) = inv(Phi(t))
    4. Determinant det(Phi) = 1 (volume-preserving Hamiltonian flow)
    """
    n = 0.0011  # Typical LEO mean motion ~ 0.0011 rad/s
    t1 = 300.0  # 300 seconds
    t2 = 500.0  # 500 seconds

    Phi_0 = cw_state_transition_matrix(0.0, n)
    np.testing.assert_allclose(Phi_0, np.eye(6), atol=1e-15)

    Phi_t1 = cw_state_transition_matrix(t1, n)
    Phi_t2 = cw_state_transition_matrix(t2, n)
    Phi_t1_plus_t2 = cw_state_transition_matrix(t1 + t2, n)

    # Composition: Phi(t1 + t2) == Phi(t2) @ Phi(t1)
    np.testing.assert_allclose(Phi_t2 @ Phi_t1, Phi_t1_plus_t2, atol=1e-12)

    # Inverse: Phi(-t) == inv(Phi(t))
    Phi_neg_t1 = cw_state_transition_matrix(-t1, n)
    np.testing.assert_allclose(Phi_neg_t1, np.linalg.inv(Phi_t1), atol=1e-12)

    # Determinant: det(Phi) == 1.0 (Liouville's theorem)
    det = np.linalg.det(Phi_t1)
    np.testing.assert_allclose(det, 1.0, atol=1e-12)


def test_cw_vs_nonlinear_numerical_propagation():
    """
    Rigorous cross-validation:
    Compare analytical CW propagation against high-order DOP853 nonlinear two-body integration.

    Conditions:
    - Chief in circular orbit at r_c = 7000 km (altitude ~622 km)
    - Relative initial separation: rho ~ 100 meters
    - Propagation duration: 0.5 orbital period (~2900 seconds)

    Validation bound:
    - Truncation error of CW is O((rho/r_c)^2).
    - For rho = 100 m and r_c = 7e6 m, (rho/r_c)^2 ~ 2e-10.
    - Expected position agreement must be within 0.05 meters (5 cm) over 2900 seconds!
    """
    r_c = 7000e3  # 7000 km
    v_c = np.sqrt(MU_EARTH / r_c)
    n = np.sqrt(MU_EARTH / (r_c**3))
    period = 2.0 * np.pi / n

    # Chief initial state in ECI
    r_sat_0 = np.array([r_c, 0.0, 0.0])
    v_sat_0 = np.array([0.0, v_c, 0.0])

    # Target initial relative state in LVLH [r, theta, h, vr, vtheta, vh]
    # Small separation: 20 m radial, 80 m along-track, 30 m cross-track
    x_rel_0 = np.array([20.0, 80.0, 30.0, 0.005, -0.01, 0.002])

    tau = 0.5 * period  # Half an orbit

    # 1. Analytical CW propagation
    x_rel_cw_tau = cw_propagate(x_rel_0, tau, n)

    # 2. Nonlinear numerical propagation
    # Transform relative state to ECI
    r_ast_0, v_ast_0 = lvlh_to_eci(
        r_sat_eci=r_sat_0,
        v_sat_eci=v_sat_0,
        r_rel_lvlh=x_rel_0[0:3],
        v_rel_lvlh=x_rel_0[3:6],
    )

    y0_coupled = np.concatenate([r_sat_0, v_sat_0, r_ast_0, v_ast_0])

    def deriv_coupled(t, y):
        r_s, v_s = y[0:3], y[3:6]
        r_a, v_a = y[6:9], y[9:12]
        a_s = point_mass_acceleration(r_s, mu=MU_EARTH)
        a_a = point_mass_acceleration(r_a, mu=MU_EARTH)
        return np.concatenate([v_s, a_s, v_a, a_a])

    sol = integrate_orbit_adaptive(
        deriv_fn=deriv_coupled,
        t_span=(0.0, tau),
        y0=y0_coupled,
        method="DOP853",
        rtol=1e-12,
        atol=1e-13,
    )

    y_final = sol.y[:, -1]
    r_sat_tau = y_final[0:3]
    v_sat_tau = y_final[3:6]
    r_ast_tau = y_final[6:9]
    v_ast_tau = y_final[9:12]

    # Convert final nonlinear ECI states back to LVLH
    r_rel_nonlin, v_rel_nonlin = eci_to_lvlh(
        r_sat_eci=r_sat_tau,
        v_sat_eci=v_sat_tau,
        r_target_eci=r_ast_tau,
        v_target_eci=v_ast_tau,
    )
    x_rel_nonlin_tau = np.concatenate([r_rel_nonlin, v_rel_nonlin])

    # Position discrepancy between CW analytical and nonlinear truth
    pos_error_m = np.linalg.norm(x_rel_cw_tau[0:3] - x_rel_nonlin_tau[0:3])
    vel_error_mps = np.linalg.norm(x_rel_cw_tau[3:6] - x_rel_nonlin_tau[3:6])

    # Verify error is < 0.05 meters (5 cm)
    assert pos_error_m < 0.05, f"CW vs nonlinear position error too large: {pos_error_m:.4f} m (expected < 0.05 m)"
    assert vel_error_mps < 1e-4, f"CW vs nonlinear velocity error too large: {vel_error_mps:.6f} m/s"


def test_yamanaka_ankersen_near_circular_limit():
    """
    Verify that Yamanaka-Ankersen matrix converges to Clohessy-Wiltshire matrix
    in the circular limit e -> 0.
    Evaluates at e = 1e-5 (strictly above zero to ensure the full YA fundamental
    matrix is computed, not the e=0 fallback).
    """
    from scipy.optimize import newton

    r_c = 7000e3
    n = np.sqrt(MU_EARTH / (r_c**3))
    tau = 300.0  # 5 minutes
    e = 1e-5  # Genuine small eccentricity
    p = r_c * (1.0 - e**2)

    # Compute exact Keplerian true anomaly corresponding to propagation time tau
    M = n * tau
    E = newton(lambda E_anom: E_anom - e * np.sin(E_anom) - M, M)
    nu_0 = 0.0
    nu_f = 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(E / 2.0), np.sqrt(1.0 - e) * np.cos(E / 2.0))

    Phi_CW = cw_state_transition_matrix(tau, n)
    Phi_YA = ya_state_transition_matrix(nu_0, nu_f, e, p, mu=MU_EARTH)

    # Agreement within O(e) ~ 0.01
    np.testing.assert_allclose(Phi_YA, Phi_CW, atol=0.01)
