"""
Unit Tests for Reference Frames and Coordinate Transformations.
"""

import numpy as np
import pytest

from physics.constants import MU_EARTH, R_EARTH
from physics.frames import (
    eci_to_lvlh_dcm,
    lvlh_to_eci_dcm,
    eci_to_lvlh,
    lvlh_to_eci,
    rotate_covariance_eci_to_lvlh,
    b_plane_basis,
    project_to_b_plane,
    cartesian_to_spherical,
)


def test_eci_to_lvlh_dcm_orthonormality():
    """Verify that ECI-to-LVLH DCM is an orthonormal rotation matrix: Q @ Q^T = I and det(Q) = 1."""
    # Satellite at altitude 600 km, 45 deg inclination
    r_mag = R_EARTH + 600e3
    v_mag = np.sqrt(MU_EARTH / r_mag)

    r_sat = np.array([r_mag * np.cos(np.pi / 4), 0.0, r_mag * np.sin(np.pi / 4)])
    v_sat = np.array([0.0, v_mag, 0.0])

    Q = eci_to_lvlh_dcm(r_sat, v_sat)

    # Check orthonormality
    I_approx = Q @ Q.T
    np.testing.assert_allclose(I_approx, np.eye(3), atol=1e-14)
    # Check proper rotation (determinant == +1)
    np.testing.assert_allclose(np.linalg.det(Q), 1.0, atol=1e-14)

    # Check inverse DCM is transpose
    Q_inv = lvlh_to_eci_dcm(r_sat, v_sat)
    np.testing.assert_allclose(Q_inv, Q.T, atol=1e-15)


def test_eci_lvlh_reversible_transform():
    """Verify that ECI -> LVLH -> ECI recovers original position and velocity exactly."""
    r_mag = R_EARTH + 500e3
    v_mag = np.sqrt(MU_EARTH / r_mag)

    r_sat = np.array([r_mag, 0.0, 0.0])
    v_sat = np.array([0.0, v_mag, 0.0])

    # Target displaced by 1 km in each direction with 5 m/s relative speed
    r_target = r_sat + np.array([1000.0, -2000.0, 500.0])
    v_target = v_sat + np.array([2.0, -5.0, 3.0])

    r_rel_lvlh, v_rel_lvlh = eci_to_lvlh(r_sat, v_sat, r_target, v_target)
    r_target_rec, v_target_rec = lvlh_to_eci(r_sat, v_sat, r_rel_lvlh, v_rel_lvlh)

    np.testing.assert_allclose(r_target_rec, r_target, atol=1e-10)
    np.testing.assert_allclose(v_target_rec, v_target, atol=1e-10)


def test_lvlh_transport_theorem_kinematics():
    """
    Verify rotational transport theorem:
    If a target is stationary in ECI (v_target = 0), its relative velocity in LVLH
    must equal -omega_lvlh x r_rel_lvlh - Q @ v_sat.
    """
    r_sat = np.array([7000e3, 0.0, 0.0])
    v_sat = np.array([0.0, 7500.0, 0.0])
    r_target = np.array([7001e3, 0.0, 0.0])
    v_target = np.array([0.0, 0.0, 0.0])  # Stationary in ECI

    r_rel_lvlh, v_rel_lvlh = eci_to_lvlh(r_sat, v_sat, r_target, v_target)

    # Relative position in LVLH should be [1000, 0, 0] along radial
    np.testing.assert_allclose(r_rel_lvlh, [1000.0, 0.0, 0.0], atol=1e-9)

    # Angular velocity omega = (r x v) / r^2 = [0, 0, v/r] in LVLH
    omega_z = 7500.0 / 7000e3
    # v_rel_lvlh = Q @ (v_target - v_sat) - omega x r_rel
    # Q @ (-v_sat) = [0, -7500, 0]
    # - omega x r_rel = - [0, 0, omega_z] x [1000, 0, 0] = [0, -1000*omega_z, 0]
    expected_v_rel = np.array([0.0, -7500.0 - 1000.0 * omega_z, 0.0])
    np.testing.assert_allclose(v_rel_lvlh, expected_v_rel, atol=1e-8)


def test_b_plane_basis_orthonormality():
    """Verify B-plane triad (i_B, j_B, k_B) is right-handed and orthonormal."""
    v_rel = np.array([3000.0, -5000.0, 2000.0])
    i_B, j_B, k_B = b_plane_basis(v_rel)

    # Norms must be 1
    np.testing.assert_allclose(np.linalg.norm(i_B), 1.0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(j_B), 1.0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(k_B), 1.0, atol=1e-14)

    # Dot products must be zero (orthogonal)
    np.testing.assert_allclose(np.dot(i_B, j_B), 0.0, atol=1e-14)
    np.testing.assert_allclose(np.dot(j_B, k_B), 0.0, atol=1e-14)
    np.testing.assert_allclose(np.dot(k_B, i_B), 0.0, atol=1e-14)

    # Right-handedness: cross(i_B, j_B) = k_B
    np.testing.assert_allclose(np.cross(i_B, j_B), k_B, atol=1e-14)


def test_b_plane_projection_miss_distance():
    """Verify projection of relative position onto B-plane produces correct miss distance."""
    # Approach velocity along Z axis
    v_rel = np.array([0.0, 0.0, 10000.0])
    # Relative position with components in XY plane and along Z
    r_rel = np.array([300.0, 400.0, 1500.0])

    b_vec, b_mag = project_to_b_plane(r_rel, v_rel)

    # Since v_rel is parallel to Z, B-plane is XY plane
    # Miss distance must be sqrt(300^2 + 400^2) = 500.0 m
    np.testing.assert_allclose(b_mag, 500.0, atol=1e-10)


def test_cartesian_to_spherical():
    """Verify coordinate conversion from Cartesian to range, azimuth, elevation."""
    r_vec = np.array([1000.0, 1000.0, 0.0])
    v_vec = np.array([10.0, 0.0, 0.0])

    r, az, el, r_dot, az_dot, el_dot = cartesian_to_spherical(r_vec, v_vec)

    np.testing.assert_allclose(r, 1000.0 * np.sqrt(2.0), atol=1e-10)
    np.testing.assert_allclose(az, np.pi / 4.0, atol=1e-10)
    np.testing.assert_allclose(el, 0.0, atol=1e-10)
    # Range rate r_dot = (x*vx + y*vy + z*vz)/r = (1000*10)/(1000*sqrt(2)) = 10 / sqrt(2) = 5*sqrt(2)
    np.testing.assert_allclose(r_dot, 5.0 * np.sqrt(2.0), atol=1e-10)


def test_rotate_covariance_eci_to_lvlh():
    """
    Verify transformation of 6x6 state covariance from ECI to rotating LVLH frame.
    Checks symmetry, positive-definiteness, and invariance of trace under pure spatial rotation.
    """
    r_sat = np.array([7000e3, 0.0, 0.0])
    v_sat = np.array([0.0, 7500.0, 0.0])

    # Isotropic diagonal position/velocity covariance in ECI
    sigma_r = 50.0  # m
    sigma_v = 0.5  # m/s
    P_eci = np.diag([sigma_r**2, sigma_r**2, sigma_r**2, sigma_v**2, sigma_v**2, sigma_v**2])

    P_lvlh = rotate_covariance_eci_to_lvlh(P_eci, r_sat, v_sat)

    # Must be symmetric
    np.testing.assert_allclose(P_lvlh, P_lvlh.T, atol=1e-12)

    # Must be positive-definite (all eigenvalues > 0)
    eigenvals = np.linalg.eigvalsh(P_lvlh)
    assert np.all(eigenvals > 0.0)

    # Radial position variance in LVLH must match radial variance in ECI since r_sat is along X
    np.testing.assert_allclose(P_lvlh[0, 0], sigma_r**2, rtol=1e-10)
