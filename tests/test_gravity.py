"""
Unit Tests for Gravitational Models and Analytical Constants of Motion.
"""

import numpy as np
import pytest

from physics.constants import MU_EARTH, R_EARTH, J2_EARTH
from physics.gravity import (
    point_mass_acceleration,
    point_mass_gravity_gradient,
    j2_perturbation_acceleration,
    total_gravitational_acceleration,
    specific_orbital_energy,
    specific_angular_momentum,
    laplace_runge_lenz_vector,
)


def test_point_mass_acceleration():
    """Verify point-mass acceleration matches analytical -mu/r^2 * r_hat."""
    r = 7000e3  # 7000 km
    r_vec = np.array([r, 0.0, 0.0])

    a = point_mass_acceleration(r_vec, mu=MU_EARTH)
    expected_mag = MU_EARTH / (r**2)

    np.testing.assert_allclose(a, [-expected_mag, 0.0, 0.0], rtol=1e-14)


def test_gravity_gradient_tensor():
    """
    Verify:
    1. Tr(G) == 0 (Laplace's equation div(g) = 0).
    2. G is symmetric (G == G.T).
    3. G matches numerical finite-difference approximation of da/dr.
    """
    r_vec = np.array([4500e3, -3200e3, 5100e3])
    G = point_mass_gravity_gradient(r_vec, mu=MU_EARTH)

    # 1. Tr(G) == 0
    np.testing.assert_allclose(np.trace(G), 0.0, atol=1e-15)

    # 2. Symmetry
    np.testing.assert_allclose(G, G.T, atol=1e-15)

    # 3. Finite difference validation
    dr = 1.0  # 1 meter step
    G_fd = np.zeros((3, 3))
    for i in range(3):
        r_plus = r_vec.copy()
        r_plus[i] += dr
        r_minus = r_vec.copy()
        r_minus[i] -= dr
        a_plus = point_mass_acceleration(r_plus, mu=MU_EARTH)
        a_minus = point_mass_acceleration(r_minus, mu=MU_EARTH)
        G_fd[:, i] = (a_plus - a_minus) / (2.0 * dr)

    np.testing.assert_allclose(G, G_fd, rtol=1e-8, atol=1e-11)


def test_j2_acceleration_symmetry_and_poles():
    """
    Verify physical behavior of J2 oblateness acceleration:
    - At the equator (z=0), a_J2 has zero Z-component and points outward/inward symmetrically.
    - At the pole (x=y=0, z=r), a_J2 has zero X and Y components and points downward.
    """
    r = 7000e3

    # Equator point
    r_eq = np.array([r, 0.0, 0.0])
    a_j2_eq = j2_perturbation_acceleration(r_eq, mu=MU_EARTH, r_body=R_EARTH, j2=J2_EARTH)
    # At equator: ax = -1.5 * mu * J2 * R^2 / r^4, ay=0, az=0
    expected_ax_eq = -1.5 * MU_EARTH * J2_EARTH * (R_EARTH**2) / (r**4)
    np.testing.assert_allclose(a_j2_eq[0], expected_ax_eq, rtol=1e-12)
    np.testing.assert_allclose(a_j2_eq[1:], [0.0, 0.0], atol=1e-15)

    # North Pole point
    r_pole = np.array([0.0, 0.0, r])
    a_j2_pole = j2_perturbation_acceleration(r_pole, mu=MU_EARTH, r_body=R_EARTH, j2=J2_EARTH)
    # At pole: z=r, az = -1.5 * mu * J2 * R^2 / r^5 * r * (3 - 5) = +3 * mu * J2 * R^2 / r^4
    # which points towards equator (negative Z)
    expected_az_pole = 3.0 * MU_EARTH * J2_EARTH * (R_EARTH**2) / (r**4)
    np.testing.assert_allclose(a_j2_pole[2], expected_az_pole, rtol=1e-12)
    np.testing.assert_allclose(a_j2_pole[:2], [0.0, 0.0], atol=1e-15)


def test_keplerian_integrals_of_motion():
    """Verify energy, angular momentum, and Laplace-Runge-Lenz eccentricity vector for circular orbit."""
    r_mag = R_EARTH + 600e3
    v_mag = np.sqrt(MU_EARTH / r_mag)

    r_vec = np.array([r_mag, 0.0, 0.0])
    v_vec = np.array([0.0, v_mag, 0.0])

    energy = specific_orbital_energy(r_vec, v_vec, mu=MU_EARTH)
    expected_energy = -MU_EARTH / (2.0 * r_mag)
    np.testing.assert_allclose(energy, expected_energy, rtol=1e-12)

    h_vec = specific_angular_momentum(r_vec, v_vec)
    expected_h = np.array([0.0, 0.0, r_mag * v_mag])
    np.testing.assert_allclose(h_vec, expected_h, rtol=1e-12)

    e_vec = laplace_runge_lenz_vector(r_vec, v_vec, mu=MU_EARTH)
    # For a circular orbit, eccentricity vector norm must be 0
    np.testing.assert_allclose(np.linalg.norm(e_vec), 0.0, atol=1e-12)


def test_j2_specific_orbital_energy_conservation():
    """
    Verify that specific orbital energy under J2 geopotential perturbation is conserved.
    Integrates an inclined orbit (a=7000 km, i=45 deg, e=0.02) over 5 orbits using DOP853.
    Relative energy drift |Delta E| / |E_0| must be < 1e-8.
    """
    from physics.integrators import integrate_orbit_adaptive

    a = 7000e3
    e = 0.02
    i = np.radians(45.0)
    r_p = a * (1.0 - e)
    v_p = np.sqrt(MU_EARTH * (2.0 / r_p - 1.0 / a))

    # State at periapsis
    r0 = np.array([r_p * np.cos(i), 0.0, r_p * np.sin(i)])
    v0 = np.array([0.0, v_p, 0.0])
    y0 = np.concatenate([r0, v0])

    period = 2.0 * np.pi * np.sqrt(a**3 / MU_EARTH)
    t_span = (0.0, 5.0 * period)

    def deriv(t, y):
        r = y[0:3]
        v = y[3:6]
        a_grav = total_gravitational_acceleration(r, include_j2=True)
        return np.concatenate([v, a_grav])

    sol = integrate_orbit_adaptive(
        deriv_fn=deriv,
        t_span=t_span,
        y0=y0,
        method="DOP853",
        rtol=1e-11,
        atol=1e-12,
    )

    all_r = sol.y[0:3, :].T
    all_v = sol.y[3:6, :].T

    e0 = specific_orbital_energy(r0, v0, include_j2=True)
    energies = np.array([
        specific_orbital_energy(r, v, include_j2=True) for r, v in zip(all_r, all_v)
    ])

    rel_drift = np.max(np.abs(energies - e0)) / np.abs(e0)
    assert rel_drift < 1e-8, f"J2 energy conservation drift too large: {rel_drift:.3e}"
