"""
Validation of Numerical Integrators: Energy/Momentum Conservation, Orbit Closure, and Symplectic Property.
"""

import numpy as np
import pytest

from physics.constants import MU_EARTH, R_EARTH
from physics.gravity import (
    point_mass_acceleration,
    specific_orbital_energy,
    specific_angular_momentum,
    laplace_runge_lenz_vector,
)
from physics.integrators import (
    integrate_orbit_adaptive,
    Yoshida4thSymplecticIntegrator,
)


def test_dop853_energy_and_momentum_conservation():
    """
    Integrate an eccentric LEO orbit (e=0.1, a=7000 km) for 10 full orbital revolutions
    using DOP853 with tight tolerances.
    Verify:
    - Relative energy drift |Delta E| / |E_0| < 1e-10
    - Relative angular momentum drift |Delta h| / |h_0| < 1e-10
    - Laplace-Runge-Lenz vector change ||Delta e|| < 1e-10
    """
    a = 7000e3  # Semi-major axis [m]
    e = 0.1  # Eccentricity
    r_p = a * (1.0 - e)  # Periapsis radius
    v_p = np.sqrt(MU_EARTH * (2.0 / r_p - 1.0 / a))  # Periapsis velocity

    r0 = np.array([r_p, 0.0, 0.0])
    v0 = np.array([0.0, v_p, 0.0])
    y0 = np.concatenate([r0, v0])

    e0 = specific_orbital_energy(r0, v0, mu=MU_EARTH)
    h0 = specific_angular_momentum(r0, v0)
    h0_norm = np.linalg.norm(h0)
    lrl0 = laplace_runge_lenz_vector(r0, v0, mu=MU_EARTH)

    # Orbital period T = 2*pi*sqrt(a^3/mu)
    period = 2.0 * np.pi * np.sqrt(a**3 / MU_EARTH)
    t_span = (0.0, 10.0 * period)

    def deriv(t, y):
        r = y[0:3]
        v = y[3:6]
        a_grav = point_mass_acceleration(r, mu=MU_EARTH)
        return np.concatenate([v, a_grav])

    sol = integrate_orbit_adaptive(
        deriv_fn=deriv,
        t_span=t_span,
        y0=y0,
        method="DOP853",
        rtol=1e-11,
        atol=1e-12,
        max_step=60.0,
    )

    # Evaluate energy and angular momentum across all trajectory points
    all_r = sol.y[0:3, :].T
    all_v = sol.y[3:6, :].T

    energies = np.array([specific_orbital_energy(r, v, mu=MU_EARTH) for r, v in zip(all_r, all_v)])
    delta_e_rel = np.abs(energies - e0) / np.abs(e0)
    max_e_drift = np.max(delta_e_rel)

    h_vecs = np.array([specific_angular_momentum(r, v) for r, v in zip(all_r, all_v)])
    delta_h_rel = np.linalg.norm(h_vecs - h0, axis=1) / h0_norm
    max_h_drift = np.max(delta_h_rel)

    lrl_vecs = np.array([laplace_runge_lenz_vector(r, v, mu=MU_EARTH) for r, v in zip(all_r, all_v)])
    delta_lrl = np.linalg.norm(lrl_vecs - lrl0, axis=1)
    max_lrl_drift = np.max(delta_lrl)

    assert max_e_drift < 1e-10, f"Energy drift too large: {max_e_drift:.3e}"
    assert max_h_drift < 1e-10, f"Angular momentum drift too large: {max_h_drift:.3e}"
    assert max_lrl_drift < 1e-10, f"LRL vector drift too large: {max_lrl_drift:.3e}"


def test_dop853_orbit_closure_period():
    """
    Verify exact orbit closure after 1 full period T in unperturbed two-body motion.
    Position error must be < 1 mm.
    """
    a = 6978137.0  # 600 km altitude
    period = 2.0 * np.pi * np.sqrt(a**3 / MU_EARTH)
    v_circ = np.sqrt(MU_EARTH / a)

    r0 = np.array([a, 0.0, 0.0])
    v0 = np.array([0.0, v_circ, 0.0])
    y0 = np.concatenate([r0, v0])

    def deriv(t, y):
        return np.concatenate([y[3:6], point_mass_acceleration(y[0:3], mu=MU_EARTH)])

    sol = integrate_orbit_adaptive(
        deriv_fn=deriv,
        t_span=(0.0, period),
        y0=y0,
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )

    r_final = sol.y[0:3, -1]
    v_final = sol.y[3:6, -1]

    pos_err = np.linalg.norm(r_final - r0)
    vel_err = np.linalg.norm(v_final - v0)

    assert pos_err < 1e-3, f"Position closure error: {pos_err:.4e} m (expected < 1 mm)"
    assert vel_err < 1e-6, f"Velocity closure error: {vel_err:.4e} m/s"


def test_yoshida_4th_symplectic_energy_boundedness():
    """
    Verify that 4th-order Yoshida symplectic integrator maintains strictly bounded
    energy oscillations over 30 orbits without secular dissipation.
    """
    a = 7000e3
    e = 0.05
    r_p = a * (1.0 - e)
    v_p = np.sqrt(MU_EARTH * (2.0 / r_p - 1.0 / a))

    q0 = np.array([r_p, 0.0, 0.0])
    p0 = np.array([0.0, v_p, 0.0])

    e0 = specific_orbital_energy(q0, p0, mu=MU_EARTH)
    period = 2.0 * np.pi * np.sqrt(a**3 / MU_EARTH)

    def acc_fn(q):
        return point_mass_acceleration(q, mu=MU_EARTH)

    yoshida = Yoshida4thSymplecticIntegrator(acc_fn=acc_fn)
    dt = 25.0  # 25 second fixed step
    t_span = (0.0, 30.0 * period)

    t_grid, q_traj, p_traj = yoshida.integrate(q0, p0, t_span, dt)

    energies = np.array([specific_orbital_energy(q, p, mu=MU_EARTH) for q, p in zip(q_traj, p_traj)])
    rel_errors = (energies - e0) / np.abs(e0)

    # Max energy error should be small (~ 1e-6 for 25s step)
    max_err = np.max(np.abs(rel_errors))
    assert max_err < 1e-5, f"Symplectic energy error too large: {max_err:.3e}"

    # Linear regression slope of energy error over time should be essentially zero (no secular dissipation)
    slope, _ = np.polyfit(t_grid, rel_errors, 1)
    assert abs(slope) < 1e-12, f"Secular energy drift detected in symplectic integrator: slope={slope:.3e}/s"
