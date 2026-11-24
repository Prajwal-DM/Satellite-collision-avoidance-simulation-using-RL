"""
Unit Tests for Coupled System Propagator: Orbital Encounter, TCA Detection, and J2 Secular Drift.
"""

import numpy as np
import pytest

from physics.constants import MU_EARTH, R_EARTH, J2_EARTH
from physics.thruster import ThrusterModel
from physics.system_propagator import SystemPropagator
from physics.frames import lvlh_to_eci, project_to_b_plane
from physics.integrators import integrate_orbit_adaptive


def test_j2_nodal_precession_secular_drift():
    """
    Verify analytical secular rate of Right Ascension of Ascending Node (RAAN) due to J2:
    Omega_dot = - (3/2) * J2 * (R_earth / p)^2 * n * cos(i)
    """
    a = 7000e3
    i = np.radians(45.0)  # 45 deg inclination
    e = 0.0
    p = a * (1.0 - e**2)
    n = np.sqrt(MU_EARTH / (a**3))
    period = 2.0 * np.pi / n

    # Analytical J2 nodal precession rate [rad / s]
    omega_dot_analytical = -1.5 * J2_EARTH * ((R_EARTH / p) ** 2) * n * np.cos(i)

    # Initial state at ascending node (theta = 0)
    # r = [a, 0, 0]
    # v = [0, v*cos(i), v*sin(i)]
    v_circ = np.sqrt(MU_EARTH / a)
    r0 = np.array([a, 0.0, 0.0])
    v0 = np.array([0.0, v_circ * np.cos(i), v_circ * np.sin(i)])

    thruster = ThrusterModel()
    propagator = SystemPropagator(
        thruster=thruster,
        include_j2=True,
        include_drag=False,
        include_srp=False,
    )

    # Propagate for 5 orbits
    n_orbits = 5
    t_total = n_orbits * period
    y0 = np.concatenate([r0, v0, [500.0], r0 + 1e6, v0])

    t = 0.0
    dt = 30.0
    y = y0.copy()
    while t < t_total:
        step_dt = min(dt, t_total - t)
        t, y, _ = propagator.step(t, step_dt, y)

    # Evaluate angular momentum vector direction at end of 5 orbits
    r_final = y[0:3]
    v_final = y[3:6]
    h_final = np.cross(r_final, v_final)
    h0 = np.cross(r0, v0)

    # RAAN is angle of ascending node: Omega = atan2(h_x, -h_y)
    raan_0 = np.arctan2(h0[0], -h0[1])
    raan_final = np.arctan2(h_final[0], -h_final[1])
    delta_raan = raan_final - raan_0

    expected_delta_raan = omega_dot_analytical * t_total

    # Secular precession rate should match within 0.5%
    rel_diff = abs(delta_raan - expected_delta_raan) / abs(expected_delta_raan)
    assert rel_diff < 0.005, f"J2 nodal precession discrepancy: {rel_diff * 100:.2f}%"


def test_system_propagator_tca_and_miss_distance():
    """
    Verify TCA determination and miss distance calculation for a known synthetic encounter.
    Generates exact initial conditions by defining encounter geometry at TCA (t=50s)
    with r_rel . v_rel = 0, and back-propagating to t=0.
    """
    r_c = 7000e3
    v_c = np.sqrt(MU_EARTH / r_c)
    t_tca_target = 50.0

    # Satellite state at TCA
    r_sat_tca = np.array([r_c, 0.0, 0.0])
    v_sat_tca = np.array([0.0, v_c, 0.0])

    # Target placed at exact miss distance 150 m in Z (out-of-plane)
    # with relative crossing velocity 1000 m/s along Y: r_rel . v_rel = 0
    r_ast_tca = r_sat_tca + np.array([0.0, 0.0, 150.0])
    v_ast_tca = v_sat_tca + np.array([0.0, -1000.0, 0.0])

    thruster = ThrusterModel()
    propagator = SystemPropagator(
        thruster=thruster,
        include_j2=False,
        include_drag=False,
        include_srp=False,
    )

    # Back-propagate to t = 0 to establish exact initial conditions
    def deriv(t_sub, y_sub):
        return propagator.state_derivatives(t_sub, y_sub)

    y_tca = np.concatenate([r_sat_tca, v_sat_tca, [500.0], r_ast_tca, v_ast_tca])
    sol_back = integrate_orbit_adaptive(
        deriv_fn=deriv,
        t_span=(t_tca_target, 0.0),
        y0=y_tca,
        method="DOP853",
    )
    y_0 = sol_back.y[:, -1]

    # Propagate forward to TCA
    t_tca, miss_dist, y_found, collision = propagator.propagate_to_tca(
        t_start=0.0,
        t_max=100.0,
        y0=y_0,
    )

    # Time of closest approach must match exactly 50.0 s
    assert np.isclose(t_tca, 50.0, atol=1e-3), f"TCA discrepancy: {t_tca} s vs 50.0 s"
    # Miss distance must match exactly 150.0 m
    assert np.isclose(miss_dist, 150.0, atol=1e-2), f"Miss distance discrepancy: {miss_dist} m vs 150.0 m"
    # Combined collision radius is 2 + 5 = 7 m, so no collision
    assert collision is False
