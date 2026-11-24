"""
Unit Tests for Non-Gravitational Orbital Perturbations: Atmospheric Density, Drag, and Solar Radiation Pressure.
"""

import numpy as np
import pytest

from physics.constants import R_EARTH, OMEGA_EARTH, P_SOLAR_1AU, ASTRONOMICAL_UNIT
from physics.perturbations import (
    atmospheric_density,
    atmospheric_drag_acceleration,
    solar_radiation_pressure_acceleration,
)


def test_atmospheric_density_continuity_and_monotonicity():
    """
    Verify that atmospheric density is strictly positive, monotonically decreasing with altitude,
    and has no discontinuities across layer boundaries (especially around 200 km).
    """
    altitudes = np.linspace(0.0, 800000.0, 801)  # 0 to 800 km in 1 km steps
    densities = np.array([atmospheric_density(h) for h in altitudes])

    # Must be strictly positive
    assert np.all(densities > 0.0)

    # Must be monotonically decreasing: rho(h + dh) < rho(h)
    diffs = np.diff(densities)
    assert np.all(diffs <= 0.0), "Density is not monotonically decreasing!"

    # Check continuity across 200 km threshold:
    # Ratio between rho(199 km) and rho(200 km) should be close to exp(1000 / 37500) ~ 1.027
    rho_199 = atmospheric_density(199000.0)
    rho_200 = atmospheric_density(200000.0)
    ratio_200 = rho_199 / rho_200
    assert 1.0 < ratio_200 < 1.05, f"Discontinuity detected at 200 km: ratio = {ratio_200}"

    # Check sea level value
    np.testing.assert_allclose(atmospheric_density(0.0), 1.225, rtol=1e-5)


def test_atmospheric_drag_direction_and_earth_rotation():
    """
    Verify aerodynamic drag opposes relative wind velocity, taking into account Earth rotation.
    For an equatorial prograde satellite, relative velocity is lower than inertial velocity:
        v_rel = v_eci - omega x r
    """
    altitude = 400000.0  # 400 km
    r_mag = R_EARTH + altitude
    v_inertial = 7670.0  # ~ circular speed at 400 km

    # Satellite at equator moving eastward (prograde along Y)
    r_eci = np.array([r_mag, 0.0, 0.0])
    v_eci = np.array([0.0, v_inertial, 0.0])

    mass = 500.0
    area = 4.0
    c_d = 2.2

    a_drag = atmospheric_drag_acceleration(r_eci, v_eci, mass, area, c_d)

    # Atmosphere speed v_atm = omega_earth * r_mag along +Y
    v_atm = OMEGA_EARTH * r_mag
    v_rel_expected = v_inertial - v_atm

    # Drag must point along -Y (opposing relative wind)
    assert a_drag[1] < 0.0
    assert a_drag[0] == 0.0
    assert a_drag[2] == 0.0

    rho = atmospheric_density(altitude)
    expected_drag_mag = 0.5 * c_d * (area / mass) * rho * (v_rel_expected**2)
    np.testing.assert_allclose(abs(a_drag[1]), expected_drag_mag, rtol=1e-10)


def test_solar_radiation_pressure_and_cylindrical_shadow():
    """
    Verify Solar Radiation Pressure:
    - Points away from the Sun in daylight.
    - Zero acceleration when spacecraft enters Earth's cylindrical umbra.
    """
    mass = 500.0
    area = 4.0
    c_r = 1.3
    sun_pos = np.array([ASTRONOMICAL_UNIT, 0.0, 0.0])

    # 1. Daylight: Spacecraft between Earth and Sun (x > 0)
    r_daylight = np.array([7000e3, 0.0, 0.0])
    a_srp_day = solar_radiation_pressure_acceleration(r_daylight, mass, area, c_r, sun_pos)
    # Directed away from Sun (along -X)
    assert a_srp_day[0] < 0.0
    expected_mag = P_SOLAR_1AU * c_r * (area / mass)
    np.testing.assert_allclose(abs(a_srp_day[0]), expected_mag, rtol=1e-3)

    # 2. Eclipse: Spacecraft in Earth umbra (x < 0 and perp distance < R_EARTH)
    r_eclipse = np.array([-7000e3, 1000e3, 0.0])  # Behind Earth, perp dist = 1000 km < R_EARTH
    a_srp_ecl = solar_radiation_pressure_acceleration(r_eclipse, mass, area, c_r, sun_pos)
    np.testing.assert_allclose(a_srp_ecl, np.zeros(3), atol=1e-15)

    # 3. Daylight behind Earth but outside shadow (perp dist > R_EARTH)
    r_outside_shadow = np.array([-7000e3, 8000e3, 0.0])  # perp dist = 8000 km > R_EARTH
    a_srp_out = solar_radiation_pressure_acceleration(r_outside_shadow, mass, area, c_r, sun_pos)
    assert np.linalg.norm(a_srp_out) > 0.0
