"""
Non-Gravitational Orbital Perturbations: Atmospheric Drag and Solar Radiation Pressure.

All calculations use SI units:
- Position: m
- Velocity: m/s
- Acceleration: m/s^2
- Mass: kg
- Area: m^2
- Density: kg / m^3
"""

from typing import Tuple
import numpy as np
from physics.constants import (
    R_EARTH,
    OMEGA_EARTH,
    ATMOSPHERE_TABLE,
    P_SOLAR_1AU,
    ASTRONOMICAL_UNIT,
)


def atmospheric_density(altitude_m: float) -> float:
    """
    Computes atmospheric density using the standard piecewise exponential profile.
    Continuous and monotonically decreasing from sea level (0 km) up to 1000+ km.

    Args:
        altitude_m: Geodetic/spherical altitude above Earth surface h = ||r|| - R_EARTH [m]

    Returns:
        rho: Atmospheric density [kg / m^3]
    """
    if altitude_m <= 0.0:
        return float(ATMOSPHERE_TABLE[0][1])

    # Beyond 1000 km, exospheric density drops exponentially from top tier
    if altitude_m >= ATMOSPHERE_TABLE[-1][0]:
        h_base, rho_base, scale_h = ATMOSPHERE_TABLE[-1]
        return float(rho_base * np.exp(-(altitude_m - h_base) / scale_h))

    for i in range(len(ATMOSPHERE_TABLE) - 1):
        h_low, rho_low, scale_h = ATMOSPHERE_TABLE[i]
        h_high = ATMOSPHERE_TABLE[i + 1][0]
        if h_low <= altitude_m < h_high:
            return float(rho_low * np.exp(-(altitude_m - h_low) / scale_h))

    h_base, rho_base, scale_h = ATMOSPHERE_TABLE[-1]
    return float(rho_base * np.exp(-(altitude_m - h_base) / scale_h))


def atmospheric_drag_acceleration(
    r_eci: np.ndarray,
    v_eci: np.ndarray,
    mass_kg: float,
    area_m2: float,
    c_d: float = 2.2,
) -> np.ndarray:
    """
    Computes aerodynamic drag acceleration in ECI frame.

    Takes into account Earth's atmospheric co-rotation:
        v_rel_atm = v_eci - omega_earth x r_eci
        a_drag = - 0.5 * C_D * (A / m) * rho(h) * |v_rel_atm| * v_rel_atm

    Args:
        r_eci: Spacecraft position in ECI [m], shape (3,)
        v_eci: Spacecraft velocity in ECI [m/s], shape (3,)
        mass_kg: Current spacecraft mass [kg]
        area_m2: Aerodynamic cross-sectional area [m^2]
        c_d: Aerodynamic drag coefficient [-], typically 2.0 to 2.5 for satellites

    Returns:
        a_drag: Acceleration vector [m / s^2], shape (3,)
    """
    r_norm = float(np.linalg.norm(r_eci))
    altitude = r_norm - R_EARTH
    if altitude > 1000000.0 or mass_kg <= 0.0 or area_m2 <= 0.0:
        return np.zeros(3)

    rho = atmospheric_density(altitude)
    if rho <= 0.0:
        return np.zeros(3)

    # Atmosphere co-rotates with Earth: v_atm = [ -omega * y, omega * x, 0 ]
    v_atm_eci = np.array([-OMEGA_EARTH * r_eci[1], OMEGA_EARTH * r_eci[0], 0.0])
    v_rel_atm = v_eci - v_atm_eci
    v_rel_norm = float(np.linalg.norm(v_rel_atm))

    fac = -0.5 * c_d * (area_m2 / mass_kg) * rho * v_rel_norm
    return fac * v_rel_atm


def solar_radiation_pressure_acceleration(
    r_eci: np.ndarray,
    mass_kg: float,
    area_m2: float,
    c_r: float = 1.3,
    sun_position_eci: np.ndarray = np.array([ASTRONOMICAL_UNIT, 0.0, 0.0]),
) -> np.ndarray:
    """
    Computes Solar Radiation Pressure (SRP) acceleration with cylindrical Earth shadow.

    Model: Cannonball approximation
        a_srp = - nu * P_srp * C_R * (A / m) * s_hat
    where s_hat is the unit vector pointing from spacecraft towards Sun.

    Args:
        r_eci: Spacecraft position in ECI [m], shape (3,)
        mass_kg: Spacecraft mass [kg]
        area_m2: Sunlit cross-sectional area [m^2]
        c_r: Radiation pressure coefficient [-], typically 1.0 (black body) to 2.0 (mirror)
        sun_position_eci: Sun position in ECI [m], defaults to Vernal Equinox 1 AU

    Returns:
        a_srp: SRP acceleration [m / s^2], shape (3,)
    """
    if mass_kg <= 0.0 or area_m2 <= 0.0:
        return np.zeros(3)

    # Vector from spacecraft to Sun
    r_sc_to_sun = sun_position_eci - r_eci
    d_sun = float(np.linalg.norm(r_sc_to_sun))
    s_hat = r_sc_to_sun / d_sun

    # Cylindrical shadow check:
    # Projection along Sun direction: dot(r_eci, s_hat)
    proj = float(np.dot(r_eci, s_hat))
    if proj < 0.0:
        # Spacecraft is on the night side of Earth
        r_perp_sq = np.dot(r_eci, r_eci) - proj**2
        if r_perp_sq < (R_EARTH**2):
            # In Earth umbra/eclipse
            return np.zeros(3)

    # Flux scaled by inverse square distance
    p_srp = P_SOLAR_1AU * ((ASTRONOMICAL_UNIT / d_sun) ** 2)
    acc_mag = p_srp * c_r * (area_m2 / mass_kg)
    # Directed away from Sun (opposite s_hat)
    return -acc_mag * s_hat
