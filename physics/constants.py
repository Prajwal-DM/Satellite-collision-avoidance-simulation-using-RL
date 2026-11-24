"""
Physical and Astrodynamical Constants.
All values are strictly in SI units:
- Distance: meters (m)
- Time: seconds (s)
- Mass: kilograms (kg)
- Angles: radians (rad)
"""

# Earth gravitational parameter [m^3 / s^2] (WGS-84 / EGM96)
MU_EARTH: float = 3.986004418e14

# Earth equatorial radius [m] (WGS-84)
R_EARTH: float = 6378137.0

# Earth J2 zonal harmonic oblateness coefficient (unnormalized) [-]
J2_EARTH: float = 1.08262668e-3

# Earth angular rotation rate [rad / s] (nominal sidereal rate)
OMEGA_EARTH: float = 7.2921159e-5

# Standard gravitational acceleration at Earth sea level [m / s^2]
G0: float = 9.80665

# Speed of light in vacuum [m / s]
SPEED_OF_LIGHT: float = 299792458.0

# Solar gravitational parameter [m^3 / s^2]
MU_SUN: float = 1.32712440018e20

# Astronomical Unit (mean Sun-Earth distance) [m]
ASTRONOMICAL_UNIT: float = 1.495978707e11

# Solar radiation pressure at 1 AU [N / m^2]
SOLAR_FLUX_1AU: float = 1361.0  # W / m^2
P_SOLAR_1AU: float = SOLAR_FLUX_1AU / SPEED_OF_LIGHT  # ~4.54e-6 N / m^2

# Atmospheric reference values (US Standard Atmosphere / Jacchia-Roberts profile from 0 to 1000 km)
# Computed with continuous piecewise scale heights H = (h1 - h0) / ln(rho0 / rho1)
# Reference altitude h_base [m], reference density rho_base [kg / m^3], scale height H [m]
ATMOSPHERE_TABLE = [
    # (h_base [m], rho_base [kg/m^3], scale_height [m])
    (0.0, 1.225, 7310.3),
    (25000.0, 4.008e-2, 6822.7),
    (50000.0, 1.027e-3, 7393.5),
    (75000.0, 3.492e-5, 6050.1),
    (100000.0, 5.604e-7, 6389.0),
    (120000.0, 2.449e-8, 12156.5),
    (150000.0, 2.076e-9, 24908.5),
    (200000.0, 2.789e-10, 40894.3),
    (300000.0, 2.418e-11, 53462.8),
    (400000.0, 3.725e-12, 59649.2),
    (500000.0, 6.967e-13, 63821.7),
    (600000.0, 1.454e-13, 71834.5),
    (700000.0, 3.614e-14, 88667.3),
    (800000.0, 1.170e-14, 124639.5),
    (900000.0, 5.245e-15, 258241.9),
    (1000000.0, 3.561e-15, 268000.0),
]
