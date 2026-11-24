"""
Gravitational Dynamics: Point-Mass Central Gravity and J2 Geopotential Oblateness.

All equations and tensors are in Earth-Centered Inertial (ECI) frame with SI units:
- Position: m
- Velocity: m/s
- Acceleration: m/s^2
- Gravitational Parameter (mu): m^3 / s^2
"""

from typing import Tuple, Optional
import numpy as np
from physics.constants import MU_EARTH, R_EARTH, J2_EARTH


def point_mass_acceleration(
    r_vec: np.ndarray,
    mu: float = MU_EARTH,
) -> np.ndarray:
    """
    Computes Newtonian two-body gravitational acceleration.

    a = - (mu / r^3) * r

    Args:
        r_vec: Position vector in inertial frame [m], shape (3,)
        mu: Gravitational parameter [m^3 / s^2]

    Returns:
        a_vec: Acceleration vector [m / s^2], shape (3,)
    """
    r_sq = float(np.dot(r_vec, r_vec))
    r = np.sqrt(r_sq)
    if r < 1.0:
        raise ValueError(f"Position vector norm too small: {r} m")
    return -(mu / (r_sq * r)) * r_vec


def point_mass_gravity_gradient(
    r_vec: np.ndarray,
    mu: float = MU_EARTH,
) -> np.ndarray:
    """
    Computes the 3x3 gravity gradient tensor G = d(a)/d(r) for point-mass gravity.

    G = - (mu / r^3) * I + (3 * mu / r^5) * (r * r^T)

    Note: Tr(G) = 0 (satisfies Laplace's equation in free space, div(g) = 0).

    Args:
        r_vec: Position vector in inertial frame [m], shape (3,)
        mu: Gravitational parameter [m^3 / s^2]

    Returns:
        G: 3x3 symmetric gravity gradient tensor [1 / s^2]
    """
    r_sq = float(np.dot(r_vec, r_vec))
    r = np.sqrt(r_sq)
    r_cube = r_sq * r
    r_fifth = r_sq * r_cube

    I3 = np.eye(3)
    outer_r = np.outer(r_vec, r_vec)
    G = -(mu / r_cube) * I3 + (3.0 * mu / r_fifth) * outer_r
    return G


def j2_perturbation_acceleration(
    r_vec: np.ndarray,
    mu: float = MU_EARTH,
    r_body: float = R_EARTH,
    j2: float = J2_EARTH,
) -> np.ndarray:
    """
    Computes gravitational acceleration due to the J2 zonal oblateness harmonic.

    Equations:
        fac = (3/2) * mu * J2 * R_body^2 / r^5
        a_x = - fac * x * (1 - 5 * z^2 / r^2)
        a_y = - fac * y * (1 - 5 * z^2 / r^2)
        a_z = - fac * z * (3 - 5 * z^2 / r^2)

    Args:
        r_vec: Position vector in inertial frame [m], shape (3,)
        mu: Gravitational parameter [m^3 / s^2]
        r_body: Equatorial radius of central body [m]
        j2: Unnormalized J2 coefficient [-]

    Returns:
        a_j2: Perturbation acceleration vector [m / s^2], shape (3,)
    """
    x, y, z = r_vec
    r_sq = float(np.dot(r_vec, r_vec))
    r = np.sqrt(r_sq)
    z_sq = z * z

    z_over_r_sq = z_sq / r_sq
    fac = 1.5 * mu * j2 * (r_body**2) / (r_sq * r_sq * r)

    ax = -fac * x * (1.0 - 5.0 * z_over_r_sq)
    ay = -fac * y * (1.0 - 5.0 * z_over_r_sq)
    az = -fac * z * (3.0 - 5.0 * z_over_r_sq)

    return np.array([ax, ay, az])


def total_gravitational_acceleration(
    r_vec: np.ndarray,
    include_j2: bool = True,
    mu: float = MU_EARTH,
    r_body: float = R_EARTH,
    j2: float = J2_EARTH,
) -> np.ndarray:
    """
    Computes total gravitational acceleration (point mass + optional J2).
    """
    a_point = point_mass_acceleration(r_vec, mu=mu)
    if include_j2:
        a_j2 = j2_perturbation_acceleration(r_vec, mu=mu, r_body=r_body, j2=j2)
        return a_point + a_j2
    return a_point


def specific_orbital_energy(
    r_vec: np.ndarray,
    v_vec: np.ndarray,
    include_j2: bool = False,
    mu: float = MU_EARTH,
    r_body: float = R_EARTH,
    j2: float = J2_EARTH,
) -> float:
    """
    Computes specific orbital energy [J / kg = m^2 / s^2].

    E = 0.5 * v^2 - mu / r - U_J2(r)
    where U_J2(r) = (mu * J2 * R_body^2 / (2 * r^3)) * (3 * z^2 / r^2 - 1)
    """
    r = float(np.linalg.norm(r_vec))
    v_sq = float(np.dot(v_vec, v_vec))
    energy = 0.5 * v_sq - mu / r

    if include_j2:
        z = r_vec[2]
        u_j2 = (0.5 * mu * j2 * (r_body**2) / (r**3)) * (3.0 * (z**2) / (r**2) - 1.0)
        # Potential U = mu/r - u_j2. Energy E = 0.5*v^2 - U = 0.5*v^2 - mu/r + u_j2
        energy += u_j2

    return energy


def specific_angular_momentum(
    r_vec: np.ndarray,
    v_vec: np.ndarray,
) -> np.ndarray:
    """
    Computes specific angular momentum vector h = r x v [m^2 / s].
    """
    return np.cross(r_vec, v_vec)


def laplace_runge_lenz_vector(
    r_vec: np.ndarray,
    v_vec: np.ndarray,
    mu: float = MU_EARTH,
) -> np.ndarray:
    """
    Computes the dimensionless Laplace-Runge-Lenz (eccentricity) vector.
    e = (v x h) / mu - r / |r|

    Note: In pure Keplerian two-body motion, e is an exact constant of motion pointing
    towards periapsis, and ||e|| is the orbital eccentricity.
    """
    r = float(np.linalg.norm(r_vec))
    h = np.cross(r_vec, v_vec)
    e_vec = np.cross(v_vec, h) / mu - (r_vec / r)
    return e_vec
