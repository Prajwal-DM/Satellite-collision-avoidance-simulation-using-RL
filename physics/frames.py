"""
Coordinate Reference Frames and Geometric Transformations.

Frames Supported:
1. Earth-Centered Inertial (ECI, J2000):
   - Cartesian frame [X, Y, Z] with origin at Earth center of mass.
   - Units: meters (m) and meters per second (m/s).
2. Satellite Local-Vertical / Local-Horizontal (LVLH / RTN):
   - Origin at satellite center of mass.
   - Basis:
     * R (Radial): along position vector away from Earth center, e_r = r / |r|
     * T (Along-track / In-track): e_theta = e_h x e_r (in direction of orbital velocity for circular orbit)
     * N (Cross-track / Normal): along orbital angular momentum, e_h = (r x v) / |r x v|
   - Units: meters (m) and meters per second (m/s).
3. Encounter Frame / B-Plane (Target-relative, plane perpendicular to relative velocity):
   - k_B: aligned with v_rel / |v_rel|
   - i_B: perpendicular to v_rel and reference pole (e.g. Earth rotation axis or orbit normal)
   - j_B: completes right-handed system (j_B = k_B x i_B)
   - Units: meters (m).

All angular quantities in radians (rad), distances in meters (m), velocities in m/s.
"""

from typing import Tuple
import numpy as np


def eci_to_lvlh_dcm(r_sat_eci: np.ndarray, v_sat_eci: np.ndarray) -> np.ndarray:
    """
    Computes the Direction Cosine Matrix (DCM) from ECI to satellite LVLH/RTN frame.

    Args:
        r_sat_eci: Satellite position in ECI [m], shape (3,)
        v_sat_eci: Satellite velocity in ECI [m/s], shape (3,)

    Returns:
        Q: 3x3 rotation matrix such that v_lvlh = Q @ v_eci.
           Rows of Q are the unit vectors [e_r, e_theta, e_h] expressed in ECI.
    """
    r_norm = np.linalg.norm(r_sat_eci)
    if r_norm < 1.0:
        raise ValueError(f"Satellite position norm too small: {r_norm} m")

    # Radial unit vector (R)
    e_r = r_sat_eci / r_norm

    # Angular momentum vector and unit normal (N)
    h_vec = np.cross(r_sat_eci, v_sat_eci)
    h_norm = np.linalg.norm(h_vec)
    if h_norm < 1e-6:
        raise ValueError("Orbital angular momentum near zero (rectilinear trajectory).")
    e_h = h_vec / h_norm

    # Along-track unit vector (T) completing right-handed triad
    e_theta = np.cross(e_h, e_r)
    e_theta /= np.linalg.norm(e_theta)

    # DCM Q: rows are the LVLH basis vectors in ECI coordinates
    Q = np.vstack([e_r, e_theta, e_h])
    return Q


def lvlh_to_eci_dcm(r_sat_eci: np.ndarray, v_sat_eci: np.ndarray) -> np.ndarray:
    """
    Computes the DCM from satellite LVLH to ECI (transpose of eci_to_lvlh_dcm).
    """
    return eci_to_lvlh_dcm(r_sat_eci, v_sat_eci).T


def eci_to_lvlh(
    r_sat_eci: np.ndarray,
    v_sat_eci: np.ndarray,
    r_target_eci: np.ndarray,
    v_target_eci: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transforms target state from ECI to satellite-centered rotating LVLH frame.

    Includes the rotational transport theorem velocity correction:
        v_rel_lvlh = Q @ (v_target_eci - v_sat_eci) - omega_lvlh x r_rel_lvlh
    where omega_lvlh is the angular velocity of the LVLH frame with respect to ECI.

    Args:
        r_sat_eci: Satellite position in ECI [m], shape (3,)
        v_sat_eci: Satellite velocity in ECI [m/s], shape (3,)
        r_target_eci: Target position in ECI [m], shape (3,)
        v_target_eci: Target velocity in ECI [m/s], shape (3,)

    Returns:
        r_rel_lvlh: Relative position in LVLH [m], shape (3,)
        v_rel_lvlh: Relative velocity in LVLH [m/s], shape (3,)
    """
    Q = eci_to_lvlh_dcm(r_sat_eci, v_sat_eci)

    # Relative position in ECI and transform to LVLH
    dr_eci = r_target_eci - r_sat_eci
    r_rel_lvlh = Q @ dr_eci

    # Angular velocity of LVLH frame in ECI: omega = (r x v) / (r . r)
    r_norm_sq = np.dot(r_sat_eci, r_sat_eci)
    h_vec = np.cross(r_sat_eci, v_sat_eci)
    omega_eci = h_vec / r_norm_sq

    # Express omega in LVLH: omega_lvlh = Q @ omega_eci = [0, 0, |h| / r^2]^T
    omega_lvlh = Q @ omega_eci

    # Relative velocity: dr_dt_inertial transformed, minus transport term (omega x r)
    dv_eci = v_target_eci - v_sat_eci
    v_rel_lvlh = Q @ dv_eci - np.cross(omega_lvlh, r_rel_lvlh)

    return r_rel_lvlh, v_rel_lvlh


def lvlh_to_eci(
    r_sat_eci: np.ndarray,
    v_sat_eci: np.ndarray,
    r_rel_lvlh: np.ndarray,
    v_rel_lvlh: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transforms relative state from satellite LVLH back to target inertial state in ECI.

    Args:
        r_sat_eci: Satellite position in ECI [m], shape (3,)
        v_sat_eci: Satellite velocity in ECI [m/s], shape (3,)
        r_rel_lvlh: Relative position in LVLH [m], shape (3,)
        v_rel_lvlh: Relative velocity in LVLH [m/s], shape (3,)

    Returns:
        r_target_eci: Target position in ECI [m], shape (3,)
        v_target_eci: Target velocity in ECI [m/s], shape (3,)
    """
    Q = eci_to_lvlh_dcm(r_sat_eci, v_sat_eci)
    Q_inv = Q.T

    # Angular velocity in LVLH
    r_norm_sq = np.dot(r_sat_eci, r_sat_eci)
    h_vec = np.cross(r_sat_eci, v_sat_eci)
    omega_eci = h_vec / r_norm_sq
    omega_lvlh = Q @ omega_eci

    # Position in ECI
    dr_eci = Q_inv @ r_rel_lvlh
    r_target_eci = r_sat_eci + dr_eci

    # Velocity in ECI: dv_eci = Q_inv @ (v_rel_lvlh + omega_lvlh x r_rel_lvlh)
    dv_lvlh_inertial = v_rel_lvlh + np.cross(omega_lvlh, r_rel_lvlh)
    dv_eci = Q_inv @ dv_lvlh_inertial
    v_target_eci = v_sat_eci + dv_eci

    return r_target_eci, v_target_eci


def rotate_covariance_eci_to_lvlh(
    P_eci_6x6: np.ndarray,
    r_sat_eci: np.ndarray,
    v_sat_eci: np.ndarray,
) -> np.ndarray:
    """
    Rotates a 6x6 state covariance matrix from ECI to LVLH frame.

    Let x_lvlh = T @ x_eci.
    Since delta_r_lvlh = Q @ delta_r_eci,
    and delta_v_lvlh = Q @ delta_v_eci - [omega_lvlh]_x @ Q @ delta_r_eci,
    the full 6x6 transformation Jacobian J is:
        J = [[Q, 0],
             [-[omega_lvlh]_x @ Q, Q]]
    Then P_lvlh = J @ P_eci @ J^T.

    Args:
        P_eci_6x6: 6x6 covariance matrix in ECI [(m, m/s)^2]
        r_sat_eci: Satellite position in ECI [m]
        v_sat_eci: Satellite velocity in ECI [m/s]

    Returns:
        P_lvlh_6x6: 6x6 covariance matrix in LVLH
    """
    Q = eci_to_lvlh_dcm(r_sat_eci, v_sat_eci)
    r_norm_sq = np.dot(r_sat_eci, r_sat_eci)
    h_vec = np.cross(r_sat_eci, v_sat_eci)
    omega_lvlh = Q @ (h_vec / r_norm_sq)

    # Skew-symmetric cross product matrix of omega_lvlh
    omega_cross = np.array([
        [0.0, -omega_lvlh[2], omega_lvlh[1]],
        [omega_lvlh[2], 0.0, -omega_lvlh[0]],
        [-omega_lvlh[1], omega_lvlh[0], 0.0],
    ])

    J = np.zeros((6, 6))
    J[0:3, 0:3] = Q
    J[3:6, 0:3] = -omega_cross @ Q
    J[3:6, 3:6] = Q

    return J @ P_eci_6x6 @ J.T


def b_plane_basis(
    v_rel_eci: np.ndarray,
    ref_pole_eci: np.ndarray = np.array([0.0, 0.0, 1.0]),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs an orthonormal basis (i_B, j_B, k_B) for the encounter B-plane.

    The B-plane is the plane perpendicular to the relative approach velocity vector (k_B).
    - k_B: Unit vector along relative velocity v_rel (asteroid relative to satellite)
    - i_B: Perpendicular to k_B and reference pole (e.g., Earth rotation pole Z_ECI)
           i_B = (k_B x ref_pole) / |k_B x ref_pole|
    - j_B: Completes right-handed system: j_B = k_B x i_B

    Args:
        v_rel_eci: Relative velocity vector in ECI [m/s], shape (3,)
        ref_pole_eci: Reference pole direction in ECI, default Earth North [0, 0, 1]

    Returns:
        (i_B, j_B, k_B): Triad of unit vectors spanning encounter coordinates.
    """
    v_norm = np.linalg.norm(v_rel_eci)
    if v_norm < 1e-6:
        raise ValueError("Relative velocity is zero; B-plane is undefined.")

    k_B = v_rel_eci / v_norm

    # Check for singularity (k_B parallel to ref_pole)
    cross_pole = np.cross(k_B, ref_pole_eci)
    cross_norm = np.linalg.norm(cross_pole)
    if cross_norm < 1e-4:
        # Fall back to alternative reference pole (e.g. X axis)
        ref_pole_eci = np.array([1.0, 0.0, 0.0])
        cross_pole = np.cross(k_B, ref_pole_eci)
        cross_norm = np.linalg.norm(cross_pole)

    i_B = cross_pole / cross_norm
    j_B = np.cross(k_B, i_B)
    j_B /= np.linalg.norm(j_B)

    return i_B, j_B, k_B


def project_to_b_plane(
    r_rel_eci: np.ndarray,
    v_rel_eci: np.ndarray,
    ref_pole_eci: np.ndarray = np.array([0.0, 0.0, 1.0]),
) -> Tuple[np.ndarray, float]:
    """
    Projects relative position vector onto the 2D B-plane.

    Args:
        r_rel_eci: Relative position vector at TCA in ECI [m], shape (3,)
        v_rel_eci: Relative velocity vector at TCA in ECI [m/s], shape (3,)
        ref_pole_eci: Reference pole direction

    Returns:
        b_vec: 2D vector [b_xi, b_zeta] in B-plane coordinates [m]
        b_mag: Miss distance magnitude ||b_vec|| [m]
    """
    i_B, j_B, _ = b_plane_basis(v_rel_eci, ref_pole_eci)
    b_xi = float(np.dot(r_rel_eci, i_B))
    b_zeta = float(np.dot(r_rel_eci, j_B))
    b_vec = np.array([b_xi, b_zeta])
    b_mag = float(np.linalg.norm(b_vec))
    return b_vec, b_mag


def cartesian_to_spherical(
    r_vec: np.ndarray,
    v_vec: np.ndarray = np.zeros(3),
) -> Tuple[float, float, float, float, float, float]:
    """
    Converts Cartesian relative state [x, y, z, vx, vy, vz] to spherical coordinates:
    range, azimuth, elevation, and their time rates.

    Definition:
        r = sqrt(x^2 + y^2 + z^2)
        azimuth (alpha) = atan2(y, x) in [-pi, pi]
        elevation (beta) = asin(z / r) in [-pi/2, pi/2]
        r_dot = (x*vx + y*vy + z*vz) / r
        alpha_dot = (x*vy - y*vx) / (x^2 + y^2)
        beta_dot = (vz*r - z*r_dot) / (r * sqrt(x^2 + y^2))

    Returns:
        (range [m], azimuth [rad], elevation [rad],
         range_rate [m/s], azimuth_rate [rad/s], elevation_rate [rad/s])
    """
    x, y, z = r_vec
    vx, vy, vz = v_vec

    rho_sq = x**2 + y**2
    r = np.sqrt(rho_sq + z**2)
    if r < 1e-9:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    rho = np.sqrt(rho_sq)
    azimuth = float(np.arctan2(y, x))
    elevation = float(np.arcsin(np.clip(z / r, -1.0, 1.0)))

    r_dot = float((x * vx + y * vy + z * vz) / r)

    if rho_sq > 1e-12:
        alpha_dot = float((x * vy - y * vx) / rho_sq)
        beta_dot = float((vz * rho - (x * vx + y * vy) * z / rho) / (r**2))
    else:
        alpha_dot = 0.0
        beta_dot = 0.0

    return r, azimuth, elevation, r_dot, alpha_dot, beta_dot
