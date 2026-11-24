"""
Covariance Propagation to TCA, B-Plane Encounter Projection, and Uncertainty Geometry.

All calculations use SI units:
- Distance / Miss Distance: m
- Variance: m^2
- Angles: radians (rad)
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from physics.relative_motion import cw_state_transition_matrix
from physics.frames import b_plane_basis, lvlh_to_eci_dcm, eci_to_lvlh_dcm, lvlh_to_eci, eci_to_lvlh
from physics.gravity import point_mass_acceleration
from scipy.integrate import solve_ivp


@dataclass
class BPlaneEncounterGeometry:
    """Detailed geometric parameters of the encounter in the B-plane."""
    tca_seconds: float
    time_to_tca_seconds: float
    miss_vector_b: np.ndarray  # [b_xi, b_zeta] in B-plane [m]
    miss_distance_m: float  # ||b|| [m]
    covariance_2x2: np.ndarray  # 2x2 B-plane positional covariance C_B [m^2]
    sigma_semi_major_m: float  # 1-sigma semi-major axis sigma_a [m]
    sigma_semi_minor_m: float  # 1-sigma semi-minor axis sigma_b [m]
    orientation_angle_rad: float  # Rotation angle psi of ellipse [rad]
    relative_speed_mps: float  # ||v_rel|| at TCA [m/s]


def propagate_covariance_to_tca(
    P_current_6x6: np.ndarray,
    tau_to_tca: float,
    mean_motion_rad_s: float,
    q_acc_density: float = 1e-6,
    r_sat_eci: Optional[np.ndarray] = None,
    v_sat_eci: Optional[np.ndarray] = None,
    x_rel_lvlh: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Propagates 6x6 relative state covariance matrix to Time of Closest Approach (TCA).

    For short horizons (tau <= 120 s), uses analytical Clohessy-Wiltshire (CW) STM.
    For longer horizons (tau > 120 s), uses full nonlinear Keplerian orbital STM
    to eliminate Keplerian curvature and secular drift errors (resolving DEF-06).

    P_TCA = Phi(tau) @ P_current @ Phi(tau)^T + Q(tau)

    Args:
        P_current_6x6: Current 6x6 covariance matrix in LVLH [(m, m/s)^2]
        tau_to_tca: Time to TCA tau = t_TCA - t_current [s]
        mean_motion_rad_s: Chief orbital mean motion n [rad/s]
        q_acc_density: Continuous acceleration process noise density [m^2 / s^3]
        r_sat_eci: Optional satellite position in ECI for nonlinear propagation [m]
        v_sat_eci: Optional satellite velocity in ECI for nonlinear propagation [m/s]
        x_rel_lvlh: Optional relative state [r_rel, v_rel] in LVLH [m, m/s]

    Returns:
        P_tca_6x6: Propagated 6x6 covariance at TCA
    """
    if tau_to_tca <= 0.0:
        return P_current_6x6.copy()

    # Determine whether to use nonlinear orbital STM
    use_nonlinear = (
        tau_to_tca > 120.0
        and r_sat_eci is not None
        and v_sat_eci is not None
        and x_rel_lvlh is not None
    )

    if use_nonlinear:
        def two_body(t, y):
            r = y[0:3]
            v = y[3:6]
            return np.concatenate([v, point_mass_acceleration(r)])

        # Satellite final state at TCA
        sol_sat = solve_ivp(
            two_body,
            (0.0, tau_to_tca),
            np.concatenate([r_sat_eci, v_sat_eci]),
            method="RK45",
            rtol=1e-6,
            atol=1e-8,
        )
        r_sat_f = sol_sat.y[0:3, -1]
        v_sat_f = sol_sat.y[3:6, -1]

        deltas = [1.0, 1.0, 1.0, 0.01, 0.01, 0.01]
        Phi = np.zeros((6, 6))

        for j in range(6):
            dx = np.zeros(6)
            dx[j] = deltas[j]

            # Positive perturbation
            r_ast_p, v_ast_p = lvlh_to_eci(r_sat_eci, v_sat_eci, x_rel_lvlh[0:3] + dx[0:3], x_rel_lvlh[3:6] + dx[3:6])
            sol_p = solve_ivp(two_body, (0.0, tau_to_tca), np.concatenate([r_ast_p, v_ast_p]), method="RK45", rtol=1e-6, atol=1e-8)
            rp_f, vp_f = eci_to_lvlh(r_sat_f, v_sat_f, sol_p.y[0:3, -1], sol_p.y[3:6, -1])

            # Negative perturbation
            r_ast_m, v_ast_m = lvlh_to_eci(r_sat_eci, v_sat_eci, x_rel_lvlh[0:3] - dx[0:3], x_rel_lvlh[3:6] - dx[3:6])
            sol_m = solve_ivp(two_body, (0.0, tau_to_tca), np.concatenate([r_ast_m, v_ast_m]), method="RK45", rtol=1e-6, atol=1e-8)
            rm_f, vm_f = eci_to_lvlh(r_sat_f, v_sat_f, sol_m.y[0:3, -1], sol_m.y[3:6, -1])

            Phi[:, j] = np.concatenate([rp_f - rm_f, vp_f - vm_f]) / (2.0 * deltas[j])
    else:
        Phi = cw_state_transition_matrix(tau_to_tca, mean_motion_rad_s)

    # Process noise Q(tau)
    I3 = np.eye(3)
    Q = np.zeros((6, 6))
    Q[0:3, 0:3] = (tau_to_tca**3 / 3.0) * q_acc_density * I3
    Q[0:3, 3:6] = (tau_to_tca**2 / 2.0) * q_acc_density * I3
    Q[3:6, 0:3] = (tau_to_tca**2 / 2.0) * q_acc_density * I3
    Q[3:6, 3:6] = tau_to_tca * q_acc_density * I3

    P_tca = Phi @ P_current_6x6 @ Phi.T + Q
    P_tca = 0.5 * (P_tca + P_tca.T)
    return P_tca


def project_covariance_to_b_plane(
    r_rel_lvlh: np.ndarray,
    v_rel_lvlh: np.ndarray,
    P_pos_3x3: np.ndarray,
    tca_seconds: float = 0.0,
    time_to_tca_seconds: float = 0.0,
    ref_pole_lvlh: np.ndarray = np.array([0.0, 0.0, 1.0]),
) -> BPlaneEncounterGeometry:
    """
    Projects 3x3 positional covariance and relative position onto the 2D B-plane.

    Args:
        r_rel_lvlh: Estimated relative position at TCA in LVLH [m], shape (3,)
        v_rel_lvlh: Estimated relative velocity at TCA in LVLH [m/s], shape (3,)
        P_pos_3x3: 3x3 positional covariance matrix at TCA in LVLH [m^2]
        tca_seconds: Epoch of TCA [s]
        time_to_tca_seconds: Remaining time until TCA [s]
        ref_pole_lvlh: Reference pole for B-plane basis, default [0, 0, 1]

    Returns:
        BPlaneEncounterGeometry dataclass containing projected quantities.
    """
    v_rel_norm = float(np.linalg.norm(v_rel_lvlh))
    if v_rel_norm < 1e-6:
        raise ValueError("Relative velocity is zero; B-plane cannot be defined.")

    # Compute B-plane orthonormal triad (i_B, j_B, k_B)
    i_B, j_B, k_B = b_plane_basis(v_rel_lvlh, ref_pole_eci=ref_pole_lvlh)

    # Projection matrix M_B (2x3)
    M_B = np.vstack([i_B, j_B])

    # 2D miss distance vector in B-plane
    b_vec = M_B @ r_rel_lvlh
    miss_distance = float(np.linalg.norm(b_vec))

    # 2D B-plane covariance: C_B = M_B @ P_pos @ M_B^T (2x2)
    C_B = M_B @ P_pos_3x3 @ M_B.T
    C_B = 0.5 * (C_B + C_B.T)

    # Eigendecomposition of C_B
    eigenvals, eigenvecs = np.linalg.eigh(C_B)
    # Sort eigenvalues descending (lambda_1 >= lambda_2 >= 0)
    idx_sort = np.argsort(eigenvals)[::-1]
    lambda_1 = max(1e-12, float(eigenvals[idx_sort[0]]))
    lambda_2 = max(1e-12, float(eigenvals[idx_sort[1]]))
    vec_major = eigenvecs[:, idx_sort[0]]

    sigma_a = np.sqrt(lambda_1)
    sigma_b = np.sqrt(lambda_2)
    orientation_psi = float(np.arctan2(vec_major[1], vec_major[0]))

    return BPlaneEncounterGeometry(
        tca_seconds=tca_seconds,
        time_to_tca_seconds=time_to_tca_seconds,
        miss_vector_b=b_vec,
        miss_distance_m=miss_distance,
        covariance_2x2=C_B,
        sigma_semi_major_m=sigma_a,
        sigma_semi_minor_m=sigma_b,
        orientation_angle_rad=orientation_psi,
        relative_speed_mps=v_rel_norm,
    )
