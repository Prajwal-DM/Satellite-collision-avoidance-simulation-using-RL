"""
Linearized Relative Motion Models: Clohessy-Wiltshire (Hill) and Yamanaka-Ankersen.

Coordinates are defined in the satellite Local-Vertical Local-Horizontal (LVLH / RTN) frame:
- r (Radial): Along position vector away from Earth center [m]
- theta (Along-track): Along orbital direction of motion [m]
- h (Cross-track): Along angular momentum vector (out-of-plane) [m]
State vector: x_rel = [r, theta, h, r_dot, theta_dot, h_dot]^T in [m, m/s].

References:
- Clohessy, W. H., and Wiltshire, R. S., "Terminal Guidance System for Satellite Rendezvous,"
  Journal of the Aerospace Sciences, Vol. 27, No. 9, 1960.
- Yamanaka, K., and Ankersen, F., "New State Transition Matrix for Relative Motion on an
  Arbitrary Elliptic Orbit," Journal of Guidance, Control, and Dynamics, Vol. 25, No. 1, 2002.
"""

from typing import Tuple
import numpy as np
from physics.constants import MU_EARTH


def cw_state_transition_matrix(tau: float, n: float) -> np.ndarray:
    """
    Computes the 6x6 Clohessy-Wiltshire (CW / Hill) state transition matrix Phi_CW(tau).

    Governing equations in RTN coordinates:
        r_ddot - 2*n*theta_dot - 3*n^2*r = 0
        theta_ddot + 2*n*r_dot = 0
        h_ddot + n^2*h = 0

    Args:
        tau: Propagation time interval [s]
        n: Chief orbital mean motion n = sqrt(mu / a^3) [rad / s]

    Returns:
        Phi: 6x6 state transition matrix such that x(tau) = Phi @ x(0)
    """
    s = np.sin(n * tau)
    c = np.cos(n * tau)
    nt = n * tau

    Phi = np.zeros((6, 6), dtype=float)

    # Position from initial position: [r, theta, h] from [r0, theta0, h0]
    Phi[0, 0] = 4.0 - 3.0 * c
    Phi[0, 1] = 0.0
    Phi[0, 2] = 0.0

    Phi[1, 0] = 6.0 * (s - nt)
    Phi[1, 1] = 1.0
    Phi[1, 2] = 0.0

    Phi[2, 0] = 0.0
    Phi[2, 1] = 0.0
    Phi[2, 2] = c

    # Position from initial velocity: [r, theta, h] from [vr0, vtheta0, vh0]
    Phi[0, 3] = s / n
    Phi[0, 4] = (2.0 / n) * (1.0 - c)
    Phi[0, 5] = 0.0

    Phi[1, 3] = -(2.0 / n) * (1.0 - c)
    Phi[1, 4] = (4.0 * s - 3.0 * nt) / n
    Phi[1, 5] = 0.0

    Phi[2, 3] = 0.0
    Phi[2, 4] = 0.0
    Phi[2, 5] = s / n

    # Velocity from initial position: [vr, vtheta, vh] from [r0, theta0, h0]
    Phi[3, 0] = 3.0 * n * s
    Phi[3, 1] = 0.0
    Phi[3, 2] = 0.0

    Phi[4, 0] = 6.0 * n * (c - 1.0)
    Phi[4, 1] = 0.0
    Phi[4, 2] = 0.0

    Phi[5, 0] = 0.0
    Phi[5, 1] = 0.0
    Phi[5, 2] = -n * s

    # Velocity from initial velocity: [vr, vtheta, vh] from [vr0, vtheta0, vh0]
    Phi[3, 3] = c
    Phi[3, 4] = 2.0 * s
    Phi[3, 5] = 0.0

    Phi[4, 3] = -2.0 * s
    Phi[4, 4] = 4.0 * c - 3.0
    Phi[4, 5] = 0.0

    Phi[5, 3] = 0.0
    Phi[5, 4] = 0.0
    Phi[5, 5] = c

    return Phi


def cw_propagate(x_rel_0: np.ndarray, tau: float, n: float) -> np.ndarray:
    """
    Propagates relative state forward by time tau using Clohessy-Wiltshire solution.

    Args:
        x_rel_0: Initial relative state [r, theta, h, vr, vtheta, vh]^T in LVLH [m, m/s]
        tau: Propagation time [s]
        n: Chief mean motion [rad / s]

    Returns:
        x_rel_tau: Propagated relative state [m, m/s], shape (6,)
    """
    Phi = cw_state_transition_matrix(tau, n)
    return Phi @ np.asarray(x_rel_0, dtype=float)


def ya_state_transition_matrix(
    nu_0: float,
    nu_f: float,
    e: float,
    p: float,
    mu: float = MU_EARTH,
) -> np.ndarray:
    """
    Computes the Yamanaka-Ankersen (YA) state transition matrix for eccentric orbits.

    Propagates relative motion in an elliptical orbit from true anomaly nu_0 to nu_f.

    Args:
        nu_0: Initial true anomaly of chief [rad]
        nu_f: Final true anomaly of chief [rad]
        e: Orbital eccentricity of chief (0 <= e < 1)
        p: Semi-latus rectum of chief orbit p = a * (1 - e^2) [m]
        mu: Central gravitational parameter [m^3 / s^2]

    Returns:
        Phi_YA: 6x6 state transition matrix mapping x_rel(nu_0) to x_rel(nu_f)
    """
    if e < 1e-12:
        # Strictly circular limit (e == 0): degenerate to CW equations
        n = np.sqrt(mu / (p**3))
        # Mean motion time approx for small eccentricity
        delta_nu = nu_f - nu_0
        tau = delta_nu / n
        return cw_state_transition_matrix(tau, n)

    # Fundamental constants of YA formulation
    h = np.sqrt(mu * p)  # Specific angular momentum

    def ya_fundamental_matrix(nu: float) -> np.ndarray:
        """Computes Yamanaka-Ankersen fundamental matrix phi(nu) and its derivative."""
        s = np.sin(nu)
        c = np.cos(nu)
        rho = 1.0 + e * c

        # Derivative of true anomaly with respect to time: nu_dot = h * rho^2 / p^2
        nu_dot = (h * rho**2) / (p**2)

        # Integral J(nu) = int rho(nu)^-2 dnu (Kepler's equation analog)
        # Using standard analytical integral:
        # J(nu) = (2 / (1 - e^2)^(3/2)) * atan(sqrt((1 - e)/(1 + e)) * tan(nu / 2)) - e * sin(nu) / ((1 - e^2) * (1 + e * cos(nu)))
        sqrt_1_e2 = np.sqrt(1.0 - e**2)
        # Handle atan half-angle branch cuts smoothly
        E_anomaly = 2.0 * np.arctan2(
            np.sqrt(1.0 - e) * np.sin(nu / 2.0),
            np.sqrt(1.0 + e) * np.cos(nu / 2.0),
        )
        J = (E_anomaly - e * np.sin(E_anomaly)) / (sqrt_1_e2**3)

        # In-plane solutions (r, theta)
        # phi_11 (radial), phi_21 (along-track)
        phi_in = np.zeros((4, 4), dtype=float)
        phi_in[0, 0] = s
        phi_in[0, 1] = c
        phi_in[0, 2] = 2.0 - 3.0 * e * s * J
        phi_in[0, 3] = -e * s / rho

        phi_in[1, 0] = c * (1.0 + 1.0 / rho)
        phi_in[1, 1] = -s * (1.0 + 1.0 / rho)
        phi_in[1, 2] = -3.0 * rho * J
        phi_in[1, 3] = 1.0 / rho

        # Time derivatives (velocities)
        phi_in[2, 0] = nu_dot * c
        phi_in[2, 1] = -nu_dot * s
        phi_in[2, 2] = -3.0 * e * nu_dot * (c * J + s / (rho**2))
        phi_in[2, 3] = -e * nu_dot * (c * rho + e * s**2) / (rho**2)

        phi_in[3, 0] = -nu_dot * (s + s / rho - e * s * c / (rho**2))
        phi_in[3, 1] = -nu_dot * (c + c / rho + e * s**2 / (rho**2))
        phi_in[3, 2] = -3.0 * nu_dot * (-e * s * J + 1.0 / rho)
        phi_in[3, 3] = -e * nu_dot * (-s) / (rho**2)

        # Out-of-plane solutions (h, h_dot)
        phi_out = np.zeros((2, 2), dtype=float)
        phi_out[0, 0] = s / rho
        phi_out[0, 1] = c / rho
        phi_out[1, 0] = nu_dot * (c / rho + e * s**2 / (rho**2))
        phi_out[1, 1] = nu_dot * (-s / rho + e * s * c / (rho**2))

        # Assemble full 6x6 matrix: rows [r, theta, h, vr, vtheta, vh]
        M = np.zeros((6, 6), dtype=float)
        # Positions
        M[0, [0, 1, 2, 3]] = phi_in[0, :]
        M[1, [0, 1, 2, 3]] = phi_in[1, :]
        M[2, [4, 5]] = phi_out[0, :]
        # Velocities
        M[3, [0, 1, 2, 3]] = phi_in[2, :]
        M[4, [0, 1, 2, 3]] = phi_in[3, :]
        M[5, [4, 5]] = phi_out[1, :]

        return M

    M_0 = ya_fundamental_matrix(nu_0)
    M_f = ya_fundamental_matrix(nu_f)

    # State transition matrix: Phi(nu_f, nu_0) = M(nu_f) @ inv(M(nu_0))
    Phi_YA = M_f @ np.linalg.inv(M_0)
    return Phi_YA
