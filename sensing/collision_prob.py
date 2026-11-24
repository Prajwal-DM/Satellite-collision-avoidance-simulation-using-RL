"""
Collision Probability (Pc) Calculation in the 2D Encounter B-Plane:
1. Foster (1992) Numerical Quadrature Integral
2. Chan (1997) Analytical Convergent Series Expansion
3. Brute-Force Monte Carlo Sampling with Binomial Confidence Intervals

Assumptions of 2D Short-Encounter Collision Probability:
- High relative velocity: encounter duration << orbital period (rectilinear relative motion).
- Position uncertainty at TCA is Gaussian: C_B = M_B @ P_pos @ M_B^T.
- Velocity uncertainty is small relative to encounter velocity (projection onto B-plane valid).
- Objects modeled as spherical with combined hard-body collision radius R_A = R_sat + R_ast.

All units SI:
- Distances / Radii: m
- Covariance: m^2
- Probabilities: dimensionless [0, 1]
"""

from typing import Optional, Tuple
import numpy as np
from scipy.integrate import quad
from scipy.special import erf


def _diagonalize_b_plane_covariance(
    b_vec: np.ndarray,
    C_B: np.ndarray,
) -> Tuple[float, float, float, float]:
    """
    Rotates B-plane miss vector and covariance into principal axis frame.

    Returns:
        (x_e, y_e, sigma_x, sigma_y) where sigma_x >= sigma_y > 0.
    """
    evals, evecs = np.linalg.eigh(C_B)
    idx = np.argsort(evals)[::-1]
    evals = np.maximum(evals[idx], 1e-12)
    evecs = evecs[:, idx]

    sigma_x = float(np.sqrt(evals[0]))
    sigma_y = float(np.sqrt(evals[1]))

    # Rotate miss vector b into principal axes
    b_rot = evecs.T @ b_vec
    x_e = float(b_rot[0])
    y_e = float(b_rot[1])

    return x_e, y_e, sigma_x, sigma_y


def collision_probability_foster(
    miss_vector_b: np.ndarray,
    covariance_2x2: np.ndarray,
    hard_body_radius_m: float,
    tol: float = 1e-9,
) -> float:
    """
    Computes 2D collision probability Pc via Foster's (1992) numerical quadrature.

    Equations:
        In principal axes (sigma_x >= sigma_y),
        Pc = (1 / (2*pi*sigma_x*sigma_y)) *
             int_0^{2*pi} int_0^{R_A} r * exp(-0.5 * ((r*cos(th)-x_e)^2/sigma_x^2 + (r*sin(th)-y_e)^2/sigma_y^2)) dr dth

    Args:
        miss_vector_b: 2D miss distance vector [b_xi, b_zeta] [m], shape (2,)
        covariance_2x2: 2x2 B-plane positional covariance matrix [m^2]
        hard_body_radius_m: Combined collision radius R_A = R_sat + R_ast [m]
        tol: Quadrature absolute tolerance

    Returns:
        Pc: Probability of collision, float in [0.0, 1.0]
    """
    R_A = float(hard_body_radius_m)
    if R_A <= 0.0:
        return 0.0

    x_e, y_e, sigma_x, sigma_y = _diagonalize_b_plane_covariance(miss_vector_b, covariance_2x2)

    # 1D angular integrand: for each theta, integrate radial Gaussian analytically
    # Let exponent = -0.5 * (A*r^2 - 2*B*r + C_const)
    # A(theta) = cos^2(theta)/sigma_x^2 + sin^2(theta)/sigma_y^2
    # B(theta) = x_e*cos(theta)/sigma_x^2 + y_e*sin(theta)/sigma_y^2
    # C_const = x_e^2/sigma_x^2 + y_e^2/sigma_y^2
    c_const = (x_e / sigma_x) ** 2 + (y_e / sigma_y) ** 2

    # If distance is huge (> 10 sigma), Pc is strictly zero
    if (x_e**2 + y_e**2) > (10.0 * (sigma_x + R_A)) ** 2:
        return 0.0

    def angular_integrand(theta: float) -> float:
        ct = np.cos(theta)
        st = np.sin(theta)
        a = (ct / sigma_x) ** 2 + (st / sigma_y) ** 2
        b = (x_e * ct) / (sigma_x**2) + (y_e * st) / (sigma_y**2)
        b_over_a = b / a
        sqrt_a_over_2 = np.sqrt(a / 2.0)

        # Exact analytical evaluation of inner radial Gaussian integral
        # int_0^{R_A} r * exp(-0.5 * (a*r^2 - 2*b*r + c_const)) dr
        term1 = (1.0 / a) * (np.exp(-0.5 * (b**2 / a)) - np.exp(-0.5 * a * ((R_A - b_over_a) ** 2)))
        term2 = (b / a) * np.sqrt(np.pi / (2.0 * a)) * (
            erf((R_A - b_over_a) * sqrt_a_over_2) + erf(b_over_a * sqrt_a_over_2)
        )
        return float(np.exp(-0.5 * (c_const - (b**2 / a))) * (term1 + term2))

    integral_val, _ = quad(angular_integrand, 0.0, 2.0 * np.pi, epsabs=tol, epsrel=tol, limit=100)
    pc = integral_val / (2.0 * np.pi * sigma_x * sigma_y)
    return float(np.clip(pc, 0.0, 1.0))


def collision_probability_chan(
    miss_vector_b: np.ndarray,
    covariance_2x2: np.ndarray,
    hard_body_radius_m: float,
    max_terms: int = 50,
) -> float:
    """
    Computes 2D collision probability Pc via Chan's (1997) analytical convergent series expansion.

    Transforms the elliptical covariance into an equivalent circular domain and computes
    convergent Poisson-like series.

    Reference:
        Chan, K., "Collision Probability for Spacecraft Encounter," Journal of Guidance,
        Control, and Dynamics, Vol. 20, No. 5, 1997.

    Args:
        miss_vector_b: 2D miss distance vector in B-plane [m]
        covariance_2x2: 2x2 B-plane positional covariance matrix [m^2]
        hard_body_radius_m: Combined collision radius R_A [m]
        max_terms: Truncation order of series expansion

    Returns:
        Pc: Probability of collision, float in [0.0, 1.0]
    """
    R_A = float(hard_body_radius_m)
    if R_A <= 0.0:
        return 0.0

    x_e, y_e, sigma_x, sigma_y = _diagonalize_b_plane_covariance(miss_vector_b, covariance_2x2)

    # Dimensionless parameters:
    # u = R_A^2 / (sigma_x * sigma_y)
    # v = (x_e / sigma_x)^2 + (y_e / sigma_y)^2
    u = (R_A**2) / (sigma_x * sigma_y)
    v = (x_e / sigma_x) ** 2 + (y_e / sigma_y) ** 2

    if v > 100.0:
        return 0.0

    # Chan's isotropic series:
    # Pc = exp(-v / 2) * sum_{m=0}^M ( (v/2)^m / m! ) * [ 1 - exp(-u / 2) * sum_{k=0}^m ( (u/2)^k / k! ) ]
    exp_neg_v2 = np.exp(-v / 2.0)
    exp_neg_u2 = np.exp(-u / 2.0)

    pc = 0.0
    v_term = 1.0  # (v / 2)^m / m!
    u_inner_sum = 1.0  # sum_{k=0}^m (u / 2)^k / k!
    u_k_term = 1.0

    for m in range(max_terms):
        term = v_term * (1.0 - exp_neg_u2 * u_inner_sum)
        pc += term

        if abs(term) < 1e-14 and m > 5:
            break

        # Update recursive terms for next iteration m + 1
        m_next = m + 1
        v_term *= (v / 2.0) / m_next
        u_k_term *= (u / 2.0) / m_next
        u_inner_sum += u_k_term

    pc *= exp_neg_v2
    return float(np.clip(pc, 0.0, 1.0))


def collision_probability_monte_carlo(
    miss_vector_b: np.ndarray,
    covariance_2x2: np.ndarray,
    hard_body_radius_m: float,
    num_samples: int = 100000,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, Tuple[float, float]]:
    """
    Estimates 2D collision probability via brute-force Monte Carlo sampling.
    Draws N samples ~ N(b, C_B) and counts fraction within ||xi|| <= R_A.

    Returns:
        (pc_estimate, (ci_lower, ci_upper)): 95% Wilson score confidence interval.
    """
    if rng is None:
        rng = np.random.default_rng(seed=42)

    samples = rng.multivariate_normal(mean=miss_vector_b, cov=covariance_2x2, size=num_samples)
    dists = np.linalg.norm(samples, axis=1)
    k_hits = int(np.sum(dists <= hard_body_radius_m))

    p_hat = float(k_hits / num_samples)

    # 95% Wilson score interval for binomial proportion
    z = 1.95996
    denominator = 1.0 + (z**2) / num_samples
    centre_adj = (p_hat + (z**2) / (2.0 * num_samples)) / denominator
    margin = (
        z
        * np.sqrt((p_hat * (1.0 - p_hat) + (z**2) / (4.0 * num_samples)) / num_samples)
        / denominator
    )

    ci_lower = max(0.0, centre_adj - margin)
    ci_upper = min(1.0, centre_adj + margin)

    return p_hat, (ci_lower, ci_upper)
