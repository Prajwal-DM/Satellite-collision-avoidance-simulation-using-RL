"""
POMDP Observation Builder and Feature Normalizer.

Constructs the 20-dimensional normalized observation vector observed by the RL agent:
    o_t in R^20
derived exclusively from on-board state estimation (EKF), covariance propagation,
B-plane risk projection, and spacecraft telemetry. Ground truth coordinates are never exposed.

All units internally SI; output strictly non-dimensionalized.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np

from sensing.covariance import BPlaneEncounterGeometry


@dataclass
class NormalizationConstants:
    """Normalization scaling factors for observation features."""
    r_norm_m: float = 500000.0  # 500 km position normalization (unclipped up to 5000 km)
    v_norm_mps: float = 1000.0  # 1 km/s velocity normalization
    sigma_r_norm_m: float = 200.0  # 200 m position uncertainty normalization
    sigma_v_norm_mps: float = 5.0  # 5 m/s velocity uncertainty normalization
    r_safe_m: float = 50.0  # 50 m safe miss distance scale
    t_norm_s: float = 600.0  # 10 min time normalization
    delta_v_budget_mps: float = 100.0  # Nominal Delta-v budget scale
    m_fuel_init_kg: float = 100.0  # Initial propellant mass
    orbit_dev_norm_m: float = 1000.0  # 1 km orbit deviation scale


def build_observation(
    r_rel_est_lvlh: np.ndarray,
    v_rel_est_lvlh: np.ndarray,
    P_est_6x6: np.ndarray,
    b_plane_geom: BPlaneEncounterGeometry,
    pc_value: float,
    time_to_tca_s: float,
    remaining_delta_v_mps: float,
    current_fuel_mass_kg: float,
    r_sat_eci: np.ndarray,
    r_sat_nominal_eci: np.ndarray,
    hard_body_radius_m: float,
    constants: Optional[NormalizationConstants] = None,
    include_covariance: bool = True,
) -> np.ndarray:
    """
    Constructs the 20-element normalized observation array.

    Index Mapping:
        0:3   - r_rel_est / R_norm (radial, along-track, cross-track)
        3:6   - v_rel_est / V_norm (radial, along-track, cross-track)
        6     - sqrt(Tr(P_rr)) / sigma_r_norm (position estimation 1-sigma)
        7     - sqrt(Tr(P_vv)) / sigma_v_norm (velocity estimation 1-sigma)
        8:10  - b_vec / R_safe (B-plane miss vector [b_xi, b_zeta])
        10    - sigma_semi_major / R_A (B-plane 1-sigma ellipse major axis)
        11    - sigma_semi_minor / R_A (B-plane 1-sigma ellipse minor axis)
        12:14 - [sin(psi_B), cos(psi_B)] (continuous ellipse orientation)
        14    - log10(max(Pc, 1e-12)) / 12 (collision risk metric in [-1, 0])
        15    - time_to_tca / T_norm (remaining time to encounter)
        16    - delta_v_rem / delta_v_budget (propellant budget fraction)
        17    - fuel_mass / fuel_init (propellant mass fraction)
        18:20 - [delta_r_radial, delta_r_in_track] / D_norm (orbit deviation)

    Returns:
        obs: 1D NumPy array of shape (20,), dtype float32, clipped to [-10, 10].
    """
    c = constants or NormalizationConstants()
    obs = np.zeros(20, dtype=np.float32)

    # 1. Estimated relative position & velocity in LVLH (6 dims)
    obs[0:3] = r_rel_est_lvlh / c.r_norm_m
    obs[3:6] = v_rel_est_lvlh / c.v_norm_mps

    # 2. Tracking uncertainty metrics (2 dims)
    tr_pos_cov = max(0.0, float(np.trace(P_est_6x6[0:3, 0:3])))
    tr_vel_cov = max(0.0, float(np.trace(P_est_6x6[3:6, 3:6])))
    obs[6] = np.sqrt(tr_pos_cov) / c.sigma_r_norm_m
    obs[7] = np.sqrt(tr_vel_cov) / c.sigma_v_norm_mps

    # 3. B-plane miss vector and uncertainty ellipse (6 dims)
    obs[8:10] = b_plane_geom.miss_vector_b / c.r_safe_m
    r_a = max(1.0, hard_body_radius_m)
    obs[10] = b_plane_geom.sigma_semi_major_m / r_a
    obs[11] = b_plane_geom.sigma_semi_minor_m / r_a
    # Continuous representation of angle eliminates +/- pi jump discontinuities
    obs[12] = np.sin(b_plane_geom.orientation_angle_rad)
    obs[13] = np.cos(b_plane_geom.orientation_angle_rad)

    # 4. Collision Probability Risk (1 dim)
    pc_clamped = max(1e-12, min(1.0, pc_value))
    obs[14] = np.log10(pc_clamped) / 12.0  # Maps [1e-12, 1.0] -> [-1.0, 0.0]

    # 5. Encounter Timeline (1 dim)
    obs[15] = max(0.0, time_to_tca_s) / c.t_norm_s

    # 6. Propulsion & Fuel Budget (2 dims)
    obs[16] = max(0.0, remaining_delta_v_mps) / c.delta_v_budget_mps
    obs[17] = max(0.0, current_fuel_mass_kg) / c.m_fuel_init_kg

    # 7. Orbit Preservation Displacement (2 dims)
    dr_orbit_eci = r_sat_eci - r_sat_nominal_eci
    # Project into radial and along-track components of nominal orbit
    r_nom_norm = np.linalg.norm(r_sat_nominal_eci)
    e_r = r_sat_nominal_eci / (r_nom_norm if r_nom_norm > 1.0 else 1.0)
    dr_radial = float(np.dot(dr_orbit_eci, e_r))
    dr_perp = float(np.linalg.norm(dr_orbit_eci - dr_radial * e_r))
    obs[18] = dr_radial / c.orbit_dev_norm_m
    obs[19] = dr_perp / c.orbit_dev_norm_m

    # Clip to guard against extreme outliers
    if not include_covariance:
        obs[6] = 0.0
        obs[7] = 0.0
        obs[10] = 0.0
        obs[11] = 0.0
        obs[12] = 0.0
        obs[13] = 0.0
        obs[14] = 0.0

    return np.clip(obs, -10.0, 10.0).astype(np.float32)
