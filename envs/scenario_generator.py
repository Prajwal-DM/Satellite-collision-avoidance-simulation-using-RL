"""
Encounter Scenario Generator: Physically Realistic Domain-Randomized Conjunctions.

Generates satellite-debris/asteroid encounter scenarios by specifying desired encounter
parameters at Time of Closest Approach (TCA) and back-propagating coupled equations of motion
to establish exact initial conditions at t = 0.

Supports two operational regimes:
- Regime 1 (Tactical): On-board sensor detection, v_rel in [0.2, 2.0] km/s, t_warn in [120, 600] s.
- Regime 2 (Strategic): Conjunction alert, v_rel in [5.0, 12.0] km/s, t_warn in [1800, 5400] s.

All units SI:
- Distance: m
- Velocity: m/s
- Time: s
- Angles: rad
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from physics.constants import MU_EARTH, R_EARTH
from physics.frames import b_plane_basis
from physics.system_propagator import SystemPropagator
from physics.integrators import integrate_orbit_adaptive
from sensing.collision_prob import collision_probability_foster


def calibrate_conjunction_miss_distance(
    pc_target: str,
    hard_radius_m: float,
    rng: np.random.Generator,
) -> Tuple[float, float]:
    """
    Calibrates B-plane miss distance and reference tracking uncertainty
    to yield collision probability (Pc) in the user's requested target range.
    """
    R_A = float(hard_radius_m)
    sigma = R_A * 0.85
    cov = np.diag([sigma**2, sigma**2])

    if pc_target == "10-20":
        target_pc = float(rng.uniform(0.10, 0.20))
    elif pc_target == "20-30":
        target_pc = float(rng.uniform(0.20, 0.30))
    elif pc_target == "30-40":
        target_pc = float(rng.uniform(0.30, 0.40))
    elif pc_target == "direct":
        miss_dist = float(rng.uniform(0.0, 0.35 * R_A))
        return miss_dist, 0.95
    else:  # default "10-40" (user recommended range)
        target_pc = float(rng.uniform(0.12, 0.38))

    # Binary search for miss distance d that yields target_pc
    d_low, d_high = 0.0, 4.0 * R_A
    for _ in range(25):
        d_mid = (d_low + d_high) / 2.0
        pc = collision_probability_foster(np.array([d_mid, 0.0]), cov, R_A)
        if pc > target_pc:
            d_low = d_mid
        else:
            d_high = d_mid

    return float(d_mid), float(target_pc)


@dataclass
class ScenarioParameters:
    """Parameters defining a randomized collision avoidance scenario."""
    regime: str  # 'tactical' or 'strategic'
    t_warning_s: float  # Warning lead time to TCA [s]
    v_rel_mag_mps: float  # Relative approach velocity magnitude [m/s]
    miss_distance_target_m: float  # Desired unmitigated miss distance at TCA [m]
    miss_angle_rad: float  # Direction angle in B-plane [rad]
    asteroid_radius_m: float  # Target physical radius [m]
    asteroid_mass_kg: float  # Target mass [kg]
    chief_altitude_m: float  # Satellite orbit altitude [m]
    chief_inclination_rad: float  # Satellite orbit inclination [rad]
    y0_coupled: np.ndarray  # Coupled 13-state initial vector at t=0
    r_sat_nominal_0: np.ndarray  # Reference nominal satellite position at t=0
    v_sat_nominal_0: np.ndarray  # Reference nominal satellite velocity at t=0
    target_pc: float = 0.25  # Target collision probability
    pc_target_mode: str = "10-40"  # User-selected Pc target mode


class ScenarioGenerator:
    """Generates domain-randomized satellite conjunction scenarios."""

    def __init__(
        self,
        default_regime: str = "tactical",
        satellite_radius_m: float = 2.0,
        satellite_dry_mass_kg: float = 400.0,
        satellite_fuel_mass_kg: float = 100.0,
    ):
        self.default_regime = default_regime
        self.satellite_radius_m = float(satellite_radius_m)
        self.satellite_dry_mass_kg = float(satellite_dry_mass_kg)
        self.satellite_fuel_mass_kg = float(satellite_fuel_mass_kg)

    def generate(
        self,
        propagator: SystemPropagator,
        regime: Optional[str] = None,
        guaranteed_high_risk: bool = True,
        pc_target: str = "10-40",
        rng: Optional[np.random.Generator] = None,
        t_warn_range: Optional[Tuple[float, float]] = None,
        v_rel_range: Optional[Tuple[float, float]] = None,
    ) -> ScenarioParameters:
        """
        Generates a complete randomized scenario.

        Args:
            propagator: SystemPropagator instance with physics configuration
            regime: 'tactical' (close range, lower v_rel) or 'strategic' (high v_rel, long lead time)
            guaranteed_high_risk: If True, impact parameter is inside [0, 1.5 * R_A]
            pc_target: Target collision probability range: '10-40', '10-20', '20-30', '30-40', or 'direct'
            rng: NumPy random generator
            t_warn_range: Optional (min, max) warning time override [s]
            v_rel_range: Optional (min, max) relative velocity override [m/s]

        Returns:
            ScenarioParameters dataclass containing initial state and encounter details.
        """
        if rng is None:
            rng = np.random.default_rng()

        chosen_regime = regime or self.default_regime

        # 1. Chief Satellite Orbit
        alt = float(rng.uniform(500e3, 750e3))  # 500 to 750 km altitude
        inc = float(rng.uniform(0.0, np.radians(98.0)))  # Equatorial to Sun-synchronous
        r_c = R_EARTH + alt
        v_c = np.sqrt(MU_EARTH / r_c)

        # Place satellite at ascending node at TCA: t = t_tca
        r_sat_tca = np.array([r_c, 0.0, 0.0])
        v_sat_tca = np.array([0.0, v_c * np.cos(inc), v_c * np.sin(inc)])

        # 2. Asteroid Parameters
        ast_radius = float(rng.uniform(1.0, 15.0))  # 1 to 15 m radius
        # Asteroid bulk density: 2000 to 3000 kg/m^3 (stony / chondritic)
        density = float(rng.uniform(2000.0, 3000.0))
        ast_mass = float((4.0 / 3.0) * np.pi * (ast_radius**3) * density)

        combined_radius = self.satellite_radius_m + ast_radius

        # 3. Encounter Kinematics at TCA
        if t_warn_range is not None:
            t_warn = float(rng.uniform(t_warn_range[0], t_warn_range[1]))
        elif chosen_regime == "tactical":
            t_warn = float(rng.uniform(180.0, 600.0))  # 3 to 10 minutes warning
        else:  # strategic
            t_warn = float(rng.uniform(1800.0, 4500.0))  # 30 to 75 minutes warning

        if v_rel_range is not None:
            v_rel_mag = float(rng.uniform(v_rel_range[0], v_rel_range[1]))
        elif chosen_regime == "tactical":
            # Realistic space debris in LEO: crossing relative velocities are typically 7.0 to 14.0 km/s (mean ~10.5 km/s)
            # (e.g. 2009 Cosmos-Iridium collision relative velocity was 11.7 km/s)
            v_rel_mag = float(rng.uniform(7000.0, 14000.0))
        else:  # strategic
            v_rel_mag = float(rng.uniform(9000.0, 15000.0))

        # Relative approach velocity direction at TCA
        # Sample azimuth and elevation in satellite encounter sphere
        az = float(rng.uniform(-np.pi, np.pi))
        el = float(rng.uniform(-np.radians(60.0), np.radians(60.0)))

        # Unit vector along relative approach velocity (asteroid relative to satellite)
        v_rel_dir = np.array([
            np.cos(el) * np.cos(az),
            np.cos(el) * np.sin(az),
            np.sin(el),
        ])
        v_rel_tca = v_rel_mag * v_rel_dir

        # 4. Impact Parameter in B-plane at TCA based on user-selected collision probability target
        i_B, j_B, k_B = b_plane_basis(v_rel_tca)

        if pc_target in ("10-40", "10-20", "20-30", "30-40"):
            miss_dist, target_pc_val = calibrate_conjunction_miss_distance(
                pc_target=pc_target,
                hard_radius_m=combined_radius,
                rng=rng,
            )
        elif pc_target == "direct" or guaranteed_high_risk:
            # Direct impact course (near 100% collision if unmitigated)
            miss_dist = float(rng.uniform(0.0, 0.35 * combined_radius))
            target_pc_val = 0.95
        else:
            # Mixed risk distribution (up to 5 times collision radius)
            miss_dist = float(rng.uniform(0.0, 5.0 * combined_radius))
            target_pc_val = float(np.clip(1.0 - (miss_dist / (5.0 * combined_radius)), 0.001, 0.99))

        miss_angle = float(rng.uniform(0.0, 2.0 * np.pi))
        miss_vector_b = miss_dist * (np.cos(miss_angle) * i_B + np.sin(miss_angle) * j_B)

        # Asteroid state at TCA
        r_ast_tca = r_sat_tca + miss_vector_b
        v_ast_tca = v_sat_tca + v_rel_tca

        # Total satellite mass at start
        m_sat_init = self.satellite_dry_mass_kg + self.satellite_fuel_mass_kg

        # 5. Back-propagation to t = 0 to establish exact physical initial conditions
        y_tca = np.concatenate([r_sat_tca, v_sat_tca, [m_sat_init], r_ast_tca, v_ast_tca])

        def deriv_back(t_sub, y_sub):
            return propagator.state_derivatives(t_sub, y_sub, thrust_lvlh=np.zeros(3))

        sol_back = integrate_orbit_adaptive(
            deriv_fn=deriv_back,
            t_span=(t_warn, 0.0),
            y0=y_tca,
            method="DOP853",
            rtol=1e-10,
            atol=1e-12,
        )

        y0_coupled = sol_back.y[:, -1].copy()

        # Nominal reference orbit (unperturbed position and velocity of satellite at t=0)
        r_sat_nominal_0 = y0_coupled[0:3].copy()
        v_sat_nominal_0 = y0_coupled[3:6].copy()

        return ScenarioParameters(
            regime=chosen_regime,
            t_warning_s=t_warn,
            v_rel_mag_mps=v_rel_mag,
            miss_distance_target_m=miss_dist,
            miss_angle_rad=miss_angle,
            asteroid_radius_m=ast_radius,
            asteroid_mass_kg=ast_mass,
            chief_altitude_m=alt,
            chief_inclination_rad=inc,
            y0_coupled=y0_coupled,
            r_sat_nominal_0=r_sat_nominal_0,
            v_sat_nominal_0=v_sat_nominal_0,
            target_pc=target_pc_val,
            pc_target_mode=pc_target,
        )
