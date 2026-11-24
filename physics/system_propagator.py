"""
Coupled System Propagator: Simultaneous High-Precision Propagation of Satellite and Target.

Propagates the coupled 13-element truth state in ECI (J2000):
    Y = [r_sat(3), v_sat(3), m_sat(1), r_ast(3), v_ast(3)]^T
using adaptive DOP853 numerical integration with TCA event detection.

All quantities in SI units (m, s, kg, rad).
"""

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple
import numpy as np

from physics.constants import (
    MU_EARTH,
    R_EARTH,
    J2_EARTH,
    G0,
)
from physics.gravity import (
    total_gravitational_acceleration,
    specific_orbital_energy,
    specific_angular_momentum,
)
from physics.perturbations import (
    atmospheric_drag_acceleration,
    solar_radiation_pressure_acceleration,
)
from physics.thruster import ThrusterModel
from physics.frames import (
    eci_to_lvlh,
    project_to_b_plane,
    lvlh_to_eci_dcm,
)
from physics.integrators import integrate_orbit_adaptive, create_tca_event, create_collision_event


@dataclass
class PropagationSnapshot:
    """State snapshot at a given simulation epoch."""
    t: float
    r_sat_eci: np.ndarray
    v_sat_eci: np.ndarray
    mass_sat_kg: float
    fuel_sat_kg: float
    r_ast_eci: np.ndarray
    v_ast_eci: np.ndarray
    r_rel_lvlh: np.ndarray
    v_rel_lvlh: np.ndarray
    distance_m: float
    thrust_eci: np.ndarray


class SystemPropagator:
    """
    Simulates coupled physical dynamics of host satellite and approaching asteroid/debris.
    """

    def __init__(
        self,
        thruster: ThrusterModel,
        satellite_radius_m: float = 2.0,
        satellite_drag_area_m2: float = 4.0,
        satellite_srp_area_m2: float = 4.0,
        satellite_cd: float = 2.2,
        satellite_cr: float = 1.3,
        asteroid_radius_m: float = 5.0,
        asteroid_mass_kg: float = 1.0e6,
        asteroid_srp_area_m2: float = 78.5,
        asteroid_cr: float = 1.1,
        include_j2: bool = True,
        include_drag: bool = True,
        include_srp: bool = False,
        mu: float = MU_EARTH,
        central_body_radius: float = R_EARTH,
    ):
        self.thruster = thruster
        self.satellite_radius_m = float(satellite_radius_m)
        self.satellite_drag_area_m2 = float(satellite_drag_area_m2)
        self.satellite_srp_area_m2 = float(satellite_srp_area_m2)
        self.satellite_cd = float(satellite_cd)
        self.satellite_cr = float(satellite_cr)

        self.asteroid_radius_m = float(asteroid_radius_m)
        self.asteroid_mass_kg = float(asteroid_mass_kg)
        self.asteroid_srp_area_m2 = float(asteroid_srp_area_m2)
        self.asteroid_cr = float(asteroid_cr)

        self.include_j2 = include_j2
        self.include_drag = include_drag
        self.include_srp = include_srp
        self.mu = float(mu)
        self.central_body_radius = float(central_body_radius)

    @property
    def collision_radius_m(self) -> float:
        """Combined collision hard-body radius (satellite radius + asteroid radius)."""
        return self.satellite_radius_m + self.asteroid_radius_m

    def state_derivatives(
        self,
        t: float,
        y: np.ndarray,
        thrust_lvlh: np.ndarray = np.zeros(3),
    ) -> np.ndarray:
        """
        Computes time derivatives of coupled 13-state vector in ECI:
            y = [r_sat(3), v_sat(3), m_sat(1), r_ast(3), v_ast(3)]^T
        """
        r_sat = y[0:3]
        v_sat = y[3:6]
        m_sat = max(self.thruster.dry_mass_kg, float(y[6]))
        r_ast = y[7:10]
        v_ast = y[10:13]

        # 1. Satellite Accelerations
        a_sat = total_gravitational_acceleration(
            r_sat,
            include_j2=self.include_j2,
            mu=self.mu,
            r_body=self.central_body_radius,
        )

        if self.include_drag:
            a_sat += atmospheric_drag_acceleration(
                r_sat, v_sat, mass_kg=m_sat, area_m2=self.satellite_drag_area_m2, c_d=self.satellite_cd
            )

        if self.include_srp:
            a_sat += solar_radiation_pressure_acceleration(
                r_sat, mass_kg=m_sat, area_m2=self.satellite_srp_area_m2, c_r=self.satellite_cr
            )

        # Thrust acceleration
        dm_dt = 0.0
        if np.any(thrust_lvlh != 0.0) and (m_sat > self.thruster.dry_mass_kg):
            dcm_lvlh_to_eci = lvlh_to_eci_dcm(r_sat, v_sat)
            thrust_eci = dcm_lvlh_to_eci @ thrust_lvlh
            a_sat += thrust_eci / m_sat
            dm_dt = -float(np.linalg.norm(thrust_lvlh)) / (self.thruster.isp_s * G0)

        # 2. Asteroid Accelerations
        a_ast = total_gravitational_acceleration(
            r_ast,
            include_j2=self.include_j2,
            mu=self.mu,
            r_body=self.central_body_radius,
        )
        if self.include_srp:
            a_ast += solar_radiation_pressure_acceleration(
                r_ast, mass_kg=self.asteroid_mass_kg, area_m2=self.asteroid_srp_area_m2, c_r=self.asteroid_cr
            )

        dy = np.zeros(13)
        dy[0:3] = v_sat
        dy[3:6] = a_sat
        dy[6] = dm_dt
        dy[7:10] = v_ast
        dy[10:13] = a_ast

        return dy

    def step(
        self,
        t_current: float,
        dt: float,
        y_current: np.ndarray,
        commanded_thrust_lvlh: np.ndarray = np.zeros(3),
        rng: Optional[np.random.Generator] = None,
        apply_noise: bool = False,
    ) -> Tuple[float, np.ndarray, PropagationSnapshot]:
        """
        Advances the physical simulation forward by timestep dt using adaptive integration.

        Args:
            t_current: Current epoch [s]
            dt: Time step duration [s]
            y_current: State vector at t_current, shape (13,)
            commanded_thrust_lvlh: Commanded thrust in LVLH [N], shape (3,)
            rng: Random generator
            apply_noise: Whether to add actuator noise

        Returns:
            t_next: New epoch [s]
            y_next: New state vector, shape (13,)
            snapshot: PropagationSnapshot containing computed variables
        """
        r_sat = y_current[0:3]
        v_sat = y_current[3:6]

        # Process thruster input with actuator uncertainty
        actual_thrust_lvlh, actual_thrust_eci, _ = self.thruster.compute_continuous_thrust(
            commanded_thrust_lvlh=commanded_thrust_lvlh,
            r_sat_eci=r_sat,
            v_sat_eci=v_sat,
            rng=rng,
            apply_noise=apply_noise,
        )

        def deriv(t_sub, y_sub):
            return self.state_derivatives(t_sub, y_sub, thrust_lvlh=actual_thrust_lvlh)

        t_span = (t_current, t_current + dt)
        sol = integrate_orbit_adaptive(
            deriv_fn=deriv,
            t_span=t_span,
            y0=y_current,
            method="DOP853",
            rtol=1e-10,
            atol=1e-12,
            max_step=min(dt, 30.0),
        )

        y_next = sol.y[:, -1].copy()
        t_next = t_current + dt

        # Update thruster internal fuel mass
        current_mass = y_next[6]
        self.thruster.fuel_mass_kg = max(0.0, current_mass - self.thruster.dry_mass_kg)

        # Compute relative state in LVLH
        r_rel_lvlh, v_rel_lvlh = eci_to_lvlh(
            r_sat_eci=y_next[0:3],
            v_sat_eci=y_next[3:6],
            r_target_eci=y_next[7:10],
            v_target_eci=y_next[10:13],
        )
        distance = float(np.linalg.norm(y_next[7:10] - y_next[0:3]))

        snapshot = PropagationSnapshot(
            t=t_next,
            r_sat_eci=y_next[0:3],
            v_sat_eci=y_next[3:6],
            mass_sat_kg=current_mass,
            fuel_sat_kg=self.thruster.fuel_mass_kg,
            r_ast_eci=y_next[7:10],
            v_ast_eci=y_next[10:13],
            r_rel_lvlh=r_rel_lvlh,
            v_rel_lvlh=v_rel_lvlh,
            distance_m=distance,
            thrust_eci=actual_thrust_eci,
        )

        return t_next, y_next, snapshot

    def propagate_to_tca(
        self,
        t_start: float,
        t_max: float,
        y0: np.ndarray,
        thrust_lvlh: np.ndarray = np.zeros(3),
    ) -> Tuple[float, float, np.ndarray, bool]:
        """
        Propagates system until Time of Closest Approach (TCA) using event root-finding.

        Returns:
            t_tca: Exact time of closest approach [s]
            miss_distance: Distance between bodies at TCA [m]
            y_tca: 13-element state at TCA
            collision: True if miss distance <= collision_radius_m
        """
        tca_evt = create_tca_event(
            idx_sat_pos=slice(0, 3),
            idx_sat_vel=slice(3, 6),
            idx_target_pos=slice(7, 10),
            idx_target_vel=slice(10, 13),
        )

        def deriv(t_sub, y_sub):
            return self.state_derivatives(t_sub, y_sub, thrust_lvlh=thrust_lvlh)

        res = integrate_orbit_adaptive(
            deriv_fn=deriv,
            t_span=(t_start, t_start + t_max),
            y0=y0,
            method="DOP853",
            rtol=1e-10,
            atol=1e-12,
            events=[tca_evt],
            dense_output=True,
        )

        # Check if root-finding event detected TCA
        if res.t_events and len(res.t_events[0]) > 0:
            t_min = float(res.t_events[0][0])
            y_min = res.sol_dense(t_min) if res.sol_dense is not None else res.y[:, -1]
            min_dist = float(np.linalg.norm(y_min[7:10] - y_min[0:3]))
        else:
            # High-precision continuous optimization on dense output interpolant
            if res.sol_dense is not None:
                from scipy.optimize import minimize_scalar

                def dist_at_t(t_eval: float) -> float:
                    y_eval = res.sol_dense(t_eval)
                    return float(np.linalg.norm(y_eval[7:10] - y_eval[0:3]))

                opt_res = minimize_scalar(
                    dist_at_t,
                    bounds=(t_start, t_start + t_max),
                    method="bounded",
                    options={"xatol": 1e-6},
                )
                t_min = float(opt_res.x)
                y_min = res.sol_dense(t_min)
                min_dist = float(opt_res.fun)
            else:
                r_rel_all = res.y[7:10, :] - res.y[0:3, :]
                dists = np.linalg.norm(r_rel_all, axis=0)
                min_idx = int(np.argmin(dists))
                t_min = float(res.t[min_idx])
                y_min = res.y[:, min_idx]
                min_dist = float(dists[min_idx])

        collision = bool(min_dist <= self.collision_radius_m)
        return t_min, min_dist, y_min, collision
