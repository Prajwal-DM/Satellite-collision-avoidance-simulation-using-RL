"""
Thruster Propulsion and Mass Depletion Dynamics.

Models spacecraft propulsion subsystem:
- Continuous finite-duration burns: T(t), mass flow rate dm/dt = -||T|| / (Isp * g0)
- Impulsive burns: Delta_v applied with instantaneous Tsiolkovsky mass reduction
- Thruster execution errors: pointing jitter and thrust magnitude noise
- Minimum impulse bit (MIB) and thrust limits
- Total Delta_v budget and fuel tracking

All units SI:
- Force/Thrust: N (kg*m/s^2)
- Specific Impulse (Isp): seconds (s)
- Delta-v: m/s
- Mass: kg
- Standard Gravity (g0): 9.80665 m/s^2
"""

from typing import Tuple, Optional
import numpy as np
from physics.constants import G0
from physics.frames import lvlh_to_eci_dcm


class ThrusterModel:
    """
    Spacecraft Thruster System with Tsiolkovsky Mass Depletion and Actuator Uncertainty.
    """

    def __init__(
        self,
        max_thrust_n: float = 20.0,
        isp_s: float = 220.0,
        min_impulse_bit_s: float = 0.05,
        pointing_error_std_rad: float = 0.005,  # ~0.28 deg
        thrust_magnitude_error_std: float = 0.02,  # 2% standard deviation
        dry_mass_kg: float = 400.0,
        initial_fuel_mass_kg: float = 100.0,
    ):
        """
        Args:
            max_thrust_n: Maximum achievable thrust magnitude [N]
            isp_s: Specific impulse of the propulsion system [s]
            min_impulse_bit_s: Minimum burn duration / impulse bit [s]
            pointing_error_std_rad: 1-sigma pointing alignment error [rad]
            thrust_magnitude_error_std: Fractional 1-sigma thrust magnitude error [-]
            dry_mass_kg: Spacecraft dry mass without propellant [kg]
            initial_fuel_mass_kg: Initial usable propellant mass [kg]
        """
        self.max_thrust_n = float(max_thrust_n)
        self.isp_s = float(isp_s)
        self.min_impulse_bit_s = float(min_impulse_bit_s)
        self.pointing_error_std_rad = float(pointing_error_std_rad)
        self.thrust_magnitude_error_std = float(thrust_magnitude_error_std)
        self.dry_mass_kg = float(dry_mass_kg)
        self.initial_fuel_mass_kg = float(initial_fuel_mass_kg)
        self.fuel_mass_kg = float(initial_fuel_mass_kg)

    @property
    def current_mass_kg(self) -> float:
        """Total current spacecraft mass [kg]."""
        return self.dry_mass_kg + self.fuel_mass_kg

    @property
    def remaining_delta_v(self) -> float:
        """
        Remaining ideal Delta-v budget based on current fuel mass [m/s].
        Delta_v = Isp * g0 * ln(m_current / m_dry)
        """
        if self.fuel_mass_kg <= 1e-9:
            return 0.0
        m_curr = self.current_mass_kg
        return float(self.isp_s * G0 * np.log(m_curr / self.dry_mass_kg))

    def reset(self, fuel_mass_kg: Optional[float] = None) -> None:
        """Resets propellant mass to initial value or specified value."""
        if fuel_mass_kg is not None:
            self.fuel_mass_kg = max(0.0, float(fuel_mass_kg))
        else:
            self.fuel_mass_kg = self.initial_fuel_mass_kg

    def compute_continuous_thrust(
        self,
        commanded_thrust_lvlh: np.ndarray,
        r_sat_eci: np.ndarray,
        v_sat_eci: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        apply_noise: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Evaluates physical thrust in LVLH and ECI frames, and mass flow rate dm/dt.

        Args:
            commanded_thrust_lvlh: Desired thrust vector in LVLH [N], shape (3,)
            r_sat_eci: Satellite position in ECI [m]
            v_sat_eci: Satellite velocity in ECI [m/s]
            rng: NumPy random generator for actuator noise
            apply_noise: If True, adds pointing jitter and thrust magnitude noise

        Returns:
            thrust_lvlh: Actual executed thrust vector in LVLH [N]
            thrust_eci: Actual executed thrust vector in ECI [N]
            mass_flow_rate: Mass rate dm/dt [kg / s] (positive scalar rate of consumption)
        """
        if self.fuel_mass_kg <= 1e-9:
            return np.zeros(3), np.zeros(3), 0.0

        t_cmd = np.asarray(commanded_thrust_lvlh, dtype=float)
        cmd_norm = float(np.linalg.norm(t_cmd))

        if cmd_norm < 1e-6:
            return np.zeros(3), np.zeros(3), 0.0

        # Enforce maximum thrust saturation
        if cmd_norm > self.max_thrust_n:
            t_cmd = t_cmd * (self.max_thrust_n / cmd_norm)
            cmd_norm = self.max_thrust_n

        # Apply actuator uncertainty if requested
        if apply_noise:
            if rng is None:
                rng = np.random.default_rng()

            # Magnitude error: multiplicative log-normal or Gaussian
            mag_scale = 1.0 + rng.normal(0.0, self.thrust_magnitude_error_std)
            mag_scale = max(0.0, mag_scale)

            # Pointing error: 2D isotropic Gaussian jitter on tangent plane yields Rayleigh distributed off-axis angle
            u_sample = rng.uniform(0.0, 1.0)
            theta_err = self.pointing_error_std_rad * np.sqrt(-2.0 * np.log(max(1e-12, 1.0 - u_sample)))
            phi_err = rng.uniform(0.0, 2.0 * np.pi)

            # Construct perturbed thrust vector
            t_dir = t_cmd / cmd_norm
            # Form an arbitrary orthogonal basis
            perp1 = np.cross(t_dir, np.array([1.0, 0.0, 0.0]))
            if np.linalg.norm(perp1) < 1e-3:
                perp1 = np.cross(t_dir, np.array([0.0, 1.0, 0.0]))
            perp1 /= np.linalg.norm(perp1)
            perp2 = np.cross(t_dir, perp1)

            perturbed_dir = (
                np.cos(theta_err) * t_dir
                + np.sin(theta_err) * np.cos(phi_err) * perp1
                + np.sin(theta_err) * np.sin(phi_err) * perp2
            )
            perturbed_dir /= np.linalg.norm(perturbed_dir)
            thrust_lvlh = cmd_norm * mag_scale * perturbed_dir
        else:
            thrust_lvlh = t_cmd

        # Rotate thrust from LVLH to ECI
        dcm_eci = lvlh_to_eci_dcm(r_sat_eci, v_sat_eci)
        thrust_eci = dcm_eci @ thrust_lvlh

        # Mass flow rate dm/dt = ||T|| / (Isp * g0)
        mass_flow_rate = float(np.linalg.norm(thrust_lvlh) / (self.isp_s * G0))

        return thrust_lvlh, thrust_eci, mass_flow_rate

    def apply_impulsive_delta_v(
        self,
        commanded_delta_v_lvlh: np.ndarray,
        r_sat_eci: np.ndarray,
        v_sat_eci: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        apply_noise: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Executes an impulsive Delta-v burn, updating spacecraft fuel mass immediately.

        Args:
            commanded_delta_v_lvlh: Desired Delta-v in LVLH [m/s], shape (3,)
            r_sat_eci: Satellite position in ECI [m]
            v_sat_eci: Satellite velocity in ECI [m/s]
            rng: NumPy random generator
            apply_noise: If True, applies pointing error and magnitude uncertainty

        Returns:
            delta_v_lvlh: Actual executed Delta-v in LVLH [m/s]
            delta_v_eci: Actual executed Delta-v in ECI [m/s]
            consumed_fuel_kg: Fuel consumed [kg]
        """
        if self.fuel_mass_kg <= 1e-9:
            return np.zeros(3), np.zeros(3), 0.0

        dv_cmd = np.asarray(commanded_delta_v_lvlh, dtype=float)
        dv_mag = float(np.linalg.norm(dv_cmd))

        if dv_mag < 1e-6:
            return np.zeros(3), np.zeros(3), 0.0

        # Cap Delta-v by remaining budget
        max_possible_dv = self.remaining_delta_v
        if dv_mag > max_possible_dv:
            dv_cmd = dv_cmd * (max_possible_dv / dv_mag)
            dv_mag = max_possible_dv

        if apply_noise:
            if rng is None:
                rng = np.random.default_rng()
            mag_scale = max(0.0, 1.0 + rng.normal(0.0, self.thrust_magnitude_error_std))
            u_sample = rng.uniform(0.0, 1.0)
            theta_err = self.pointing_error_std_rad * np.sqrt(-2.0 * np.log(max(1e-12, 1.0 - u_sample)))
            phi_err = rng.uniform(0.0, 2.0 * np.pi)

            dv_dir = dv_cmd / dv_mag
            perp1 = np.cross(dv_dir, np.array([1.0, 0.0, 0.0]))
            if np.linalg.norm(perp1) < 1e-3:
                perp1 = np.cross(dv_dir, np.array([0.0, 1.0, 0.0]))
            perp1 /= np.linalg.norm(perp1)
            perp2 = np.cross(dv_dir, perp1)

            perturbed_dir = (
                np.cos(theta_err) * dv_dir
                + np.sin(theta_err) * np.cos(phi_err) * perp1
                + np.sin(theta_err) * np.sin(phi_err) * perp2
            )
            perturbed_dir /= np.linalg.norm(perturbed_dir)
            delta_v_lvlh = dv_mag * mag_scale * perturbed_dir
        else:
            delta_v_lvlh = dv_cmd

        actual_dv_mag = float(np.linalg.norm(delta_v_lvlh))

        # Tsiolkovsky mass consumption:
        # m_final = m_init * exp(-dv / (Isp * g0))
        # delta_m = m_init * (1 - exp(-dv / (Isp * g0)))
        m_init = self.current_mass_kg
        ideal_consumed_fuel = float(m_init * (1.0 - np.exp(-actual_dv_mag / (self.isp_s * G0))))

        # Enforce strict propellant and momentum conservation
        if ideal_consumed_fuel > self.fuel_mass_kg:
            # Propellant is exhausted mid-burn: scale delivered Delta-v down to available fuel
            consumed_fuel = self.fuel_mass_kg
            m_final = m_init - consumed_fuel
            achievable_dv = float(self.isp_s * G0 * np.log(m_init / m_final)) if m_final > self.dry_mass_kg else 0.0
            if actual_dv_mag > 1e-9:
                delta_v_lvlh = delta_v_lvlh * (achievable_dv / actual_dv_mag)
            self.fuel_mass_kg = 0.0
        else:
            consumed_fuel = ideal_consumed_fuel
            self.fuel_mass_kg = max(0.0, self.fuel_mass_kg - consumed_fuel)

        # Rotate Delta-v to ECI
        dcm_eci = lvlh_to_eci_dcm(r_sat_eci, v_sat_eci)
        delta_v_eci = dcm_eci @ delta_v_lvlh

        return delta_v_lvlh, delta_v_eci, consumed_fuel
