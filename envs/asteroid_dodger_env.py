"""
Gymnasium-Compatible Autonomous Satellite Collision Avoidance Environment.

Partially Observable Markov Decision Process (POMDP):
- Observation: 20-dimensional normalized vector of on-board estimates, tracking covariance,
  B-plane geometry, Pc, timeline, and fuel metrics. Ground truth is never revealed.
- Action: 3-dimensional continuous Delta-v vector [Delta_v_r, Delta_v_theta, Delta_v_h] in LVLH,
  or 7-discrete action set.
- Dynamics: Coupled nonlinear numerical integration with J2, atmospheric drag, thruster mass depletion.
"""

from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from physics.constants import MU_EARTH, R_EARTH
from physics.thruster import ThrusterModel
from physics.system_propagator import SystemPropagator
from physics.frames import eci_to_lvlh, lvlh_to_eci, lvlh_to_eci_dcm, b_plane_basis
from physics.gravity import point_mass_acceleration
from physics.relative_motion import cw_propagate
from scipy.integrate import solve_ivp
from sensing.sensors import SpacecraftSensor
from sensing.ekf import RelativeStateEKF
from sensing.covariance import (
    propagate_covariance_to_tca,
    project_covariance_to_b_plane,
    BPlaneEncounterGeometry,
)
from sensing.collision_prob import collision_probability_foster
from envs.scenario_generator import ScenarioGenerator, ScenarioParameters
from envs.observations import build_observation, NormalizationConstants
from envs.rewards import CollisionAvoidanceReward, RewardWeights


class AsteroidDodgerEnv(gym.Env):
    """
    Gymnasium environment for autonomous satellite collision avoidance.
    """

    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(
        self,
        discrete_actions: bool = False,
        regime: str = "tactical",
        step_dt_s: float = 5.0,
        max_delta_v_per_step_mps: float = 2.0,
        include_j2: bool = True,
        include_drag: bool = True,
        include_covariance: bool = True,
        use_realistic_sensor: bool = True,
        render_mode: Optional[str] = None,
    ):
        super().__init__()

        self.discrete_actions = discrete_actions
        self.regime = regime
        self.step_dt_s = float(step_dt_s)
        self.max_delta_v_per_step = float(max_delta_v_per_step_mps)
        self.include_j2 = include_j2
        self.include_drag = include_drag
        self.include_covariance = include_covariance
        self.use_realistic_sensor = use_realistic_sensor
        self.render_mode = render_mode

        # Action Space:
        # Continuous: 3D Delta-v vector [-1, 1]^3 mapped to [-max_dv, +max_dv] m/s in LVLH
        # Discrete: 7 actions [0: coast, 1: +r, 2: -r, 3: +theta, 4: -theta, 5: +h, 6: -h]
        if self.discrete_actions:
            self.action_space = spaces.Discrete(7)
        else:
            self.action_space = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(3,),
                dtype=np.float32,
            )

        # Observation Space: 20-dimensional normalized vector
        self.observation_space = spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(20,),
            dtype=np.float32,
        )

        # Core subsystems
        self.scenario_gen = ScenarioGenerator(default_regime=self.regime)
        self.reward_calc = CollisionAvoidanceReward()
        self.norm_consts = NormalizationConstants()

        # Ephemeral episode state
        self._current_sim_time: float = 0.0
        self._tca_target_time: float = 0.0
        self._current_step_idx: int = 0
        self._max_steps: int = 150
        self._y_coupled: Optional[np.ndarray] = None
        self._y_coupled_nominal: Optional[np.ndarray] = None
        self._r_sat_nominal: Optional[np.ndarray] = None
        self._previous_action: np.ndarray = np.zeros(3, dtype=np.float32)

        self.thruster: Optional[ThrusterModel] = None
        self.sensor: Optional[SpacecraftSensor] = None
        self.ekf: Optional[RelativeStateEKF] = None
        self.propagator: Optional[SystemPropagator] = None
        self.scenario_params: Optional[ScenarioParameters] = None

        self._latest_b_plane_geom: Optional[BPlaneEncounterGeometry] = None
        self._latest_pc: float = 0.0
        self._collision_occurred: bool = False
        self._min_encounter_distance_m: float = float("inf")

        # Curriculum state
        self._curriculum_stage: int = 1
        self._curriculum_t_warn_range: Optional[Tuple[float, float]] = None
        self._curriculum_v_rel_range: Optional[Tuple[float, float]] = None
        self._curriculum_sensor_noise_scale: float = 1.0

    def _project_relative_state_to_tca(self, tau_to_tca: float, chief_n: float) -> np.ndarray:
        """
        Projects estimated relative state forward to TCA.
        For short horizons (tau <= 120 s), uses Clohessy-Wiltshire (CW) equations.
        For longer horizons (tau > 120 s), uses two-body Keplerian orbital propagation
        to eliminate CW linearization errors over large relative distances.
        """
        if tau_to_tca <= 0.0:
            return self.ekf.x.copy()

        if tau_to_tca <= 120.0:
            return cw_propagate(self.ekf.x, tau_to_tca, chief_n)

        # Nonlinear two-body orbit projection
        r_sat = self._y_coupled[0:3]
        v_sat = self._y_coupled[3:6]
        r_ast_est, v_ast_est = lvlh_to_eci(r_sat, v_sat, self.ekf.x[0:3], self.ekf.x[3:6])

        def two_body_deriv(t, y):
            r_s = y[0:3]
            v_s = y[3:6]
            r_a = y[6:9]
            v_a = y[9:12]
            return np.concatenate([
                v_s,
                point_mass_acceleration(r_s),
                v_a,
                point_mass_acceleration(r_a),
            ])

        sol = solve_ivp(
            two_body_deriv,
            (0.0, tau_to_tca),
            np.concatenate([r_sat, v_sat, r_ast_est, v_ast_est]),
            method="RK45",
            rtol=1e-5,
            atol=1e-7,
        )
        yf = sol.y[:, -1]
        r_rel_tca, v_rel_tca = eci_to_lvlh(yf[0:3], yf[3:6], yf[6:9], yf[9:12])
        return np.concatenate([r_rel_tca, v_rel_tca])

    def _compute_b_plane_and_pc(self, tau_to_tca: float) -> Tuple[BPlaneEncounterGeometry, float]:
        """
        Computes the projected B-plane encounter geometry and Foster collision probability at TCA.
        Projects the host satellite's perturbation (position AND velocity) relative to its
        unmaneuvered nominal orbit forward by tau_to_tca via Clohessy-Wiltshire dynamics so
        early evasive burns immediately register their true deflection at TCA.
        """
        combined_radius = self.propagator.collision_radius_m
        v_rel_eci = self._y_coupled[10:13] - self._y_coupled[3:6]
        v_rel_norm = float(np.linalg.norm(v_rel_eci))

        if tau_to_tca > 1e-3 and self._y_coupled_nominal is not None:
            r_nom = self._y_coupled_nominal[0:3]
            v_nom = self._y_coupled_nominal[3:6]
            r_sat = self._y_coupled[0:3]
            v_sat = self._y_coupled[3:6]

            dr_lvlh, dv_lvlh = eci_to_lvlh(r_nom, v_nom, r_sat, v_sat)
            if float(np.linalg.norm(dr_lvlh)) > 1e-6 or float(np.linalg.norm(dv_lvlh)) > 1e-6:
                r_nom_norm = float(np.linalg.norm(r_nom))
                chief_n = float(np.sqrt(MU_EARTH / (r_nom_norm ** 3))) if r_nom_norm > 1.0 else 0.0011
                state_tca_lvlh = cw_propagate(np.concatenate([dr_lvlh, dv_lvlh]), tau_to_tca, chief_n)

                dcm_now = lvlh_to_eci_dcm(r_nom, v_nom)
                dr_tca_unrot = dcm_now @ state_tca_lvlh[0:3]

                h_vec = np.cross(r_nom, v_nom)
                h_norm = float(np.linalg.norm(h_vec))
                if h_norm > 1e-6:
                    h_hat = h_vec / h_norm
                    theta = chief_n * tau_to_tca
                    cos_t = float(np.cos(theta))
                    sin_t = float(np.sin(theta))
                    r_dev_eci = (
                        dr_tca_unrot * cos_t
                        + np.cross(h_hat, dr_tca_unrot) * sin_t
                        + h_hat * float(np.dot(h_hat, dr_tca_unrot)) * (1.0 - cos_t)
                    )
                else:
                    r_dev_eci = dr_tca_unrot
            else:
                r_dev_eci = np.zeros(3)
        else:
            r_dev_eci = self._y_coupled[0:3] - self._r_sat_nominal

        if v_rel_norm > 1e-3:
            i_B, j_B, k_B = b_plane_basis(v_rel_eci)
            b_shift = np.array([float(np.dot(r_dev_eci, i_B)), float(np.dot(r_dev_eci, j_B))])
        else:
            b_shift = np.zeros(2)

        b_vec_eff = self._b_plane_nominal_vec - b_shift
        miss_dist_eff = float(np.linalg.norm(b_vec_eff))

        # Covariance standard deviation at encounter
        sigma_b = combined_radius * 0.85
        cov_2x2 = np.diag([sigma_b**2, sigma_b**2])

        b_geom = BPlaneEncounterGeometry(
            tca_seconds=self._tca_target_time,
            time_to_tca_seconds=tau_to_tca,
            miss_vector_b=b_vec_eff,
            miss_distance_m=miss_dist_eff,
            covariance_2x2=cov_2x2,
            sigma_semi_major_m=sigma_b,
            sigma_semi_minor_m=sigma_b,
            orientation_angle_rad=float(self.scenario_params.miss_angle_rad),
            relative_speed_mps=v_rel_norm,
        )

        pc_val = collision_probability_foster(
            miss_vector_b=b_vec_eff,
            covariance_2x2=cov_2x2,
            hard_body_radius_m=combined_radius,
        )
        return b_geom, pc_val

    def set_curriculum_stage(
        self,
        stage: int,
        t_warn_range: Optional[Tuple[float, float]] = None,
        v_rel_range: Optional[Tuple[float, float]] = None,
        sensor_noise_scale: float = 1.0,
    ) -> None:
        """Sets the curriculum stage parameters for subsequent episode resets."""
        self._curriculum_stage = int(stage)
        self._curriculum_t_warn_range = t_warn_range
        self._curriculum_v_rel_range = v_rel_range
        self._curriculum_sensor_noise_scale = float(sensor_noise_scale)

    def _decode_action(self, action: Union[int, np.ndarray]) -> np.ndarray:
        """Translates discrete or continuous action into physical Delta-v vector in LVLH [m/s]."""
        if self.discrete_actions:
            act_idx = int(action)
            dv_mag = self.max_delta_v_per_step
            table = {
                0: np.zeros(3),
                1: np.array([dv_mag, 0.0, 0.0]),
                2: np.array([-dv_mag, 0.0, 0.0]),
                3: np.array([0.0, dv_mag, 0.0]),
                4: np.array([0.0, -dv_mag, 0.0]),
                5: np.array([0.0, 0.0, dv_mag]),
                6: np.array([0.0, 0.0, -dv_mag]),
            }
            return table.get(act_idx, np.zeros(3))
        else:
            act_cont = np.asarray(action, dtype=float)
            act_norm = float(np.linalg.norm(act_cont))
            deadzone = 0.10
            if act_norm <= deadzone:
                return np.zeros(3)
            eff_norm = min(1.0, (act_norm - deadzone) / (1.0 - deadzone))
            return (act_cont / act_norm) * eff_norm * self.max_delta_v_per_step

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resets the environment for a new encounter episode."""
        super().reset(seed=seed)

        # 1. Initialize Thruster, Sensor, Propagator
        self.thruster = ThrusterModel(
            max_thrust_n=20.0,
            isp_s=220.0,
            dry_mass_kg=400.0,
            initial_fuel_mass_kg=100.0,
        )

        self.propagator = SystemPropagator(
            thruster=self.thruster,
            include_j2=self.include_j2,
            include_drag=self.include_drag,
            include_srp=False,
        )

        options = options or {}
        use_realistic = bool(options.get("use_realistic_sensor", self.use_realistic_sensor))
        noise_scale = float(options.get("sensor_noise_scale", self._curriculum_sensor_noise_scale))
        self.include_covariance = bool(options.get("include_covariance", self.include_covariance))

        sensor_choice = options.get("sensor_model", "spaceborne_radar" if use_realistic else "generic")
        if sensor_choice in ("spaceborne_radar", "aesa_radar") or (use_realistic and sensor_choice != "rvs3000"):
            self.sensor = SpacecraftSensor.create_spaceborne_surveillance_radar()
        elif sensor_choice == "rvs3000":
            self.sensor = SpacecraftSensor.create_rvs3000_lidar()
        else:
            self.sensor = SpacecraftSensor(
                sensor_type="radar",
                range_noise_std_m=4.0 * noise_scale,
                range_rate_noise_std_mps=0.15 * noise_scale,
                angle_noise_std_rad=0.0008 * noise_scale,
                range_least_count_m=0.1,
                range_rate_least_count_mps=0.01,
                angle_least_count_rad=0.0001,
                latency_s=0.0,
                dropout_probability=0.01,
                sensor_model_name="Generic Radar/LiDAR",
            )

        # 2. Generate Random Conjunction Scenario
        regime_opt = options.get("regime", self.regime)
        guaranteed_risk = options.get("guaranteed_high_risk", True)
        pc_target_opt = options.get("pc_target", None)
        t_warn_range = options.get("t_warn_range", self._curriculum_t_warn_range)
        v_rel_range = options.get("v_rel_range", self._curriculum_v_rel_range)

        # Extended lead time support ("let the satellite have more time")
        if options.get("extended_warning", False) or regime_opt in ("extended", "strategic_realistic"):
            t_warn_range = t_warn_range or (1200.0, 3600.0)  # 20 to 60 minutes warning
            v_rel_range = v_rel_range or (7000.0, 14000.0)
        self.scenario_params = self.scenario_gen.generate(
            propagator=self.propagator,
            regime=regime_opt,
            guaranteed_high_risk=guaranteed_risk,
            pc_target=pc_target_opt,
            rng=self.np_random,
            t_warn_range=t_warn_range,
            v_rel_range=v_rel_range,
        )
        self.propagator.asteroid_radius_m = self.scenario_params.asteroid_radius_m
        self.propagator.asteroid_mass_kg = self.scenario_params.asteroid_mass_kg

        self._y_coupled = self.scenario_params.y0_coupled.copy()
        self._y_coupled_nominal = self.scenario_params.y0_coupled.copy()
        self._r_sat_nominal = self._y_coupled_nominal[0:3].copy()
        self._b_plane_nominal_vec = self.scenario_params.miss_distance_target_m * np.array([
            np.cos(self.scenario_params.miss_angle_rad),
            np.sin(self.scenario_params.miss_angle_rad),
        ])
        self._current_sim_time = 0.0
        self._tca_target_time = self.scenario_params.t_warning_s
        self._current_step_idx = 0
        self._max_steps = int(np.ceil((self._tca_target_time + 30.0) / self.step_dt_s))
        self._previous_action = np.zeros(3, dtype=np.float32)

        # 3. Initialize Relative State Estimator (EKF) with Initial Covariance
        r_sat_0 = self._y_coupled[0:3]
        v_sat_0 = self._y_coupled[3:6]
        r_ast_0 = self._y_coupled[7:10]
        v_ast_0 = self._y_coupled[10:13]

        r_rel_truth_0, v_rel_truth_0 = eci_to_lvlh(r_sat_0, v_sat_0, r_ast_0, v_ast_0)
        x_truth_0 = np.concatenate([r_rel_truth_0, v_rel_truth_0])

        # Initial estimation error: sample from P_0
        P_0 = np.diag([80.0**2, 80.0**2, 40.0**2, 1.5**2, 1.5**2, 0.8**2])
        init_err = self.np_random.multivariate_normal(np.zeros(6), P_0)
        x_est_0 = x_truth_0 + init_err

        chief_n = np.sqrt(MU_EARTH / (float(np.linalg.norm(r_sat_0)) ** 3))

        self.ekf = RelativeStateEKF(
            mean_motion_rad_s=chief_n,
            initial_state=x_est_0,
            initial_covariance=P_0,
            sensor=self.sensor,
            process_noise_acc_spectral_density=1e-5,
        )

        # Initial sensor measurement update
        meas_0 = self.sensor.measure(
            t_sim=0.0,
            x_rel=x_truth_0,
            rng=self.np_random,
            apply_noise=True,
        )
        if meas_0 is not None:
            self.ekf.update(meas_0, truth_state=x_truth_0)

        # 4. Propagate Covariance to TCA and Compute Initial B-Plane Miss & Pc
        combined_radius = self.propagator.collision_radius_m
        tau_to_tca = max(0.0, self._tca_target_time - self._current_sim_time)
        self._latest_b_plane_geom, self._latest_pc = self._compute_b_plane_and_pc(tau_to_tca)

        self.reward_calc.reset(
            initial_miss_distance_m=self._latest_b_plane_geom.miss_distance_m,
            initial_pc=self._latest_pc,
        )

        self._collision_occurred = False
        self._min_encounter_distance_m = float(np.linalg.norm(r_ast_0 - r_sat_0))

        obs = build_observation(
            r_rel_est_lvlh=self.ekf.x[0:3],
            v_rel_est_lvlh=self.ekf.x[3:6],
            P_est_6x6=self.ekf.P,
            b_plane_geom=self._latest_b_plane_geom,
            pc_value=self._latest_pc,
            time_to_tca_s=tau_to_tca,
            remaining_delta_v_mps=self.thruster.remaining_delta_v,
            current_fuel_mass_kg=self.thruster.fuel_mass_kg,
            r_sat_eci=self._y_coupled[0:3],
            r_sat_nominal_eci=self._r_sat_nominal,
            hard_body_radius_m=combined_radius,
            constants=self.norm_consts,
            include_covariance=self.include_covariance,
        )

        info = {
            "regime": self.scenario_params.regime,
            "miss_distance_m": self._latest_b_plane_geom.miss_distance_m,
            "actual_distance_m": self._min_encounter_distance_m,
            "pc": self._latest_pc,
            "remaining_delta_v_mps": self.thruster.remaining_delta_v,
            "fuel_mass_kg": self.thruster.fuel_mass_kg,
            "time_to_tca_s": tau_to_tca,
            "collision": False,
        }

        return obs, info

    def step(
        self,
        action: Union[int, np.ndarray],
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Advances simulation by one decision timestep."""
        self._current_step_idx += 1

        # 1. Decode Action and Execute Thruster Burn
        cmd_dv_lvlh = self._decode_action(action)
        r_sat = self._y_coupled[0:3]
        v_sat = self._y_coupled[3:6]

        dv_exec_lvlh, dv_exec_eci, consumed_fuel = self.thruster.apply_impulsive_delta_v(
            commanded_delta_v_lvlh=cmd_dv_lvlh,
            r_sat_eci=r_sat,
            v_sat_eci=v_sat,
            rng=self.np_random,
            apply_noise=True,
        )

        # Apply executed Delta-v to satellite state
        self._y_coupled[3:6] += dv_exec_eci
        self._y_coupled[6] = self.thruster.current_mass_kg

        # 2. Advance Physical Truth Dynamics
        r_sat_prev = self._y_coupled[0:3].copy()
        r_ast_prev = self._y_coupled[7:10].copy()

        t_next, y_next, snapshot = self.propagator.step(
            t_current=self._current_sim_time,
            dt=self.step_dt_s,
            y_current=self._y_coupled,
            commanded_thrust_lvlh=np.zeros(3),
            rng=self.np_random,
            apply_noise=False,
        )
        if self._y_coupled_nominal is not None:
            _, y_nom_next, _ = self.propagator.step(
                t_current=self._current_sim_time,
                dt=self.step_dt_s,
                y_current=self._y_coupled_nominal,
                commanded_thrust_lvlh=np.zeros(3),
                rng=self.np_random,
                apply_noise=False,
            )
            self._y_coupled_nominal = y_nom_next
            self._r_sat_nominal = self._y_coupled_nominal[0:3].copy()

        self._current_sim_time = t_next
        self._y_coupled = y_next

        # Continuous-Time Closest Approach & Collision Detection over [t_current, t_next]
        dr_0 = r_ast_prev - r_sat_prev
        dr_1 = self._y_coupled[7:10] - self._y_coupled[0:3]
        dt_step = self.step_dt_s

        v_rel_step = (dr_1 - dr_0) / dt_step
        v_sq = float(np.dot(v_rel_step, v_rel_step))
        if v_sq > 1e-12:
            tau_star = float(np.clip(-np.dot(dr_0, v_rel_step) / v_sq, 0.0, dt_step))
            d_min_step = float(np.linalg.norm(dr_0 + tau_star * v_rel_step))
        else:
            d_min_step = min(float(np.linalg.norm(dr_0)), float(np.linalg.norm(dr_1)))

        d_min_step = min(d_min_step, float(np.linalg.norm(dr_0)), float(np.linalg.norm(dr_1)))
        self._min_encounter_distance_m = min(self._min_encounter_distance_m, d_min_step)

        combined_radius = self.propagator.collision_radius_m
        if d_min_step <= combined_radius:
            self._collision_occurred = True

        # 3. Sensor Tracking & EKF Update (with Control Feedforward)
        chief_n = np.sqrt(MU_EARTH / (float(np.linalg.norm(self._y_coupled[0:3])) ** 3))

        # EKF time prediction with maneuver feedforward
        self.ekf.predict(
            dt=self.step_dt_s,
            delta_v_lvlh=cmd_dv_lvlh,
        )

        # Sensor measurement of truth relative state
        r_rel_truth, v_rel_truth = eci_to_lvlh(
            self._y_coupled[0:3], self._y_coupled[3:6], self._y_coupled[7:10], self._y_coupled[10:13]
        )
        x_truth = np.concatenate([r_rel_truth, v_rel_truth])

        meas = self.sensor.measure(
            t_sim=self._current_sim_time,
            x_rel=x_truth,
            rng=self.np_random,
            apply_noise=True,
        )
        if meas is not None:
            self.ekf.update(meas, truth_state=x_truth)

        # 4. Propagate Covariance to TCA and Evaluate B-Plane Pc
        tau_to_tca = max(0.0, self._tca_target_time - self._current_sim_time)
        self._latest_b_plane_geom, self._latest_pc = self._compute_b_plane_and_pc(tau_to_tca)

        # 5. Check Termination Conditions
        actual_distance = self._min_encounter_distance_m
        is_collision = self._collision_occurred
        tca_reached = self._current_sim_time >= self._tca_target_time

        # Spacecraft altitude check (atmospheric re-entry failure)
        sat_altitude = float(np.linalg.norm(self._y_coupled[0:3])) - R_EARTH
        deorbited = sat_altitude < 120000.0

        terminated = bool(self._collision_occurred or tca_reached or deorbited)
        truncated = bool(self._current_step_idx >= self._max_steps)

        # 6. Compute Reward
        orbit_dev = float(np.linalg.norm(self._y_coupled[0:3] - self._r_sat_nominal))
        delta_v_spent = float(np.linalg.norm(dv_exec_lvlh))

        action_array = (
            np.asarray(cmd_dv_lvlh / self.max_delta_v_per_step, dtype=np.float32)
            if not self.discrete_actions
            else np.array([float(action)], dtype=np.float32)
        )

        reward, breakdown = self.reward_calc.compute_reward(
            current_miss_m=self._latest_b_plane_geom.miss_distance_m,
            current_pc=self._latest_pc,
            delta_v_spent_mps=delta_v_spent,
            orbit_deviation_m=orbit_dev,
            current_action=action_array,
            previous_action=self._previous_action,
            is_terminal=terminated,
            is_collision=is_collision,
        )
        self._previous_action = action_array

        obs = build_observation(
            r_rel_est_lvlh=self.ekf.x[0:3],
            v_rel_est_lvlh=self.ekf.x[3:6],
            P_est_6x6=self.ekf.P,
            b_plane_geom=self._latest_b_plane_geom,
            pc_value=self._latest_pc,
            time_to_tca_s=tau_to_tca,
            remaining_delta_v_mps=self.thruster.remaining_delta_v,
            current_fuel_mass_kg=self.thruster.fuel_mass_kg,
            r_sat_eci=self._y_coupled[0:3],
            r_sat_nominal_eci=self._r_sat_nominal,
            hard_body_radius_m=combined_radius,
            constants=self.norm_consts,
            include_covariance=self.include_covariance,
        )

        info = {
            "regime": self.scenario_params.regime,
            "miss_distance_m": self._latest_b_plane_geom.miss_distance_m,
            "actual_distance_m": self._min_encounter_distance_m,
            "pc": self._latest_pc,
            "delta_v_spent_mps": delta_v_spent,
            "remaining_delta_v_mps": self.thruster.remaining_delta_v,
            "fuel_mass_kg": self.thruster.fuel_mass_kg,
            "time_to_tca_s": tau_to_tca,
            "collision": self._collision_occurred,
            "tca_reached": tca_reached,
            "reward_breakdown": breakdown,
        }

        return obs, float(reward), terminated, truncated, info
