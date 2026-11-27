"""
Classical Astrodynamic Baselines for Satellite Collision Avoidance:
1. Passive Baseline: Zero maneuver (natural drift)
2. Analytical Optimal B-Plane Impulsive Maneuver: Sensitivity matrix M_B @ Phi_rv
3. Heuristic Threshold-Pc Policy: Fires optimal diversion when Pc exceeds threshold
4. Linearized CW-MPC Baseline: Sequential convex programming with half-plane chance constraint

Provides standardized evaluation runners for 1000+ Monte Carlo benchmark episodes.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from physics.relative_motion import cw_state_transition_matrix
from physics.frames import b_plane_basis
from envs.asteroid_dodger_env import AsteroidDodgerEnv


@dataclass
class BaselineEvaluationMetrics:
    """Metrics aggregated over Monte Carlo evaluation runs."""
    policy_name: str
    num_episodes: int
    collision_rate_percent: float
    success_rate_percent: float
    mean_miss_distance_m: float
    std_miss_distance_m: float
    median_miss_distance_m: float
    mean_delta_v_spent_mps: float
    p95_delta_v_spent_mps: float
    mean_pc_at_tca: float
    mean_fuel_remaining_percent: float


class BaseCollisionAvoidancePolicy(ABC):
    """Abstract base class for avoidance policies."""

    @abstractmethod
    def act(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        """Returns 3D continuous action vector in [-1, 1]^3."""
        pass

    def reset(self) -> None:
        """Resets internal policy state between episodes."""
        pass


class PassivePolicy(BaseCollisionAvoidancePolicy):
    """Zero-maneuver passive baseline: satellite drifts naturally without firing thrusters."""

    def act(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        return np.zeros(3, dtype=np.float32)


class OptimalBPlanePolicy(BaseCollisionAvoidancePolicy):
    """
    Classical Optimal B-Plane Deflection Maneuver.

    Calculates the analytical sensitivity matrix of B-plane miss vector b to an impulsive Delta-v:
        K = d(b) / d(Delta_v) = M_B @ Phi_rv(tau) in R^{2x3}
    where tau = t_TCA - t.
    Fires minimum-norm burn to displace miss vector beyond safe threshold R_safe:
        Delta_v* = K^T @ inv(K @ K^T) @ (b_safe - b_0)
    """

    def __init__(
        self,
        r_safe_m: float = 60.0,
        lead_time_trigger_s: float = 300.0,  # Firing window
        max_delta_v_step_mps: float = 2.0,
    ):
        self.r_safe_m = float(r_safe_m)
        self.lead_time_trigger_s = float(lead_time_trigger_s)
        self.max_delta_v_step_mps = float(max_delta_v_step_mps)
        self._maneuver_executed: bool = False

    def reset(self) -> None:
        self._maneuver_executed = False

    def act(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        if self._maneuver_executed:
            return np.zeros(3, dtype=np.float32)

        time_to_tca = float(info.get("time_to_tca_s", 0.0))
        pc = float(info.get("pc", 0.0))
        miss_dist = float(info.get("miss_distance_m", 0.0))

        # Check if within trigger window and at risk (Pc > 1e-4 or miss < R_safe)
        if time_to_tca <= self.lead_time_trigger_s and (pc > 1e-4 or miss_dist < self.r_safe_m):
            # Extract estimated relative velocity and position from observation
            r_rel_norm = obs[0:3] * 500000.0  # Denormalize
            v_rel_norm = obs[3:6] * 1000.0

            # B-plane projection basis
            i_B, j_B, k_B = b_plane_basis(v_rel_norm)
            M_B = np.vstack([i_B, j_B])

            # State transition matrix sensitivity Phi_rv
            n_motion = 0.0011  # Mean motion ~ 0.0011 rad/s
            Phi = cw_state_transition_matrix(time_to_tca, n_motion)
            Phi_rv = Phi[0:3, 3:6]

            # Sensitivity matrix K = M_B @ Phi_rv (2x3)
            K = M_B @ Phi_rv

            # Current B-plane miss vector b0
            b0 = M_B @ r_rel_norm
            b0_mag = float(np.linalg.norm(b0))

            # Desired safe displacement direction (radially outward from current miss)
            if b0_mag > 1e-3:
                b_dir = b0 / b0_mag
            else:
                # Displace along major sensitivity singular vector
                U, S, Vt = np.linalg.svd(K)
                b_dir = U[:, 0]

            b_target = b_dir * self.r_safe_m
            delta_b = b_target - b0

            # Minimum-norm Delta-v solution: Delta_v* = K^T @ inv(K @ K^T) @ delta_b
            KKT = K @ K.T
            try:
                inv_KKT = np.linalg.inv(KKT)
            except np.linalg.LinAlgError:
                inv_KKT = np.linalg.pinv(KKT)

            dv_optimal = K.T @ inv_KKT @ delta_b
            dv_mag = float(np.linalg.norm(dv_optimal))

            self._maneuver_executed = True

            # Scale to [-1, 1]^3 action
            if dv_mag > 1e-6:
                act = dv_optimal / self.max_delta_v_step_mps
                act_norm = float(np.linalg.norm(act))
                if act_norm > 1.0:
                    act = act / act_norm
                return act.astype(np.float32)

        return np.zeros(3, dtype=np.float32)


class ThresholdPcPolicy(BaseCollisionAvoidancePolicy):
    """
    Heuristic Pc-Threshold Policy.
    Fires an optimal diversion maneuver as soon as estimated Pc exceeds threshold
    and tracking covariance has converged sufficiently.
    """

    def __init__(
        self,
        pc_threshold: float = 1e-4,
        r_safe_m: float = 60.0,
        max_delta_v_step_mps: float = 2.0,
    ):
        self.pc_threshold = float(pc_threshold)
        self.optimal_planner = OptimalBPlanePolicy(
            r_safe_m=r_safe_m,
            lead_time_trigger_s=600.0,
            max_delta_v_step_mps=max_delta_v_step_mps,
        )

    def reset(self) -> None:
        self.optimal_planner.reset()

    def act(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        pc = float(info.get("pc", 0.0))
        # Tracking position variance from obs[6]
        pos_sigma_norm = float(obs[6])

        # Require reasonable estimation convergence (sigma_r < 100 m)
        if pc >= self.pc_threshold and pos_sigma_norm < 1.0:
            return self.optimal_planner.act(obs, info)

        return np.zeros(3, dtype=np.float32)


class CWMPCBaselinePolicy(BaseCollisionAvoidancePolicy):
    """
    Receding-Horizon Linear Model Predictive Control (CW-MPC).

    Solves a convex quadratic program over prediction horizon N at each decision step:
        min_{Delta_v_{0:N-1}, slack} sum_{j=0}^{N-1} ||Delta_v(j)||^2 + lambda_slack * slack^2
    subject to:
        CW discrete dynamics propagation to TCA
        ||Delta_v(j)||_inf <= Delta_v_max
        n_B^T @ b(Delta_v_{0:N-1}) + slack >= R_safe (separating half-plane chance constraint)
        slack >= 0
    Applies Delta_v(0) in receding-horizon manner.
    """

    def __init__(
        self,
        horizon_steps: int = 5,
        r_safe_m: float = 60.0,
        max_delta_v_step_mps: float = 2.0,
        lead_time_trigger_s: float = 300.0,
    ):
        self.horizon = int(max(2, horizon_steps))
        self.r_safe_m = float(r_safe_m)
        self.max_delta_v = float(max_delta_v_step_mps)
        self.lead_time_trigger_s = float(lead_time_trigger_s)
        self._step_counter: int = 0

    def reset(self) -> None:
        self._step_counter = 0

    def act(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        time_to_tca = float(info.get("time_to_tca_s", 0.0))
        pc = float(info.get("pc", 0.0))
        miss_dist = float(info.get("miss_distance_m", 0.0))

        # Only trigger when within lead-time window and at risk
        if time_to_tca > self.lead_time_trigger_s:
            return np.zeros(3, dtype=np.float32)

        if pc < 1e-5 and miss_dist >= self.r_safe_m:
            return np.zeros(3, dtype=np.float32)

        # Relative state in LVLH from observation
        r_rel_est = obs[0:3] * 500000.0
        v_rel_est = obs[3:6] * 1000.0

        i_B, j_B, _ = b_plane_basis(v_rel_est)
        M_B = np.vstack([i_B, j_B])

        n_motion = 0.0011  # Mean motion ~ 0.0011 rad/s (LEO)
        N = self.horizon

        # Extract B-plane miss vector from observation
        b_nom = obs[8:10] * 50.0  # Denormalize with r_safe_m = 50.0
        b_norm = float(np.linalg.norm(b_nom))

        # Chance-constrained target margin:
        # If Pc > 1e-4, chance constraint requires deflecting beyond current miss + safety margin
        if pc > 1e-4:
            r_target_safe = max(self.r_safe_m, b_norm + 150.0)
        else:
            r_target_safe = self.r_safe_m

        if b_norm >= r_target_safe and pc <= 1e-4:
            return np.zeros(3, dtype=np.float32)

        # Separating half-plane normal vector n_B
        n_B = b_nom / b_norm if b_norm > 1e-3 else i_B

        # Multi-step discretization: predict impact of burns across horizon
        tau_tca = max(1.0, time_to_tca)
        dt_sub = min(tau_tca / N, 10.0)
        sensitivities = []
        for j in range(N):
            tau_j = max(0.0, tau_tca - j * dt_sub)
            Phi_j = cw_state_transition_matrix(tau_j, n_motion)
            # Satellite thrust accelerates satellite; relative vector r_ast - r_sat moves in opposite direction
            sensitivities.append(-M_B @ Phi_j[0:3, 3:6])  # Shape (2, 3)

        # Formulate Receding-Horizon QP:
        # Decision vector u: [dv_0(3), dv_1(3), ..., dv_{N-1}(3), slack(1)] -> (3N + 1,)
        def cost(u):
            dvs = u[:-1].reshape((N, 3))
            slack = u[-1]
            return float(np.sum(dvs**2) + 1000.0 * (slack**2))

        def safety_constraint(u):
            dvs = u[:-1].reshape((N, 3))
            slack = u[-1]
            b_pred = b_nom.copy()
            for j in range(N):
                b_pred += sensitivities[j] @ dvs[j]
            return float(np.dot(n_B, b_pred) + slack - r_target_safe)

        bounds = [(-self.max_delta_v, self.max_delta_v)] * (3 * N) + [(0.0, 500.0)]
        u0 = np.zeros(3 * N + 1)

        from scipy.optimize import minimize
        try:
            res = minimize(
                cost,
                u0,
                method="SLSQP",
                bounds=bounds,
                constraints={"type": "ineq", "fun": safety_constraint},
                options={"maxiter": 50, "ftol": 1e-4},
            )
            if res.success:
                dvs_opt = res.x[:-1].reshape((N, 3))
                dv_0 = dvs_opt[0]
            else:
                # Analytical minimum-norm fallback along primary sensitivity
                K0 = sensitivities[0]
                KKT = K0 @ K0.T
                inv_KKT = np.linalg.pinv(KKT)
                b_target = n_B * self.r_safe_m
                dv_0 = K0.T @ inv_KKT @ (b_target - b_nom)
        except Exception:
            K0 = sensitivities[0]
            dv_0 = K0.T @ np.linalg.pinv(K0 @ K0.T) @ (n_B * self.r_safe_m - b_nom)

        # Scale to [-1, 1]^3 action
        dv_mag = float(np.linalg.norm(dv_0))
        if dv_mag > 1e-6:
            act = dv_0 / self.max_delta_v
            act_norm = float(np.linalg.norm(act))
            if act_norm > 1.0:
                act = act / act_norm
            return act.astype(np.float32)

        return np.zeros(3, dtype=np.float32)


class AnalyticalOptimalCAMPolicy(BaseCollisionAvoidancePolicy):
    """
    Operational Analytical Minimum-Fuel Collision Avoidance Maneuver (CAM).

    Mirrors real-world flight-system conjunction guidance (CARA / ESA CREAM style):
    1. Computes the closed-form Clohessy-Wiltshire B-plane sensitivity matrix
           K = M_B @ Phi_rv(tau) in R^{2x3}
       where tau = t_TCA - t is the remaining warning time.
    2. Uses the SVD dominant singular direction v_1 (maximum miss-distance gain
       sigma_1 per unit Delta-v, naturally exploiting orbital +3*tau coupling).
    3. Executes the exact minimum-norm impulse at early lead time along a single
       locked direction to reach safe standoff (miss >= 500 m, Pc <= 1e-6),
       then immediately shuts down thrusters and coasts passively past TCA.
    """

    def __init__(
        self,
        r_target_m: float = 500.0,
        r_safe_coast_m: float = 450.0,
        pc_threshold: float = 1e-6,
        max_delta_v_step_mps: float = 2.0,
        deadzone: float = 0.10,
    ):
        self.r_target_m = float(r_target_m)
        self.r_safe_coast_m = float(r_safe_coast_m)
        self.pc_threshold = float(pc_threshold)
        self.max_delta_v_step_mps = float(max_delta_v_step_mps)
        self.deadzone = float(deadzone)
        self._locked_dir_lvlh: Optional[np.ndarray] = None
        self._safe_achieved: bool = False

    def reset(self) -> None:
        self._locked_dir_lvlh = None
        self._safe_achieved = False

    def act(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        time_to_tca = float(info.get("time_to_tca_s", 0.0))
        pc = float(info.get("pc", 0.0))
        miss_dist = float(info.get("miss_distance_m", 0.0))

        # Once safe standoff is achieved, lock thrusters off and coast cleanly past TCA
        if self._safe_achieved or (miss_dist >= self.r_safe_coast_m and pc <= self.pc_threshold):
            self._safe_achieved = True
            return np.zeros(3, dtype=np.float32)

        if time_to_tca <= 1.0:
            return np.zeros(3, dtype=np.float32)

        # Wait at most for initial EKF convergence unless warning horizon is tight
        pos_sigma_norm = float(obs[6])
        if time_to_tca > 90.0 and pos_sigma_norm > 0.75:
            return np.zeros(3, dtype=np.float32)

        v_rel_est = obs[3:6] * 1000.0
        i_B, j_B, _ = b_plane_basis(v_rel_est)
        M_B = np.vstack([i_B, j_B])

        n_motion = 0.0011  # LEO mean motion [rad/s]
        Phi = cw_state_transition_matrix(time_to_tca, n_motion)
        K = M_B @ Phi[0:3, 3:6]

        # SVD: v_1 yields maximum B-plane displacement per m/s (singular value sigma_1)
        _, S, Vt = np.linalg.svd(K, full_matrices=False)
        sigma_1 = float(S[0]) if len(S) > 0 and S[0] > 1e-6 else max(1.0, time_to_tca)
        v_opt = Vt[0, :]

        # Lock a single burn direction across the entire maneuver so thrust never wanders
        if self._locked_dir_lvlh is None:
            self._locked_dir_lvlh = v_opt / max(1e-9, float(np.linalg.norm(v_opt)))
        burn_dir = self._locked_dir_lvlh

        # Exact minimum Delta-v needed to reach r_target_m from current projected miss
        deficit_m = max(0.0, self.r_target_m - miss_dist)
        if deficit_m < 1e-3 and pc <= self.pc_threshold:
            self._safe_achieved = True
            return np.zeros(3, dtype=np.float32)

        dv_req = max(0.05, deficit_m / sigma_1)
        eff_frac = min(1.0, dv_req / self.max_delta_v_step_mps)

        # Invert environment deadzone [deadzone, 1.0] -> [0.0, 1.0] for exact Delta-v delivery
        act_mag = self.deadzone + (1.0 - self.deadzone) * eff_frac
        act = burn_dir * min(1.0, act_mag)
        return act.astype(np.float32)


def evaluate_policy_monte_carlo(
    policy: BaseCollisionAvoidancePolicy,
    env: AsteroidDodgerEnv,
    num_episodes: int = 1000,
    seed_start: int = 1000,
) -> BaselineEvaluationMetrics:
    """
    Runs a rigorous Monte Carlo evaluation of a policy over N episodes.

    Args:
        policy: Candidate collision avoidance policy
        env: AsteroidDodgerEnv environment
        num_episodes: Number of independent randomized episodes (default 1000)
        seed_start: Starting random seed

    Returns:
        BaselineEvaluationMetrics dataclass containing aggregate benchmark results.
    """
    collisions = 0
    successes = 0
    miss_distances = []
    delta_vs_spent = []
    pcs_at_tca = []
    fuels_remaining_pct = []

    for ep in range(num_episodes):
        ep_seed = seed_start + ep
        obs, info = env.reset(seed=ep_seed)
        policy.reset()

        ep_dv_spent = 0.0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = policy.act(obs, info)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_dv_spent += float(info.get("delta_v_spent_mps", 0.0))

        # Record final encounter outcome
        is_collision = bool(info.get("collision", False))
        final_miss = float(info.get("miss_distance_m", 0.0))
        final_pc = float(info.get("pc", 0.0))
        fuel_rem = float(info.get("fuel_mass_kg", 0.0))

        if is_collision:
            collisions += 1
        else:
            successes += 1

        miss_distances.append(final_miss)
        delta_vs_spent.append(ep_dv_spent)
        pcs_at_tca.append(final_pc)
        fuels_remaining_pct.append((fuel_rem / 100.0) * 100.0)

    miss_arr = np.array(miss_distances)
    dv_arr = np.array(delta_vs_spent)

    return BaselineEvaluationMetrics(
        policy_name=policy.__class__.__name__,
        num_episodes=num_episodes,
        collision_rate_percent=float((collisions / num_episodes) * 100.0),
        success_rate_percent=float((successes / num_episodes) * 100.0),
        mean_miss_distance_m=float(np.mean(miss_arr)),
        std_miss_distance_m=float(np.std(miss_arr)),
        median_miss_distance_m=float(np.median(miss_arr)),
        mean_delta_v_spent_mps=float(np.mean(dv_arr)),
        p95_delta_v_spent_mps=float(np.percentile(dv_arr, 95)),
        mean_pc_at_tca=float(np.mean(pcs_at_tca)),
        mean_fuel_remaining_percent=float(np.mean(fuels_remaining_pct)),
    )
