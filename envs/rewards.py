"""
Reinforcement Learning Reward Function for Fast Autonomous Collision Avoidance.

Redesigned by RL Specialist based on operational orbital mechanics:
1. Direct Risk Reduction Maximization:
   R_risk_reduction = w_risk_reduction * (Risk_t - Risk_{t+1})
   Directly rewards actions proportional to the magnitude of risk minimized.
   The higher the risk minimized, the higher the reward.
2. Continuous Non-Saturating Clearance Potential:
   Sublinear clearance metric b / (b + R_ref) guarantees strong, non-vanishing
   policy gradient across the entire operational envelope (0 to 1,000+ m) without
   the artificial 50m saturation cliff.
3. Linear Propellant Expenditure Penalty:
   Strongly penalizes unnecessary thruster firing, incentivizing the agent
   to execute decisive, early burns and coast once safety is guaranteed.
4. Action Smoothness Penalty Removed:
   Eliminated action-change damping (w_smooth = 0.0) so the policy can fire
   instantaneous, sharp impulsive maneuvers without resistance.
5. Potential-Based Reward Shaping (PBRS):
   Maintains telescoping shaping gamma * Phi(s') - Phi(s) for policy invariance.
6. Catastrophic Collision Penalty (-1000) & Safe Encounter Completion Bonus (+200).
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np


@dataclass
class RewardWeights:
    """Weights and parameters for the risk-minimizing reward function."""
    w_terminal_collision: float = 1000.0
    w_terminal_safe: float = 200.0
    w_risk_reduction: float = 50.0  # Reward proportional to risk minimized (User suggestion)
    w_miss: float = 20.0            # Continuous clearance potential weight
    w_risk: float = 25.0            # Potential risk penalty weight
    w_fuel: float = 10.0            # Linear fuel consumption penalty (User suggestion)
    w_orbit: float = 0.05           # Low orbit slot deviation penalty
    w_smooth: float = 0.0           # Smoothness removed per user instruction
    gamma_discount: float = 0.99
    r_ref_m: float = 250.0          # Sublinear clearance scale distance (m)
    pc_safe_threshold: float = 1e-6 # Target safe Pc threshold
    delta_v_max_mps: float = 5.0    # Max delta-v per step
    orbit_dev_max_m: float = 2000.0
    # Legacy aliases for backward compatibility with existing tests
    r_safe_m: float = 50.0
    pc_acceptable: float = 1e-4


@dataclass
class RewardBreakdown:
    """Decomposition of individual reward terms for telemetry and debugging."""
    total_reward: float
    shaping_reward: float
    risk_reduction_reward: float
    fuel_penalty: float
    orbit_penalty: float
    smooth_penalty: float
    terminal_reward: float
    delta_risk: float


class CollisionAvoidanceReward:
    """
    Calculates step rewards and tracks potential for fast-learning collision avoidance.
    """

    def __init__(self, weights: Optional[RewardWeights] = None):
        self.w = weights or RewardWeights()
        self._prev_risk: float = 0.0
        self._previous_potential: float = 0.0

    def compute_risk(self, miss_distance_m: float, pc_value: float) -> float:
        """
        Quantifies composite encounter risk in [0, 1+]:
        - Foster collision probability log-scale risk (ranges from 0 at Pc <= 1e-8 to 1.0 at Pc = 1.0)
        - B-plane miss distance proximity deficit (ranges from 0 at miss >= 500m to 1.0 at miss = 0m)
        """
        log_pc = np.log10(max(1e-12, min(1.0, pc_value)))
        log_safe = np.log10(self.w.pc_safe_threshold)  # -6.0 or -8.0
        # Risk from Pc: normalized to [0, 1.0] over [1e-6, 1.0]
        risk_pc = max(0.0, (log_pc - log_safe) / (-log_safe))

        # Risk from miss distance proximity deficit: 1.0 when miss=0, 0.0 when miss >= target_clearance
        r_target = max(50.0, 2.0 * self.w.r_ref_m)  # default 500m
        risk_prox = max(0.0, (r_target - min(r_target, miss_distance_m)) / r_target)

        # Composite risk index: 65% collision probability weight + 35% geometric proximity deficit
        return float(0.65 * risk_pc + 0.35 * risk_prox)

    def compute_potential(self, miss_distance_m: float, pc_value: float) -> float:
        """
        Smooth, non-saturating safety potential Phi(s):
        - Sublinear clearance b / (b + R_ref): continuously rewards expanding miss distance
          from 0 to 1,000+ meters with diminishing returns, avoiding artificial saturation cliff.
        - Negative risk penalty based on composite risk.
        """
        clearance = miss_distance_m / (miss_distance_m + self.w.r_ref_m)
        risk = self.compute_risk(miss_distance_m, pc_value)
        return float(self.w.w_miss * clearance - self.w.w_risk * risk)

    def reset(self, initial_miss_distance_m: float, initial_pc: float) -> None:
        """Initializes potential function and risk tracker at the start of an episode."""
        self._prev_risk = self.compute_risk(initial_miss_distance_m, initial_pc)
        self._previous_potential = self.compute_potential(initial_miss_distance_m, initial_pc)

    def compute_reward(
        self,
        current_miss_m: float,
        current_pc: float,
        delta_v_spent_mps: float,
        orbit_deviation_m: float,
        current_action: np.ndarray,
        previous_action: np.ndarray,
        is_terminal: bool,
        is_collision: bool,
    ) -> Tuple[float, RewardBreakdown]:
        """
        Computes total reward for the current step.

        Returns:
            (total_reward, RewardBreakdown)
        """
        # 1. Direct Risk Reduction Reward ("higher it minimizes more reward it gets")
        current_risk = self.compute_risk(current_miss_m, current_pc)
        delta_risk = self._prev_risk - current_risk
        risk_reduction_reward = self.w.w_risk_reduction * delta_risk
        self._prev_risk = current_risk

        # 2. Potential-Based Reward Shaping: gamma * Phi(s') - Phi(s)
        current_potential = self.compute_potential(current_miss_m, current_pc)
        shaping_reward = self.w.gamma_discount * current_potential - self._previous_potential
        self._previous_potential = current_potential

        # 3. Fuel penalty: proportional to Delta-v consumed
        fuel_penalty = -self.w.w_fuel * (delta_v_spent_mps / max(0.1, self.w.delta_v_max_mps))

        # 4. Orbit deviation penalty (minimal during evasive maneuver)
        orbit_ratio = min(2.0, max(0.0, orbit_deviation_m) / max(1.0, self.w.orbit_dev_max_m))
        orbit_penalty = -self.w.w_orbit * orbit_ratio

        # 5. Action smoothness penalty (0.0: removed per user instruction)
        smooth_penalty = -self.w.w_smooth * float(np.sum((current_action - previous_action)**2))

        # 6. Terminal bonuses / penalties at TCA
        terminal_reward = 0.0
        if is_terminal:
            if is_collision:
                terminal_reward = -self.w.w_terminal_collision
            elif (not is_collision) and (current_miss_m >= self.w.r_safe_m) and (current_pc <= self.w.pc_acceptable):
                terminal_reward = +self.w.w_terminal_safe

        total = shaping_reward + risk_reduction_reward + fuel_penalty + orbit_penalty + smooth_penalty + terminal_reward

        breakdown = RewardBreakdown(
            total_reward=float(total),
            shaping_reward=float(shaping_reward),
            risk_reduction_reward=float(risk_reduction_reward),
            fuel_penalty=float(fuel_penalty),
            orbit_penalty=float(orbit_penalty),
            smooth_penalty=float(smooth_penalty),
            terminal_reward=float(terminal_reward),
            delta_risk=float(delta_risk),
        )

        return float(total), breakdown
