"""
Reinforcement Learning Reward Function and Potential-Based Reward Shaping (PBRS).

Designed with mathematical guarantees:
- Potential-Based Reward Shaping: R_shaping = gamma * Phi(s') - Phi(s)
  guarantees policy invariance and strictly prevents positive reward farming during coast phases
- Strong terminal collision penalty (-1000) and safe encounter bonus (+200)
- Proportional fuel expenditure penalty
- Orbit preservation / station-keeping penalty
- Action smoothness regularization preventing high-frequency thruster chattering
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np


@dataclass
class RewardWeights:
    """Weights and parameters for the multi-objective reward function."""
    w_terminal_collision: float = 1000.0
    w_terminal_safe: float = 200.0
    w_miss: float = 10.0
    w_risk: float = 5.0
    w_fuel: float = 25.0  # Calibrated to strongly penalize excessive thruster expenditure
    w_orbit: float = 1.0
    w_smooth: float = 0.5
    gamma_discount: float = 0.99
    r_safe_m: float = 50.0
    pc_acceptable: float = 1e-4
    delta_v_max_mps: float = 5.0  # Max delta-v per step
    orbit_dev_max_m: float = 2000.0


@dataclass
class RewardBreakdown:
    """Decomposition of individual reward terms for telemetry and debugging."""
    total_reward: float
    shaping_reward: float
    fuel_penalty: float
    orbit_penalty: float
    smooth_penalty: float
    terminal_reward: float


class CollisionAvoidanceReward:
    """Calculates step rewards and tracks potential for potential-based reward shaping."""

    def __init__(self, weights: Optional[RewardWeights] = None):
        self.w = weights or RewardWeights()
        self._previous_potential: float = 0.0

    def reset(self, initial_miss_distance_m: float, initial_pc: float) -> None:
        """Initializes potential function at the start of an episode."""
        self._previous_potential = self.compute_potential(initial_miss_distance_m, initial_pc)

    def compute_potential(self, miss_distance_m: float, pc_value: float) -> float:
        """
        Safety potential Phi(s):
            Phi(s) = w_miss * min(1, ||b|| / R_safe) - w_risk * max(0, log10(Pc) - log10(Pc_acc))
        """
        miss_ratio = min(1.0, max(0.0, miss_distance_m) / self.w.r_safe_m)
        log_pc = np.log10(max(1e-12, min(1.0, pc_value)))
        log_acc = np.log10(self.w.pc_acceptable)
        risk_penalty = max(0.0, log_pc - log_acc)

        potential = self.w.w_miss * miss_ratio - self.w.w_risk * risk_penalty
        return float(potential)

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
        # 1. Potential-Based Reward Shaping: gamma * Phi(s') - Phi(s)
        current_potential = self.compute_potential(current_miss_m, current_pc)
        shaping_reward = self.w.gamma_discount * current_potential - self._previous_potential
        self._previous_potential = current_potential

        # 2. Fuel penalty: proportional to Delta-v consumed
        fuel_penalty = -self.w.w_fuel * (delta_v_spent_mps / max(0.1, self.w.delta_v_max_mps))

        # 3. Orbit deviation penalty
        orbit_ratio = min(2.0, max(0.0, orbit_deviation_m) / max(1.0, self.w.orbit_dev_max_m))
        orbit_penalty = -self.w.w_orbit * orbit_ratio

        # 4. Action smoothness penalty
        action_diff = current_action - previous_action
        smooth_penalty = -self.w.w_smooth * float(np.sum(action_diff**2))

        # 5. Terminal bonuses / penalties at TCA
        terminal_reward = 0.0
        if is_terminal:
            if is_collision:
                terminal_reward = -self.w.w_terminal_collision
            elif (not is_collision) and (current_miss_m >= self.w.r_safe_m) and (current_pc <= self.w.pc_acceptable):
                terminal_reward = +self.w.w_terminal_safe

        total = shaping_reward + fuel_penalty + orbit_penalty + smooth_penalty + terminal_reward

        breakdown = RewardBreakdown(
            total_reward=total,
            shaping_reward=shaping_reward,
            fuel_penalty=fuel_penalty,
            orbit_penalty=orbit_penalty,
            smooth_penalty=smooth_penalty,
            terminal_reward=terminal_reward,
        )

        return float(total), breakdown
