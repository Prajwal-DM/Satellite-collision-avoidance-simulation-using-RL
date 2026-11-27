"""
Reinforcement Learning Reward Function for Fast Autonomous Collision Avoidance.

Fine-tuned for Dual-Regime Collision Avoidance & Fuel Conservation:
1. Threat / Evasive Regime (Risk above safety threshold):
   - Thrusters HAVE to fire to minimize risk.
   - Direct Risk Reduction Reward: R_risk_reduction = w_risk_reduction * (Risk_t - Risk_{t+1})
   - Inaction Penalty: Idling when risk is high incurs an active inaction penalty.
   - Modest base fuel penalty so safety dominates evasive action.
2. Safe / Coasting Regime (Risk minimized below threshold: Pc <= pc_safe_threshold & miss >= r_safe_target_m):
   - Safety target achieved: clearance potential saturates (no reward for wasteful burning into deep space).
   - Fuel matters: Further thrusting is actively punished with a heavy Excess Thrust Penalty.
   - Coasting Bonus: Satellite is rewarded for preserving fuel and coasting safely along its new orbit.
3. Potential-Based Reward Shaping (PBRS):
   Maintains telescoping shaping gamma * Phi(s') - Phi(s) for policy invariance.
4. Terminal bonuses: Catastrophic Collision Penalty (-1000) & Safe Encounter Completion Bonus (+200).
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np


@dataclass
class RewardWeights:
    """Weights and parameters for the risk-minimizing Pareto-optimal reward function."""
    w_terminal_collision: float = 1000.0
    w_terminal_safe: float = 200.0
    w_terminal_safe_base: float = 100.0        # Base survival bonus at TCA
    w_terminal_clearance: float = 50.0         # Bounded closest-approach bonus (saturates at r_safe_target_m)
    w_terminal_fuel_preserved: float = 50.0    # Propellant conservation bonus at TCA
    dv_budget_ref_mps: float = 100.0           # Reference Delta-v budget for terminal fuel bonus scaling
    w_risk_reduction: float = 50.0  # Reward proportional to risk minimized
    w_miss: float = 20.0            # Continuous clearance potential weight
    w_risk: float = 25.0            # Potential risk penalty weight
    w_fuel: float = 10.0            # Base linear fuel consumption penalty
    w_excess_thrust: float = 40.0   # Heavy punishment for thrusting after risk is minimized
    w_coasting_bonus: float = 2.0   # Positive reward for coasting once safe
    w_inaction_penalty: float = 5.0 # Penalty for idling when risk is critically high
    w_orbit: float = 0.05           # Low orbit slot deviation penalty
    w_smooth: float = 0.5           # Directional smoothness penalty to hold single burn axis
    gamma_discount: float = 0.99
    r_ref_m: float = 250.0          # Sublinear clearance scale distance (m)
    r_safe_coast_m: float = 200.0   # Safe coasting distance threshold where collision risk is minimized (m)
    r_safe_target_m: float = 500.0  # Pareto upper clearance target where shaping & terminal bonus saturate (m)
    pc_safe_threshold: float = 1e-5 # Target safe Pc threshold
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
    excess_thrust_penalty: float = 0.0
    coasting_bonus: float = 0.0
    inaction_penalty: float = 0.0
    is_safe: bool = False
    terminal_clearance_bonus: float = 0.0
    terminal_fuel_bonus: float = 0.0


class CollisionAvoidanceReward:
    """
    Calculates step rewards and tracks potential for fast-learning collision avoidance.
    """

    def __init__(self, weights: Optional[RewardWeights] = None):
        self.w = weights or RewardWeights()
        self._prev_risk: float = 0.0
        self._previous_potential: float = 0.0
        self._cumulative_dv_mps: float = 0.0

    def compute_risk(self, miss_distance_m: float, pc_value: float) -> float:
        """
        Quantifies composite encounter risk in [0, 1+]:
        - Foster collision probability log-scale risk (ranges from 0 at Pc <= pc_safe_threshold to 1.0 at Pc = 1.0)
        - B-plane miss distance proximity deficit (ranges from 0 at miss >= r_safe_target_m to 1.0 at miss = 0m)
        """
        log_pc = np.log10(max(1e-12, min(1.0, pc_value)))
        log_safe = np.log10(self.w.pc_safe_threshold)  # e.g. -5.0 or -6.0
        # Risk from Pc: normalized to [0, 1.0] over [pc_safe_threshold, 1.0]
        risk_pc = max(0.0, (log_pc - log_safe) / (-log_safe))

        # Risk from miss distance proximity deficit: 1.0 when miss=0, 0.0 when miss >= r_safe_coast_m
        r_coast = max(50.0, self.w.r_safe_coast_m)  # default 200m
        risk_prox = max(0.0, (r_coast - min(r_coast, miss_distance_m)) / r_coast)

        # Composite risk index: 65% collision probability weight + 35% geometric proximity deficit
        return float(0.65 * risk_pc + 0.35 * risk_prox)

    def is_risk_minimized(self, miss_distance_m: float, pc_value: float) -> bool:
        """
        Returns True if risk has been minimized to the safe coasting operational threshold:
        1. Collision probability Pc <= pc_safe_threshold (e.g. <= 1e-5)
        2. Miss distance >= r_safe_coast_m (e.g. >= 200m)
        """
        return bool(pc_value <= self.w.pc_safe_threshold and miss_distance_m >= self.w.r_safe_coast_m)

    def compute_potential(self, miss_distance_m: float, pc_value: float) -> float:
        """
        Smooth, non-saturating safety potential Phi(s):
        - Sublinear clearance min(r_target, b) / (min(r_target, b) + R_ref):
          rewards expanding miss distance up to the safe target radius r_safe_target_m.
          Once safety is achieved (miss >= r_safe_target_m), clearance saturates
          so that the agent is not rewarded for unnecessary burning into deep space.
        - Negative risk penalty based on composite risk.
        """
        r_target = max(50.0, self.w.r_safe_target_m)
        effective_miss = min(r_target, max(0.0, miss_distance_m))
        clearance = effective_miss / (effective_miss + self.w.r_ref_m)
        risk = self.compute_risk(miss_distance_m, pc_value)
        return float(self.w.w_miss * clearance - self.w.w_risk * risk)

    def reset(self, initial_miss_distance_m: float, initial_pc: float) -> None:
        """Initializes potential function, risk tracker, and cumulative Delta-v at episode start."""
        self._prev_risk = self.compute_risk(initial_miss_distance_m, initial_pc)
        self._previous_potential = self.compute_potential(initial_miss_distance_m, initial_pc)
        self._cumulative_dv_mps = 0.0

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
        total_delta_v_spent_mps: Optional[float] = None,
    ) -> Tuple[float, RewardBreakdown]:
        """
        Computes total reward for the current step under the fine-tuned dual-regime Pareto policy:
        - When risk is high: thrusters must fire to reduce risk (risk reduction reward, inaction penalty).
        - Once risk is minimized to the threshold: clearance saturates, coasting is rewarded,
          and any further thrusting is punished.
        - At TCA terminal step (if safe): awards Bounded Terminal Pareto Reward combining
          survival base (+100), bounded closest-approach clearance (up to +50, saturating at 500m),
          and propellant conservation bonus (up to +50).
        """
        self._cumulative_dv_mps += max(0.0, float(delta_v_spent_mps))
        cum_dv = float(total_delta_v_spent_mps) if total_delta_v_spent_mps is not None else self._cumulative_dv_mps
        # 1. Direct Risk Reduction Reward ("higher it minimizes more reward it gets")
        current_risk = self.compute_risk(current_miss_m, current_pc)
        delta_risk = self._prev_risk - current_risk
        risk_reduction_reward = self.w.w_risk_reduction * delta_risk
        self._prev_risk = current_risk

        # 2. Potential-Based Reward Shaping: gamma * Phi(s') - Phi(s)
        current_potential = self.compute_potential(current_miss_m, current_pc)
        shaping_reward = self.w.gamma_discount * current_potential - self._previous_potential
        self._previous_potential = current_potential

        # Check if risk has been minimized to the operational target
        is_safe = self.is_risk_minimized(current_miss_m, current_pc)

        # 3. Base Fuel penalty: proportional to Delta-v consumed
        dv_ratio = delta_v_spent_mps / max(0.1, self.w.delta_v_max_mps)
        fuel_penalty = -self.w.w_fuel * dv_ratio

        # 4. Dual-Regime Thrust Punishment vs Inaction Enforcement:
        excess_thrust_penalty = 0.0
        coasting_bonus = 0.0
        inaction_penalty = 0.0

        if is_safe:
            # Safe regime: Risk is already minimized!
            # Fuel matters and further thrust is punished!
            if delta_v_spent_mps > 0.005:
                # Active punishment for wasting fuel when safety is already guaranteed
                excess_thrust_penalty = -self.w.w_excess_thrust * dv_ratio
            else:
                # Reward for coasting quietly and conserving propellant
                coasting_bonus = +self.w.w_coasting_bonus
        else:
            # Threat regime: Thrusters HAVE to fire to minimize risk!
            # If the satellite idly drifts toward collision without maneuvering, penalize inaction
            if delta_v_spent_mps < 0.005 and current_risk > 0.05:
                inaction_penalty = -self.w.w_inaction_penalty * current_risk

        # 5. Orbit deviation penalty (minimal during evasive maneuver, scales with displacement)
        orbit_ratio = min(2.0, max(0.0, orbit_deviation_m) / max(1.0, self.w.orbit_dev_max_m))
        orbit_penalty = -self.w.w_orbit * orbit_ratio

        # 6. Action smoothness penalty
        smooth_penalty = -self.w.w_smooth * float(np.sum((current_action - previous_action)**2))

        # 7. Bounded Terminal Pareto Reward / Collision Penalty at TCA
        terminal_reward = 0.0
        terminal_clearance_bonus = 0.0
        terminal_fuel_bonus = 0.0
        if is_terminal:
            if is_collision:
                terminal_reward = -self.w.w_terminal_collision
            elif (not is_collision) and (current_miss_m >= self.w.r_safe_m) and (current_pc <= self.w.pc_acceptable):
                r_target = max(50.0, self.w.r_safe_target_m)
                eff_miss = min(r_target, max(0.0, current_miss_m))
                # Normalized sublinear clearance in [0.0, 1.0], saturating at r_safe_target_m
                norm_clearance = (eff_miss / (eff_miss + self.w.r_ref_m)) * ((r_target + self.w.r_ref_m) / r_target)
                terminal_clearance_bonus = self.w.w_terminal_clearance * norm_clearance

                fuel_preserved_ratio = max(0.0, min(1.0, 1.0 - cum_dv / max(1.0, self.w.dv_budget_ref_mps)))
                terminal_fuel_bonus = self.w.w_terminal_fuel_preserved * fuel_preserved_ratio

                terminal_reward = self.w.w_terminal_safe_base + terminal_clearance_bonus + terminal_fuel_bonus

        total = (
            shaping_reward
            + risk_reduction_reward
            + fuel_penalty
            + excess_thrust_penalty
            + coasting_bonus
            + inaction_penalty
            + orbit_penalty
            + smooth_penalty
            + terminal_reward
        )

        breakdown = RewardBreakdown(
            total_reward=float(total),
            shaping_reward=float(shaping_reward),
            risk_reduction_reward=float(risk_reduction_reward),
            fuel_penalty=float(fuel_penalty),
            orbit_penalty=float(orbit_penalty),
            smooth_penalty=float(smooth_penalty),
            terminal_reward=float(terminal_reward),
            delta_risk=float(delta_risk),
            excess_thrust_penalty=float(excess_thrust_penalty),
            coasting_bonus=float(coasting_bonus),
            inaction_penalty=float(inaction_penalty),
            is_safe=is_safe,
            terminal_clearance_bonus=float(terminal_clearance_bonus),
            terminal_fuel_bonus=float(terminal_fuel_bonus),
        )

        return float(total), breakdown
