"""
Comprehensive Monte Carlo Evaluation & Ablation Suite.

Evaluates trained RL agents (PPO, SAC, Ablations) against Classical Baselines
(Passive, Optimal B-Plane, Threshold-Pc, CW-MPC) across 1,000+ Monte Carlo episodes
with exact seed alignment, statistical confidence intervals, and condition stratifications.
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

import numpy as np
import scipy.stats as stats
from stable_baselines3 import PPO, SAC

from envs.asteroid_dodger_env import AsteroidDodgerEnv
from agents.baselines import (
    PassivePolicy,
    OptimalBPlanePolicy,
    ThresholdPcPolicy,
    CWMPCBaselinePolicy,
)


def wilson_score_interval(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Calculates Wilson score confidence interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    z = stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0)
    p_hat = k / n
    denom = 1.0 + (z**2) / n
    center = (p_hat + (z**2) / (2 * n)) / denom
    half_width = (z * np.sqrt((p_hat * (1.0 - p_hat) + (z**2) / (4 * n)) / n)) / denom
    lower = max(0.0, center - half_width) * 100.0
    upper = min(1.0, center + half_width) * 100.0
    return float(lower), float(upper)


class RLAgentPolicyWrapper:
    """Wraps a Stable-Baselines3 model for standard policy evaluation."""
    def __init__(self, model, name: str, is_discrete: bool = False):
        self.model = model
        self.name = name
        self.is_discrete = is_discrete

    def compute_action(self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> Any:
        action, _ = self.model.predict(obs, deterministic=True)
        if self.is_discrete:
            return int(action)
        return action

    def act(self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> Any:
        return self.compute_action(obs, info)

    def reset(self):
        pass


def evaluate_policy(
    policy,
    env: AsteroidDodgerEnv,
    num_episodes: int = 250,
    base_seed: int = 1000,
) -> Dict[str, Any]:
    """Evaluates a policy over num_episodes with fixed random seeds."""
    collisions = 0
    successes = 0
    miss_distances = []
    delta_vs = []
    pcs_at_tca = []
    fuel_remaining = []
    orbit_devs = []
    warning_times = []
    approach_speeds = []
    episode_durations = []

    t_start_total = time.time()

    for ep in range(num_episodes):
        ep_seed = base_seed + ep
        obs, info = env.reset(seed=ep_seed)
        if hasattr(policy, "reset"):
            policy.reset()

        ep_dv = 0.0
        terminated = False
        truncated = False
        step_count = 0
        t0_ep = time.time()

        while not (terminated or truncated):
            if hasattr(policy, "act"):
                action = policy.act(obs, info)
            elif hasattr(policy, "compute_action"):
                action = policy.compute_action(obs, info)
            else:
                action = policy(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_dv += info.get("delta_v_spent_mps", 0.0)
            step_count += 1

        dt_ep = time.time() - t0_ep
        episode_durations.append(dt_ep)

        is_collision = info.get("collision", False)
        miss_m = info.get("miss_distance_m", 0.0)
        pc_tca = info.get("pc", 0.0)
        fuel_pct = (info.get("fuel_mass_kg", 100.0) / 100.0) * 100.0
        r_dev = info.get("orbit_deviation_m", 0.0)
        t_warn = env.scenario_params.t_warning_s
        v_rel = env.scenario_params.v_rel_mag_mps

        if is_collision:
            collisions += 1
        elif miss_m > 50.0:  # R_safe
            successes += 1

        miss_distances.append(miss_m)
        delta_vs.append(ep_dv)
        pcs_at_tca.append(pc_tca)
        fuel_remaining.append(fuel_pct)
        orbit_devs.append(r_dev)
        warning_times.append(t_warn)
        approach_speeds.append(v_rel)

    total_time = time.time() - t_start_total
    miss_arr = np.array(miss_distances)
    dv_arr = np.array(delta_vs)
    pc_arr = np.array(pcs_at_tca)
    warn_arr = np.array(warning_times)

    col_rate = (collisions / num_episodes) * 100.0
    col_ci_low, col_ci_high = wilson_score_interval(collisions, num_episodes)
    succ_rate = (successes / num_episodes) * 100.0
    succ_ci_low, succ_ci_high = wilson_score_interval(successes, num_episodes)

    # Stratified analysis by warning time
    short_mask = warn_arr < 300.0
    long_mask = warn_arr >= 300.0

    return {
        "policy_name": getattr(policy, "name", policy.__class__.__name__),
        "num_episodes": num_episodes,
        "collision_rate_percent": float(col_rate),
        "collision_rate_ci_95": [col_ci_low, col_ci_high],
        "success_rate_percent": float(succ_rate),
        "success_rate_ci_95": [succ_ci_low, succ_ci_high],
        "miss_distance_m": {
            "mean": float(np.mean(miss_arr)),
            "std": float(np.std(miss_arr)),
            "median": float(np.median(miss_arr)),
            "p5": float(np.percentile(miss_arr, 5)),
            "p95": float(np.percentile(miss_arr, 95)),
        },
        "delta_v_spent_mps": {
            "mean": float(np.mean(dv_arr)),
            "std": float(np.std(dv_arr)),
            "median": float(np.median(dv_arr)),
            "p95": float(np.percentile(dv_arr, 95)),
            "max": float(np.max(dv_arr)),
        },
        "mean_pc_at_tca": float(np.mean(pc_arr)),
        "median_pc_at_tca": float(np.median(pc_arr)),
        "mean_fuel_remaining_percent": float(np.mean(fuel_remaining)),
        "stratified_by_warning_time": {
            "short_warning_under_300s": {
                "count": int(np.sum(short_mask)),
                "mean_miss_m": float(np.mean(miss_arr[short_mask])) if np.any(short_mask) else 0.0,
                "mean_delta_v_mps": float(np.mean(dv_arr[short_mask])) if np.any(short_mask) else 0.0,
                "mean_pc": float(np.mean(pc_arr[short_mask])) if np.any(short_mask) else 0.0,
            },
            "long_warning_over_300s": {
                "count": int(np.sum(long_mask)),
                "mean_miss_m": float(np.mean(miss_arr[long_mask])) if np.any(long_mask) else 0.0,
                "mean_delta_v_mps": float(np.mean(dv_arr[long_mask])) if np.any(long_mask) else 0.0,
                "mean_pc": float(np.mean(pc_arr[long_mask])) if np.any(long_mask) else 0.0,
            },
        },
        "elapsed_seconds": float(total_time),
        "mean_step_time_ms": float(np.mean(episode_durations) / max(1, np.mean([len(episode_durations)])) * 1000.0),
    }


def run_full_evaluation(
    episodes_per_policy: int = 250,
    base_seed: int = 1000,
    output_json: str = "configs/evaluation_results.json",
):
    print("=" * 80)
    print("   MONTE CARLO EVALUATION & ABLATION BENCHMARK (1000+ EPISODES)")
    print(f"   Episodes per policy: {episodes_per_policy} (Base Seed: {base_seed})")
    print(f"   Output results:      {output_json}")
    print("=" * 80)

    results = {}

    # 1. Classical Baselines
    baseline_defs = [
        ("Passive (No-Maneuver)", PassivePolicy(), False, True),
        ("Optimal B-Plane Deflection", OptimalBPlanePolicy(), False, True),
        ("Threshold-Pc Heuristic", ThresholdPcPolicy(pc_threshold=1e-4), False, True),
        ("CW-MPC Receding Horizon", CWMPCBaselinePolicy(), False, True),
    ]

    for name, pol, disc, incl_cov in baseline_defs:
        print(f"\n---> Evaluating Baseline: {name} ({episodes_per_policy} episodes)...")
        env = AsteroidDodgerEnv(
            discrete_actions=disc,
            regime="tactical",
            include_covariance=incl_cov,
        )
        res = evaluate_policy(pol, env, num_episodes=episodes_per_policy, base_seed=base_seed)
        results[name] = res
        print(f"     Collision Rate: {res['collision_rate_percent']:.2f}% (95% CI: [{res['collision_rate_ci_95'][0]:.2f}%, {res['collision_rate_ci_95'][1]:.2f}%])")
        print(f"     Mean Miss:      {res['miss_distance_m']['mean']:.1f} m (Median: {res['miss_distance_m']['median']:.1f} m)")
        print(f"     Mean Delta-v:   {res['delta_v_spent_mps']['mean']:.3f} m/s (P95: {res['delta_v_spent_mps']['p95']:.3f} m/s)")
        print(f"     Mean Pc at TCA: {res['mean_pc_at_tca']:.2e}")

    # 2. RL Agents & Ablations
    rl_models = [
        ("PPO (Continuous, Full Covariance)", "agents/models/ppo_asteroid_dodger.zip", PPO, False, True),
        ("SAC (Continuous Off-Policy)", "agents/models/sac_asteroid_dodger.zip", SAC, False, True),
        ("PPO Ablation (No Covariance in Obs)", "agents/models/ppo_no_cov.zip", PPO, False, False),
        ("PPO Ablation (Discrete Actions)", "agents/models/ppo_discrete.zip", PPO, True, True),
    ]

    for name, model_path, algo_cls, disc, incl_cov in rl_models:
        if not os.path.exists(model_path):
            print(f"\n[Warning] Model checkpoint not found: {model_path}. Skipping {name}.")
            continue

        print(f"\n---> Evaluating RL Agent: {name} ({episodes_per_policy} episodes)...")
        model = algo_cls.load(model_path)
        pol = RLAgentPolicyWrapper(model, name=name, is_discrete=disc)
        env = AsteroidDodgerEnv(
            discrete_actions=disc,
            regime="tactical",
            include_covariance=incl_cov,
        )
        res = evaluate_policy(pol, env, num_episodes=episodes_per_policy, base_seed=base_seed)
        results[name] = res
        print(f"     Collision Rate: {res['collision_rate_percent']:.2f}% (95% CI: [{res['collision_rate_ci_95'][0]:.2f}%, {res['collision_rate_ci_95'][1]:.2f}%])")
        print(f"     Mean Miss:      {res['miss_distance_m']['mean']:.1f} m (Median: {res['miss_distance_m']['median']:.1f} m)")
        print(f"     Mean Delta-v:   {res['delta_v_spent_mps']['mean']:.3f} m/s (P95: {res['delta_v_spent_mps']['p95']:.3f} m/s)")
        print(f"     Mean Pc at TCA: {res['mean_pc_at_tca']:.2e}")

    # Save to JSON
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Success] Full evaluation results saved to: {output_json}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=250)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output", type=str, default="configs/evaluation_results.json")
    args = parser.parse_args()

    run_full_evaluation(
        episodes_per_policy=args.episodes,
        base_seed=args.seed,
        output_json=args.output,
    )
