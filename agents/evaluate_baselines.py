"""
Monte Carlo Baseline Evaluation Runner:
Executes 1000+ randomized conjunction episodes per baseline policy and computes
comprehensive statistical benchmarks:
- Collision rate (%)
- Success rate (%)
- Mean and 95th-percentile Delta-v expenditure (m/s)
- Miss distance distribution (mean, median, std)
- Mean collision probability Pc at TCA
- Mean propellant remaining (%)

Saves structured results to artifacts and console summary.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

# Ensure workspace root is in sys.path
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np

from envs.asteroid_dodger_env import AsteroidDodgerEnv
from agents.baselines import (
    PassivePolicy,
    OptimalBPlanePolicy,
    ThresholdPcPolicy,
    CWMPCBaselinePolicy,
    evaluate_policy_monte_carlo,
    BaselineEvaluationMetrics,
)


def run_comprehensive_baseline_benchmark(
    num_episodes_per_policy: int = 250,  # 250 x 4 policies = 1000 total episodes
    step_dt_s: float = 10.0,
    regime: str = "tactical",
    output_json_path: Optional[str] = None,
) -> Dict[str, Dict]:
    """
    Evaluates all 4 classical baselines across randomized encounter scenarios.
    """
    print("=" * 80)
    print(f"STARTING BASELINE BENCHMARK ({regime.upper()} REGIME - {num_episodes_per_policy} EPS/POLICY)")
    print("=" * 80)

    env = AsteroidDodgerEnv(step_dt_s=step_dt_s, regime=regime)

    policies = [
        ("Passive (No-Maneuver)", PassivePolicy()),
        ("Optimal B-Plane Deflection", OptimalBPlanePolicy(r_safe_m=60.0)),
        ("Threshold-Pc Heuristic", ThresholdPcPolicy(pc_threshold=1e-4, r_safe_m=60.0)),
        ("CW-MPC Receding Horizon", CWMPCBaselinePolicy(r_safe_m=60.0)),
    ]

    results = {}

    for name, policy in policies:
        print(f"\nEvaluating: {name} ...")
        t0 = time.perf_counter()
        metrics = evaluate_policy_monte_carlo(
            policy=policy,
            env=env,
            num_episodes=num_episodes_per_policy,
            seed_start=10000,
        )
        elapsed = time.perf_counter() - t0

        print(f"Finished {num_episodes_per_policy} episodes in {elapsed:.1f} s ({elapsed/num_episodes_per_policy*1000:.1f} ms/ep)")
        print(f"  Collision Rate:    {metrics.collision_rate_percent:.2f}%")
        print(f"  Success Rate:      {metrics.success_rate_percent:.2f}%")
        print(f"  Mean Miss Dist:    {metrics.mean_miss_distance_m:.1f} m (median: {metrics.median_miss_distance_m:.1f} m)")
        print(f"  Mean Delta-v:      {metrics.mean_delta_v_spent_mps:.3f} m/s (P95: {metrics.p95_delta_v_spent_mps:.3f} m/s)")
        print(f"  Mean Pc at TCA:    {metrics.mean_pc_at_tca:.4e}")
        print(f"  Fuel Remaining:    {metrics.mean_fuel_remaining_percent:.2f}%")

        results[name] = {
            "policy_name": metrics.policy_name,
            "num_episodes": metrics.num_episodes,
            "collision_rate_percent": metrics.collision_rate_percent,
            "success_rate_percent": metrics.success_rate_percent,
            "mean_miss_distance_m": metrics.mean_miss_distance_m,
            "std_miss_distance_m": metrics.std_miss_distance_m,
            "median_miss_distance_m": metrics.median_miss_distance_m,
            "mean_delta_v_spent_mps": metrics.mean_delta_v_spent_mps,
            "p95_delta_v_spent_mps": metrics.p95_delta_v_spent_mps,
            "mean_pc_at_tca": metrics.mean_pc_at_tca,
            "mean_fuel_remaining_percent": metrics.mean_fuel_remaining_percent,
            "elapsed_seconds": elapsed,
        }

    if output_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
        with open(output_json_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved benchmark metrics to {output_json_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run baseline evaluation benchmarks.")
    parser.add_argument("--episodes", type=int, default=250, help="Episodes per policy")
    parser.add_argument("--regime", type=str, default="tactical", help="tactical or strategic")
    parser.add_argument("--output", type=str, default="configs/baselines_results.json", help="Output JSON path")
    args = parser.parse_args()

    run_comprehensive_baseline_benchmark(
        num_episodes_per_policy=args.episodes,
        regime=args.regime,
        output_json_path=args.output,
    )
