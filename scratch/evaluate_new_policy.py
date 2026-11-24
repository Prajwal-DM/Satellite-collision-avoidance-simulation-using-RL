"""
Evaluation script to benchmark the newly trained PPO collision avoidance policy
against random conjunction scenarios across various regimes and seeds.
"""

import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

from stable_baselines3 import PPO
from envs.asteroid_dodger_env import AsteroidDodgerEnv


def evaluate_policy(
    model_path: str = "agents/models/ppo_asteroid_dodger.zip",
    num_episodes: int = 25,
    seed_start: int = 100,
):
    print("=" * 75)
    print(f"BENCHMARK EVALUATION: {model_path}")
    print(f"Episodes: {num_episodes} | Regimes: Tactical, Extended, Random")
    print("=" * 75)

    if not os.path.exists(model_path):
        print(f"Error: Model file {model_path} does not exist!")
        return

    model = PPO.load(model_path)
    env = AsteroidDodgerEnv(discrete_actions=False, include_covariance=True)

    results = []

    for ep in range(num_episodes):
        seed = seed_start + ep
        obs, info = env.reset(seed=seed)
        done = False
        step_count = 0
        total_reward = 0.0
        spent_dv = 0.0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            spent_dv += float(np.linalg.norm(env._decode_action(action)))
            step_count += 1
            done = terminated or truncated

        collision = info.get("collision", False)
        miss_dist = info.get("miss_distance_m", 0.0)
        min_encounter_dist = info.get("actual_distance_m", 0.0)
        final_pc = info.get("pc", 0.0)
        fuel_left_kg = info.get("fuel_mass_kg", 0.0)
        fuel_pct = (fuel_left_kg / 100.0) * 100.0

        results.append({
            "seed": seed,
            "collision": collision,
            "miss_distance_m": miss_dist,
            "min_encounter_m": min_encounter_dist,
            "final_pc": final_pc,
            "delta_v_spent_mps": spent_dv,
            "fuel_left_pct": fuel_pct,
            "steps": step_count,
            "total_reward": total_reward,
        })

        status = "CRASH" if collision else "CLEAR"
        print(f"Ep {ep+1:02d} [Seed {seed}]: {status} | Miss: {miss_dist:7.1f}m | MinDist: {min_encounter_dist:7.1f}m | Pc: {final_pc:.2e} | Δv: {spent_dv:5.2f}m/s | Fuel: {fuel_pct:4.1f}%")

    collisions = sum(1 for r in results if r["collision"])
    mean_miss = np.mean([r["miss_distance_m"] for r in results])
    median_miss = np.median([r["miss_distance_m"] for r in results])
    mean_dv = np.mean([r["delta_v_spent_mps"] for r in results])
    mean_pc = np.mean([r["final_pc"] for r in results])
    success_rate = (num_episodes - collisions) / num_episodes * 100.0

    print("-" * 75)
    print(f"SUMMARY ({num_episodes} Encounters):")
    print(f"  Success Rate:        {success_rate:.1f}% ({num_episodes - collisions}/{num_episodes})")
    print(f"  Mean Miss Distance:  {mean_miss:.1f} m (Median: {median_miss:.1f} m)")
    print(f"  Mean Collision Prob: {mean_pc:.3e}")
    print(f"  Mean Delta-v Spent:  {mean_dv:.2f} m/s")
    print("=" * 75)
    return results


if __name__ == "__main__":
    evaluate_policy()
