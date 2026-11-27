import os
import sys
import numpy as np
import json
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

from stable_baselines3 import PPO
from envs.asteroid_dodger_env import AsteroidDodgerEnv

def evaluate_model(model_path, num_episodes=50, base_seed=1000):
    env = AsteroidDodgerEnv(regime='tactical', include_covariance=True)
    model = PPO.load(model_path)
    
    total_dvs = []
    miss_distances = []
    orbit_devs = []
    burn_step_counts = []
    total_steps_list = []
    pcs = []
    collisions = 0
    
    for ep in range(num_episodes):
        obs, info = env.reset(seed=base_seed + ep)
        ep_dv = 0.0
        burn_steps = 0
        total_steps = 0
        terminated = False
        truncated = False
        
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            step_dv = float(info.get('delta_v_spent_mps', 0.0))
            if step_dv > 1e-4:
                burn_steps += 1
            ep_dv += step_dv
            total_steps += 1
            
        if info.get('collision', False):
            collisions += 1
        total_dvs.append(ep_dv)
        miss_distances.append(info.get('miss_distance_m', 0.0))
        orbit_devs.append(info.get('orbit_deviation_m', 0.0))
        burn_step_counts.append(burn_steps)
        total_steps_list.append(total_steps)
        pcs.append(info.get('pc', 0.0))
        
    return {
        'model': model_path,
        'episodes': num_episodes,
        'collisions': collisions,
        'collision_rate_pct': (collisions / num_episodes) * 100.0,
        'mean_delta_v_mps': float(np.mean(total_dvs)),
        'median_delta_v_mps': float(np.median(total_dvs)),
        'mean_miss_distance_m': float(np.mean(miss_distances)),
        'median_miss_distance_m': float(np.median(miss_distances)),
        'mean_orbit_dev_m': float(np.mean(orbit_devs)),
        'median_orbit_dev_m': float(np.median(orbit_devs)),
        'mean_burn_fraction_pct': float(np.mean(np.array(burn_step_counts) / np.array(total_steps_list)) * 100.0),
        'mean_pc': float(np.mean(pcs)),
    }

if __name__ == '__main__':
    print('Evaluating original model (agents/models/ppo_asteroid_dodger_prev.zip)...')
    orig_res = evaluate_model('agents/models/ppo_asteroid_dodger_prev.zip', num_episodes=50)
    print('Evaluating dual-regime model (agents/models/ppo_asteroid_dodger_prev2.zip)...')
    prev_res = evaluate_model('agents/models/ppo_asteroid_dodger_prev2.zip', num_episodes=50)
    print('Evaluating new Pareto-optimal model (agents/models/ppo_asteroid_dodger.zip)...')
    new_res = evaluate_model('agents/models/ppo_asteroid_dodger.zip', num_episodes=50)

    print('\n' + '='*88)
    print('EVALUATION COMPARISON: ORIGINAL vs DUAL-REGIME vs PARETO-OPTIMAL (NEW)')
    print('='*88)
    print(f"{'Metric':<30} | {'Original':<16} | {'Dual-Regime':<16} | {'Pareto (New)':<16}")
    print('-'*88)
    print(f"{'Collision Rate (%)':<30} | {orig_res['collision_rate_pct']:>15.1f}% | {prev_res['collision_rate_pct']:>15.1f}% | {new_res['collision_rate_pct']:>15.1f}%")
    print(f"{'Mean Delta-V (m/s)':<30} | {orig_res['mean_delta_v_mps']:>16.3f} | {prev_res['mean_delta_v_mps']:>16.3f} | {new_res['mean_delta_v_mps']:>16.3f}")
    print(f"{'Median Delta-V (m/s)':<30} | {orig_res['median_delta_v_mps']:>16.3f} | {prev_res['median_delta_v_mps']:>16.3f} | {new_res['median_delta_v_mps']:>16.3f}")
    print(f"{'Mean Miss Distance (m)':<30} | {orig_res['mean_miss_distance_m']:>16.1f} | {prev_res['mean_miss_distance_m']:>16.1f} | {new_res['mean_miss_distance_m']:>16.1f}")
    print(f"{'Median Miss Distance (m)':<30} | {orig_res['median_miss_distance_m']:>16.1f} | {prev_res['median_miss_distance_m']:>16.1f} | {new_res['median_miss_distance_m']:>16.1f}")
    print(f"{'Burn Steps Fraction (%)':<30} | {orig_res['mean_burn_fraction_pct']:>15.1f}% | {prev_res['mean_burn_fraction_pct']:>15.1f}% | {new_res['mean_burn_fraction_pct']:>15.1f}%")
    print(f"{'Mean Collision Prob Pc':<30} | {orig_res['mean_pc']:>16.2e} | {prev_res['mean_pc']:>16.2e} | {new_res['mean_pc']:>16.2e}")
    print('='*88)

    with open('agents/models/comparison_results.json', 'w') as f:
        json.dump({'original': orig_res, 'dual_regime': prev_res, 'pareto_new': new_res}, f, indent=2)
    print('\nResults saved to agents/models/comparison_results.json')
