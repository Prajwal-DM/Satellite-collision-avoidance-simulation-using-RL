import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

from stable_baselines3 import PPO
from envs.asteroid_dodger_env import AsteroidDodgerEnv

env = AsteroidDodgerEnv(regime='tactical', include_covariance=True)
prev_model = PPO.load('agents/models/ppo_asteroid_dodger_prev.zip')
new_model = PPO.load('agents/models/ppo_asteroid_dodger.zip')

for label, model in [('PREVIOUS MODEL', prev_model), ('RETRAINED MODEL', new_model)]:
    obs, info = env.reset(seed=1000)
    terminated = False
    truncated = False
    step = 0
    print(f'=== {label} (Seed 1000) ===')
    burns = []
    misses = []
    pcs = []
    cum_dv = 0.0
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        thrust_mag = float(np.linalg.norm(action))
        burns.append(thrust_mag)
        obs, reward, terminated, truncated, info = env.step(action)
        cum_dv += info.get('delta_v_spent_mps', 0.0)
        misses.append(info.get('miss_distance_m', 0.0))
        pcs.append(info.get('pc', 0.0))
        step += 1
    print(f'Total steps: {step}, Final miss: {info.get("miss_distance_m", 0.0):.1f}m, Delta-V: {cum_dv:.2f} m/s')
    thrust_profile = [f'{np.mean(burns[i:i+5]):.2f}' for i in range(0, len(burns), 5)]
    print('Thrust avg in 5-step windows:', ' -> '.join(thrust_profile[:10]))
    print(f'Final 5-step avg thrust: {np.mean(burns[-5:]):.2f}\n')
