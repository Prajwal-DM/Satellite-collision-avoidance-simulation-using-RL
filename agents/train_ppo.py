"""
PPO Training Script for Autonomous Satellite Collision Avoidance.

Trains a Proximal Policy Optimization (PPO) agent with curriculum learning across
increasing encounter difficulty, uncertainty, and shorter warning horizons.
"""

import os
import sys
import argparse
from typing import Optional
import yaml
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

from envs.asteroid_dodger_env import AsteroidDodgerEnv
from agents.curriculum import CurriculumCallback


def make_env(rank: int, seed: int = 42, include_covariance: bool = True, discrete: bool = False):
    def _init():
        env = AsteroidDodgerEnv(
            discrete_actions=discrete,
            regime="tactical",
            step_dt_s=5.0,
            max_delta_v_per_step_mps=2.0,
            include_j2=True,
            include_drag=True,
            include_covariance=include_covariance,
        )
        env.reset(seed=seed + rank)
        return env
    return _init


def train_ppo(
    config_path: str = "configs/training/ppo_config.yaml",
    total_timesteps: Optional[int] = None,
    include_covariance: bool = True,
    discrete: bool = False,
    output_model_path: str = "agents/models/ppo_asteroid_dodger.zip",
    seed: int = 42,
    num_envs: int = 6,
):
    print("=" * 70, flush=True)
    print("   PPO TRAINING: Autonomous Collision Avoidance", flush=True)
    print(f"   Covariance in Obs: {include_covariance}", flush=True)
    print(f"   Discrete Actions:  {discrete}", flush=True)
    print(f"   Model Output:      {output_model_path}", flush=True)
    print("=" * 70, flush=True)

    # Load configuration
    cfg = {}
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)

    timesteps = total_timesteps or cfg.get("total_timesteps", 60000)
    curriculum_cfg = cfg.get("curriculum", {})

    # Create vectorized environments
    env_fns = [make_env(i, seed=seed, include_covariance=include_covariance, discrete=discrete) for i in range(num_envs)]
    if num_envs > 1:
        vec_env = SubprocVecEnv(env_fns)
    else:
        vec_env = DummyVecEnv(env_fns)

    # Curriculum callback
    curriculum_cb = CurriculumCallback(curriculum_dict=curriculum_cfg, verbose=1)

    # Network architecture
    net_arch = cfg.get("network_architecture", {"pi": [128, 128], "vf": [128, 128]})

    policy_kwargs = dict(
        net_arch=net_arch,
    )

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=float(cfg.get("learning_rate", 3e-4)),
        n_steps=int(cfg.get("n_steps", 1024)),
        batch_size=int(cfg.get("batch_size", 64)),
        n_epochs=int(cfg.get("n_epochs", 10)),
        gamma=float(cfg.get("gamma", 0.99)),
        gae_lambda=float(cfg.get("gae_lambda", 0.95)),
        clip_range=float(cfg.get("clip_range", 0.2)),
        ent_coef=float(cfg.get("ent_coef", 0.005)),
        vf_coef=float(cfg.get("vf_coef", 0.5)),
        max_grad_norm=float(cfg.get("max_grad_norm", 0.5)),
        policy_kwargs=policy_kwargs,
        seed=seed,
        verbose=1,
    )

    print(f"[Training] Beginning PPO training for {timesteps} timesteps across {num_envs} environments...", flush=True)
    model.learn(
        total_timesteps=timesteps,
        callback=curriculum_cb,
        progress_bar=False,
    )

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
    model.save(output_model_path)
    print(f"\n[Success] PPO Model successfully saved to: {output_model_path}", flush=True)

    vec_env.close()
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/training/ppo_config.yaml")
    parser.add_argument("--timesteps", type=int, default=60000)
    parser.add_argument("--no-cov", action="store_true", help="Ablation: zero out covariance in observations")
    parser.add_argument("--discrete", action="store_true", help="Use discrete action space")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-envs", type=int, default=6)
    args = parser.parse_args()

    include_cov = not args.no_cov
    if args.output is None:
        if not include_cov:
            out_path = "agents/models/ppo_no_cov.zip"
        elif args.discrete:
            out_path = "agents/models/ppo_discrete.zip"
        else:
            out_path = "agents/models/ppo_asteroid_dodger.zip"
    else:
        out_path = args.output

    train_ppo(
        config_path=args.config,
        total_timesteps=args.timesteps,
        include_covariance=include_cov,
        discrete=args.discrete,
        output_model_path=out_path,
        seed=args.seed,
        num_envs=args.num_envs,
    )
