"""
SAC Training Script for Autonomous Satellite Collision Avoidance.

Trains a Soft Actor-Critic (SAC) continuous off-policy agent with curriculum learning.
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
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.asteroid_dodger_env import AsteroidDodgerEnv
from agents.curriculum import CurriculumCallback


def make_sac_env(seed: int = 42, include_covariance: bool = True):
    def _init():
        env = AsteroidDodgerEnv(
            discrete_actions=False,
            regime="tactical",
            step_dt_s=5.0,
            max_delta_v_per_step_mps=2.0,
            include_j2=True,
            include_drag=True,
            include_covariance=include_covariance,
        )
        env.reset(seed=seed)
        return env
    return _init


def train_sac(
    config_path: str = "configs/training/sac_config.yaml",
    curriculum_config_path: str = "configs/training/ppo_config.yaml",
    total_timesteps: Optional[int] = None,
    include_covariance: bool = True,
    output_model_path: str = "agents/models/sac_asteroid_dodger.zip",
    seed: int = 42,
):
    print("=" * 70)
    print("   SAC TRAINING: Autonomous Collision Avoidance")
    print(f"   Covariance in Obs: {include_covariance}")
    print(f"   Model Output:      {output_model_path}")
    print("=" * 70)

    # Load configuration
    cfg = {}
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)

    curriculum_cfg = {}
    if os.path.exists(curriculum_config_path):
        with open(curriculum_config_path, "r") as f:
            p_cfg = yaml.safe_load(f)
            curriculum_cfg = p_cfg.get("curriculum", {})

    timesteps = total_timesteps or cfg.get("total_timesteps", 40000)

    # Single vectorized env for off-policy SAC
    vec_env = DummyVecEnv([make_sac_env(seed=seed, include_covariance=include_covariance)])

    # Curriculum callback
    curriculum_cb = CurriculumCallback(curriculum_dict=curriculum_cfg, verbose=1)

    policy_kwargs = dict(
        net_arch=dict(pi=[128, 128], qf=[128, 128]),
    )

    model = SAC(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=float(cfg.get("learning_rate", 3e-4)),
        buffer_size=int(min(50000, cfg.get("buffer_size", 50000))),
        learning_starts=500,
        batch_size=int(cfg.get("batch_size", 128)),
        tau=float(cfg.get("tau", 0.005)),
        gamma=float(cfg.get("gamma", 0.99)),
        train_freq=(4, "step"),
        gradient_steps=4,
        ent_coef=cfg.get("ent_coef", "auto"),
        policy_kwargs=policy_kwargs,
        seed=seed,
        verbose=1,
    )

    print(f"[Training] Beginning SAC training for {timesteps} timesteps...")
    model.learn(
        total_timesteps=timesteps,
        callback=curriculum_cb,
        progress_bar=False,
    )

    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
    model.save(output_model_path)
    print(f"\n[Success] SAC Model successfully saved to: {output_model_path}")

    vec_env.close()
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/training/sac_config.yaml")
    parser.add_argument("--timesteps", type=int, default=40000)
    parser.add_argument("--no-cov", action="store_true", help="Ablation: zero out covariance in observations")
    parser.add_argument("--output", type=str, default="agents/models/sac_asteroid_dodger.zip")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_sac(
        config_path=args.config,
        total_timesteps=args.timesteps,
        include_covariance=not args.no_cov,
        output_model_path=args.output,
        seed=args.seed,
    )
