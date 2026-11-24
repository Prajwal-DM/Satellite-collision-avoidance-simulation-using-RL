"""
Ablation Training Script.

Trains:
1. PPO with No Covariance in Observations (ppo_no_cov.zip)
2. PPO with Discrete Action Space (ppo_discrete.zip)
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

from agents.train_ppo import train_ppo


def main():
    print("=" * 80)
    print("   TRAINING ABLATION 1: PPO WITHOUT COVARIANCE IN OBSERVATIONS")
    print("=" * 80)
    train_ppo(
        config_path="configs/training/ppo_config.yaml",
        total_timesteps=25000,
        include_covariance=False,
        discrete=False,
        output_model_path="agents/models/ppo_no_cov.zip",
        num_envs=4,
    )

    print("\n" + "=" * 80)
    print("   TRAINING ABLATION 2: PPO WITH DISCRETE ACTION SPACE")
    print("=" * 80)
    train_ppo(
        config_path="configs/training/ppo_config.yaml",
        total_timesteps=25000,
        include_covariance=True,
        discrete=True,
        output_model_path="agents/models/ppo_discrete.zip",
        num_envs=4,
    )
    print("\n[All Ablation Models Successfully Trained!]")


if __name__ == "__main__":
    main()
