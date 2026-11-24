"""
Curriculum Learning Manager for Satellite Collision Avoidance.

Manages automated progression across difficulty stages during reinforcement learning:
- Stage 1: Easy, long warning horizon (400-800 s), low measurement noise (0.5x).
- Stage 2: Moderate warning horizon (200-600 s), nominal measurement noise (1.0x).
- Stage 3: Challenging short warning (120-400 s), amplified measurement noise (1.5x).
"""

from typing import Dict, Any, Optional, Tuple
from stable_baselines3.common.callbacks import BaseCallback


class CurriculumCallback(BaseCallback):
    """
    Automates curriculum transitions across training timesteps.
    """

    def __init__(
        self,
        curriculum_dict: Dict[str, Any],
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.curriculum_dict = curriculum_dict
        self.current_stage = 0

        # Parse stages from config
        self.stages = []
        # Support either stage_1, stage_2, ... or list
        if "stage_1" in curriculum_dict:
            s1 = curriculum_dict["stage_1"]
            s2 = curriculum_dict.get("stage_2", {})
            s3 = curriculum_dict.get("stage_3", {})
            t1 = s1.get("timesteps", 30000)
            t2 = t1 + s2.get("timesteps", 40000)
            t3 = t2 + s3.get("timesteps", 30000)

            self.stages = [
                (1, 0, (s1.get("t_warning_min_s", 400.0), s1.get("t_warning_max_s", 800.0)), s1.get("sensor_noise_scale", 0.5), s1.get("description", "")),
                (2, t1, (s2.get("t_warning_min_s", 200.0), s2.get("t_warning_max_s", 600.0)), s2.get("sensor_noise_scale", 1.0), s2.get("description", "")),
                (3, t2, (s3.get("t_warning_min_s", 120.0), s3.get("t_warning_max_s", 400.0)), s3.get("sensor_noise_scale", 1.5), s3.get("description", "")),
            ]
        else:
            self.stages = [
                (1, 0, (400.0, 800.0), 0.5, "Stage 1: Long warning, low noise"),
                (2, 30000, (200.0, 600.0), 1.0, "Stage 2: Nominal warning & noise"),
                (3, 70000, (120.0, 400.0), 1.5, "Stage 3: Short warning & high noise"),
            ]

    def _on_step(self) -> bool:
        # Check if we should advance to the next stage
        for stage_idx, thresh, t_warn, noise_scale, desc in reversed(self.stages):
            if self.num_timesteps >= thresh:
                if self.current_stage != stage_idx:
                    self.current_stage = stage_idx
                    if self.verbose > 0:
                        print(f"\n[Curriculum] Advancing to Stage {stage_idx} at step {self.num_timesteps}: {desc}", flush=True)
                        print(f"             Warning horizon: {t_warn[0]:.0f} - {t_warn[1]:.0f} s, Noise scale: {noise_scale:.1f}x", flush=True)
                    
                    if hasattr(self.training_env, "env_method"):
                        self.training_env.env_method(
                            "set_curriculum_stage",
                            stage=stage_idx,
                            t_warn_range=t_warn,
                            v_rel_range=None,
                            sensor_noise_scale=noise_scale,
                        )
                break
        return True
