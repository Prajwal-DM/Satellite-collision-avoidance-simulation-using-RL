"""
Unit Tests for Gymnasium Environment, Scenario Generator, and Baselines.
Verifies API conformance via gymnasium.utils.env_checker.check_env.
"""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from envs.asteroid_dodger_env import AsteroidDodgerEnv
from agents.baselines import (
    PassivePolicy,
    OptimalBPlanePolicy,
    ThresholdPcPolicy,
    CWMPCBaselinePolicy,
    AnalyticalOptimalCAMPolicy,
    evaluate_policy_monte_carlo,
)


def test_gymnasium_env_api_conformance():
    """
    Runs Gymnasium's official env_checker on AsteroidDodgerEnv.
    Validates observation space, action space, step return signatures, and reset protocol.
    """
    env = AsteroidDodgerEnv(step_dt_s=10.0)
    # check_env raises exceptions if environment violates any Gymnasium API specification
    check_env(env.unwrapped)


def test_gymnasium_discrete_env_api_conformance():
    """Verify Gymnasium API conformance for discrete action space variant."""
    env = AsteroidDodgerEnv(discrete_actions=True, step_dt_s=10.0)
    check_env(env.unwrapped)


def test_environment_reset_and_determinism():
    """Verify reset protocol and deterministic trajectory reproduction with seeded RNG."""
    env = AsteroidDodgerEnv(step_dt_s=10.0)

    obs1, info1 = env.reset(seed=42)
    obs2, info2 = env.reset(seed=42)

    # Observations and initial states should be identical for identical seeds
    np.testing.assert_allclose(obs1, obs2, atol=1e-6)
    assert info1["regime"] == info2["regime"]
    np.testing.assert_allclose(info1["miss_distance_m"], info2["miss_distance_m"], atol=1e-5)


def test_step_execution_and_observation_bounds():
    """Verify that step outputs 20-dim observation within valid [-10, 10] bounds."""
    env = AsteroidDodgerEnv(step_dt_s=5.0)
    obs, info = env.reset(seed=123)

    assert obs.shape == (20,)
    assert obs.dtype == np.float32
    assert np.all(obs >= -10.0) and np.all(obs <= 10.0)

    # Step with zero action (coast)
    action = np.zeros(3, dtype=np.float32)
    obs_next, reward, terminated, truncated, info_next = env.step(action)

    assert obs_next.shape == (20,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "reward_breakdown" in info_next


def test_potential_based_reward_telescoping():
    """
    Verify potential-based reward shaping property:
    Sum of shaping rewards over an unperturbed coasting trajectory equals gamma^N * Phi_N - Phi_0.
    """
    env = AsteroidDodgerEnv(step_dt_s=10.0)
    obs, info = env.reset(seed=555)

    gamma = env.reward_calc.w.gamma_discount
    phi_0 = env.reward_calc._previous_potential

    shaping_sum = 0.0
    discount = 1.0

    action = np.zeros(3, dtype=np.float32)
    for step in range(10):
        obs, reward, term, trunc, info = env.step(action)
        breakdown = info["reward_breakdown"]
        shaping_sum += discount * breakdown.shaping_reward
        discount *= gamma
        if term or trunc:
            break

    phi_final = env.reward_calc._previous_potential
    expected_shaping = discount * phi_final - phi_0

    # Must match telescoping sum exactly
    np.testing.assert_allclose(shaping_sum, expected_shaping, atol=1e-5)


def test_classical_baselines_execution():
    """Verify that all 4 classical baseline policies execute steps and make avoidance decisions."""
    env = AsteroidDodgerEnv(step_dt_s=10.0)

    policies = [
        PassivePolicy(),
        OptimalBPlanePolicy(),
        ThresholdPcPolicy(),
        CWMPCBaselinePolicy(),
        AnalyticalOptimalCAMPolicy(),
    ]

    for pol in policies:
        obs, info = env.reset(seed=777)
        pol.reset()

        # Step 5 times with policy
        for _ in range(5):
            act = pol.act(obs, info)
            assert act.shape == (3,)
            assert np.all(act >= -1.0) and np.all(act <= 1.0)
            obs, reward, term, trunc, info = env.step(act)
            if term or trunc:
                break
