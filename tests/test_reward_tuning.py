"""
Unit tests for the fine-tuned dual-regime reward function:
1. Threat regime: Thrusters must fire to minimize risk (rewarded for risk reduction, penalized for idling).
2. Safe regime: Once risk is minimized to the operational threshold, fuel matters and further thrust is punished,
   while coasting is rewarded.
3. Potential saturation: Clearance potential saturates at the safe target distance, preventing runaway burns.
"""

import pytest
import numpy as np
from envs.rewards import CollisionAvoidanceReward, RewardWeights


def test_threat_regime_thrusters_must_fire():
    """
    In the threat regime (miss < 500m, Pc > 1e-5), the thrusters must fire:
    - Firing that minimizes risk produces high positive risk reduction reward.
    - Idling (delta_v = 0) without reducing risk incurs an inaction penalty.
    """
    weights = RewardWeights(
        w_risk_reduction=50.0,
        w_fuel=10.0,
        w_inaction_penalty=10.0,
        r_safe_target_m=500.0,
        pc_safe_threshold=1e-5,
    )
    calc = CollisionAvoidanceReward(weights=weights)

    # Initial state: High threat (miss = 10m, Pc = 0.5)
    calc.reset(initial_miss_distance_m=10.0, initial_pc=0.5)

    # Case A: Satellite fires 1.5 m/s burn and opens miss distance to 200m, Pc drops to 1e-3
    reward_fired, b_fired = calc.compute_reward(
        current_miss_m=200.0,
        current_pc=1e-3,
        delta_v_spent_mps=1.5,
        orbit_deviation_m=50.0,
        current_action=np.array([0.3, 0.0, 0.0], dtype=np.float32),
        previous_action=np.zeros(3, dtype=np.float32),
        is_terminal=False,
        is_collision=False,
    )

    assert b_fired.is_safe is False
    assert b_fired.delta_risk > 0.0, "Risk must decrease."
    assert b_fired.risk_reduction_reward > 0.0, "Risk reduction must give positive reward."
    assert b_fired.inaction_penalty == 0.0, "Firing satellite must not be penalized for inaction."
    assert b_fired.excess_thrust_penalty == 0.0, "No excess thrust penalty while still in danger."

    # Case B: Reset and test idling (delta_v = 0.0 m/s) under high threat
    calc.reset(initial_miss_distance_m=10.0, initial_pc=0.5)
    reward_idle, b_idle = calc.compute_reward(
        current_miss_m=10.0,
        current_pc=0.5,
        delta_v_spent_mps=0.0,
        orbit_deviation_m=0.0,
        current_action=np.zeros(3, dtype=np.float32),
        previous_action=np.zeros(3, dtype=np.float32),
        is_terminal=False,
        is_collision=False,
    )

    assert b_idle.is_safe is False
    assert b_idle.inaction_penalty < 0.0, "Idling under high threat must incur inaction penalty."
    assert reward_fired > reward_idle, "Firing to minimize risk must yield substantially higher reward than doing nothing."


def test_safe_regime_coasting_rewarded_and_thrust_punished():
    """
    Once risk is minimized (miss >= 500m, Pc <= 1e-5):
    - Coasting (delta_v = 0) is awarded a coasting bonus (+2.0).
    - Further thrusting is actively punished with excess thrust penalty (-40.0 * ratio).
    """
    weights = RewardWeights(
        w_fuel=10.0,
        w_excess_thrust=40.0,
        w_coasting_bonus=2.0,
        r_safe_target_m=500.0,
        pc_safe_threshold=1e-5,
        delta_v_max_mps=5.0,
    )
    calc = CollisionAvoidanceReward(weights=weights)

    # Initial state: Already safe (miss = 600m, Pc = 1e-6)
    calc.reset(initial_miss_distance_m=600.0, initial_pc=1e-6)
    assert calc.is_risk_minimized(600.0, 1e-6) is True

    # Case A: Satellite coasts (delta_v = 0.0 m/s)
    reward_coast, b_coast = calc.compute_reward(
        current_miss_m=600.0,
        current_pc=1e-6,
        delta_v_spent_mps=0.0,
        orbit_deviation_m=100.0,
        current_action=np.zeros(3, dtype=np.float32),
        previous_action=np.zeros(3, dtype=np.float32),
        is_terminal=False,
        is_collision=False,
    )

    assert b_coast.is_safe is True
    assert b_coast.coasting_bonus == pytest.approx(2.0, abs=1e-5), "Coasting once safe must receive coasting bonus."
    assert b_coast.fuel_penalty == pytest.approx(0.0, abs=1e-5)
    assert b_coast.excess_thrust_penalty == pytest.approx(0.0, abs=1e-5)

    # Case B: Satellite continues burning 2.5 m/s when already safe
    calc.reset(initial_miss_distance_m=600.0, initial_pc=1e-6)
    reward_burn, b_burn = calc.compute_reward(
        current_miss_m=700.0,
        current_pc=1e-7,
        delta_v_spent_mps=2.5,
        orbit_deviation_m=200.0,
        current_action=np.array([0.5, 0.0, 0.0], dtype=np.float32),
        previous_action=np.zeros(3, dtype=np.float32),
        is_terminal=False,
        is_collision=False,
    )

    assert b_burn.is_safe is True
    assert b_burn.coasting_bonus == 0.0, "Burning satellite cannot receive coasting bonus."
    # 2.5 / 5.0 = 0.5 ratio
    # Base fuel penalty: -10.0 * 0.5 = -5.0
    # Excess thrust penalty: -40.0 * 0.5 = -20.0
    # Total fuel punishment = -25.0
    assert b_burn.fuel_penalty == pytest.approx(-5.0, abs=1e-5)
    assert b_burn.excess_thrust_penalty == pytest.approx(-20.0, abs=1e-5), "Excess thrusting when safe must be punished."
    assert reward_burn < reward_coast, "Further burning when safe must result in net negative punishment compared to coasting."


def test_clearance_potential_saturates_at_safe_target():
    """
    Tests that clearance potential saturates once miss >= r_safe_target_m.
    Further expanding miss distance (e.g. 500m -> 1000m -> 5000m) does not increase potential,
    eliminating the runaway burn gradient.
    """
    weights = RewardWeights(r_ref_m=250.0, r_safe_target_m=500.0, pc_safe_threshold=1e-5)
    calc = CollisionAvoidanceReward(weights=weights)

    phi_at_target = calc.compute_potential(miss_distance_m=500.0, pc_value=1e-6)
    phi_far = calc.compute_potential(miss_distance_m=1000.0, pc_value=1e-6)
    phi_extreme = calc.compute_potential(miss_distance_m=5000.0, pc_value=1e-6)

    assert phi_at_target == pytest.approx(phi_far, abs=1e-6), "Potential must saturate at r_safe_target_m."
    assert phi_at_target == pytest.approx(phi_extreme, abs=1e-6), "Potential must remain constant beyond safe target."


def test_bounded_terminal_pareto_reward_hierarchy():
    """
    Tests the Bounded Terminal Pareto Reward:
    1. Collision penalty (-1000) dominates all positive bonuses.
    2. Higher safe closest approach up to 500m earns higher clearance bonus, then saturates.
    3. Lower total Delta-v spent earns higher fuel preservation bonus.
    4. Maximum terminal safe reward is strictly bounded at +200.0.
    """
    calc = CollisionAvoidanceReward()

    def eval_terminal(miss_m, pc, total_dv, is_col=False):
        calc.reset(initial_miss_distance_m=miss_m, initial_pc=pc)
        _, b = calc.compute_reward(
            current_miss_m=miss_m,
            current_pc=pc,
            delta_v_spent_mps=0.0,
            orbit_deviation_m=100.0,
            current_action=np.zeros(3, dtype=np.float32),
            previous_action=np.zeros(3, dtype=np.float32),
            is_terminal=True,
            is_collision=is_col,
            total_delta_v_spent_mps=total_dv,
        )
        return b

    b_col = eval_terminal(5.0, 0.9, 5.0, is_col=True)
    assert b_col.terminal_reward == pytest.approx(-1000.0)

    b_tight = eval_terminal(60.0, 1e-6, 15.0)
    b_optimal = eval_terminal(500.0, 1e-6, 15.0)
    b_overshoot = eval_terminal(5000.0, 1e-6, 15.0)
    b_wasteful = eval_terminal(500.0, 1e-6, 80.0)

    # Higher closest approach up to 500m gives higher terminal reward
    assert b_optimal.terminal_clearance_bonus > b_tight.terminal_clearance_bonus
    assert b_optimal.terminal_reward > b_tight.terminal_reward

    # Saturates at 500m (no reward for overshooting to 5000m)
    assert b_overshoot.terminal_clearance_bonus == pytest.approx(b_optimal.terminal_clearance_bonus, abs=1e-6)
    assert b_overshoot.terminal_reward == pytest.approx(b_optimal.terminal_reward, abs=1e-6)

    # Fuel conservation rewarded
    assert b_optimal.terminal_fuel_bonus > b_wasteful.terminal_fuel_bonus
    assert b_optimal.terminal_reward > b_wasteful.terminal_reward

    # Strictly bounded in [100, 200]
    assert 100.0 <= b_tight.terminal_reward <= 200.0
    assert 100.0 <= b_optimal.terminal_reward <= 200.0
    assert b_optimal.terminal_clearance_bonus == pytest.approx(50.0, abs=1e-6)


def test_env_cw_projection_and_deadzone():
    """
    Verify:
    1. Continuous thruster deadzone (||act|| <= 0.10) executes 0.0 m/s Delta-v so agents can coast cleanly.
    2. Early evasive burn immediately reflects projected TCA miss distance and transitions to safe coasting.
    """
    from envs.asteroid_dodger_env import AsteroidDodgerEnv

    env = AsteroidDodgerEnv(regime="tactical", include_covariance=True)
    obs, info = env.reset(seed=1000)

    # Small residual action inside deadzone must produce zero thrust
    _, _, _, _, info_dead = env.step(np.array([0.05, -0.04, 0.03], dtype=np.float32))
    assert info_dead["delta_v_spent_mps"] == 0.0

    # Optimal early single burn immediately jumps projected TCA miss > 200m and Pc -> 0
    obs, info = env.reset(seed=1000)
    _, _, _, _, info_burn = env.step(np.array([0.84, 0.52, -0.14], dtype=np.float32))
    assert info_burn["miss_distance_m"] > 500.0
    assert info_burn["pc"] <= 1e-5
    assert info_burn["reward_breakdown"].is_safe is True

    # Next coasting step immediately earns coasting_bonus (+2.0) with zero inaction_penalty
    _, _, _, _, info_coast = env.step(np.zeros(3, dtype=np.float32))
    assert info_coast["reward_breakdown"].coasting_bonus == pytest.approx(2.0)
    assert info_coast["reward_breakdown"].inaction_penalty == 0.0
