"""
Standalone CLI Display & Verification Script for Autonomous Satellite Collision Avoidance.

Executes a high-fidelity conjunction simulation with an actual spaceflight sensor:
- Jena-Optronik RVS3000-3D Spaceborne Flash LiDAR
- Hardware least-count quantization:
    * Range LSB: 1.0 cm (0.01 m)
    * Range-rate LSB: 2.0 mm/s (0.002 m/s)
    * Angular LSB: 10.0 microrad (2.06 arcsec)
- Extended warning time horizon for orbital dynamics evasion
- Displays a formatted chronological breakdown table of all actions taken by the satellite
- Exports complete telemetry to viz/data/latest_episode.json for interactive 3D WebGL inspection
"""

import argparse
import sys
import os
from pathlib import Path
import json
import numpy as np

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from envs.asteroid_dodger_env import AsteroidDodgerEnv
from sensing.sensors import SpacecraftSensor
from agents.baselines import (
    PassivePolicy,
    OptimalBPlanePolicy,
    ThresholdPcPolicy,
    CWMPCBaselinePolicy,
)
from agents.evaluate import RLAgentPolicyWrapper
from viz.telemetry_logger import TelemetryLogger
from stable_baselines3 import PPO, SAC


def format_table_row(cols, widths, align="left"):
    row_strs = []
    for c, w in zip(cols, widths):
        s = str(c)
        if len(s) > w:
            s = s[:w-1] + "…"
        if align == "right":
            row_strs.append(s.rjust(w))
        else:
            row_strs.append(s.ljust(w))
    return "│ " + " │ ".join(row_strs) + " │"


def run_and_display_actions(
    policy_name: str = "optimal_bplane",
    seed: int = 42,
    warning_time_s: float = 300.0,
    rel_speed_mps: float = 120.0,
    output_json: str = "viz/data/latest_episode.json",
):
    print("=" * 110)
    print("      AUTONOMOUS SATELLITE ASTEROID DODGER — ACTION SEQUENCE DISPLAY & VERIFICATION")
    print("=" * 110)

    # 1. Hardware Sensor Profile
    sensor = SpacecraftSensor.create_rvs3000_lidar()
    print("\n🛰️  SPACEFLIGHT SENSOR SPECIFICATION:")
    print(f"   Model:                     {sensor.sensor_model_name}")
    print(f"   Operating Principle:       Time-of-Flight (ToF) Pulsed Coherent Laser Flash LiDAR")
    print(f"   Heritage Missions:         ESA ATV (Automated Transfer Vehicle), Cygnus, ADRIOS")
    print(f"   Range 1-σ Noise:           {sensor.range_noise_std_m * 100.0:.1f} cm  (Hardware LSB: {sensor.range_least_count_m * 100.0:.1f} cm)")
    print(f"   Range-Rate 1-σ Noise:      {sensor.range_rate_noise_std_mps * 1000.0:.1f} mm/s (Hardware LSB: {sensor.range_rate_least_count_mps * 1000.0:.1f} mm/s)")
    print(f"   Angular 1-σ Noise:         {sensor.angle_noise_std_rad * 1e6:.1f} μrad / {np.degrees(sensor.angle_noise_std_rad)*3600.0:.2f} arcsec (LSB: {sensor.angle_least_count_rad * 1e6:.1f} μrad)")
    print(f"   Quantization Variance:     Sheppard's Correction Δ²/12 augmented in measurement covariance R")
    print(f"   Operational Range Gate:    {sensor.min_range_m:.1f} m to {sensor.max_range_m / 1000.0:.1f} km")
    print(f"   Field of View (FOV):       ±{np.degrees(sensor.fov_azimuth_rad)/2.0:.1f}° Azimuth × ±{np.degrees(sensor.fov_elevation_rad)/2.0:.1f}° Elevation")
    print(f"   Processing Latency:        {sensor.latency_s * 1000.0:.0f} ms")

    # 2. Initialize Environment
    # In tactical regime with extended warning (e.g. 5-10 mins) and ~100 m/s relative speed,
    # initial range is ~30-45 km, perfectly inside the RVS3000-3D acquisition envelope.
    env = AsteroidDodgerEnv(
        discrete_actions=False,
        regime="tactical",
        use_realistic_sensor=True,
    )

    opts = {
        "regime": "tactical",
        "use_realistic_sensor": True,
        "t_warn_range": (warning_time_s, warning_time_s),
        "v_rel_range": (rel_speed_mps, rel_speed_mps),
        "guaranteed_high_risk": True,
    }
    obs, info = env.reset(seed=seed, options=opts)

    # 3. Policy Setup
    pol = None
    if policy_name == "ppo":
        model_path = Path("agents/models/ppo_asteroid_dodger.zip")
        if model_path.exists():
            model = PPO.load(str(model_path))
            pol = RLAgentPolicyWrapper(model, name="PPO Agent", is_discrete=False)
        else:
            print("   ⚠️ PPO model not found on disk, defaulting to Optimal B-Plane policy.")
            pol = OptimalBPlanePolicy(lead_time_trigger_s=warning_time_s, r_safe_m=150.0)
    elif policy_name == "sac":
        model_path = Path("agents/models/sac_asteroid_dodger.zip")
        if model_path.exists():
            model = SAC.load(str(model_path))
            pol = RLAgentPolicyWrapper(model, name="SAC Agent", is_discrete=False)
        else:
            pol = OptimalBPlanePolicy(lead_time_trigger_s=warning_time_s, r_safe_m=150.0)
    elif policy_name == "optimal_bplane":
        pol = OptimalBPlanePolicy(lead_time_trigger_s=warning_time_s, r_safe_m=150.0)
    elif policy_name == "threshold_pc":
        pol = ThresholdPcPolicy(pc_threshold=1e-4)
    elif policy_name == "cw_mpc":
        pol = CWMPCBaselinePolicy()
    elif policy_name == "passive":
        pol = PassivePolicy()
    else:
        pol = OptimalBPlanePolicy(lead_time_trigger_s=warning_time_s, r_safe_m=150.0)

    pol_name = getattr(pol, "name", policy_name.upper())

    # 4. Telemetry Logger
    logger = TelemetryLogger(scenario_name=f"{policy_name.upper()}_SEED_{seed}")

    scen = env.scenario_params
    y0 = scen.y0_coupled
    r_rel_init = np.linalg.norm(y0[7:10] - y0[0:3])

    print(f"\n🎯  CONJUNCTION SCENARIO SETUP (Seed {seed}):")
    print(f"   Guidance Policy:           {pol_name}")
    print(f"   Warning Lead Time (t_warn): {scen.t_warning_s:.1f} s ({scen.t_warning_s/60.0:.1f} minutes)")
    print(f"   Relative Approach Speed:   {scen.v_rel_mag_mps:.1f} m/s ({scen.v_rel_mag_mps*3.6:.1f} km/h)")
    print(f"   Initial Relative Range:    {r_rel_init / 1000.0:.2f} km")
    print(f"   Unmitigated Miss Target:   {scen.miss_distance_target_m:.2f} m  (Collision Threshold: {env.propagator.collision_radius_m:.2f} m)")
    print(f"   Target Asteroid Radius:    {scen.asteroid_radius_m:.1f} m (Mass: {scen.asteroid_mass_kg:,.0f} kg)")
    print(f"   Satellite Dry / Fuel Mass: {env.thruster.dry_mass_kg:.0f} kg / {env.thruster.fuel_mass_kg:.0f} kg")

    # 5. Simulation Execution & Telemetry Recording
    actions_taken = []
    terminated = False
    truncated = False
    step_count = 0

    while not (terminated or truncated):
        r_sat = env._y_coupled[0:3].copy()
        v_sat = env._y_coupled[3:6].copy()
        m_sat = float(env._y_coupled[6])
        r_ast = env._y_coupled[7:10].copy()
        v_ast = env._y_coupled[10:13].copy()

        pc_before = float(env._latest_pc)
        miss_before = float(env._latest_b_plane_geom.miss_distance_m)

        if hasattr(pol, "act"):
            action = pol.act(obs, info)
        elif hasattr(pol, "compute_action"):
            action = pol.compute_action(obs, info)
        else:
            action = pol(obs)

        # Step environment
        obs, reward, terminated, truncated, info = env.step(action)
        step_count += 1

        dv_spent = float(info.get("delta_v_spent_mps", 0.0))
        is_firing = dv_spent > 1e-4

        cmd_dv_lvlh = env._decode_action(action) if is_firing else np.zeros(3)

        # Record action event if thruster fired
        if is_firing:
            comp_names = ["Radial", "Along-Track", "Cross-Track"]
            dom_idx = int(np.argmax(np.abs(cmd_dv_lvlh)))
            sign_str = "+" if cmd_dv_lvlh[dom_idx] > 0 else "-"
            dom_desc = f"{sign_str}{comp_names[dom_idx]}"

            actions_taken.append({
                "burn_num": len(actions_taken) + 1,
                "step": step_count,
                "time_s": env._current_sim_time,
                "lead_time_s": info.get("time_to_tca_s", 0.0),
                "dv_mps": dv_spent,
                "cmd_dv_lvlh": cmd_dv_lvlh,
                "direction": dom_desc,
                "fuel_rem_kg": env.thruster.fuel_mass_kg,
                "miss_before_m": miss_before,
                "miss_after_m": float(env._latest_b_plane_geom.miss_distance_m),
                "pc_before": pc_before,
                "pc_after": float(env._latest_pc),
                "reason": f"Evasive Burn ({dom_desc})",
            })

        logger.record_step(
            sim_time_s=env._current_sim_time,
            dt_s=env.step_dt_s,
            r_sat_eci=r_sat,
            v_sat_eci=v_sat,
            m_sat_kg=m_sat,
            m_fuel_kg=env.thruster.fuel_mass_kg,
            remaining_dv_mps=env.thruster.remaining_delta_v,
            r_nominal_eci=env._r_sat_nominal,
            r_ast_eci=r_ast,
            v_ast_eci=v_ast,
            ast_radius_m=env.scenario_params.asteroid_radius_m,
            ast_mass_kg=env.scenario_params.asteroid_mass_kg,
            x_est_lvlh=env.ekf.x,
            P_est_6x6=env.ekf.P,
            b_plane_geom=env._latest_b_plane_geom,
            pc_value=env._latest_pc,
            tca_s=env._tca_target_time,
            time_to_tca_s=info.get("time_to_tca_s", 0.0),
            action_executed_lvlh=cmd_dv_lvlh,
            dv_magnitude_mps=dv_spent,
            is_firing=is_firing,
            burn_reason=f"Maneuver: Pc={env._latest_pc:.2e}",
        )

    # 6. Save Telemetry
    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    logger.export_json(str(out_path))

    # 7. Print Formatted Chronological Action Breakdown Table
    print("\n" + "=" * 110)
    print("                CHRONOLOGICAL SATELLITE ACTIONS TAKEN TO DODGE ASTEROID")
    print("=" * 110)

    headers = ["Burn #", "Sim Time", "Lead to TCA", "Δv Executed", "Thruster Axis", "Fuel Left", "Miss (Pre→Post)", "Pc Outcome", "Guidance Action Rationale"]
    widths = [7, 10, 13, 13, 14, 11, 18, 14, 25]

    header_border = "┌─" + "─┬─".join("─" * w for w in widths) + "─┐"
    header_str = "│ " + " │ ".join(h.ljust(w) for h, w in zip(headers, widths)) + " │"
    div_str = "├─" + "─┼─".join("─" * w for w in widths) + "─┤"
    bottom_border = "└─" + "─┴─".join("─" * w for w in widths) + "─┘"

    print(header_border)
    print(header_str)
    print(div_str)

    if not actions_taken:
        empty_str = "No maneuvers executed during this run (Trajectory passive or initially safe)."
        print("│ " + empty_str.center(sum(widths) + len(widths) * 3 - 3) + " │")
    else:
        for a in actions_taken:
            burn_id = f"#{a['burn_num']}"
            t_sim = f"T+{a['time_s']:.1f}s"
            t_lead = f"{a['lead_time_s']:.0f}s ({a['lead_time_s']/60.0:.1f}m)"
            dv = f"{a['dv_mps']:.3f} m/s"
            dir_str = a['direction']
            fuel = f"{a['fuel_rem_kg']:.2f} kg"
            miss = f"{a['miss_before_m']:.0f}m → {a['miss_after_m']:.0f}m"
            pc_str = f"{a['pc_before']:.1e}→{a['pc_after']:.1e}" if a['pc_after'] >= 1e-6 else f"{a['pc_before']:.1e}→<1e-6"
            reason = a['reason']

            cols = [burn_id, t_sim, t_lead, dv, dir_str, fuel, miss, pc_str, reason]
            print("│ " + " │ ".join(str(c).ljust(w) for c, w in zip(cols, widths)) + " │")

    print(bottom_border)

    # 8. Mission Outcome & Physics Verification Summary
    total_dv = sum(a['dv_mps'] for a in actions_taken)
    total_fuel_spent = 100.0 - env.thruster.fuel_mass_kg
    final_miss = info.get("miss_distance_m", 0.0)
    final_actual_dist = info.get("actual_distance_m", 0.0)
    final_pc = info.get("pc", 0.0)
    collision = info.get("collision", False)
    r_hard = env.propagator.collision_radius_m

    status_str = "✅ SUCCESSFUL ASTEROID EVASION — SATELLITE SAFE" if not collision else "❌ COLLISION DETECTED"

    print("\n" + "=" * 110)
    print(f"                                MISSION OUTCOME: {status_str}")
    print("=" * 110)
    print(f"   Total Decision Steps:      {step_count} steps (Timestep dt = {env.step_dt_s:.1f} s)")
    print(f"   Total Maneuvers Executed:  {len(actions_taken)} burn{'s' if len(actions_taken) != 1 else ''}")
    print(f"   Total Delta-v Expended:    {total_dv:.4f} m/s  (Remaining Budget: {env.thruster.remaining_delta_v:.2f} m/s)")
    print(f"   Propellant Consumed:       {total_fuel_spent:.3f} kg ({total_fuel_spent:.1f}% of total budget)")
    print(f"   Hard-Body Collision Radius:{r_hard:.2f} m")
    print(f"   Final Miss Distance at TCA:{final_miss:.2f} m  ({final_miss / r_hard:.1f}x collision radius)")
    print(f"   Actual Separation at TCA:  {final_actual_dist:.2f} m")
    print(f"   Final Collision Prob (Pc): {final_pc:.2e}  (Threshold: 1.0e-04)")
    print(f"   Orbit Deviation from Ref:  {float(np.linalg.norm(env._y_coupled[0:3] - env._r_sat_nominal)):.2f} m")
    print(f"   Telemetry File Saved:      {out_path.resolve()}")
    print("=" * 110)
    print("   To view this encounter in 3D WebGL:")
    print("   1. Run:  python viz/server.py")
    print("   2. Open: http://localhost:8080")
    print("=" * 110 + "\n")

    return {
        "policy": pol_name,
        "actions_taken": actions_taken,
        "total_dv": total_dv,
        "total_fuel_spent": total_fuel_spent,
        "final_miss": final_miss,
        "final_pc": final_pc,
        "collision": collision,
        "telemetry_path": str(out_path.resolve()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Display satellite actions taken to dodge asteroid.")
    parser.add_argument("--policy", type=str, default="optimal_bplane", choices=["ppo", "sac", "optimal_bplane", "threshold_pc", "cw_mpc", "passive"], help="Guidance policy")
    parser.add_argument("--warning-time", type=float, default=300.0, help="Warning lead time to TCA in seconds")
    parser.add_argument("--speed", type=float, default=120.0, help="Relative approach speed in m/s")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--out", type=str, default="viz/data/latest_episode.json", help="Telemetry output path")

    args = parser.parse_args()
    run_and_display_actions(
        policy_name=args.policy,
        seed=args.seed,
        warning_time_s=args.warning_time,
        rel_speed_mps=args.speed,
        output_json=args.out,
    )
