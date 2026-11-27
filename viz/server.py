"""
FastAPI Simulation Streaming and Telemetry Server for 3D Visualizer.

Provides REST and WebSocket endpoints for real-time simulation streaming,
interactive policy evaluation, and pre-computed episode replay.
"""

import os
import sys
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

import json
import numpy as np
from fastapi import FastAPI, WebSocket, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from stable_baselines3 import PPO, SAC

from envs.asteroid_dodger_env import AsteroidDodgerEnv
from physics.thruster import ThrusterModel
from physics.system_propagator import SystemPropagator
from agents.baselines import (
    PassivePolicy,
    OptimalBPlanePolicy,
    ThresholdPcPolicy,
    CWMPCBaselinePolicy,
    AnalyticalOptimalCAMPolicy,
)
from agents.evaluate import RLAgentPolicyWrapper
from viz.telemetry_logger import TelemetryLogger

app = FastAPI(title="Asteroid Dodger 3D Visualization Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_no_cache_header(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

STATIC_DIR = Path(__file__).parent / "static"
DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Cache loaded policies
_POLICY_CACHE = {}


def get_policy(policy_name: str):
    if policy_name in _POLICY_CACHE:
        return _POLICY_CACHE[policy_name]

    if policy_name == "passive":
        pol = PassivePolicy()
    elif policy_name == "optimal_bplane":
        pol = OptimalBPlanePolicy()
    elif policy_name == "threshold_pc":
        pol = ThresholdPcPolicy(pc_threshold=1e-4)
    elif policy_name == "cw_mpc":
        pol = CWMPCBaselinePolicy()
    elif policy_name == "analytical_optimal":
        pol = AnalyticalOptimalCAMPolicy()
    elif policy_name == "ppo":
        model_path = Path("agents/models/ppo_asteroid_dodger.zip")
        if model_path.exists():
            model = PPO.load(str(model_path))
            pol = RLAgentPolicyWrapper(model, name="PPO Agent", is_discrete=False)
        else:
            pol = OptimalBPlanePolicy()
    elif policy_name == "sac":
        model_path = Path("agents/models/sac_asteroid_dodger.zip")
        if model_path.exists():
            model = SAC.load(str(model_path))
            pol = RLAgentPolicyWrapper(model, name="SAC Agent", is_discrete=False)
        else:
            pol = OptimalBPlanePolicy()
    else:
        pol = OptimalBPlanePolicy()

    _POLICY_CACHE[policy_name] = pol
    return pol


def compute_passive_trajectory(scenario_params, total_steps: int, step_dt: float):
    """
    Propagates unperturbed passive satellite orbit (zero thrust) under the exact
    coupled dynamics to determine where the satellite would travel if no action is taken.
    """
    thruster = ThrusterModel(dry_mass_kg=400.0, initial_fuel_mass_kg=100.0)
    prop = SystemPropagator(
        thruster=thruster,
        satellite_radius_m=2.0,
        asteroid_radius_m=scenario_params.asteroid_radius_m,
        asteroid_mass_kg=scenario_params.asteroid_mass_kg,
        include_j2=True,
        include_drag=True,
    )
    y = scenario_params.y0_coupled.copy()
    sat_passive_orbit = [[float(x) for x in y[0:3]]]
    r_sat_0 = y[0:3]
    r_ast_0 = y[7:10]
    min_dist = float(np.linalg.norm(r_ast_0 - r_sat_0))
    t = 0.0

    for _ in range(total_steps):
        r_sat_prev = y[0:3].copy()
        r_ast_prev = y[7:10].copy()

        t, y, _ = prop.step(
            t_current=t,
            dt=step_dt,
            y_current=y,
            commanded_thrust_lvlh=np.zeros(3),
            rng=None,
            apply_noise=False,
        )
        sat_passive_orbit.append([float(x) for x in y[0:3]])

        # Continuous-time closest approach
        dr_0 = r_ast_prev - r_sat_prev
        dr_1 = y[7:10] - y[0:3]
        v_rel = (dr_1 - dr_0) / step_dt
        v_sq = float(np.dot(v_rel, v_rel))
        if v_sq > 1e-12:
            tau_star = float(np.clip(-np.dot(dr_0, v_rel) / v_sq, 0.0, step_dt))
            d_min_step = float(np.linalg.norm(dr_0 + tau_star * v_rel))
        else:
            d_min_step = min(float(np.linalg.norm(dr_0)), float(np.linalg.norm(dr_1)))
        d_min_step = min(d_min_step, float(np.linalg.norm(dr_0)), float(np.linalg.norm(dr_1)))
        min_dist = min(min_dist, d_min_step)

    return sat_passive_orbit, min_dist


def insert_exact_controlled_tca_frame(logger: TelemetryLogger, propagator: SystemPropagator) -> Optional[float]:
    """
    Finds the exact continuous-time closest approach between the controlled (new) satellite
    and the debris across all recorded frame intervals, and inserts a telemetry frame at that
    exact instant so the visualizer's closest-approach marker and dwell align with the new satellite.
    """
    import copy
    from physics.frames import eci_to_lvlh

    frames = logger.frames
    if len(frames) < 2:
        return None

    best_i = -1
    best_dist = float("inf")

    for i in range(len(frames) - 1):
        f0 = frames[i]
        f1 = frames[i + 1]
        dt = float(f1["time_s"] - f0["time_s"])
        if dt <= 1e-4:
            continue

        r0 = np.array(f0["asteroid"]["r_eci"]) - np.array(f0["satellite"]["r_eci"])
        r1 = np.array(f1["asteroid"]["r_eci"]) - np.array(f1["satellite"]["r_eci"])
        v_approx = (r1 - r0) / dt
        v_sq = float(np.dot(v_approx, v_approx))
        if v_sq > 1e-12:
            tau_est = float(np.clip(-np.dot(r0, v_approx) / v_sq, 0.0, dt))
            d_est = float(np.linalg.norm(r0 + tau_est * v_approx))
        else:
            d_est = float(np.linalg.norm(r0))

        if d_est < best_dist:
            best_dist = d_est
            best_i = i

    if best_i < 0:
        return None

    f0 = frames[best_i]
    f1 = frames[best_i + 1]
    dt_total = float(f1["time_s"] - f0["time_s"])
    if dt_total <= 0.05:
        return best_dist

    y0 = np.concatenate([
        np.array(f0["satellite"]["r_eci"], dtype=np.float64),
        np.array(f0["satellite"]["v_eci"], dtype=np.float64),
        [float(f0["satellite"]["mass_kg"])],
        np.array(f0["asteroid"]["r_eci"], dtype=np.float64),
        np.array(f0["asteroid"]["v_eci"], dtype=np.float64),
    ])
    t0 = float(f0["time_s"])

    def eval_dist(tau: float):
        if tau <= 1e-6:
            y_t = y0
        else:
            _, y_t, _ = propagator.step(
                t_current=t0,
                dt=tau,
                y_current=y0,
                commanded_thrust_lvlh=np.zeros(3),
                rng=None,
                apply_noise=False,
            )
        return float(np.linalg.norm(y_t[7:10] - y_t[0:3])), y_t

    gr = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = 0.0, dt_total
    c = b - gr * (b - a)
    d_pt = a + gr * (b - a)
    fc, _ = eval_dist(c)
    fd, _ = eval_dist(d_pt)
    for _ in range(20):
        if fc < fd:
            b = d_pt
            d_pt = c
            fd = fc
            c = b - gr * (b - a)
            fc, _ = eval_dist(c)
        else:
            a = c
            c = d_pt
            fc = fd
            d_pt = a + gr * (b - a)
            fd, _ = eval_dist(d_pt)

    tau_star = 0.5 * (a + b)
    exact_dist, y_star = eval_dist(tau_star)

    if 0.02 < tau_star < dt_total - 0.02:
        frac = tau_star / dt_total
        r_sat_star = y_star[0:3]
        v_sat_star = y_star[3:6]
        r_ast_star = y_star[7:10]
        v_ast_star = y_star[10:13]
        r_nom_0 = np.array(f0["satellite"]["r_nominal_eci"], dtype=np.float64)
        r_nom_1 = np.array(f1["satellite"]["r_nominal_eci"], dtype=np.float64)
        r_nom_star = r_nom_0 + frac * (r_nom_1 - r_nom_0)

        r_rel_eci = r_ast_star - r_sat_star
        v_rel_eci = v_ast_star - v_sat_star
        range_m = float(np.linalg.norm(r_rel_eci))
        range_rate_mps = float(np.dot(r_rel_eci, v_rel_eci) / (range_m if range_m > 1e-3 else 1.0))

        r_rel_lvlh, _ = eci_to_lvlh(r_sat_star, v_sat_star, r_ast_star, v_ast_star)
        az_rad = float(np.arctan2(r_rel_lvlh[1], r_rel_lvlh[0]))
        el_rad = float(np.arcsin(np.clip(r_rel_lvlh[2] / (range_m if range_m > 1e-3 else 1.0), -1.0, 1.0)))

        exact_frame = copy.deepcopy(f0)
        exact_frame["time_s"] = t0 + tau_star
        exact_frame["dt_s"] = dt_total - tau_star
        f0["dt_s"] = tau_star

        exact_frame["satellite"]["r_eci"] = [float(x) for x in r_sat_star]
        exact_frame["satellite"]["v_eci"] = [float(x) for x in v_sat_star]
        exact_frame["satellite"]["r_nominal_eci"] = [float(x) for x in r_nom_star]
        exact_frame["satellite"]["orbit_deviation_m"] = float(np.linalg.norm(r_sat_star - r_nom_star))

        exact_frame["asteroid"]["r_eci"] = [float(x) for x in r_ast_star]
        exact_frame["asteroid"]["v_eci"] = [float(x) for x in v_ast_star]

        exact_frame["encounter"]["range_m"] = range_m
        exact_frame["encounter"]["range_rate_mps"] = range_rate_mps
        exact_frame["encounter"]["relative_speed_mps"] = float(np.linalg.norm(v_rel_eci))
        exact_frame["encounter"]["azimuth_rad"] = az_rad
        exact_frame["encounter"]["azimuth_deg"] = float(np.degrees(az_rad))
        exact_frame["encounter"]["elevation_rad"] = el_rad
        exact_frame["encounter"]["elevation_deg"] = float(np.degrees(el_rad))
        exact_frame["encounter"]["time_to_tca_s"] = 0.0

        exact_frame["action"]["is_firing"] = False
        exact_frame["action"]["dv_magnitude_mps"] = 0.0
        exact_frame["action"]["dv_executed_lvlh"] = [0.0, 0.0, 0.0]
        exact_frame["action"]["thrust_dir_eci"] = [0.0, 0.0, 0.0]
        exact_frame["action"]["burn_reason"] = "Controlled Closest Approach (TCA)"

        frames.insert(best_i + 1, exact_frame)
        logger.sat_past_orbit.insert(best_i + 1, [float(x) for x in r_sat_star])
        logger.ast_past_orbit.insert(best_i + 1, [float(x) for x in r_ast_star])

    return exact_dist


def generate_episode_telemetry(
    policy_name: str = "ppo",
    seed: int = 42,
    regime: str = "tactical",
    pc_target: str = "10-40",
    use_realistic_sensor: bool = True,
    out_filepath: Optional[str] = None,
) -> dict:
    """Runs a complete episode with realistic sensor least-count and randomized scenario."""
    pol = get_policy(policy_name)
    step_dt = 15.0 if regime in ("extended", "strategic_realistic") else 5.0
    env = AsteroidDodgerEnv(
        discrete_actions=False,
        regime=regime,
        step_dt_s=step_dt,
        use_realistic_sensor=use_realistic_sensor,
    )
    logger = TelemetryLogger(scenario_name=f"{policy_name.upper()}_{regime.upper()}_{seed}")

    opts = {
        "regime": regime,
        "use_realistic_sensor": use_realistic_sensor,
        "guaranteed_high_risk": True,
        "pc_target": pc_target,
        "extended_warning": (regime in ("extended", "strategic_realistic")),
    }
    obs, info = env.reset(seed=seed, options=opts)
    if hasattr(pol, "reset"):
        pol.reset()

    # Record initial state at t = 0
    logger.record_step(
        sim_time_s=env._current_sim_time,
        dt_s=env.step_dt_s,
        r_sat_eci=env._y_coupled[0:3].copy(),
        v_sat_eci=env._y_coupled[3:6].copy(),
        m_sat_kg=float(env._y_coupled[6]),
        m_fuel_kg=env.thruster.fuel_mass_kg,
        remaining_dv_mps=env.thruster.remaining_delta_v,
        r_nominal_eci=env._r_sat_nominal,
        r_ast_eci=env._y_coupled[7:10].copy(),
        v_ast_eci=env._y_coupled[10:13].copy(),
        ast_radius_m=env.scenario_params.asteroid_radius_m,
        ast_mass_kg=env.scenario_params.asteroid_mass_kg,
        x_est_lvlh=env.ekf.x,
        P_est_6x6=env.ekf.P,
        b_plane_geom=env._latest_b_plane_geom,
        pc_value=env._latest_pc,
        tca_s=env._tca_target_time,
        time_to_tca_s=info.get("time_to_tca_s", env._tca_target_time),
        action_executed_lvlh=np.zeros(3),
        dv_magnitude_mps=0.0,
        is_firing=False,
        burn_reason="Initial State",
    )

    terminated = False
    truncated = False

    while not (terminated or truncated):
        # Adjust dt if the next step would overshoot TCA, so a frame lands exactly at TCA
        time_left_to_tca = env._tca_target_time - env._current_sim_time
        if 0.1 < time_left_to_tca < env.step_dt_s:
            env.step_dt_s = time_left_to_tca

        if hasattr(pol, "act"):
            action = pol.act(obs, info)
        elif hasattr(pol, "compute_action"):
            action = pol.compute_action(obs, info)
        else:
            action = pol(obs)

        # Step
        obs, reward, terminated, truncated, info = env.step(action)

        dv_spent = float(info.get("delta_v_spent_mps", 0.0))
        is_firing = dv_spent > 1e-4

        logger.record_step(
            sim_time_s=env._current_sim_time,
            dt_s=env.step_dt_s,
            r_sat_eci=env._y_coupled[0:3].copy(),
            v_sat_eci=env._y_coupled[3:6].copy(),
            m_sat_kg=float(env._y_coupled[6]),
            m_fuel_kg=env.thruster.fuel_mass_kg,
            remaining_dv_mps=env.thruster.remaining_delta_v,
            r_nominal_eci=env._r_sat_nominal,
            r_ast_eci=env._y_coupled[7:10].copy(),
            v_ast_eci=env._y_coupled[10:13].copy(),
            ast_radius_m=env.scenario_params.asteroid_radius_m,
            ast_mass_kg=env.scenario_params.asteroid_mass_kg,
            x_est_lvlh=env.ekf.x,
            P_est_6x6=env.ekf.P,
            b_plane_geom=env._latest_b_plane_geom,
            pc_value=env._latest_pc,
            tca_s=env._tca_target_time,
            time_to_tca_s=info.get("time_to_tca_s", 0.0),
            action_executed_lvlh=env._decode_action(action) if dv_spent > 1e-4 else np.zeros(3),
            dv_magnitude_mps=dv_spent,
            is_firing=is_firing,
            burn_reason=f"Maneuver: Pc={env._latest_pc:.2e}",
        )

    # Continue post-TCA flyby propagation for 90 seconds (debris visibly flies past and recedes)
    post_tca_duration_s = 90.0
    post_step_dt = 3.0
    post_steps = int(np.ceil(post_tca_duration_s / post_step_dt))

    y_post = env._y_coupled.copy()
    y_post_nom = env._y_coupled_nominal.copy() if env._y_coupled_nominal is not None else y_post.copy()
    t_post = env._current_sim_time

    for _ in range(post_steps):
        t_next, y_next, _ = env.propagator.step(
            t_current=t_post,
            dt=post_step_dt,
            y_current=y_post,
            commanded_thrust_lvlh=np.zeros(3),
            rng=env.np_random,
            apply_noise=False,
        )
        _, y_nom_next, _ = env.propagator.step(
            t_current=t_post,
            dt=post_step_dt,
            y_current=y_post_nom,
            commanded_thrust_lvlh=np.zeros(3),
            rng=env.np_random,
            apply_noise=False,
        )
        t_post = t_next
        y_post = y_next
        y_post_nom = y_nom_next

        logger.record_step(
            sim_time_s=t_post,
            dt_s=post_step_dt,
            r_sat_eci=y_post[0:3].copy(),
            v_sat_eci=y_post[3:6].copy(),
            m_sat_kg=float(y_post[6]),
            m_fuel_kg=env.thruster.fuel_mass_kg,
            remaining_dv_mps=env.thruster.remaining_delta_v,
            r_nominal_eci=y_post_nom[0:3].copy(),
            r_ast_eci=y_post[7:10].copy(),
            v_ast_eci=y_post[10:13].copy(),
            ast_radius_m=env.scenario_params.asteroid_radius_m,
            ast_mass_kg=env.scenario_params.asteroid_mass_kg,
            x_est_lvlh=env.ekf.x,
            P_est_6x6=env.ekf.P,
            b_plane_geom=env._latest_b_plane_geom,
            pc_value=env._latest_pc,
            tca_s=env._tca_target_time,
            time_to_tca_s=0.0,
            action_executed_lvlh=np.zeros(3),
            dv_magnitude_mps=0.0,
            is_firing=False,
            burn_reason="Post-Encounter Flyby (Coasting)",
        )

    # Insert exact frame at the controlled (new) satellite's true closest approach
    exact_ctrl_min = insert_exact_controlled_tca_frame(logger, env.propagator)

    # Compute unmitigated passive trajectory (no action taken) directly from frame nominal states
    passive_orbit = [f["satellite"]["r_nominal_eci"] for f in logger.frames]
    passive_min_d = min(
        float(np.linalg.norm(np.array(f["asteroid"]["r_eci"]) - np.array(f["satellite"]["r_nominal_eci"])))
        for f in logger.frames
    )
    logger.set_passive_orbit(passive_orbit, passive_min_d)

    controlled_min_d = min(env._min_encounter_distance_m, exact_ctrl_min) if exact_ctrl_min is not None else env._min_encounter_distance_m
    hard_radius = env.propagator.collision_radius_m
    evaded = (controlled_min_d > hard_radius) and not env._collision_occurred

    logger.set_summary({
        "scenario_seed": seed,
        "policy_name": policy_name,
        "regime": regime,
        "pc_target": pc_target,
        "target_pc": float(getattr(env.scenario_params, "target_pc", 0.25)),
        "target_tca_s": float(env._tca_target_time),
        "hard_body_radius_m": float(hard_radius),
        "asteroid_radius_m": float(env.scenario_params.asteroid_radius_m),
        "controlled_min_distance_m": float(controlled_min_d),
        "passive_min_distance_m": float(passive_min_d),
        "collision_if_no_action": bool(passive_min_d <= hard_radius),
        "evasion_successful": bool(evaded),
    })

    out_file = Path(out_filepath) if out_filepath else (DATA_DIR / "latest_episode.json")
    logger.export_json(str(out_file))

    with open(out_file, "r") as f:
        return json.load(f)


@app.get("/api/replay_data")
def get_replay_data():
    latest_file = DATA_DIR / "latest_episode.json"
    if not latest_file.exists():
        return generate_episode_telemetry(policy_name="optimal_bplane", seed=42)
    with open(latest_file, "r") as f:
        return json.load(f)


@app.get("/api/run_episode")
def run_episode(
    policy: str = Query("ppo"),
    seed: Optional[int] = Query(None),
    regime: str = Query("tactical"),
    pc_target: str = Query("10-40"),
    sensor: str = Query("aesa_radar"),
):
    rng_seed = seed if seed is not None else int(np.random.randint(0, 1000000))
    use_realistic = (sensor != "generic")
    data = generate_episode_telemetry(
        policy_name=policy,
        seed=rng_seed,
        regime=regime,
        pc_target=pc_target,
        use_realistic_sensor=use_realistic,
    )
    return JSONResponse(content=data)


# Mount static assets
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


def run_server(host: str = "127.0.0.1", port: int = 8080):
    import uvicorn
    # Generate initial telemetry episode if none exists
    latest_file = DATA_DIR / "latest_episode.json"
    if not latest_file.exists():
        generate_episode_telemetry(policy_name="optimal_bplane", seed=42)
    print(f"Starting Visualization Server at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
