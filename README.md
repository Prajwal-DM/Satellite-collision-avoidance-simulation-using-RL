# Asteroid Dodger — Autonomous Satellite Collision Avoidance

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB.svg)](https://www.python.org/)
[![Gymnasium](https://img.shields.io/badge/Environment-Gymnasium-0081A5.svg)](https://gymnasium.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3-F97316.svg)](https://stable-baselines3.readthedocs.io/)
[![Three.js](https://img.shields.io/badge/3D%20Visualizer-Three.js%20WebGL-111827.svg)](https://threejs.org/)
[![Tests](https://img.shields.io/badge/pytest-58%20passed-22C55E.svg)](tests/)

An orbital mechanics simulation and reinforcement learning framework for autonomous satellite collision avoidance in Low Earth Orbit (LEO). Using noisy sensor measurements, an Extended Kalman Filter (EKF), and B-plane collision probability ($P_c$) estimates, a spacecraft plans fuel-efficient evasive burns around incoming space debris, accompanied by an interactive 3D WebGL visualizer.

---

## Key Capabilities

- **High-Fidelity Orbital Dynamics (`physics/`):** Coupled 13-state nonlinear equations of motion integrated with adaptive 8th-order Runge-Kutta (`DOP853`), including $J_2$ Earth oblateness, exponential atmospheric drag with planetary rotation, and Tsiolkovsky propellant mass depletion.
- **Partial Observability & Risk Estimation (`sensing/`):** Agents never access ground truth. Onboard state estimates come from noisy range/bearing sensors, a relative-motion Extended Kalman Filter (EKF) and Unscented Kalman Filter (UKF), Clohessy-Wiltshire state transition covariance propagation to Time of Closest Approach (TCA), and closed-form 2D B-plane collision probability ($P_c$).
- **RL & Classical Guidance Suite (`agents/`):** Supports continuous and discrete Proximal Policy Optimization (PPO), Soft Actor-Critic (SAC), an operational flight-style SVD bang-coast policy (`AnalyticalOptimalCAMPolicy`), Optimal B-Plane Deflection, Threshold-$P_c$, Receding-Horizon CW-MPC, and Passive (No-Op) baselines.
- **Real-Time 3D WebGL Cockpit (`viz/`):** FastAPI + Three.js visualizer featuring 1:1 LEO spacecraft (`4 m × 19 m`) and debris scaling, floating-origin Hermite trajectory rendering (zero close-up jitter), zoom-adaptive trajectory tubes, closest-approach freeze-frames for both nominal and maneuvered paths, 3-sigma covariance ellipsoids, a 2D B-plane inset, and dual approach sky-dome radars.

---

## Quickstart

### 1. Installation

Install core dependencies from [pyproject.toml](pyproject.toml) (Python 3.10+):

```bash
pip install -e .
```

For training scripts and the 3D WebGL server, also install YAML and ASGI server packages if not already present:

```bash
pip install pyyaml fastapi uvicorn
```

### 2. Run the Test Suite

```bash
pytest -v
```

### 3. Launch the 3D Visualizer

```bash
python viz/server.py
```

Open `http://127.0.0.1:8080` in your browser to compare policies on identical seeded conjunctions, switch camera modes (`Chase`, `Encounter`, `Free Orbit`, `B-Plane`), inspect burn vectors, toggle the separation distance box (`DIST BOX`), and watch automated closest-approach dwell markers for both the unmaneuvered collision course and the evasive orbit.

### 4. Train & Evaluate Policies

```bash
# Train continuous PPO with curriculum learning
python agents/train_ppo.py --config configs/training/ppo_config.yaml

# Train continuous SAC
python agents/train_sac.py --config configs/training/sac_config.yaml --timesteps 40000

# Run Monte Carlo comparison benchmark (RL + classical baselines)
python agents/evaluate.py --episodes 150 --seed 1000 --output configs/evaluation_results.json

# Benchmark classical guidance baselines only
python agents/evaluate_baselines.py
```

---

## Guidance Policies

| Policy | Key (`viz/server.py`) | Description |
| :--- | :--- | :--- |
| **RL: PPO Agent** | `ppo` | Continuous PPO trained with curriculum learning and Bounded Terminal Pareto reward. |
| **RL: SAC Agent** | `sac` | Continuous off-policy SAC baseline. |
| **Analytical CAM (Flight System)** | `analytical_optimal` | Operational SVD minimum-fuel bang-coast guidance using CW B-plane sensitivity; fires once early and coasts past TCA. |
| **Optimal B-Plane** | `optimal_bplane` | Classical analytical minimum-norm $\Delta v$ deflection along the B-plane miss direction. |
| **Threshold-$P_c$** | `threshold_pc` | Fires only when predicted $P_c$ exceeds $10^{-4}$. |
| **CW-MPC** | `cw_mpc` | Receding-horizon Clohessy-Wiltshire model predictive controller. |
| **Passive (No-Op)** | `passive` | Zero-thrust baseline showing the unmaneuvered collision trajectory. |

---

## Benchmark Summary

Results recorded in [configs/evaluation_results.json](configs/evaluation_results.json) across 1,200 total seeded tactical encounter episodes (150 episodes per policy):

| Policy / Algorithm | Collision Rate (95% CI) | Success Rate ($d > 50\text{ m}$) | Mean Miss Dist. (Median) | Mean $\Delta v$ (P95) | Mean $P_c$ at TCA | Fuel Left (%) | Mean Step Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Passive (No-Op)** | 0.00% `[0.0, 2.5%]` | 66.67% `[58.8, 73.7%]` | 1397.2 m (282.7 m) | 0.000 m/s (0.000) | $9.64 \times 10^{-2}$ | 100.0% | 12.5 ms |
| **Optimal B-Plane** | 0.00% `[0.0, 2.5%]` | 92.67% `[87.3, 95.9%]` | 1520.2 m (511.0 m) | 0.839 m/s (2.034) | $9.52 \times 10^{-6}$ | 99.81% | 8.8 ms |
| **Threshold-$P_c$** | 0.00% `[0.0, 2.5%]` | 91.33% `[85.7, 94.9%]` | 1525.2 m (543.8 m) | 0.770 m/s (2.045) | $2.60 \times 10^{-4}$ | 99.82% | 6.7 ms |
| **CW-MPC** | 0.00% `[0.0, 2.5%]` | 66.67% `[58.8, 73.7%]` | 1398.7 m (282.7 m) | 0.974 m/s (4.068) | $2.67 \times 10^{-2}$ | 99.77% | 9.7 ms |
| **PPO (Full Cov)** | 0.00% `[0.0, 2.5%]` | **100.0%** `[97.5, 100%]` | 6833.4 m (5998.7 m) | 40.235 m/s (66.714) | $7.84 \times 10^{-7}$ | 90.77% | 11.8 ms |
| **SAC (Off-Policy)** | 0.00% `[0.0, 2.5%]` | **100.0%** `[97.5, 100%]` | 19774.3 m (15739.3 m) | 156.106 m/s (223.57) | $3.57 \times 10^{-8}$ | 65.20% | 12.5 ms |
| **PPO (No Cov Ablation)** | 0.00% `[0.0, 2.5%]` | **100.0%** `[97.5, 100%]` | 5531.7 m (3598.4 m) | 29.269 m/s (62.173) | $1.71 \times 10^{-6}$ | 93.28% | 10.4 ms |
| **PPO (Discrete Ablation)** | 0.00% `[0.0, 2.5%]` | 98.67% `[95.3, 99.6%]` | 20460.9 m (17301.0 m) | 161.471 m/s (227.28) | $2.28 \times 10^{-6}$ | 64.05% | 10.7 ms |

*Under short-warning encounters ($t_{\text{warn}} < 300\text{ s}$), including covariance geometry in observations lowers mean $P_c$ from $6.57 \times 10^{-6}$ (`PPO No Cov`) to $2.49 \times 10^{-6}$ (`PPO Full Cov`), while continuous thrust avoids the ~4× $\Delta v$ chattering penalty of discrete pulsing.*

---

## Repository Structure

```text
.
├── physics/                 # Coupled dynamics, integrators, reference frames & perturbations
│   ├── constants.py         # SI physical constants (mu_earth, J2, R_earth)
│   ├── frames.py            # ECI, LVLH, and B-plane basis transformations
│   ├── gravity.py           # Two-body & J2 geopotential acceleration
│   ├── perturbations.py     # Exponential atmospheric drag & solar radiation pressure
│   ├── thruster.py          # Propulsion model & Tsiolkovsky mass depletion
│   ├── relative_motion.py   # Clohessy-Wiltshire & Yamanaka-Ankersen state transition matrices
│   ├── integrators.py       # Adaptive DOP853 & 4th-order symplectic Yoshida integrators
│   └── system_propagator.py # Coupled 13-state truth propagation & TCA projection
├── sensing/                 # Partial observability, filtering & collision probability
│   ├── sensors.py           # Radar/optical observation noise, FOV, and latency models
│   ├── ekf.py               # Relative-motion Extended Kalman Filter
│   ├── ukf.py               # Unscented Kalman Filter
│   ├── covariance.py        # STM covariance propagation to TCA & B-plane geometry
│   └── collision_prob.py    # 2D B-plane collision probability (Foster/Chan erf)
├── envs/                    # Gymnasium POMDP simulation environment
│   ├── asteroid_dodger_env.py
│   ├── observations.py
│   ├── rewards.py
│   └── scenario_generator.py
├── agents/                  # RL training, analytical baselines & evaluation
│   ├── baselines.py         # AnalyticalOptimalCAMPolicy, OptimalBPlane, ThresholdPc, CW-MPC, Passive
│   ├── curriculum.py        # 3-stage curriculum callback
│   ├── train_ppo.py
│   ├── train_sac.py
│   ├── train_ablations.py
│   ├── evaluate.py
│   ├── evaluate_baselines.py
│   └── models/              # Saved SB3 checkpoints (.zip) & comparison JSONs
├── viz/                     # FastAPI streaming server & Three.js WebGL cockpit
│   ├── server.py
│   ├── telemetry_logger.py
│   ├── static/              # index.html, app.js, style.css
│   └── data/                # Episode telemetry JSON replay payloads
├── configs/                 # Simulation configs, training hyperparameters & benchmark outputs
├── tests/                   # 58 unit & integration tests
└── docs/                    # Detailed technical derivations (scientific_report.md)
```

---

## Modeling Assumptions & Further Reading

- **Strict SI Units:** Distances in $\text{m}$, velocities in $\text{m/s}$, time in $\text{s}$, mass in $\text{kg}$, angles in $\text{rad}$.
- **Encounter Plane Approximation:** 2D B-plane $P_c$ assumes rectilinear relative motion across the short conjunction window.
- **Linearized Estimation:** EKF and covariance propagation use the Clohessy-Wiltshire STM for near-circular LEO encounters.
- **Full Technical Report:** See [docs/scientific_report.md](docs/scientific_report.md) for mathematical derivations and verification details.
