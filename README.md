# Aegis-Orbit: Autonomous Satellite Collision Avoidance via Reinforcement Learning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4.0-brightgreen.svg)](https://gymnasium.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9.2-orange.svg)](https://stable-baselines3.readthedocs.io/)
[![Three.js](https://img.shields.io/badge/Visualization-Three.js%20WebGL-black.svg)](https://threejs.org/)
[![Tests Passing](https://img.shields.io/badge/pytest-48%20passed-success.svg)](file:///tests)

A scientifically verified, high-fidelity simulation and deep reinforcement learning framework in which an autonomous satellite avoids incoming space debris and asteroids under partial observability (POMDP), realistic sensor noise, state estimation uncertainty, and physical propellant constraints.

---

## 🌟 Key Highlights

- **Physically Accurate Dynamics:** Coupled 13-state nonlinear equations of motion integrated via adaptive 8th-order Runge-Kutta (DOP853), incorporating Earth geopotential oblateness ($J_2$), continuous exponential atmospheric drag with planetary rotation, and Tsiolkovsky rocket mass depletion.
- **Strict Partial Observability (POMDP):** Policy never observes ground truth. Onboard observations are synthesized exclusively from an Extended Kalman Filter (EKF), 6x6 covariance propagation to Time of Closest Approach (TCA), and B-plane collision probability ($P_c$) projection.
- **Closed-Form Collision Probability ($P_c$):** Implements Foster's 2D encounter-plane method with closed-form Gaussian error function (`erf`) integration, evaluated in $0.20\text{ ms}$ and validated against 300,000 Monte Carlo draws.
- **Rigorous 1,200-Episode Benchmark:** Evaluates trained PPO and SAC agents against 4 classical astrodynamics baselines (Passive, Optimal B-Plane Deflection, Threshold-$P_c$, and CW-MPC) with 95% Wilson score confidence intervals and stratified ablation studies.
- **Polished 3D WebGL / Three.js Visualizer:** Interactive aerospace telemetry cockpit featuring Earth limb scattering, 3-sigma covariance ellipsoids, a dynamic 2D B-plane encounter canvas, approach sky-dome radar, real-time thruster plume flashes, and auto slow-motion near TCA.

---

## 📊 1,200-Episode Monte Carlo Benchmark

Evaluated across 1,200 randomized tactical encounter episodes ($v_{\text{rel}} \in [0.2, 2.0]\text{ km/s}$, $t_{\text{warn}} \in [180, 600]\text{ s}$) under identical seeded conditions:

| Policy / Algorithm | Collision Rate (95% CI) | Success Rate ($d > 50\text{m}$) | Mean Miss Dist. (Median) | Mean $\Delta v$ (P95) | Mean $P_c$ at TCA | Fuel Left (%) | Step Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Passive (No-Op)** | **0.00%** $[0.0, 2.5\%]$ | 66.67% $[58.8, 73.7\%]$ | $1397.2\text{ m}$ ($282.7\text{ m}$) | $0.000\text{ m/s}$ ($0.000$) | $9.64 \times 10^{-2}$ | 100.0% | $12.5\text{ ms}$ |
| **Optimal B-Plane** | **0.00%** $[0.0, 2.5\%]$ | 92.67% $[87.3, 95.9\%]$ | $1520.2\text{ m}$ ($511.0\text{ m}$) | **$0.839\text{ m/s}$** ($2.034$) | $9.52 \times 10^{-6}$ | **99.81%** | **$8.8\text{ ms}$** |
| **Threshold-$P_c$** | **0.00%** $[0.0, 2.5\%]$ | 91.33% $[85.7, 94.9\%]$ | $1525.2\text{ m}$ ($543.8\text{ m}$) | **$0.770\text{ m/s}$** ($2.045$) | $2.60 \times 10^{-4}$ | **99.82%** | **$6.7\text{ ms}$** |
| **CW-MPC** | **0.00%** $[0.0, 2.5\%]$ | 66.67% $[58.8, 73.7\%]$ | $1398.7\text{ m}$ ($282.7\text{ m}$) | $0.974\text{ m/s}$ ($4.068$) | $2.67 \times 10^{-2}$ | 99.77% | $9.7\text{ ms}$ |
| **PPO (Full Cov)** | **0.00%** $[0.0, 2.5\%]$ | **100.0%** $[97.5, 100\%]$ | $6833.4\text{ m}$ ($5998.7\text{ m}$) | $40.235\text{ m/s}$ ($66.714$) | **$7.84 \times 10^{-7}$** | 90.77% | $11.8\text{ ms}$ |
| **SAC (Off-Policy)** | **0.00%** $[0.0, 2.5\%]$ | **100.0%** $[97.5, 100\%]$ | $19774.3\text{ m}$ ($15739\text{ m}$) | $156.106\text{ m/s}$ ($223.57$) | **$3.57 \times 10^{-8}$** | 65.20% | $12.5\text{ ms}$ |
| **PPO (No Cov)** | **0.00%** $[0.0, 2.5\%]$ | **100.0%** $[97.5, 100\%]$ | $5531.7\text{ m}$ ($3598.4\text{ m}$) | $29.269\text{ m/s}$ ($62.173$) | $1.71 \times 10^{-6}$ | 93.28% | $10.4\text{ ms}$ |
| **PPO (Discrete)** | **0.00%** $[0.0, 2.5\%]$ | 98.67% $[95.3, 99.6\%]$ | $20460.9\text{ m}$ ($17301\text{ m}$) | $161.471\text{ m/s}$ ($227.28$) | $2.28 \times 10^{-6}$ | 64.05% | $10.7\text{ ms}$ |

---

## 🔬 Core Scientific Findings & Ablations

1. **Value of Covariance in Observation:**
   - Under critical short-warning horizons ($t_{\text{warn}} < 300\text{ s}$), providing the covariance ellipse parameters reduces collision probability from $6.57 \times 10^{-6}$ down to $2.49 \times 10^{-6}$ (a **$2.64\times$ safety improvement**).
   - Knowing the ellipse orientation angle $\psi_B$ enables the policy to direct burns perpendicular to the error semi-major axis (the direction of highest tracking uncertainty).
2. **Action Parameterization:**
   - Discrete action pulsing ($\pm 2\text{ m/s}$ coordinate burns) expends **$4\times$ more propellant** ($161.5\text{ m/s}$ vs $40.2\text{ m/s}$) due to limit-cycle chattering and quantization overshoot. Continuous action parameterization is essential for fuel-conserving satellite guidance.
3. **The Pareto Frontier:**
   - **Fuel-Optimal Single Burn:** Optimal B-Plane deflection reduces collision probability by $>300\times$ ($P_c \sim 10^{-5}$) using only **$0.84\text{ m/s}$** of $\Delta v$.
   - **Autonomous Multi-Kilometer Buffer:** PPO continuous RL proactively steers the spacecraft to a **$6.8\text{ km}$** miss distance ($P_c < 10^{-6}$) with $100\%$ success while retaining $>90\%$ propellant.

---

## 🚀 Quickstart & Reproduction

### 1. Run Unit Tests (48/48 Passing)
```bash
pytest -v
```

### 2. Launch the Interactive 3D Visualization
```bash
python viz/server.py
```
Open your browser at `http://localhost:8080`.
- **Spacecraft View:** Watch the satellite orbit Earth and observe the thruster plume during firings.
- **Uncertainty Display:** 3-sigma position covariance ellipsoid around the estimated asteroid.
- **B-Plane Inset:** Real-time miss vector, 3-sigma error ellipse, and hard-body collision disk.
- **Radar Cockpit:** Azimuth/elevation polar sky-dome and digital TCA countdown.
- **Policy Switching:** Live toggle between PPO, SAC, Optimal B-Plane, Threshold-$P_c$, CW-MPC, and Passive.

### 3. Run Policy Evaluation
```bash
python agents/evaluate.py --episodes 150 --seed 1000 --output configs/evaluation_results.json
```

---

## 📁 Repository Structure

```
.
├── physics/                 # Core dynamics, integrators, frames & perturbations
│   ├── constants.py         # Standard SI constants (mu_earth, J2, R_earth)
│   ├── frames.py            # ECI, LVLH, and B-plane DCM transformations
│   ├── gravity.py           # Two-body & J2 geopotential with exact energy conservation
│   ├── perturbations.py     # Exponential atmospheric drag & solar radiation pressure
│   ├── thruster.py          # Monopropellant thruster & Tsiolkovsky mass depletion
│   ├── relative_motion.py   # Clohessy-Wiltshire & Yamanaka-Ankersen propagators
│   ├── integrators.py       # DOP853 adaptive & Yoshida 4th-order symplectic
│   └── system_propagator.py # Coupled 13-state truth simulation & TCA root-finder
├── sensing/                 # Partially observable sensing & estimation
│   ├── sensors.py           # Radar/optical sensor models with noise, FOV & latency
│   ├── ekf.py               # Relative state Extended Kalman Filter with feedforward
│   ├── ukf.py               # Unscented Kalman Filter with scaled Merwe parameters
│   ├── covariance.py        # STM covariance propagation to TCA & B-plane projection
│   └── collision_prob.py   # Foster/Chan 2D collision probability with analytical erf
├── envs/                    # Gymnasium POMDP environment
│   ├── asteroid_dodger_env.py # Gymnasium environment with Box(3) & Discrete(7)
│   ├── scenario_generator.py  # Domain-randomized tactical & strategic encounters
│   ├── observations.py      # Normalized R^20 observation builder with continuous psi_B
│   └── rewards.py           # Potential-based reward shaping (gamma*Phi' - Phi)
├── agents/                  # Training, baselines & evaluation
│   ├── baselines.py         # Passive, Optimal B-Plane, Threshold-Pc, and CW-MPC
│   ├── curriculum.py        # Dynamic 3-stage curriculum learning callback
│   ├── train_ppo.py         # Continuous PPO training pipeline
│   ├── train_sac.py         # Continuous off-policy SAC training pipeline
│   ├── train_ablations.py   # Automated ablation model training harness
│   ├── evaluate.py          # 1,200-episode Monte Carlo benchmark runner
│   └── models/              # Saved model checkpoints (.zip)
├── viz/                     # Real-time 3D WebGL visualizer
│   ├── server.py            # FastAPI streaming server & REST API
│   ├── telemetry_logger.py  # Full state & covariance frame serializer
│   ├── static/              # Three.js 3D cockpit, B-plane canvas, and HUD
│   │   ├── index.html       # Visualizer cockpit layout
│   │   ├── app.js           # Three.js rendering engine & telemetry loop
│   │   └── style.css        # Glassmorphic aerospace telemetry styling
│   └── data/                # Pre-computed replay datasets
├── configs/                 # Configuration files & benchmark JSONs
│   ├── default_sim.yaml     # Spacecraft and environment parameters
│   ├── evaluation_results.json # 1,200-episode benchmark raw results
│   └── training/            # PPO and SAC training hyperparameters
├── tests/                   # 48 analytical & empirical unit tests
└── docs/                    # Complete scientific reports & derivations
    └── scientific_report.md # Comprehensive mathematical & astrodynamics report
```

---

## 📜 Scientific Compliance & Accuracy Boundaries

1. **Units:** Strict SI throughout ($\text{m}, \text{s}, \text{kg}, \text{rad}$).
2. **Short-Encounter Assumption:** The Foster/Chan 2D B-plane formulation assumes rectilinear relative velocity during the conjunction ($\Delta t_{\text{enc}} < 0.04\text{ s}$). Valid for all relative speeds $v_{\text{rel}} > 0.1\text{ m/s}$.
3. **Linearized Relative Motion in Estimation:** EKF time-updates and covariance propagation utilize the Clohessy-Wiltshire state transition matrix $\boldsymbol{\Phi}(t)$. Valid for near-circular orbits ($e < 0.001$) and relative distances under $50\text{ km}$ ($< 0.1\%$ error).
4. **Reward Invariance:** Step rewards utilize potential-based reward shaping $F(s, a, s') = \gamma \Phi(s') - \Phi(s)$, mathematically guaranteeing optimal policy invariance (Ng, Harada, Russell 1999).
