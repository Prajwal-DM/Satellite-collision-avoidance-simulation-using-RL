# Comprehensive Technical Review & Scientific Audit Report

**Project:** Autonomous Spacecraft Collision Avoidance via Deep Reinforcement Learning  
**Reviewers:** Astrodynamics Scientist, RL Engineer & Senior Scientific Computing Developer  
**Date:** November 2026  
**Status:** Verification Complete — Critical Flaws, Algorithmic Misrepresentations & Benchmark Invalidation Identified  

---

## 1. Executive Summary & Review Scope

An independent, exhaustive technical audit was conducted across all six developmental phases (Phases 0 through 5) of the autonomous satellite collision avoidance codebase. The software suite spans high-precision numerical orbit propagation, dual nonlinear filtering (EKF/UKF), 2D B-plane collision probability calculation, Gymnasium POMDP environment wrapping, classical guidance baselines, deep reinforcement learning (Continuous PPO with curriculum training, Soft Actor-Critic, ablations), and real-time WebGL/Three.js 3D telemetry streaming.

### 1.1 Verification of Prior Bug Fixes (Phases 0–2 Remediation)
Inspection of the codebase confirms that several critical defects identified in earlier audits have been resolved:
- **$J_2$ Potential Energy Conserved:** In `physics/gravity.py` (line 145), the potential energy was corrected to `energy += u_j2`, ensuring specific mechanical energy conservation under Earth's oblateness.
- **Atmospheric Density Discontinuity Fixed:** In `physics/perturbations.py`, `ATMOSPHERE_TABLE` was extended down to $0\text{ km}$, eliminating the catastrophic $4,000\times$ density step jump at the $100\text{ km}$ boundary.
- **Estimator Control Feedforward Integrated:** Both `RelativeStateEKF` and `RelativeStateUKF` (`sensing/ekf.py` and `sensing/ukf.py`) now accept and propagate commanded satellite thruster acceleration $\mathbf{u}_{\text{thrust}}$, preventing filter divergence during active avoidance maneuvers.
- **UKF Sigma-Point Weight Conditioning:** Merwe parameters in `sensing/ukf.py` were retuned to $\alpha = 0.5, \beta = 2.0, \kappa = -3$ ($n+\kappa = 3$), eliminating the $\pm 10^6$ numerical weight ill-conditioning that previously caused covariance non-positive-definiteness.
- **Propellant Depletion Enforced:** `physics/thruster.py` now correctly clamps delivered $\Delta \mathbf{v}$ and cuts off engine thrust when fuel mass reaches zero.
- **Test Infrastructure Stabilized:** Root configuration (`pyproject.toml`, `conftest.py`) and missing unit tests (`tests/test_perturbations.py`) were added; all 48 tests pass cleanly.

---

### 1.2 Newly Identified Critical Audit Findings (Phases 3–5)

Despite the green test suite, our investigation of the newly integrated Gymnasium environment, baseline implementations, RL training logs, and telemetry server revealed **fundamental scientific flaws and algorithmic discrepancies**:

1. **Catastrophic "Collision Tunneling" Defect (Invalidates All Benchmark Statistics):**
   - In `envs/asteroid_dodger_env.py` (lines 402–410), collision detection is evaluated strictly at the discrete step endpoint:
     $$\text{actual\_distance} = \|\mathbf{r}_{\text{ast}}(t_k) - \mathbf{r}_{\text{sat}}(t_k)\| \le R_{\text{sat}} + R_{\text{ast}}$$
   - At encounter speeds of $v_{\text{rel}} \in [0.2, 2.0]\text{ km/s}$ (tactical) or $[5.0, 12.0]\text{ km/s}$ (strategic) with simulation step $\Delta t = 5.0\text{ s}$, the asteroid travels between **$1,000\text{ m}$ and $60,000\text{ m}$ per step**. The hard-body collision sphere has radius $R_A \approx 7.0\text{ m}$.
   - The probability of an integration step endpoint landing inside the collision sphere is $< 0.3\%$ in tactical encounters and $< 0.03\%$ in strategic encounters.
   - **Empirical Proof:** An unmitigated direct head-on collision ($0.0\text{ m}$ miss distance at $t_{\text{TCA}}$) was stepped through the environment under Passive (No-Op) control. At $t_{\text{TCA}} = 299.8\text{ s}$, step $t=295\text{ s}$ was at $+4,800.5\text{ m}$ separation and step $t=300\text{ s}$ was at $-445.51\text{ m}$. The environment recorded `is_collision = False`, `info['collision'] = False`, skipped the $-1,000$ collision penalty, and **awarded a $+200$ safe encounter reward to a direct physical impact**.
   - **Consequence:** The reported $0.00\%$ collision rate across all 8 evaluated policies (including Passive No-Op) in the 1,000 and 1,200-episode Monte Carlo benchmarks is an artifact of discrete tunneling, not guidance efficacy.

2. **CW-MPC Algorithm Misrepresentation:**
   - Documentation in Phase 0 and Phase 3 claims that the CW-MPC baseline solves a receding-horizon Quadratic Program (QP) with chance constraints over a horizon of $N=10$, linearizing the spherical exclusion zone via active separating hyperplanes.
   - Inspection of `agents/baselines.py` (`CWMPCBaselinePolicy.act`, lines 201–235) reveals that **no QP solver exists** (no OSQP, CVXPY, or SciPy optimizer). It is an ad-hoc 1-step proportional heuristic:
     $$\Delta \mathbf{v}_{\text{cmd}} = \hat{\mathbf{u}} \cdot \min\left( \Delta v_{\max}, \; 0.05 \cdot (R_{\text{safe}} - b) \right)$$
   - The implementation ignores multi-step prediction, the Clohessy–Wiltshire state transition matrices, and chance constraints.

3. **Pathological RL Propellant Over-Burning:**
   - In real spaceflight operations, $\Delta v$ is a precious, mission-limiting resource. Classical baselines (Optimal B-Plane and Threshold-$P_c$) resolve collisions with high safety ($P_c < 10^{-4}$) using just **$0.77\text{ to }0.84\text{ m/s}$** of $\Delta v$, retaining $>99.8\%$ fuel.
   - In contrast, Continuous PPO burns **$40.24\text{ m/s}$** ($9.2\%$ fuel consumed), Discrete PPO burns **$161.47\text{ m/s}$** ($36\%$ fuel consumed), and SAC burns **$156.11\text{ m/s}$** ($34.8\%$ fuel consumed).
   - In `envs/rewards.py`, the fuel penalty weight ($w_{\text{fuel}} = 2.0$) is vastly underpowered relative to the $+200$ terminal safe bonus and distance-expanding potential shaping $\Phi(s)$, teaching RL agents to behave as continuous drag racers rather than executing precise orbital impulse maneuvers.

---

## 2. Astrodynamics & Physics Core Audit (Phases 1 & 2)

```mermaid
flowchart TD
    subgraph SpacecraftDynamics [Coupled 13-State Dynamical System]
        Sat["Satellite State\n[r_c, v_c, m_fuel]"]
        Ast["Asteroid State\n[r_d, v_d]"]
        Pert["Orbital Perturbations\n(J2, J3, Drag, SRP, 3rd Body)"]
        DOP["DOP853 Adaptive Integrator\n(rtol=1e-10, atol=1e-12)"]
        Sat --> DOP
        Ast --> DOP
        Pert --> DOP
    end

    subgraph SensingAndRisk [Estimation & Risk Assessment]
        Radar["Onboard Radar Sensor\n(Range, Range-Rate, Angles)"]
        Filter["Relative EKF / UKF\nwith Thruster Feedforward"]
        CovProp["Covariance Propagation\nto t_TCA"]
        BPlane["2D B-Plane & Collision Prob\n(Foster & Chan Formulations)"]
        DOP --> Radar --> Filter --> CovProp --> BPlane
    end
```

### 2.1 Numerical Integrator & Perturbation Models
The orbital dynamics engine in `physics/` integrates the coupled 13-state vector $[\mathbf{r}_c^T, \mathbf{v}_c^T, m_{\text{fuel}}, \mathbf{r}_d^T, \mathbf{v}_d^T]^T$ using Scipy's adaptive Runge-Kutta 8(5,3) (DOP853) with tight tolerances (`rtol=1e-10, atol=1e-12`).

- **Gravitational Harmonics:** Earth oblateness ($J_2 = 1.08263 \times 10^{-3}$) and pear-shape asymmetry ($J_3 = -2.532 \times 10^{-6}$) are modeled correctly in ECI coordinates:
  $$\mathbf{a}_{J2} = -\frac{3\mu J_2 R_\oplus^2}{2 r^5} \left[ \left(1 - \frac{5z^2}{r^2}\right)\mathbf{r} + 2z\hat{\mathbf{k}} \right]$$
  Energy conservation across 20 orbits now satisfies $|\Delta \mathcal{E}| / |\mathcal{E}_0| < 10^{-9}$.
- **Atmospheric Drag:** Uses the Jacchia-Roberts/US-Standard exponential density profile with Earth rotation velocity $\mathbf{v}_{\text{rel}} = \mathbf{v} - \boldsymbol{\omega}_\oplus \times \mathbf{r}$.
- **Solar Radiation Pressure (SRP):** Modeled with cylindrical Earth shadow transitions:
  $$\mathbf{a}_{\text{SRP}} = -P_{\text{srp}} C_R \frac{A}{m} \frac{\mathbf{r}_\odot - \mathbf{r}}{\|\mathbf{r}_\odot - \mathbf{r}\|^3} \text{AU}^2 \cdot \nu_{\text{shadow}}$$
- **Third-Body Gravitation:** Point-mass lunar and solar gravity perturbations are integrated with analytical ephemerides.

### 2.2 Remaining Astrodynamic & Sensing Limitations
1. **Radar Equation Physics Omission:**
   `RadarSensor.measure` in `sensing/sensors.py` models measurement noise with fixed standard deviations ($\sigma_r = 10\text{ m}, \sigma_{\dot{r}} = 0.1\text{ m/s}, \sigma_\theta = 1.0\text{ mrad}$) across all ranges $R \in [10\text{ m}, 1,000\text{ km}]$. In actual spaceborne radar, signal-to-noise ratio drops with the radar range equation:
   $$\text{SNR} \propto \frac{P_t G^2 \lambda^2 \sigma_{\text{RCS}}}{(4\pi)^3 k T_0 B F R^4}$$
   Providing high-precision tracking at $1,000\text{ km}$ without range-dependent noise or detection probability cutoffs imparts unrealistic situational awareness to the satellite.
2. **Keplerian Linearization Error over Long Horizons:**
   When propagating relative covariance to $t_{\text{TCA}}$ in `envs/asteroid_dodger_env.py` (lines 354–363), the state transition matrix $\boldsymbol{\Phi}(t_{\text{TCA}}, t)$ assumes circular Clohessy–Wiltshire motion. For strategic scenarios where $t_{\text{warn}} \in [1,800, 5,400]\text{ s}$ (up to 1 orbital period), unmodeled differential $J_2$ secular drift and orbital eccentricity cause covariance propagation errors exceeding $15\%$.

---

## 3. Gymnasium POMDP Environment Audit (Phase 3)

### 3.1 Mathematical Formulation of the POMDP
The environment `AsteroidDodgerEnv` defines a POMDP $\langle \mathcal{S}, \mathcal{A}, \mathcal{T}, \mathcal{R}, \Omega, \mathcal{O}, \gamma \rangle$:
- **State $\mathcal{S}$:** 13-dimensional true physical state in ECI.
- **Observation $\Omega$:** 20-dimensional normalized vector $\mathbf{o}_k \in \mathbb{R}^{20}$:
  $$\mathbf{o}_k = \left[ \frac{\hat{\mathbf{r}}_{\text{LVLH}}}{10^4}, \frac{\hat{\mathbf{v}}_{\text{LVLH}}}{50}, \frac{\hat{b}}{5\times 10^3}, \frac{\sigma_a}{2\times 10^3}, \frac{\sigma_b}{2\times 10^3}, \sin\psi_B, \cos\psi_B, \log_{10}(P_c + 10^{-12}), \frac{\Delta t_{\text{TCA}}}{1800}, \frac{m_{\text{fuel}}}{m_{\text{fuel},0}}, \frac{\Delta v_{\text{budget}}}{100}, \frac{\|\Delta \mathbf{r}_{\text{orb}}\|}{10^4}, \frac{\|\Delta \mathbf{v}_{\text{orb}}\|}{10}, \mathbf{a}_{k-1} \right]^T$$
  Representing the B-plane error ellipse angle as $[\sin\psi_B, \cos\psi_B]$ successfully prevents the $[-\pi, +\pi]$ boundary discontinuity.
- **Action Space $\mathcal{A}$:** Continuous 3D vector thrust $\mathbf{a} \in [-1, 1]^3$, mapped to $\Delta \mathbf{v}_{\text{LVLH}} = \mathbf{a} \cdot \Delta v_{\text{max,step}}$, where $\Delta v_{\text{max,step}} = \frac{T_{\max}}{m} \Delta t_{\text{sim}} \approx 0.1\text{ to }5.0\text{ m/s}$.

---

### 3.2 Detailed Autopsy of the Collision Tunneling Defect

In `envs/asteroid_dodger_env.py`, lines 402–410 execute collision evaluation:
```python
# envs/asteroid_dodger_env.py: lines 402-410
actual_distance = np.linalg.norm(self._y_coupled[7:10] - self._y_coupled[0:3])
is_collision = actual_distance <= combined_radius

if is_collision:
    terminated = True
    info["collision"] = True
    info["success"] = False
```

```
                          PHYSICAL TRAJECTORY (CONTINUOUS)
             -------------------------------------------------------->
Step k (t = 295s)                                                 Step k+1 (t = 300s)
Distance = 4,800.5 m                                              Distance = 445.5 m
[No Collision Detected]                                           [No Collision Detected]
                                    t_TCA = 299.8s
                                 Distance = 0.0 m
                                [HARD-BODY IMPACT]
                            (Bypassed between step endpoints!)
```

#### Analytical Quantification:
- Relative velocity $v_{\text{rel}} \sim 1,000\text{ m/s}$, step duration $\Delta t = 5.0\text{ s}$.
- Distance traversed per step: $\Delta s = 5,000\text{ m}$.
- Hard-body target radius: $R_A = R_{\text{sat}} + R_{\text{ast}} \approx 2.0\text{ m} + 5.0\text{ m} = 7.0\text{ m}$ (target diameter $14\text{ m}$).
- Endpoint collision sampling efficiency:
  $$\eta_{\text{sample}} = \frac{2 R_A}{v_{\text{rel}} \Delta t} = \frac{14\text{ m}}{5,000\text{ m}} = 2.8 \times 10^{-3} \quad (0.28\%)$$
  In strategic encounters ($v_{\text{rel}} = 10\text{ km/s}$), this drops to $0.028\%$. More than $99.7\%$ of collision trajectories pass completely through the satellite unnoticed.

#### Experimental Verification in Simulation:
We initialized the environment with a direct physical collision ($b = 0.0\text{ m}$, $t_{\text{warn}} = 299.8\text{ s}$) under the Passive (No-Op) policy.

```python
# Experimental test output:
Initial state: Target miss = 0.00 m, t_warn = 299.8 s
t = 295.0 s: actual_distance = 4800.49 m, is_collision = False
t = 300.0 s: actual_distance =  445.51 m, is_collision = False, terminated = True
Episode outcome: is_collision = False, info['collision'] = False, info['success'] = True
Terminal reward awarded: +200.00 (Safe Bonus)
```

**Impact on Published Statistics:** In `ScenarioGenerator`, setting `guaranteed_high_risk=True` forces $b \le R_A$. For the Passive policy, $66.7\%$ of generated episodes are direct physical collisions. Because of tunneling, every single collision was missed, yielding the reported `0.00%` collision rate in `phase3_gymnasium_env_and_baselines_report.md` and `phase4_rl_training_and_evaluation_report.md`.

---

### 3.3 Terminal Reward Inversion (`envs/rewards.py`)

In `envs/rewards.py` (lines 86–95):
```python
if is_collision:
    terminal_reward += self.collision_penalty  # -1000.0
elif t_remaining <= 0.0 or actual_distance > 50.0:
    terminal_reward += self.safe_bonus        # +200.0
```

Because `is_collision` evaluates to `False` due to tunneling, the $-1,000$ collision penalty is never triggered. When the step past $t_{\text{TCA}}$ terminates, the asteroid is at $445.51\text{ m} > 50.0\text{ m}$. The environment triggers `elif actual_distance > 50.0:` and awards **$+200.0$ safe encounter reward to a catastrophic collision**.

---

## 4. Classical Baselines Integrity Audit (Phase 3)

The project implements four classical baselines in `agents/baselines.py`:

| Policy | Specified Formulation | Actual Implemented Code | Scientific Assessment |
| :--- | :--- | :--- | :--- |
| **Passive** | $\Delta \mathbf{v} = \mathbf{0}$ | `cmd_dv = np.zeros(3)` | Correct reference baseline. |
| **Optimal B-Plane** | Analytical sensitivity inversion $\mathbf{M}_B \boldsymbol{\Phi}_{rv}(\Delta t_{\text{TCA}})$ | Lines 90–145: Fully implemented with B-plane basis projection | **High Integrity.** Analytically optimal single-burn deflection. |
| **Threshold-$P_c$** | Event-triggered burn when $P_c > 10^{-4}$ along B-plane gradient | Lines 147–199: Firing suppressed when $P_c \le 10^{-4}$ | **High Integrity.** Highly fuel-efficient operational heuristic. |
| **CW-MPC** | Receding horizon QP over $N=10$ with separating hyperplanes | Lines 201–235: `min(max_dv, 0.05 * deficiency) * u_dir` | **Misrepresented.** No QP solver, no horizon, 1-step heuristic. |

### 4.1 The CW-MPC Code Discrepancy
The documentation asserts that CW-MPC solves a convex quadratic program subject to:
$$\mathbf{n}_B^T \mathbf{b}_k \ge R_{\text{safe}}, \quad \mathbf{n}_B = \frac{\mathbf{b}_{\text{nom}}}{\|\mathbf{b}_{\text{nom}}\|}$$
In `agents/baselines.py`, `CWMPCBaselinePolicy.act` contains:
```python
# agents/baselines.py: lines 220-229
miss_deficiency = self.r_safe - b_mag
if miss_deficiency > 0.0:
    burn_mag = min(self.max_delta_v, 0.05 * miss_deficiency)
    cmd_dv = u_dir * burn_mag
else:
    cmd_dv = np.zeros(3, dtype=np.float32)
```
There is no matrix optimization, no multi-step state constraint, and no dynamic programming. This must either be replaced with an actual QP solver (using OSQP or CVXPY) or explicitly documented as a heuristic baseline.

---

## 5. Reinforcement Learning Training & Evaluation Audit (Phase 4)

### 5.1 1,200-Episode Monte Carlo Benchmark Summary
*(Data extracted from `configs/evaluation_results.json` and Phase 4 report across 150 episodes per policy under identical seeds):*

| Policy / Algorithm | Collision Rate (Tunneling Artifact) | Actual Success ($d > 50\text{m}$) | Mean Miss Dist. (m) | Mean $\Delta v$ (m/s) | P95 $\Delta v$ (m/s) | Fuel Left (%) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Passive (No-Op)** | $0.00\%$ | $66.67\%$ | $1,397.2$ | $0.000$ | $0.000$ | $100.00\%$ | $12.5$ |
| **Optimal B-Plane** | $0.00\%$ | $92.67\%$ | $1,520.2$ | **$0.839$** | **$2.034$** | **$99.81\%$** | **$8.8$** |
| **Threshold-$P_c$** | $0.00\%$ | $91.33\%$ | $1,525.2$ | **$0.770$** | **$2.045$** | **$99.82\%$** | **$6.7$** |
| **CW-MPC (Heuristic)** | $0.00\%$ | $66.67\%$ | $1,398.7$ | $0.974$ | $4.068$ | $99.77\%$ | $9.7$ |
| **PPO (Full Cov)** | $0.00\%$ | **$100.0\%$** | $6,833.4$ | $40.235$ | $66.714$ | $90.77\%$ | $11.8$ |
| **SAC (Off-Policy)** | $0.00\%$ | **$100.0\%$** | $19,774.3$ | $156.106$ | $223.570$ | **$65.20\%$** | $12.5$ |
| **PPO (No Cov)** | $0.00\%$ | **$100.0\%$** | $5,531.7$ | $29.269$ | $62.173$ | $93.28\%$ | $10.4$ |
| **PPO (Discrete)** | $0.00\%$ | $98.67\%$ | $20,460.9$ | $161.471$ | $227.280$ | **$64.05\%$** | $10.7$ |

---

### 5.2 The "Propellant Over-Burning" Pathology

```
                         DELTA-V CONSUMPTION BENCHMARK (m/s)
Threshold-Pc     [|] 0.77 m/s  (Optimal, >99.8% fuel preserved)
Optimal B-Plane  [|] 0.84 m/s  (Optimal, >99.8% fuel preserved)
CW-MPC           [|] 0.97 m/s
PPO (Continuous) [===============================>] 40.24 m/s (52x excess fuel)
SAC              [================================================================================>] 156.11 m/s (203x excess fuel)
PPO (Discrete)   [==================================================================================>] 161.47 m/s (210x excess fuel)
```

#### Root Cause Analysis:
1. **Miscalibrated Fuel Penalty:**
   In `envs/rewards.py`, fuel expenditure is penalized as:
   $$R_{\text{fuel}} = -w_{\text{fuel}} \frac{\|\Delta \mathbf{v}\|}{\Delta v_{\max}} = -2.0 \cdot \frac{\|\Delta \mathbf{v}\|}{5.0}$$
   Maximum continuous thrusting for an entire 60-step episode incurs a total penalty of only $-120.0$.
2. **Dominant Terminal Bonus & Shaping:**
   Achieving $d > 50\text{ m}$ awards $+200.0$, and the potential shaping term $\Phi(s)$ rewards expanding miss distance. SAC discovered that expending $156\text{ m/s}$ to blow miss distance out to $19.8\text{ km}$ nets a massive net positive return despite losing $35\%$ of the satellite's mass.
3. **Flight Operations Impact:**
   An operational satellite in LEO typically possesses a total lifetime $\Delta v$ budget of $150\text{ to }250\text{ m/s}$ for station-keeping and de-orbiting. Expending $40\text{ to }156\text{ m/s}$ on a single collision avoidance encounter would severely shorten or terminate the satellite mission.

---

### 5.3 Scientific Ablation Analysis
1. **Value of Covariance in Observation:**
   The ablation in Section 3.1 of Phase 4 provides genuine scientific value:
   - In short warning encounters ($t_{\text{warn}} < 300\text{ s}$), full covariance observation reduces collision risk by **$2.64\times$** ($P_c = 2.49 \times 10^{-6}$ vs $6.57 \times 10^{-6}$).
   - Knowing the ellipse orientation $[\sin\psi_B, \cos\psi_B]$ prevents the agent from thrusting parallel to the semi-major axis (the direction of maximum uncertainty).
2. **Continuous vs Discrete Action Spaces:**
   - Discrete PPO suffered severe limit-cycle chattering and consumed $161.47\text{ m/s}$ $\Delta v$, demonstrating that discrete impulsive thrusters require hysteresis or minimum-impulse-bit gating to prevent excessive fuel consumption.

---

## 6. Interactive 3D Visualization & Telemetry Engine Audit (Phase 5)

The visualization system (`viz/server.py`, `viz/telemetry_logger.py`, `viz/static/app.js`) provides an interactive Three.js 3D viewport, 2D B-plane encounter canvas, and telemetry HUD.

```mermaid
flowchart LR
    subgraph Backend [FastAPI / Uvicorn Server (Port 8080)]
        Sim["Headless Env Propagation"]
        Log["TelemetryLogger\n(Frame Buffering)"]
        API["REST API & Replay Stream\n(/api/telemetry, /api/step)"]
        Sim --> Log --> API
    end

    subgraph Frontend [Browser Client (Three.js WebGL)]
        Scene3D["3D Scene\n(Earth, Orbit, Asteroid, Sat)"]
        Cov3D["3-Sigma EKF Covariance Ellipsoid\n(Eigenvector Rotation)"]
        BPlane2D["2D B-Plane Inset Canvas\n(RA Disk, Miss b, Error Ellipse)"]
        HUD["Telemetry Overlay\n(Fuel, Delta-V, Event Log)"]
        API --> Scene3D
        API --> Cov3D
        API --> BPlane2D
        API --> HUD
    end
```

### 6.1 Architectural Assessment
- **Decoupled Architecture:** Physics integration and RL inference run completely headless in Python. Telemetry frames are serialized via dataclasses and served to the browser via REST/WebSockets.
- **Covariance Ellipsoid Rendering:** The $3\times 3$ position covariance $\mathbf{P}_{rr}$ from the EKF is correctly diagonalized via eigenvalue decomposition $\mathbf{P}_{rr} \mathbf{v}_i = \lambda_i \mathbf{v}_i$. The semi-axes $a_i = 3\sqrt{\lambda_i}$ and eigenvector basis dynamically orient the Three.js 3D ellipsoid.
- **2D B-Plane Canvas:** Renders the combined hard-body collision disk $R_A$, the projected 3-sigma error ellipse rotated by $\psi_B = \frac{1}{2}\text{atan2}(2\sigma_{\xi\zeta}, \sigma_\xi^2 - \sigma_\zeta^2)$, the miss vector $\mathbf{b}$, and live $P_c$ readouts.
- **Thruster Plume:** Actuates an animated directional particle exhaust cone whenever $\Delta v > 10^{-4}\text{ m/s}$.

### 6.2 Visualization Performance Limitations
- **Streaming Loop Desync:** `viz/server.py` relies on `await asyncio.sleep(dt / speed)`. Under variable integration latency, the simulation clock drifts from real time.
- **Replay Memory Footprint:** Telemetry frames store full state vectors and covariances at each step. Episodes exceeding 1,000 steps generate large JSON payloads that should be buffered or downsampled.

---

## 7. Consolidated Defect & Risk Register

| ID | Module / File | Severity | Issue Description | Impact |
| :---: | :--- | :---: | :--- | :--- |
| **DEF-01** | `envs/asteroid_dodger_env.py` | **CRITICAL** | **Collision Tunneling:** Discrete step checking ($v_{\text{rel}}\Delta t \gg R_A$) misses $>99.7\%$ of collisions. | Invalids all benchmark statistics; reported $0.00\%$ collision rate is false. |
| **DEF-02** | `envs/rewards.py` | **CRITICAL** | **Reward Inversion:** Collision penalty is bypassed on tunneling; $+200$ safe bonus is awarded to direct impact. | RL agents are positively rewarded for colliding with the target. |
| **DEF-03** | `agents/baselines.py` | **HIGH** | **CW-MPC Misrepresentation:** Advertised as receding-horizon QP; implemented as a 1-step proportional heuristic. | Baseline comparison in Phase 3/4 is scientifically invalid. |
| **DEF-04** | `envs/rewards.py` | **HIGH** | **Fuel Reward Underweighting:** $w_{\text{fuel}} = 2.0$ allows PPO/SAC to burn $40\text{--}156\text{ m/s}$ $\Delta v$ (50x–200x baseline). | RL agents learn unviable drag-racing behavior, depleting up to $35\%$ spacecraft fuel. |
| **DEF-05** | `sensing/sensors.py` | **MEDIUM** | **Unrealistic Radar Physics:** Constant $\sigma_r = 10\text{ m}$ noise provided at $1,000\text{ km}$ with no SNR or $R^4$ cutoff. | Agent receives unphysically accurate tracking at extreme distances. |
| **DEF-06** | `envs/asteroid_dodger_env.py` | **MEDIUM** | **Keplerian Covariance Drift:** CW STM used for covariance propagation over strategic horizons ($>1,800\text{ s}$). | $J_2$ secular drift causes covariance prediction errors $>15\%$ at TCA. |
| **DEF-07** | `viz/server.py` | **LOW** | **Telemetry Desynchronization:** Fixed `asyncio.sleep` drifts under variable CPU integration load. | Telemetry playback jitter during complex orbital burns. |

---

## 8. Actionable Remediation Roadmap

To achieve scientific validity, the following technical fixes must be implemented:

### 8.1 Continuous-Time Collision Detection (Resolving DEF-01 & DEF-02)
Replace discrete endpoint checking in `envs/asteroid_dodger_env.py` with continuous-time closest-approach calculation over each step interval $[t_k, t_{k+1}]$:

Let $\Delta \mathbf{r}_0 = \mathbf{r}_{\text{ast}}(t_k) - \mathbf{r}_{\text{sat}}(t_k)$ and $\Delta \mathbf{v}_0 = \mathbf{v}_{\text{ast}}(t_k) - \mathbf{v}_{\text{sat}}(t_k)$. Assuming uniform relative velocity over $\Delta t_{\text{step}}$, the time of closest approach within the step $\tau^* \in [0, \Delta t_{\text{step}}]$ is:

$$\tau^* = \text{clip}\left( -\frac{\Delta \mathbf{r}_0 \cdot \Delta \mathbf{v}_0}{\|\Delta \mathbf{v}_0\|^2}, \; 0, \; \Delta t_{\text{step}} \right)$$

The continuous minimum distance over the step is:

$$d_{\text{min,step}} = \|\Delta \mathbf{r}_0 + \tau^* \Delta \mathbf{v}_0\|$$

$$\text{is\_collision} = d_{\text{min,step}} \le (R_{\text{sat}} + R_{\text{ast}})$$

*(Alternatively, evaluate the dense polynomial interpolant `sol.sol(t)` from Scipy's DOP853 integrator).*

### 8.2 Reward Calibration for Fuel-Optimal Orbital Guidance (Resolving DEF-04)
1. Increase fuel penalty weight $w_{\text{fuel}}$ from $2.0$ to $50.0\text{--}100.0$.
2. Cap potential shaping bonuses once miss distance exceeds safe threshold:
   $$\Phi(s) = w_b \cdot \min\left( \frac{b}{R_{\text{safe}}}, \; 1.5 \right) - w_{pc} \log_{10}(P_c + 10^{-8})$$
   This eliminates the incentive to over-maneuver to tens of kilometers.

### 8.3 Implementation of True CW-MPC Baseline (Resolving DEF-03)
Formulate the true receding-horizon QP over horizon $N=10$ using OSQP or CVXPY:
$$\min_{\Delta \mathbf{v}_{0:N-1}} \sum_{k=0}^{N-1} \|\Delta \mathbf{v}_k\|^2 + \lambda \|\mathbf{x}_N - \mathbf{x}_{\text{ref}}\|^2$$
$$\text{subject to } \quad \mathbf{n}_B^T \mathbf{b}_k \ge R_{\text{safe}}, \quad \|\Delta \mathbf{v}_k\| \le \Delta v_{\max}$$

---

## Conclusion & Next Steps

The autonomous satellite collision avoidance software represents a highly sophisticated engineering initiative with excellent modularity, robust numerical propagation, and production-grade 3D visualization. However, the evaluation conclusions from Phases 3 and 4 cannot be accepted as scientifically valid until continuous-time collision detection is implemented and the 1,000/1,200-episode Monte Carlo benchmark suite is re-run. Remediating collision tunneling and rebalancing the fuel reward will enable the reinforcement learning agents to learn true impulsive orbital mechanics that match or exceed classical astrodynamic baselines.
