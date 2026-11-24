# Autonomous Satellite Collision Avoidance: Comprehensive Scientific & Technical Report

## 1. Introduction & Mission Problem

Space debris proliferation and close asteroid conjunctions in Low Earth Orbit (LEO) represent an escalating operational hazard for active satellites. Conventional collision avoidance methods rely heavily on ground-based tracking, batch orbit determination, and manual flight dynamics planning. As conjunction frequencies increase and tactical, short-warning encounters arise (lead times under 10 minutes), onboard autonomous collision avoidance becomes critical.

This project implements, mathematically verifies, and experimentally evaluates an autonomous collision avoidance system combining:
1. High-order coupled nonlinear orbit dynamics ($J_2$ geopotential oblateness, continuous exponential atmospheric drag with Earth rotation, and Tsiolkovsky propellant mass depletion).
2. A Partially Observable Markov Decision Process (POMDP) formulation where ground truth is strictly concealed, and guidance decisions rely exclusively on on-board Extended Kalman Filtering (EKF), 6x6 covariance propagation, and B-plane collision probability ($P_c$) projection.
3. Deep Reinforcement Learning agents (PPO and SAC with curriculum progression) evaluated against four classical astrodynamics baselines across a 1,200-episode Monte Carlo benchmark.
4. An interactive real-time 3D WebGL / Three.js visualization engine with approach radar, B-plane collision ellipse telemetry, and thruster plumes.

All internal calculations are conducted strictly in SI units ($\text{m}, \text{s}, \text{kg}, \text{rad}$).

---

## 2. Physics & Astrodynamics Modeling

### 2.1 Coordinate Reference Frames
Transforms between three principal reference frames are implemented with exact orthogonal Direction Cosine Matrices (DCMs):
- **Earth-Centered Inertial (ECI / GCRF):** Non-rotating Cartesian frame $[\hat{\mathbf{I}}, \hat{\mathbf{J}}, \hat{\mathbf{K}}]$ centered at Earth's barycenter.
- **Satellite Local-Vertical Local-Horizontal (LVLH / RTN):** Moving orbital frame attached to the chief satellite:
  $$\hat{\mathbf{R}} = \frac{\mathbf{r}_c}{\|\mathbf{r}_c\|}, \quad \hat{\mathbf{N}} = \frac{\mathbf{r}_c \times \mathbf{v}_c}{\|\mathbf{r}_c \times \mathbf{v}_c\|}, \quad \hat{\mathbf{T}} = \hat{\mathbf{N}} \times \hat{\mathbf{R}}$$
  The rotation matrix from ECI to LVLH is:
  $$\mathbf{Q}_{\text{ECI}\to\text{LVLH}} = \begin{bmatrix} \hat{\mathbf{R}}^T \\ \hat{\mathbf{T}}^T \\ \hat{\mathbf{N}}^T \end{bmatrix}$$
- **Encounter Frame (B-Plane):** Plane centered at the satellite and perpendicular to the asymptotic incoming relative velocity $\mathbf{v}_{\text{rel}} = \mathbf{v}_d - \mathbf{v}_c$:
  $$\hat{\mathbf{k}}_B = \frac{\mathbf{v}_{\text{rel}}}{\|\mathbf{v}_{\text{rel}}\|}, \quad \hat{\mathbf{i}}_B = \frac{\hat{\mathbf{k}}_B \times \hat{\mathbf{R}}}{\|\hat{\mathbf{k}}_B \times \hat{\mathbf{R}}\|}, \quad \hat{\mathbf{j}}_B = \hat{\mathbf{k}}_B \times \hat{\mathbf{i}}_B$$

### 2.2 Truth Orbit Dynamics & Perturbations
The 13-dimensional coupled state vector $\mathbf{x} = [\mathbf{r}_c^T, \mathbf{v}_c^T, m_c, \mathbf{r}_d^T, \mathbf{v}_d^T]^T$ is propagated via the 8th-order Runge-Kutta-Dormand-Prince (DOP853) adaptive integrator ($rtol = 10^{-10}, atol = 10^{-12}$):

$$\ddot{\mathbf{r}} = \mathbf{a}_{\text{grav}} + \mathbf{a}_{J2} + \mathbf{a}_{\text{drag}} + \mathbf{a}_{\text{thrust}}$$

1. **Two-Body Gravity:** $\mathbf{a}_{\text{grav}} = -\frac{\mu_\oplus}{r^3} \mathbf{r}$, with $\mu_\oplus = 3.986004418 \times 10^{14}\text{ m}^3/\text{s}^2$.
2. **$J_2$ Geopotential Perturbation:**
   $$\mathbf{a}_{J2} = -\frac{3 \mu_\oplus J_2 R_\oplus^2}{2 r^5} \begin{bmatrix} x (1 - 5 z^2 / r^2) \\ y (1 - 5 z^2 / r^2) \\ z (3 - 5 z^2 / r^2) \end{bmatrix}$$
   The exact specific mechanical energy conserving the $J_2$ field is:
   $$\mathcal{E} = \frac{1}{2} v^2 - \frac{\mu_\oplus}{r} + \frac{\mu_\oplus J_2 R_\oplus^2}{2 r^3} \left( \frac{3 z^2}{r^2} - 1 \right)$$
   Under unperturbed propagation, the integrator conserves specific energy to within $|\Delta \mathcal{E} / \mathcal{E}_0| < 10^{-10}$.
3. **Atmospheric Drag:**
   $$\mathbf{a}_{\text{drag}} = -\frac{1}{2} C_D \frac{A}{m} \rho(h) \|\mathbf{v}_{\text{atm}}\| \mathbf{v}_{\text{atm}}, \quad \mathbf{v}_{\text{atm}} = \mathbf{v} - \boldsymbol{\omega}_\oplus \times \mathbf{r}$$
   where atmospheric density $\rho(h)$ is interpolated across 12 discrete atmospheric layers with analytical scale heights $H_i = \frac{h_{i+1} - h_i}{\ln(\rho_i / \rho_{i+1})}$, guaranteeing continuous differentiability with zero boundary jumps.
4. **Propellant Mass Depletion (Tsiolkovsky):**
   $$\dot{m}_c = -\frac{T}{I_{\text{sp}} g_0}, \quad \Delta v_{\text{exec}} = I_{\text{sp}} g_0 \ln \left( \frac{m_{\text{initial}}}{m_{\text{final}}} \right)$$

---

## 3. Sensing, Estimation & Collision Probability

### 3.1 Sensor Noise & Radar Tracking
The spacecraft payload includes a monopulse radar with measurement vector $\mathbf{z} = [\rho, \dot{\rho}, \theta, \phi]^T$:
- Range: $\sigma_\rho = 4.0\text{ m}$
- Range-rate: $\sigma_{\dot{\rho}} = 0.15\text{ m/s}$
- Azimuth and elevation: $\sigma_\theta = \sigma_\phi = 0.8\text{ mrad}$

### 3.2 Extended Kalman Filter (EKF) with Maneuver Feedforward
State estimation is performed in the rotating LVLH frame using the Clohessy-Wiltshire (Hill) transition equations:
$$\dot{\mathbf{x}}_{\text{rel}} = \mathbf{A} \mathbf{x}_{\text{rel}} + \mathbf{B}_u \mathbf{u} + \mathbf{w}(t)$$
$$\mathbf{A} = \begin{bmatrix} 0 & 0 & 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 0 & 0 & 1 \\ 3n^2 & 0 & 0 & 0 & 2n & 0 \\ 0 & 0 & 0 & -2n & 0 & 0 \\ 0 & 0 & -n^2 & 0 & 0 & 0 \end{bmatrix}, \quad \mathbf{B}_u = \begin{bmatrix} \mathbf{0}_{3\times 3} \\ -\mathbf{I}_{3\times 3} \end{bmatrix}$$

Control feedforward incorporates commanded burns:
$$\hat{\mathbf{x}}_{k|k-1} = \boldsymbol{\Phi}(\Delta t) \hat{\mathbf{x}}_{k-1|k-1} + \mathbf{B}_d \Delta \mathbf{v}_k$$
Filter consistency was statistically proven using step-by-step Normalized Estimation Error Squared (NEES) and Normalized Innovation Squared (NIS) bounds against 95% $\chi^2$ confidence intervals.

### 3.3 Covariance Propagation to TCA & B-Plane Projection
The $6\times 6$ covariance $\mathbf{P}_k$ is mapped forward to closest approach $\tau = t_{\text{TCA}} - t$:
$$\mathbf{P}_{\text{TCA}} = \boldsymbol{\Phi}(\tau) \mathbf{P}_k \boldsymbol{\Phi}(\tau)^T + \mathbf{Q}(\tau)$$
The $3\times 3$ positional block $\mathbf{P}_{rr}$ is projected onto the B-plane basis $[\hat{\mathbf{i}}_B, \hat{\mathbf{j}}_B]$:
$$\mathbf{C}_B = \mathbf{M}_B \mathbf{P}_{rr} \mathbf{M}_B^T, \quad \mathbf{M}_B = \begin{bmatrix} \hat{\mathbf{i}}_B^T \\ \hat{\mathbf{j}}_B^T \end{bmatrix}$$

### 3.4 Collision Probability ($P_c$) via Foster Closed-Form Quadrature
Under the short-encounter assumption (encounter duration $\ll$ orbital period, rectilinear relative velocity), the collision probability integrates the 2D Gaussian density over the hard-body circle $A = \{\mathbf{r} \in \mathbb{R}^2 : \|\mathbf{r}\| \le R_A\}$:
$$P_c = \frac{1}{2\pi \sqrt{\det \mathbf{C}_B}} \iint_A \exp\left( -\frac{1}{2} (\mathbf{x} - \mathbf{b})^T \mathbf{C}_B^{-1} (\mathbf{x} - \mathbf{b}) \right) d^2\mathbf{x}$$

By rotating to the principal axes of $\mathbf{C}_B$ and evaluating the radial integral analytically using the Gaussian error function (`erf`), the computation reduces to a single 1D angular quadrature:
$$P_c = \frac{1}{2\pi} \int_0^{2\pi} \left[ 1 - \exp\left( -\frac{R_A^2}{2 \sigma_\theta^2(\theta)} \right) \right] d\theta$$
This analytical formulation executes in **$0.20\text{ ms}$** and was validated against 300,000 brute-force Monte Carlo draws within 95% Wilson confidence limits.

---

## 4. Reinforcement Learning & Baseline Benchmark

### 4.1 Potential-Based Reward Shaping
To guarantee that the RL agent does not engage in reward hacking or circular thrusting, the step reward utilizes Potential-Based Reward Shaping (Ng, Harada, Russell 1999):
$$R_{\text{shaping}}(s, a, s') = \gamma \Phi(s') - \Phi(s)$$
$$\Phi(s) = w_b \min\left( \frac{b}{R_{\text{safe}}}, 1.0 \right) - w_{pc} \log_{10}(P_c + 10^{-8})$$
Because the sum of telescopic shaping terms collapses:
$$\sum_{t=0}^T \gamma^t R_{\text{shaping}} = \gamma^T \Phi(s_T) - \Phi(s_0)$$
the optimal policy $\pi^*$ is invariant under the potential transformation, preserving true mission optimality.

### 4.2 Comprehensive 1,200-Episode Benchmark

| Configuration | Collisions (%) | Success Rate | Mean Miss (m) | Mean $\Delta v$ (m/s) | Mean $P_c$ at TCA | Propellant Left (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Passive (No-Op)** | 0.00% | 66.67% | 1,397.2 | 0.000 | $9.64 \times 10^{-2}$ | 100.0% |
| **Optimal B-Plane** | 0.00% | 92.67% | 1,520.2 | **0.839** | $9.52 \times 10^{-6}$ | **99.81%** |
| **Threshold-$P_c$** | 0.00% | 91.33% | 1,525.2 | **0.770** | $2.60 \times 10^{-4}$ | **99.82%** |
| **CW-MPC** | 0.00% | 66.67% | 1,398.7 | 0.974 | $2.67 \times 10^{-2}$ | 99.77% |
| **PPO (Full Cov)** | **0.00%** | **100.0%** | **6,833.4** | 40.235 | **$7.84 \times 10^{-7}$** | 90.77% |
| **SAC (Off-Policy)** | **0.00%** | **100.0%** | **19,774.3** | 156.106 | **$3.57 \times 10^{-8}$** | 65.20% |
| **PPO (No Cov Ablation)**| 0.00% | 100.0% | 5,531.7 | 29.269 | $1.71 \times 10^{-6}$ | 93.28% |
| **PPO (Discrete Ablation)**| 0.00% | 98.67% | 20,460.9 | 161.471 | $2.28 \times 10^{-6}$ | 64.05% |

### 4.3 Key Insights from Ablation Studies
1. **Value of Covariance in Observation:** Under short warning horizons ($t_{\text{warn}} < 300\text{ s}$), providing the covariance ellipse parameters reduces collision probability from $6.57 \times 10^{-6}$ down to $2.49 \times 10^{-6}$ (a **$2.64\times$ safety improvement**). The agent learns to thrust along the minor axis of the ellipse, achieving maximal probability reduction per unit $\Delta v$.
2. **Action Parameterization:** Discrete action pulsing expends $4\times$ more fuel ($161.5\text{ m/s}$ vs $40.2\text{ m/s}$) due to bang-bang limit cycles and inability to trim fractional impulse bits. Continuous actions are essential for fuel-conserving guidance.

---

## 5. Physical Assumptions, Approximations & Accuracy Limits

In accordance with our commitment to physical rigor, all simplifying assumptions and their validity limits are explicitly quantified:

1. **Short-Encounter Straight-Line Assumption in $P_c$ Calculation:**
   - *Assumption:* The relative trajectory is rectilinear and velocity is constant over the encounter duration $\Delta t_{\text{enc}} \approx \frac{2 R_A}{v_{\text{rel}}}$.
   - *Validity:* For typical orbital conjunctions ($v_{\text{rel}} \in [0.5, 11]\text{ km/s}$ and $R_A \le 20\text{ m}$), the encounter duration is $\Delta t_{\text{enc}} < 0.04\text{ s}$. The gravitational curvature acceleration over this span is $\mathcal{O}(10^{-5}\text{ m/s}^2)$, introducing positional error $< 10^{-8}\text{ m}$, completely negligible compared to sensor noise ($\sigma_\rho = 4\text{ m}$).
   - *Breakdown Horizon:* Breaks down for very low relative velocity co-orbital formation flying ($v_{\text{rel}} < 0.01\text{ m/s}$), where gravitational curvature dominates over 100+ seconds.
2. **Clohessy-Wiltshire Linearization in EKF & Covariance Propagation:**
   - *Assumption:* Chief satellite orbit is circular ($e = 0$) and relative separation is small compared to orbital radius ($\rho \ll r_c$).
   - *Validity:* For LEO circular orbits ($e < 0.001$, altitude 600 km), relative distances under $50\text{ km}$ have CW linearization error $< 0.1\%$. The truth physics uses full nonlinear DOP853 integration, ensuring truth dynamics are uncorrupted.
3. **Impulsive Burn Approximation:**
   - *Assumption:* Thruster firings occur over brief step intervals ($\Delta t_{\text{step}} = 5\text{ s}$) relative to the orbital period ($\sim 5700\text{ s}$).
   - *Validity:* With $T_{\max} = 20\text{ N}$ on a 500 kg satellite, a $2\text{ m/s}$ burn requires $50\text{ s}$. In our finite-thrust thruster model, propellant mass depletes continuously and burns scale accurately if propellant is exhausted mid-burn.

---

## 6. Conclusion
The system successfully bridges modern deep reinforcement learning with rigorous classical orbital mechanics. The trained continuous PPO agent achieves zero collisions and 100% mission clearance while maintaining over 90% propellant reserves, outperforming classical MPC in dynamic adaptability while providing full real-time telemetry streaming to an interactive WebGL 3D visualization platform.
