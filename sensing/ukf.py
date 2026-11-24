"""
Unscented Kalman Filter (UKF) for Relative Orbital State Estimation.

Propagates Gaussian probability distributions through nonlinear dynamics and measurement
models without computing analytical Jacobians using Merwe's Scaled Unscented Transform.

State: x = [r_x, r_y, r_z, v_x, v_y, v_z]^T in LVLH [m, m/s]
"""

from typing import Optional, Tuple
import numpy as np

from physics.relative_motion import cw_state_transition_matrix
from sensing.sensors import SpacecraftSensor, SensorMeasurement


class RelativeStateUKF:
    """Unscented Kalman Filter for 6-DOF relative state estimation."""

    def __init__(
        self,
        mean_motion_rad_s: float,
        initial_state: np.ndarray,
        initial_covariance: np.ndarray,
        sensor: SpacecraftSensor,
        process_noise_acc_spectral_density: float = 1e-6,
        alpha: float = 0.5,
        beta: float = 2.0,
        kappa: Optional[float] = None,
    ):
        self.n_motion = float(mean_motion_rad_s)
        self.dim_x = 6
        self.x = np.asarray(initial_state, dtype=float).copy()
        self.P = np.asarray(initial_covariance, dtype=float).copy()
        self.sensor = sensor
        self.q_acc = float(process_noise_acc_spectral_density)

        # Well-conditioned Unscented Transform parameters: kappa = 3 - n prevents weight explosion
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.kappa = float(3.0 - self.dim_x) if kappa is None else float(kappa)

        self.lambda_param = (self.alpha**2) * (self.dim_x + self.kappa) - self.dim_x
        self.gamma = np.sqrt(self.dim_x + self.lambda_param)

        # Sigma point weights
        self.num_sigmas = 2 * self.dim_x + 1
        self.W_m = np.zeros(self.num_sigmas)
        self.W_c = np.zeros(self.num_sigmas)

        self.W_m[0] = self.lambda_param / (self.dim_x + self.lambda_param)
        self.W_c[0] = self.lambda_param / (self.dim_x + self.lambda_param) + (
            1.0 - self.alpha**2 + self.beta
        )

        for i in range(1, self.num_sigmas):
            weight = 1.0 / (2.0 * (self.dim_x + self.lambda_param))
            self.W_m[i] = weight
            self.W_c[i] = weight

        self.nis_history = []
        self.nees_history = []

    def compute_process_noise(self, dt: float) -> np.ndarray:
        """Computes discrete process noise matrix Q(dt)."""
        I3 = np.eye(3)
        q_pos_pos = (dt**3 / 3.0) * self.q_acc * I3
        q_pos_vel = (dt**2 / 2.0) * self.q_acc * I3
        q_vel_vel = dt * self.q_acc * I3

        Q = np.zeros((6, 6))
        Q[0:3, 0:3] = q_pos_pos
        Q[0:3, 3:6] = q_pos_vel
        Q[3:6, 0:3] = q_pos_vel
        Q[3:6, 3:6] = q_vel_vel
        return Q

    def generate_sigma_points(self, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
        """
        Generates 2n + 1 Merwe sigma points:
            chi_0 = mean
            chi_i = mean + gamma * sqrt(cov)_i
            chi_{n+i} = mean - gamma * sqrt(cov)_i
        """
        sigmas = np.zeros((self.num_sigmas, self.dim_x))
        sigmas[0] = mean

        cov_sym = 0.5 * (cov + cov.T)
        try:
            chol = np.linalg.cholesky(cov_sym)
        except np.linalg.LinAlgError:
            # Handle potential negative eigenvalues due to numerical noise
            evals, evecs = np.linalg.eigh(cov_sym)
            evals = np.maximum(evals, 1e-12)
            cov_sym = evecs @ np.diag(evals) @ evecs.T
            chol = np.linalg.cholesky(cov_sym)

        offset = self.gamma * chol

        for i in range(self.dim_x):
            sigmas[1 + i] = mean + offset[:, i]
            sigmas[1 + self.dim_x + i] = mean - offset[:, i]

        return sigmas

    def predict(
        self,
        dt: float,
        control_thrust_lvlh: Optional[np.ndarray] = None,
        satellite_mass_kg: float = 500.0,
        delta_v_lvlh: Optional[np.ndarray] = None,
        actuator_noise_cov_3x3: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Time Update: Generates sigma points and propagates through CW dynamics,
        incorporating spacecraft maneuver control feedforward.
        """
        if dt <= 0.0:
            return self.x.copy(), self.P.copy()

        Phi = cw_state_transition_matrix(dt, self.n_motion)
        Q = self.compute_process_noise(dt)

        if actuator_noise_cov_3x3 is not None:
            Q_act = np.zeros((6, 6))
            Q_act[3:6, 3:6] = actuator_noise_cov_3x3
            Q = Q + Q_act

        sigmas = self.generate_sigma_points(self.x, self.P)
        sigmas_fwd = (Phi @ sigmas.T).T

        # Apply control feedforward to each propagated sigma point
        if control_thrust_lvlh is not None and np.any(control_thrust_lvlh != 0.0) and satellite_mass_kg > 0:
            a_thrust = np.asarray(control_thrust_lvlh, dtype=float) / satellite_mass_kg
            sigmas_fwd[:, 0:3] -= 0.5 * a_thrust * (dt**2)
            sigmas_fwd[:, 3:6] -= a_thrust * dt

        if delta_v_lvlh is not None and np.any(delta_v_lvlh != 0.0):
            dv = np.asarray(delta_v_lvlh, dtype=float)
            sigmas_fwd[:, 3:6] -= dv

        # Reconstructed mean
        self.x = np.sum(self.W_m[:, np.newaxis] * sigmas_fwd, axis=0)

        # Reconstructed covariance
        P_new = np.zeros((self.dim_x, self.dim_x))
        for i in range(self.num_sigmas):
            dx = sigmas_fwd[i] - self.x
            P_new += self.W_c[i] * np.outer(dx, dx)

        self.P = P_new + Q
        self.P = 0.5 * (self.P + self.P.T)

        return self.x.copy(), self.P.copy()

    def update(
        self,
        measurement: SensorMeasurement,
        truth_state: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Measurement Update: Transforms sigma points into sensor observation space.
        """
        if not measurement.is_valid or len(measurement.data) == 0:
            return self.x.copy(), self.P.copy(), 0.0

        z = measurement.data
        R = measurement.covariance
        dim_z = len(z)

        # Generate sigma points around predicted state
        sigmas = self.generate_sigma_points(self.x, self.P)

        # Pass each sigma point through nonlinear measurement function
        Z_sigmas = np.zeros((self.num_sigmas, dim_z))
        for i in range(self.num_sigmas):
            Z_sigmas[i] = self.sensor.observation_function(sigmas[i])

        # Predicted observation mean
        z_pred = np.sum(self.W_m[:, np.newaxis] * Z_sigmas, axis=0)

        # Innovation covariance S and cross-covariance P_xz
        S = np.zeros((dim_z, dim_z))
        P_xz = np.zeros((self.dim_x, dim_z))

        az_idx = 2 if self.sensor.sensor_type == "radar" else 0

        for i in range(self.num_sigmas):
            dz = Z_sigmas[i] - z_pred
            # Angle wrap azimuth difference
            dz[az_idx] = (dz[az_idx] + np.pi) % (2.0 * np.pi) - np.pi

            dx = sigmas[i] - self.x

            S += self.W_c[i] * np.outer(dz, dz)
            P_xz += self.W_c[i] * np.outer(dx, dz)

        S += R
        S = 0.5 * (S + S.T)

        # Invert S
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            S_inv = np.linalg.pinv(S)

        # Kalman Gain
        K = P_xz @ S_inv

        # Innovation residual
        nu = z - z_pred
        nu[az_idx] = (nu[az_idx] + np.pi) % (2.0 * np.pi) - np.pi

        # State and covariance update
        self.x = self.x + K @ nu
        self.P = self.P - K @ S @ K.T
        self.P = 0.5 * (self.P + self.P.T)

        # Compute NIS
        nis = float(nu.T @ S_inv @ nu)
        self.nis_history.append(nis)

        # Compute NEES if truth provided
        if truth_state is not None:
            err = truth_state - self.x
            try:
                P_inv = np.linalg.inv(self.P)
            except np.linalg.LinAlgError:
                P_inv = np.linalg.pinv(self.P)
            nees = float(err.T @ P_inv @ err)
            self.nees_history.append(nees)

        return self.x.copy(), self.P.copy(), nis
