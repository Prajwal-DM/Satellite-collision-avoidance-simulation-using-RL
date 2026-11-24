"""
Extended Kalman Filter (EKF) for Relative Orbital State Estimation.

Estimates 6-element relative state in satellite LVLH frame:
    x = [r_x, r_y, r_z, v_x, v_y, v_z]^T  [m, m/s]
from noisy radar/lidar or optical observations.

Features:
- State propagation via Clohessy-Wiltshire state transition matrix Phi_CW
- Continuous-to-discrete process noise Q(dt) driven by acceleration spectral density
- Numerically stable Joseph form covariance update
- Robust angle wrapping on azimuth residuals
- Normalized Innovation Squared (NIS) and Normalized Estimation Error Squared (NEES) consistency tracking.
"""

from typing import Optional, Tuple
import numpy as np

from physics.relative_motion import cw_state_transition_matrix
from sensing.sensors import SpacecraftSensor, SensorMeasurement


class RelativeStateEKF:
    """Extended Kalman Filter for 6-DOF relative state and covariance estimation."""

    def __init__(
        self,
        mean_motion_rad_s: float,
        initial_state: np.ndarray,
        initial_covariance: np.ndarray,
        sensor: SpacecraftSensor,
        process_noise_acc_spectral_density: float = 1e-6,  # [m^2 / s^3]
    ):
        """
        Args:
            mean_motion_rad_s: Chief orbital mean motion n [rad/s]
            initial_state: Initial state estimate x_0 [m, m/s], shape (6,)
            initial_covariance: Initial 6x6 covariance matrix P_0 [(m, m/s)^2]
            sensor: SpacecraftSensor instance defining observation model h(x) and R
            process_noise_acc_spectral_density: Continuous acceleration noise density q_acc
        """
        self.n = float(mean_motion_rad_s)
        self.x = np.asarray(initial_state, dtype=float).copy()
        self.P = np.asarray(initial_covariance, dtype=float).copy()
        self.sensor = sensor
        self.q_acc = float(process_noise_acc_spectral_density)

        # Consistency metric histories
        self.nis_history = []
        self.nees_history = []

    def compute_process_noise(self, dt: float) -> np.ndarray:
        """
        Computes discrete process noise covariance matrix Q_k from continuous white noise
        acceleration with spectral density q_acc:
            Q_pos_pos = (dt^3 / 3) * q_acc * I_3
            Q_pos_vel = (dt^2 / 2) * q_acc * I_3
            Q_vel_vel = dt * q_acc * I_3
        """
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

    def predict(
        self,
        dt: float,
        control_thrust_lvlh: Optional[np.ndarray] = None,
        satellite_mass_kg: float = 500.0,
        delta_v_lvlh: Optional[np.ndarray] = None,
        actuator_noise_cov_3x3: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Time Update: Propagates state estimate and covariance forward by dt using CW dynamics,
        incorporating spacecraft maneuver control feedforward.

        x_{k|k-1} = Phi(dt) @ x_{k-1|k-1} + B_d @ u
        P_{k|k-1} = Phi(dt) @ P_{k-1|k-1} @ Phi(dt)^T + Q(dt) + Q_control

        Args:
            dt: Time step [s]
            control_thrust_lvlh: Commanded satellite thrust vector in LVLH [N]
            satellite_mass_kg: Current spacecraft mass [kg]
            delta_v_lvlh: Impulsive satellite velocity change in LVLH [m/s]
            actuator_noise_cov_3x3: Actuator execution uncertainty covariance [m^2 / s^2]

        Returns:
            x_pred, P_pred
        """
        if dt <= 0.0:
            return self.x.copy(), self.P.copy()

        Phi = cw_state_transition_matrix(dt, self.n)
        Q = self.compute_process_noise(dt)

        self.x = Phi @ self.x

        # Control feedforward: satellite maneuvers change relative state in the opposite direction
        # Continuous burn
        if control_thrust_lvlh is not None and np.any(control_thrust_lvlh != 0.0) and satellite_mass_kg > 0:
            a_thrust = np.asarray(control_thrust_lvlh, dtype=float) / satellite_mass_kg
            # Discrete control input B_d @ u
            self.x[0:3] -= 0.5 * a_thrust * (dt**2)
            self.x[3:6] -= a_thrust * dt

        # Impulsive burn
        if delta_v_lvlh is not None and np.any(delta_v_lvlh != 0.0):
            dv = np.asarray(delta_v_lvlh, dtype=float)
            self.x[3:6] -= dv

        # Add actuator execution noise to covariance if provided
        if actuator_noise_cov_3x3 is not None:
            Q_act = np.zeros((6, 6))
            Q_act[3:6, 3:6] = actuator_noise_cov_3x3
            Q = Q + Q_act

        self.P = Phi @ self.P @ Phi.T + Q
        # Enforce exact symmetry
        self.P = 0.5 * (self.P + self.P.T)

        return self.x.copy(), self.P.copy()

    def update(
        self,
        measurement: SensorMeasurement,
        truth_state: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Measurement Update: Incorporates new sensor observation via Joseph form.

        Args:
            measurement: Valid SensorMeasurement packet
            truth_state: Optional ground truth state [m, m/s] for NEES calculation

        Returns:
            (x_updated, P_updated, nis_value)
        """
        if not measurement.is_valid or len(measurement.data) == 0:
            return self.x.copy(), self.P.copy(), 0.0

        z = measurement.data
        R = measurement.covariance

        # Predicted observation and Jacobian
        z_pred = self.sensor.observation_function(self.x)
        H = self.sensor.observation_jacobian(self.x)

        # Innovation residual nu = z - h(x)
        nu = z - z_pred

        # Angle wrapping for azimuth component
        az_idx = 2 if self.sensor.sensor_type == "radar" else 0
        nu[az_idx] = (nu[az_idx] + np.pi) % (2.0 * np.pi) - np.pi

        # Innovation covariance S = H @ P @ H^T + R
        S = H @ self.P @ H.T + R
        S = 0.5 * (S + S.T)

        # Kalman Gain K = P @ H^T @ inv(S)
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            S_inv = np.linalg.pinv(S)

        K = self.P @ H.T @ S_inv

        # State update
        self.x = self.x + K @ nu

        # Joseph Form Covariance Update:
        # P = (I - K @ H) @ P @ (I - K @ H)^T + K @ R @ K^T
        # Guarantees positive semi-definiteness even with roundoff errors
        I6 = np.eye(6)
        IKH = I6 - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

        # Calculate Normalized Innovation Squared (NIS): nu^T @ inv(S) @ nu ~ chi^2(dim_z)
        nis = float(nu.T @ S_inv @ nu)
        self.nis_history.append(nis)

        # Calculate Normalized Estimation Error Squared (NEES) if ground truth is supplied:
        # e_x^T @ inv(P) @ e_x ~ chi^2(6)
        if truth_state is not None:
            err = truth_state - self.x
            try:
                P_inv = np.linalg.inv(self.P)
            except np.linalg.LinAlgError:
                P_inv = np.linalg.pinv(self.P)
            nees = float(err.T @ P_inv @ err)
            self.nees_history.append(nees)

        return self.x.copy(), self.P.copy(), nis
