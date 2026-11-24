"""
Sensor Models: Radar/Lidar and Optical (Angles-Only) with Noise, Dropout, Latency, and Field of View.

Sensor observations are expressed in the satellite-centered sensor coordinate frame:
- Radar / Lidar: z = [r, r_dot, azimuth, elevation]^T
- Optical: z = [azimuth, elevation]^T
with additive Gaussian noise: w ~ N(0, R).

All units SI:
- Distance / Range: m
- Range-rate: m/s
- Angles: radians (rad)
- Time / Latency: seconds (s)
"""

from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple, Union
import numpy as np

from physics.frames import cartesian_to_spherical


@dataclass
class SensorMeasurement:
    """Container for sensor measurement packet."""
    timestamp: float
    data: np.ndarray  # [r, r_dot, az, el] or [az, el]
    is_valid: bool
    sensor_type: str  # 'radar' or 'optical'
    covariance: np.ndarray  # Measurement noise covariance matrix R


class SpacecraftSensor:
    """
    Simulates onboard sensor suite tracking relative position and velocity of approaching object.
    """

    def __init__(
        self,
        sensor_type: str = "radar",  # 'radar' or 'optical'
        range_noise_std_m: float = 5.0,  # Range noise 1-sigma [m]
        range_rate_noise_std_mps: float = 0.1,  # Range-rate noise 1-sigma [m/s]
        angle_noise_std_rad: float = 0.0005,  # Angular noise 1-sigma [rad] (~1.7 arcmin)
        max_range_m: float = 200000.0,  # Maximum acquisition range (200 km)
        min_range_m: float = 5.0,  # Minimum sensor blind zone
        fov_azimuth_rad: float = np.radians(120.0),  # +/- 60 deg azimuth FOV
        fov_elevation_rad: float = np.radians(120.0),  # +/- 60 deg elevation FOV
        dropout_probability: float = 0.02,  # 2% random measurement loss
        latency_s: float = 0.1,  # 100 ms processing/telemetry delay
        range_least_count_m: Optional[float] = None,  # Digital ADC least-count / resolution [m]
        range_rate_least_count_mps: Optional[float] = None,  # Doppler least-count [m/s]
        angle_least_count_rad: Optional[float] = None,  # Encoder / IFOV least-count [rad]
        ref_range_m: Optional[float] = None,  # Reference range R0 for radar equation SNR scaling [m]
        sensor_model_name: str = "Generic Sensor",
    ):
        if sensor_type not in ("radar", "optical"):
            raise ValueError(f"Unknown sensor type: {sensor_type}. Must be 'radar' or 'optical'.")

        self.sensor_type = sensor_type
        self.range_noise_std_m = float(range_noise_std_m)
        self.range_rate_noise_std_mps = float(range_rate_noise_std_mps)
        self.angle_noise_std_rad = float(angle_noise_std_rad)
        self.max_range_m = float(max_range_m)
        self.min_range_m = float(min_range_m)
        self.fov_azimuth_rad = float(fov_azimuth_rad)
        self.fov_elevation_rad = float(fov_elevation_rad)
        self.dropout_probability = float(dropout_probability)
        self.latency_s = float(latency_s)
        self.range_least_count_m = float(range_least_count_m) if range_least_count_m is not None else None
        self.range_rate_least_count_mps = float(range_rate_least_count_mps) if range_rate_least_count_mps is not None else None
        self.angle_least_count_rad = float(angle_least_count_rad) if angle_least_count_rad is not None else None
        self.ref_range_m = float(ref_range_m) if ref_range_m is not None else None
        self.sensor_model_name = sensor_model_name

        # Build measurement noise covariance matrix R incorporating Sheppard's quantization correction:
        # sigma_total^2 = sigma_analog^2 + Delta^2 / 12
        var_r = self.range_noise_std_m**2 + ((self.range_least_count_m**2 / 12.0) if self.range_least_count_m else 0.0)
        var_rdot = self.range_rate_noise_std_mps**2 + ((self.range_rate_least_count_mps**2 / 12.0) if self.range_rate_least_count_mps else 0.0)
        var_ang = self.angle_noise_std_rad**2 + ((self.angle_least_count_rad**2 / 12.0) if self.angle_least_count_rad else 0.0)

        if self.sensor_type == "radar":
            self.R = np.diag([
                var_r,
                var_rdot,
                var_ang,
                var_ang,
            ])
        else:  # optical
            self.R = np.diag([
                var_ang,
                var_ang,
            ])

        # Buffer to simulate measurement latency: stores (time_ready, measurement)
        self._delay_queue: deque = deque()

    @classmethod
    def create_spaceborne_surveillance_radar(cls) -> "SpacecraftSensor":
        """
        Factory creating authentic spaceborne collision-avoidance surveillance radar.
        Modeled after multi-panel AESA debris tracking radar suites (e.g. USAF SBSS / ESA SSA):
        - Operating Range: up to 500 km (500,000 m)
        - Full spherical / multi-panel coverage: 360 deg azimuth, 180 deg elevation
        - Range noise 1-sigma: 0.5 m
        - Range digital least-count (LSB): 0.1 m
        - Range-rate noise 1-sigma: 0.02 m/s
        - Range-rate Doppler least-count: 0.005 m/s
        - Angular noise 1-sigma: 50 microrad (10.3 arcsec)
        - Angular encoder least-count: 10 microrad (2.06 arcsec)
        - Processing Latency: 50 ms
        - Dropout probability: 0.5% (0.005)
        - Sensor Model: Spaceborne Ka-Band Multi-Panel AESA Radar
        """
        return cls(
            sensor_type="radar",
            range_noise_std_m=0.5,
            range_rate_noise_std_mps=0.02,
            angle_noise_std_rad=50e-6,
            range_least_count_m=0.1,
            range_rate_least_count_mps=0.005,
            angle_least_count_rad=10e-6,
            max_range_m=500000.0,
            min_range_m=1.0,
            fov_azimuth_rad=2.0 * np.pi,
            fov_elevation_rad=np.pi,
            dropout_probability=0.005,
            latency_s=0.05,
            ref_range_m=50000.0,
            sensor_model_name="Spaceborne Ka-Band Multi-Panel AESA Radar",
        )

    @classmethod
    def create_rvs3000_lidar(cls) -> "SpacecraftSensor":
        """
        Factory creating authentic Jena-Optronik RVS3000-3D / RVS-X spaceflight flash LiDAR.
        Flown on ESA ATV, Cygnus, and active debris removal missions.
        - Range noise 1-sigma: 5 cm (0.05 m)
        - Range least-count (LSB): 1 cm (0.01 m)
        - Range-rate noise 1-sigma: 1 cm/s (0.01 m/s)
        - Range-rate least-count (LSB): 2 mm/s (0.002 m/s)
        - Angular noise 1-sigma: 50 microrad (10.3 arcsec)
        - Angular least-count (LSB): 10 microrad (2.06 arcsec)
        - Operational acquisition range: 50 km
        - Processing Latency: 50 ms
        """
        return cls(
            sensor_type="radar",
            range_noise_std_m=0.05,
            range_rate_noise_std_mps=0.01,
            angle_noise_std_rad=50e-6,
            range_least_count_m=0.01,
            range_rate_least_count_mps=0.002,
            angle_least_count_rad=10e-6,
            max_range_m=50000.0,
            min_range_m=1.0,
            fov_azimuth_rad=np.radians(80.0),
            fov_elevation_rad=np.radians(80.0),
            dropout_probability=0.005,
            latency_s=0.05,
            sensor_model_name="Jena-Optronik RVS3000-3D LiDAR",
        )

    def reset(self) -> None:
        """Clears latency buffer."""
        self._delay_queue.clear()

    def observation_function(self, x_rel: np.ndarray) -> np.ndarray:
        """
        Nonlinear measurement model h(x) evaluating ideal noiseless sensor observation
        from 6-element relative state x_rel = [x, y, z, vx, vy, vz]^T in LVLH.

        Returns:
            z_ideal: [r, r_dot, az, el] for radar, or [az, el] for optical.
        """
        r_vec = x_rel[0:3]
        v_vec = x_rel[3:6]
        r, az, el, r_dot, _, _ = cartesian_to_spherical(r_vec, v_vec)

        if self.sensor_type == "radar":
            return np.array([r, r_dot, az, el])
        else:
            return np.array([az, el])

    def observation_jacobian(self, x_rel: np.ndarray) -> np.ndarray:
        """
        Computes analytical observation Jacobian H = dh/dx (dim_z x 6).

        State: x = [x, y, z, vx, vy, vz]^T
        """
        x, y, z = x_rel[0:3]
        vx, vy, vz = x_rel[3:6]

        rho_sq = x**2 + y**2
        r_sq = rho_sq + z**2
        r = np.sqrt(r_sq)
        rho = np.sqrt(rho_sq)

        if r < 1e-6 or rho < 1e-6:
            # Singularity handling near origin / pole
            dim_z = 4 if self.sensor_type == "radar" else 2
            return np.zeros((dim_z, 6))

        # dr/dx
        dr_dx = np.array([x / r, y / r, z / r, 0.0, 0.0, 0.0])

        # daz/dx: az = atan2(y, x) -> daz/dx = -y/rho^2, daz/dy = x/rho^2
        daz_dx = np.array([-y / rho_sq, x / rho_sq, 0.0, 0.0, 0.0, 0.0])

        # del/dx: el = asin(z / r)
        # del/dz = (1/r - z^2/r^3) / sqrt(1 - z^2/r^2) = rho / r^2
        # del/dx = - x*z / (r^2 * rho), del/dy = - y*z / (r^2 * rho)
        del_dx = np.array([
            -x * z / (r_sq * rho),
            -y * z / (r_sq * rho),
            rho / r_sq,
            0.0,
            0.0,
            0.0,
        ])

        if self.sensor_type == "radar":
            # dr_dot/dx
            # r_dot = (x*vx + y*vy + z*vz) / r
            # d(r_dot)/dx_i = v_i / r - x_i * r_dot / r^2
            r_dot = (x * vx + y * vy + z * vz) / r
            drdot_dx = np.array([
                vx / r - x * r_dot / r_sq,
                vy / r - y * r_dot / r_sq,
                vz / r - z * r_dot / r_sq,
                x / r,
                y / r,
                z / r,
            ])
            H = np.vstack([dr_dx, drdot_dx, daz_dx, del_dx])
        else:
            H = np.vstack([daz_dx, del_dx])

        return H

    def measure(
        self,
        t_sim: float,
        x_rel: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        apply_noise: bool = True,
    ) -> Optional[SensorMeasurement]:
        """
        Generates noisy measurement from relative state x_rel with latency queue.

        Args:
            t_sim: Current simulation time [s]
            x_rel: Truth relative state [x, y, z, vx, vy, vz]^T in LVLH [m, m/s]
            rng: NumPy random generator
            apply_noise: Whether to add measurement noise and dropouts

        Returns:
            SensorMeasurement ready at time t_sim (after latency), or None if unavailable.
        """
        if rng is None:
            rng = np.random.default_rng()

        r_vec = x_rel[0:3]
        v_vec = x_rel[3:6]
        r, az, el, r_dot, _, _ = cartesian_to_spherical(r_vec, v_vec)

        # Check field of view and range gates
        in_range = self.min_range_m <= r <= self.max_range_m
        in_fov = (abs(az) <= self.fov_azimuth_rad / 2.0) and (abs(el) <= self.fov_elevation_rad / 2.0)

        is_valid = in_range and in_fov

        # Check random dropout
        if apply_noise and is_valid:
            if rng.uniform(0.0, 1.0) < self.dropout_probability:
                is_valid = False

        if is_valid:
            z_ideal = self.observation_function(x_rel)
            if apply_noise:
                # Physical radar equation / SNR scaling with distance
                # SNR ~ (R_0 / R)^4 for radar, (R_0 / R)^2 for optical
                # Variance scales inversely with SNR
                R_meas = self.R.copy()
                if self.ref_range_m is not None and r > self.ref_range_m:
                    scale_factor = (r / self.ref_range_m) ** 2.0
                    R_meas = R_meas * scale_factor

                # Add zero-mean Gaussian noise w ~ N(0, R_meas)
                noise = rng.multivariate_normal(np.zeros(len(z_ideal)), R_meas)
                z_meas = z_ideal + noise
                # Normalize angles
                if self.sensor_type == "radar":
                    z_meas[2] = (z_meas[2] + np.pi) % (2.0 * np.pi) - np.pi
                    z_meas[3] = np.clip(z_meas[3], -np.pi / 2.0, np.pi / 2.0)
                else:
                    z_meas[0] = (z_meas[0] + np.pi) % (2.0 * np.pi) - np.pi
                    z_meas[1] = np.clip(z_meas[1], -np.pi / 2.0, np.pi / 2.0)

                # Quantization: discretize to sensor hardware least-count
                if self.range_least_count_m is not None and self.range_least_count_m > 0:
                    z_meas[0] = np.round(z_meas[0] / self.range_least_count_m) * self.range_least_count_m
                if self.range_rate_least_count_mps is not None and self.range_rate_least_count_mps > 0:
                    z_meas[1] = np.round(z_meas[1] / self.range_rate_least_count_mps) * self.range_rate_least_count_mps
                if self.angle_least_count_rad is not None and self.angle_least_count_rad > 0:
                    az_idx = 2 if self.sensor_type == "radar" else 0
                    el_idx = 3 if self.sensor_type == "radar" else 1
                    z_meas[az_idx] = np.round(z_meas[az_idx] / self.angle_least_count_rad) * self.angle_least_count_rad
                    z_meas[el_idx] = np.round(z_meas[el_idx] / self.angle_least_count_rad) * self.angle_least_count_rad
            else:
                z_meas = z_ideal
                R_meas = self.R.copy()

            meas_packet = SensorMeasurement(
                timestamp=t_sim,
                data=z_meas,
                is_valid=True,
                sensor_type=self.sensor_type,
                covariance=R_meas,
            )
        else:
            meas_packet = SensorMeasurement(
                timestamp=t_sim,
                data=np.array([]),
                is_valid=False,
                sensor_type=self.sensor_type,
                covariance=self.R.copy(),
            )

        # Enqueue with latency
        time_available = t_sim + self.latency_s
        self._delay_queue.append((time_available, meas_packet))

        # Check if an earlier measurement has arrived
        if self._delay_queue and self._delay_queue[0][0] <= t_sim:
            _, ready_meas = self._delay_queue.popleft()
            return ready_meas if ready_meas.is_valid else None

        return None
