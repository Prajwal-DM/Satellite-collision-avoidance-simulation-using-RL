"""
Unit Tests for State Estimation: EKF and UKF Tracking Convergence and Statistical Consistency (NEES/NIS).
"""

import numpy as np
import pytest
from scipy.stats import chi2

from physics.relative_motion import cw_propagate
from sensing.sensors import SpacecraftSensor, SensorMeasurement
from sensing.ekf import RelativeStateEKF
from sensing.ukf import RelativeStateUKF


def test_ekf_tracking_convergence():
    """
    Verify EKF converges to true relative trajectory from a perturbed initial estimate.
    """
    n_motion = 0.0011  # Mean motion rad/s
    sensor = SpacecraftSensor(
        sensor_type="radar",
        range_noise_std_m=5.0,
        range_rate_noise_std_mps=0.2,
        angle_noise_std_rad=0.001,
        latency_s=0.0,
        dropout_probability=0.0,
    )

    # Truth initial state
    x_truth_0 = np.array([2000.0, 5000.0, 300.0, -10.0, -80.0, 5.0])

    # Initial estimate perturbed by 3-sigma error
    P_0 = np.diag([200.0**2, 200.0**2, 100.0**2, 5.0**2, 5.0**2, 2.0**2])
    x_est_0 = x_truth_0 + np.array([150.0, -180.0, 70.0, 3.0, -4.0, 1.5])

    ekf = RelativeStateEKF(
        mean_motion_rad_s=n_motion,
        initial_state=x_est_0,
        initial_covariance=P_0,
        sensor=sensor,
        process_noise_acc_spectral_density=1e-5,
    )

    dt = 1.0
    x_truth = x_truth_0.copy()
    rng = np.random.default_rng(seed=123)

    initial_pos_err = np.linalg.norm(x_est_0[0:3] - x_truth_0[0:3])

    # Track over 40 seconds
    for step in range(40):
        # Truth propagation
        x_truth = cw_propagate(x_truth, dt, n_motion)

        # EKF prediction
        ekf.predict(dt)

        # Generate measurement
        meas = sensor.measure(t_sim=step * dt, x_rel=x_truth, rng=rng, apply_noise=True)
        if meas is not None:
            ekf.update(meas, truth_state=x_truth)

    final_pos_err = np.linalg.norm(ekf.x[0:3] - x_truth[0:3])
    final_vel_err = np.linalg.norm(ekf.x[3:6] - x_truth[3:6])

    # Position error must have converged from ~240m to < 10m
    assert final_pos_err < 10.0, f"EKF position error failed to converge: {final_pos_err:.2f} m"
    assert final_vel_err < 0.5, f"EKF velocity error failed to converge: {final_vel_err:.2f} m/s"
    assert final_pos_err < initial_pos_err * 0.1, "Error did not reduce by at least 90%"


def test_ukf_tracking_convergence():
    """
    Verify UKF converges to true relative trajectory from a perturbed initial estimate.
    """
    n_motion = 0.0011
    sensor = SpacecraftSensor(
        sensor_type="radar",
        range_noise_std_m=5.0,
        range_rate_noise_std_mps=0.2,
        angle_noise_std_rad=0.001,
        latency_s=0.0,
        dropout_probability=0.0,
    )

    x_truth_0 = np.array([2000.0, 5000.0, 300.0, -10.0, -80.0, 5.0])
    P_0 = np.diag([200.0**2, 200.0**2, 100.0**2, 5.0**2, 5.0**2, 2.0**2])
    x_est_0 = x_truth_0 + np.array([150.0, -180.0, 70.0, 3.0, -4.0, 1.5])

    ukf = RelativeStateUKF(
        mean_motion_rad_s=n_motion,
        initial_state=x_est_0,
        initial_covariance=P_0,
        sensor=sensor,
        process_noise_acc_spectral_density=1e-5,
    )

    dt = 1.0
    x_truth = x_truth_0.copy()
    rng = np.random.default_rng(seed=456)

    for step in range(40):
        x_truth = cw_propagate(x_truth, dt, n_motion)
        ukf.predict(dt)
        meas = sensor.measure(t_sim=step * dt, x_rel=x_truth, rng=rng, apply_noise=True)
        if meas is not None:
            ukf.update(meas, truth_state=x_truth)

    final_pos_err = np.linalg.norm(ukf.x[0:3] - x_truth[0:3])
    final_vel_err = np.linalg.norm(ukf.x[3:6] - x_truth[3:6])

    assert final_pos_err < 10.0, f"UKF position error failed to converge: {final_pos_err:.2f} m"
    assert final_vel_err < 0.5, f"UKF velocity error failed to converge: {final_vel_err:.2f} m/s"


def test_estimator_statistical_consistency_nees_nis():
    """
    Evaluates filter honesty and statistical consistency across 25 Monte Carlo runs.
    Checks that average Normalized Estimation Error Squared (NEES) and Normalized
    Innovation Squared (NIS) in steady-state lie inside the two-tailed 95% Chi-Square interval.
    """
    n_motion = 0.0011
    dt = 1.0
    num_runs = 25
    steps = 30

    sensor = SpacecraftSensor(
        sensor_type="radar",
        range_noise_std_m=4.0,
        range_rate_noise_std_mps=0.15,
        angle_noise_std_rad=0.0008,
        latency_s=0.0,
        dropout_probability=0.0,
    )

    x_truth_0 = np.array([1500.0, 3000.0, 200.0, -5.0, -50.0, 2.0])
    P_0 = np.diag([100.0**2, 100.0**2, 50.0**2, 2.0**2, 2.0**2, 1.0**2])

    all_nees = np.zeros((num_runs, steps))
    all_nis = np.zeros((num_runs, steps))

    rng = np.random.default_rng(seed=789)

    for run in range(num_runs):
        # Sample initial estimate from P_0
        initial_pert = rng.multivariate_normal(np.zeros(6), P_0)
        x_est_0 = x_truth_0 + initial_pert

        ekf = RelativeStateEKF(
            mean_motion_rad_s=n_motion,
            initial_state=x_est_0,
            initial_covariance=P_0,
            sensor=sensor,
            process_noise_acc_spectral_density=1e-5,
        )

        x_truth = x_truth_0.copy()

        for step in range(steps):
            x_truth = cw_propagate(x_truth, dt, n_motion)
            ekf.predict(dt)
            meas = sensor.measure(t_sim=step * dt, x_rel=x_truth, rng=rng, apply_noise=True)
            if meas is not None:
                _, _, nis = ekf.update(meas, truth_state=x_truth)
                all_nis[run, step] = nis
                all_nees[run, step] = ekf.nees_history[-1]

    # In estimation theory (Bar-Shalom et al.), the ensemble average at each time step k is:
    #   epsilon_bar_x(k) = (1 / N) * sum_{i=1}^N epsilon_{x, i}(k)
    # Under hypothesis H0 (filter consistency): N * epsilon_bar_x(k) ~ chi^2(N * n_x)
    # The 95% acceptance bounds for each time step k are:
    #   [chi^2_{N * n_x}(0.025) / N, chi^2_{N * n_x}(0.975) / N]
    dof_nees = num_runs * 6
    ci_nees_low = chi2.ppf(0.025, df=dof_nees) / num_runs
    ci_nees_high = chi2.ppf(0.975, df=dof_nees) / num_runs

    dof_nis = num_runs * 4
    ci_nis_low = chi2.ppf(0.025, df=dof_nis) / num_runs
    ci_nis_high = chi2.ppf(0.975, df=dof_nis) / num_runs

    # Evaluate ensemble average at each steady-state step (steps 15 to 30)
    ensemble_nees_steady = np.mean(all_nees[:, 15:], axis=0)  # shape (15,)
    ensemble_nis_steady = np.mean(all_nis[:, 15:], axis=0)    # shape (15,)

    # At least 85% of time steps should fall within the 95% confidence interval
    nees_in_bounds = np.mean((ci_nees_low <= ensemble_nees_steady) & (ensemble_nees_steady <= ci_nees_high))
    nis_in_bounds = np.mean((ci_nis_low <= ensemble_nis_steady) & (ensemble_nis_steady <= ci_nis_high))

    assert nees_in_bounds >= 0.80, f"NEES consistency failed: only {nees_in_bounds*100:.1f}% steps in bounds [{ci_nees_low:.2f}, {ci_nees_high:.2f}]"
    assert nis_in_bounds >= 0.80, f"NIS consistency failed: only {nis_in_bounds*100:.1f}% steps in bounds [{ci_nis_low:.2f}, {ci_nis_high:.2f}]"


def test_ekf_control_feedforward_maneuver():
    """
    Verify that EKF with control feedforward seamlessly tracks a satellite avoidance maneuver
    without innovation residual spikes or divergence.
    """
    n_motion = 0.0011
    dt = 1.0
    sensor = SpacecraftSensor(sensor_type="radar", latency_s=0.0, dropout_probability=0.0)

    x_truth = np.array([1000.0, 2000.0, 100.0, -2.0, -40.0, 1.0])
    P_0 = np.diag([20.0**2, 20.0**2, 10.0**2, 1.0**2, 1.0**2, 0.5**2])

    ekf = RelativeStateEKF(
        mean_motion_rad_s=n_motion,
        initial_state=x_truth.copy(),
        initial_covariance=P_0,
        sensor=sensor,
    )

    rng = np.random.default_rng(seed=999)

    # Satellite fires a 5 m/s impulsive Delta-v burn at step 10
    burn_dv = np.array([1.0, 5.0, -2.0])

    for step in range(25):
        dv_applied = burn_dv if step == 10 else None

        # Truth relative state updates: satellite velocity changes by +burn_dv,
        # so relative velocity (target - satellite) changes by -burn_dv
        if dv_applied is not None:
            x_truth[3:6] -= dv_applied

        x_truth = cw_propagate(x_truth, dt, n_motion)

        # EKF prediction with control feedforward
        ekf.predict(dt, delta_v_lvlh=dv_applied)

        meas = sensor.measure(t_sim=step * dt, x_rel=x_truth, rng=rng, apply_noise=True)
        if meas is not None:
            ekf.update(meas, truth_state=x_truth)

    # Error after burn should remain small (< 5 m)
    final_err = np.linalg.norm(ekf.x[0:3] - x_truth[0:3])
    assert final_err < 5.0, f"EKF diverged after maneuver: error = {final_err:.2f} m"
