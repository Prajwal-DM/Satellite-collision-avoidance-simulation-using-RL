"""
Unit Tests for Telemetry Logger and Visualization Server.
"""

import os
import json
import numpy as np
import pytest

from viz.telemetry_logger import TelemetryLogger
from sensing.covariance import BPlaneEncounterGeometry
from viz.server import generate_episode_telemetry


def test_telemetry_logger_step_and_export(tmp_path):
    logger = TelemetryLogger(scenario_name="TestEncounter")

    r_sat = np.array([7000e3, 0.0, 0.0])
    v_sat = np.array([0.0, 7.5e3, 0.0])
    r_ast = np.array([7000e3 + 200.0, 500.0, -100.0])
    v_ast = np.array([-100.0, 7.0e3, 50.0])

    b_geom = BPlaneEncounterGeometry(
        tca_seconds=300.0,
        time_to_tca_seconds=300.0,
        miss_vector_b=np.array([45.0, -30.0]),
        miss_distance_m=float(np.hypot(45.0, -30.0)),
        covariance_2x2=np.diag([40.0**2, 25.0**2]),
        sigma_semi_major_m=40.0,
        sigma_semi_minor_m=25.0,
        orientation_angle_rad=0.35,
        relative_speed_mps=1000.0,
    )

    logger.record_step(
        sim_time_s=10.0,
        dt_s=5.0,
        r_sat_eci=r_sat,
        v_sat_eci=v_sat,
        m_sat_kg=498.0,
        m_fuel_kg=98.0,
        remaining_dv_mps=95.0,
        r_nominal_eci=r_sat,
        r_ast_eci=r_ast,
        v_ast_eci=v_ast,
        ast_radius_m=3.5,
        ast_mass_kg=50000.0,
        x_est_lvlh=np.zeros(6),
        P_est_6x6=np.eye(6) * 100.0,
        b_plane_geom=b_geom,
        pc_value=1.5e-3,
        tca_s=300.0,
        time_to_tca_s=290.0,
        action_executed_lvlh=np.array([0.5, 0.0, 0.0]),
        dv_magnitude_mps=0.5,
        is_firing=True,
        burn_reason="Risk mitigation burn",
    )

    assert len(logger.frames) == 1
    frame = logger.frames[0]
    assert frame["time_s"] == 10.0
    assert frame["action"]["is_firing"] is True
    assert frame["b_plane"]["miss_distance_m"] == pytest.approx(float(np.hypot(45.0, -30.0)))
    assert frame["b_plane"]["pc"] == pytest.approx(1.5e-3)

    out_file = str(tmp_path / "test_telem.json")
    saved_path = logger.export_json(out_file)
    assert os.path.exists(saved_path)

    with open(saved_path, "r") as f:
        data = json.load(f)
    assert data["total_frames"] == 1
    assert len(data["frames"]) == 1
    assert data["scenario_name"] == "TestEncounter"


def test_generate_episode_telemetry(tmp_path):
    # Test episode generation with optimal_bplane baseline
    tmp_out = str(tmp_path / "test_ep_telem.json")
    data = generate_episode_telemetry(policy_name="optimal_bplane", seed=99, out_filepath=tmp_out)
    assert "frames" in data
    assert len(data["frames"]) > 10
    first_frame = data["frames"][0]
    assert "satellite" in first_frame
    assert "asteroid" in first_frame
    assert "b_plane" in first_frame
