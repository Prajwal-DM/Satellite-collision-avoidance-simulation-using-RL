"""
Telemetry Logger for Autonomous Satellite Collision Avoidance.

Records high-fidelity multi-frame simulation traces, EKF estimation uncertainty,
3-sigma covariance ellipsoids, B-plane collision metrics, and thruster plumes
for real-time streaming and smooth WebGL/Three.js 3D replay.
"""

import json
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional
import numpy as np

from physics.frames import eci_to_lvlh, lvlh_to_eci, lvlh_to_eci_dcm, b_plane_basis
from sensing.covariance import BPlaneEncounterGeometry


class TelemetryLogger:
    """
    Captures complete frame-by-frame physics and estimation telemetry for 3D visualization.
    """

    def __init__(self, scenario_name: str = "Encounter"):
        self.scenario_name = scenario_name
        self.frames: List[Dict[str, Any]] = []
        self.maneuver_events: List[Dict[str, Any]] = []
        self.sat_past_orbit: List[List[float]] = []
        self.sat_passive_orbit: List[List[float]] = []
        self.ast_past_orbit: List[List[float]] = []
        self.summary: Dict[str, Any] = {}

    def set_passive_orbit(self, orbit_points: List[List[float]], passive_min_dist: float):
        """Stores the unperturbed passive satellite orbit and its closest encounter distance."""
        self.sat_passive_orbit = orbit_points
        self.summary["passive_min_distance_m"] = float(passive_min_dist)

    def set_summary(self, summary_dict: Dict[str, Any]):
        """Sets summary metrics for the entire encounter episode."""
        self.summary.update(summary_dict)

    def record_step(
        self,
        sim_time_s: float,
        dt_s: float,
        # Spacecraft truth
        r_sat_eci: np.ndarray,
        v_sat_eci: np.ndarray,
        m_sat_kg: float,
        m_fuel_kg: float,
        remaining_dv_mps: float,
        r_nominal_eci: np.ndarray,
        # Asteroid truth
        r_ast_eci: np.ndarray,
        v_ast_eci: np.ndarray,
        ast_radius_m: float,
        ast_mass_kg: float,
        # Onboard Estimation & Covariance
        x_est_lvlh: np.ndarray,
        P_est_6x6: np.ndarray,
        b_plane_geom: BPlaneEncounterGeometry,
        pc_value: float,
        tca_s: float,
        time_to_tca_s: float,
        # Satellite Action
        action_executed_lvlh: np.ndarray,
        dv_magnitude_mps: float,
        is_firing: bool,
        burn_reason: str = "",
        # Predicted trajectories for pre/post visualization
        sat_pred_orbit: Optional[List[List[float]]] = None,
        ast_pred_orbit: Optional[List[List[float]]] = None,
    ):
        # 1. Update past trajectory points (subsampled every step)
        self.sat_past_orbit.append([float(x) for x in r_sat_eci])
        self.ast_past_orbit.append([float(x) for x in r_ast_eci])

        # 2. Relative truth kinematics
        r_rel_eci = r_ast_eci - r_sat_eci
        v_rel_eci = v_ast_eci - v_sat_eci
        r_rel_lvlh, v_rel_lvlh = eci_to_lvlh(r_sat_eci, v_sat_eci, r_ast_eci, v_ast_eci)
        range_m = float(np.linalg.norm(r_rel_eci))
        range_rate_mps = float(np.dot(r_rel_eci, v_rel_eci) / (range_m if range_m > 1e-3 else 1.0))

        # Approach azimuth and elevation in satellite LVLH frame
        # Azimuth in along-track / cross-track plane, elevation relative to radial
        azimuth_rad = float(np.arctan2(r_rel_lvlh[1], r_rel_lvlh[0]))
        elevation_rad = float(np.arcsin(np.clip(r_rel_lvlh[2] / (range_m if range_m > 1e-3 else 1.0), -1.0, 1.0)))

        # 3. 3-Sigma Position Covariance Ellipsoid in LVLH
        P_pos = P_est_6x6[0:3, 0:3]
        eigvals, eigvecs = np.linalg.eigh(P_pos)
        # Sort descending
        idx = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(0.0, eigvals[idx])
        eigvecs = eigvecs[:, idx]
        semi_axes_3sigma = [float(3.0 * np.sqrt(ev)) for ev in eigvals]

        # Convert thruster action to ECI unit vector for plume display
        thrust_dir_eci = [0.0, 0.0, 0.0]
        if is_firing and dv_magnitude_mps > 1e-4:
            dv_dir_lvlh = action_executed_lvlh / dv_magnitude_mps
            dv_dir_eci = lvlh_to_eci_dcm(r_sat_eci, v_sat_eci) @ dv_dir_lvlh
            norm_eci = np.linalg.norm(dv_dir_eci)
            if norm_eci > 1e-6:
                dv_dir_eci = dv_dir_eci / norm_eci
            thrust_dir_eci = [float(x) for x in dv_dir_eci]

            # Determine dominant burn axis
            comp_names = ["Radial", "Along-Track", "Cross-Track"]
            dom_idx = int(np.argmax(np.abs(action_executed_lvlh)))
            sign_str = "+" if action_executed_lvlh[dom_idx] > 0 else "-"
            dom_desc = f"{sign_str}{comp_names[dom_idx]}"

            self.maneuver_events.append({
                "burn_num": len(self.maneuver_events) + 1,
                "time_s": float(sim_time_s),
                "time_to_tca_s": float(time_to_tca_s),
                "dv_mps": float(dv_magnitude_mps),
                "dv_lvlh": [float(x) for x in action_executed_lvlh],
                "direction_desc": dom_desc,
                "thrust_dir_eci": thrust_dir_eci,
                "burn_location_eci": [float(x) for x in r_sat_eci],
                "fuel_remaining_kg": float(m_fuel_kg),
                "miss_distance_m": float(b_plane_geom.miss_distance_m),
                "pc": float(pc_value),
                "reason": burn_reason or f"Avoidance Burn: {dom_desc}",
            })

        frame_data = {
            "time_s": float(sim_time_s),
            "dt_s": float(dt_s),
            # Spacecraft telemetry
            "satellite": {
                "r_eci": [float(x) for x in r_sat_eci],
                "v_eci": [float(x) for x in v_sat_eci],
                "mass_kg": float(m_sat_kg),
                "fuel_kg": float(m_fuel_kg),
                "remaining_dv_mps": float(remaining_dv_mps),
                "r_nominal_eci": [float(x) for x in r_nominal_eci],
                "orbit_deviation_m": float(np.linalg.norm(r_sat_eci - r_nominal_eci)),
            },
            # Asteroid telemetry
            "asteroid": {
                "r_eci": [float(x) for x in r_ast_eci],
                "v_eci": [float(x) for x in v_ast_eci],
                "radius_m": float(ast_radius_m),
                "mass_kg": float(ast_mass_kg),
            },
            # Truth encounter geometry
            "encounter": {
                "range_m": range_m,
                "range_rate_mps": range_rate_mps,
                "relative_speed_mps": float(np.linalg.norm(v_rel_eci)),
                "azimuth_rad": azimuth_rad,
                "azimuth_deg": float(np.degrees(azimuth_rad)),
                "elevation_rad": elevation_rad,
                "elevation_deg": float(np.degrees(elevation_rad)),
                "time_to_tca_s": float(time_to_tca_s),
                "tca_s": float(tca_s),
            },
            # State estimation & uncertainty
            "estimation": {
                "r_rel_est_lvlh": [float(x) for x in x_est_lvlh[0:3]],
                "v_rel_est_lvlh": [float(x) for x in x_est_lvlh[3:6]],
                "sigma_pos_m": float(np.sqrt(max(0.0, np.trace(P_pos)))),
                "ellipsoid_3sigma": {
                    "semi_axes": semi_axes_3sigma,
                    "eigenvectors": eigvecs.tolist(),
                },
            },
            # B-plane collision metrics
            "b_plane": {
                "miss_vector_m": [float(x) for x in b_plane_geom.miss_vector_b],
                "miss_distance_m": float(b_plane_geom.miss_distance_m),
                "sigma_semi_major_m": float(b_plane_geom.sigma_semi_major_m),
                "sigma_semi_minor_m": float(b_plane_geom.sigma_semi_minor_m),
                "orientation_angle_rad": float(b_plane_geom.orientation_angle_rad),
                "orientation_angle_deg": float(np.degrees(b_plane_geom.orientation_angle_rad)),
                "hard_body_radius_m": 2.0 + ast_radius_m,
                "pc": float(pc_value),
            },
            # Action & thruster actuation
            "action": {
                "is_firing": bool(is_firing),
                "dv_magnitude_mps": float(dv_magnitude_mps),
                "dv_executed_lvlh": [float(x) for x in action_executed_lvlh],
                "thrust_dir_eci": thrust_dir_eci,
                "burn_reason": burn_reason,
            },
            # Orbit prediction segments
            "trajectories": {
                "sat_pred": sat_pred_orbit or [],
                "ast_pred": ast_pred_orbit or [],
            },
        }

        self.frames.append(frame_data)

    def export_json(self, filepath: str):
        """Serializes complete episode telemetry to disk."""
        payload = {
            "scenario_name": self.scenario_name,
            "total_frames": len(self.frames),
            "sat_past_orbit": self.sat_past_orbit,
            "sat_passive_orbit": self.sat_passive_orbit,
            "passive_min_distance_m": self.summary.get("passive_min_distance_m"),
            "ast_past_orbit": self.ast_past_orbit,
            "maneuver_events": self.maneuver_events,
            "summary": self.summary,
            "frames": self.frames,
        }
        with open(filepath, "w") as f:
            json.dump(payload, f)
        print(f"[Telemetry] Saved {len(self.frames)} frames to {filepath}")
        return filepath
