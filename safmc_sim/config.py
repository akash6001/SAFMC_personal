"""Configuration: every tunable number in the simulator lives here.

Values are grouped by subsystem. Each default carries a short note on where it
comes from:
  [booklet]  SAFMC 2027 Category Swarm Challenge Booklet v1.0 (21 Sep 2026)
  [urex]     Maxwell Guico, UREx report (NanoSLAM on ESP32-S3), Nov 2026
  [lab]      team logbook / drone 8 notes (Dec 2026)
  [ds]       component datasheet (VL53L5CX DS13754, ESP32-S3 datasheet v2.x)
  [px4]      PX4 v1.15 parameter defaults
  [lit]      peer-reviewed literature (see README for references)
  [assume]   assumption - measure on your own drone / venue and override

Load order: DEFAULTS <- JSON/YAML file(s) <- --set key=value overrides.
Unknown keys raise an error so typos do not silently do nothing.
"""
from __future__ import annotations

import copy
import json
import math
import os
from typing import Any

DEFAULTS: dict[str, Any] = {
    "seed": 0,                 # noise seed (sensors, comms, dynamics)
    "arena_seed": None,        # arena layout seed; None -> same as seed
    "sim": {
        "dt": 1 / 30,          # physics + PX4 control step [s]
        "mission_time_s": 600.0,   # 10 min run limit [booklet 3.3.1, UREx 1.1]
        "tof_hz": 15.0,        # 8x8 ToF frame rate [urex 3.3.2, ds: 15 Hz max at 8x8]
        "camera_hz": 5.0,      # AprilTag detection rate on the ESP32-S3 core 1 [assume]
        "decision_hz": 5.0,    # onboard mission/behaviour loop
        "comms_hz": 20.0,      # radio scheduler tick
        "replay_hz": 4.0,      # frames stored for the HTML replay (0 = off)
        "record_replay": False,
        "stop_when_all_landed": True,
    },
    "arena": {
        # Perimeter wall interpretation. The diagram draws the orange 2.0 m perimeter
        # wall only around the Unknown Search Area (top/left/right); text says "perimeter
        # wall on three sides, netting on all sides". "as_drawn" = walls only around the
        # Unknown Search Area, netting elsewhere. "full" = walls on left, right and far
        # side of the whole field. [booklet 3.2]
        "perimeter_mode": "as_drawn",
        "field_w": 18.0, "field_h": 18.0,          # [booklet]
        "start_depth": 5.0,                        # Start Area 18 x 5 [booklet]
        "band_depth": 6.5,                         # Known 11 x 6.5, VRA 7 x 6.5 [booklet]
        "known_w": 11.0,                           # [booklet]
        "wall_height": 2.0, "wall_thickness": 0.10,  # 2.0 m walls [booklet]; thickness [assume]
        "layout_jitter_m": 0.3,    # inner-wall positions are "not given" -> jitter around the diagram [booklet 3.2]
        "doorway_center_x": [2.5, 3.5],  # diagram: doorway ~2.0-4.0 m from the left wall
        "doorway_width": [2.0, 2.5],     # walls gap >= 2 m [booklet]
        "unknown_walls": [1, 4],         # "unknown number of inner walls" [booklet] -> range [assume]
        "unknown_wall_len": [1.5, 5.0],
        "unknown_wall_attached_p": 0.6,
        "unknown_wall_angles": "axis",   # "axis" or "any" (non-Manhattan walls)
        "wall_gap_min": 2.0,             # [booklet table + legend]
        "pillars": [2, 6],               # [assume]
        "pillar_radius": 0.15, "pillar_base_radius": 0.25, "pillar_base_height": 0.15,  # [booklet]
        "pillar_gap_min": 1.0,     # table says >=1 m, diagram legend says >=1.5 m [booklet]
        "n_regular": [2, 4],       # teams supply 4 regular markers [booklet 3.3.3]
        "n_bonus": [1, 4],         # 4 bonus markers; >=1 in Unknown area [booklet 3.3.8]
        "n_fire": [1, 4],          # 4 fire markers; >=1 in Unknown area [booklet]
        "p_regular_in_unknown": 0.25,
        "p_bonus_in_unknown": 0.8,  # "harder to rescue" regions [booklet 3.3.3]
        "p_fire_near_victim": 0.5,  # fire placed within 2.5 m of a victim
        "p_comms_both_unknown": 0.5,
        "target_wall_clearance": 0.35,
        "target_min_spacing": 0.6,
        "net_detect_prob": 0.15,    # ToF return probability off netting [assume]
        "marker": {                 # team-designed markers: <=30x30x100 cm, <1 kg [booklet]
            "footprint": 0.30,
            "height": 0.30,         # >= flight_alt - 0.15 makes the marker a ToF obstacle
            "tag_size": 0.20,       # printed AprilTag edge [m] (black square)
            "tag_faces": "top",     # "top" (facing up), "sides" (4 vertical faces) or "both"
        },
        "floor_poor_texture_frac": 0.0,  # fraction of floor where optical flow degrades [assume]
        "prior_error_report": True,
    },
    "drone": {
        "radius": 0.13,            # collision radius (30 cm box max [booklet]) [assume]
        "flight_alt": 0.5,         # cruise altitude [lab: 0.5 m]; max 1.4 m [booklet]
        "hover_endurance_s": 480.0,  # hover time to battery-critical [assume: MEASURE THIS]
        "endurance_spread": 0.05,  # per-pack variation (fraction)
        "speed_power_coeff": 0.05, # extra power fraction per (m/s)^2
        "battery_land_frac": 0.08, # PX4 critical-battery failsafe -> land in place
        "drag": 0.35,              # linear rotor drag [1/s] (small quad) [lit: Faessler 2018]
        "turbulence_acc": 0.12,    # OU acceleration disturbance std [m/s^2] [assume]
        "turbulence_tau": 0.5,
        "tau_att": 0.08,           # attitude/thrust response time constant [s]
        "touchdown_slide_sigma": 0.05,  # slide after touchdown [lab: PX4 slides ~3 s before disarm]
        "touchdown_slide_big_p": 0.05,  # probability of a big slide (sigma x4)
        "landed_height": 0.08,
        "body_height": 0.08,
        "crash_on_contact_p": 0.8,  # drone-drone contact -> both go down
        "wall_contact_margin": 0.02,
        "placement_pos_sigma": 0.03,   # hand placement in Start Area [assume]
        "placement_yaw_sigma_deg": 2.0,  # [lab: 16 deg error once crashed a flight]
        "takeoff_hold_s": 2.0,
        "land_detect_s": 1.5,
        "crashed_count_as_landed": False,
    },
    "px4": {   # PX4 v1.15 multicopter position control defaults [px4]; override with a .params file
        "params_file": None,
        "MPC_XY_P": 0.95,
        "MPC_XY_VEL_P_ACC": 1.8,
        "MPC_XY_VEL_I_ACC": 0.4,
        "MPC_XY_VEL_D_ACC": 0.2,
        "MPC_XY_VEL_MAX": 1.0,     # [lab] raise from 0.4 to 1.0 before fast flights
        "MPC_TILTMAX_AIR": 45.0,
        "MPC_ACC_HOR": 3.0,
        "MPC_TKO_SPEED": 1.5,
        "MPC_LAND_SPEED": 0.7,
    },
    "odom": {  # PX4 EKF2 optical flow + rangefinder + gyro, no compass [urex 3.2.1]
        "scale_mean": 0.02,        # flow over-reads distance 2-3 % [urex 4.4]
        "scale_sigma": 0.01,
        "vel_noise": 0.02,         # coloured velocity noise std [m/s] (calibrated vs lab landing errors)
        "vel_noise_tau": 0.6,
        "gyro_bias_sigma_dps": 0.012,  # heading drift < 0.03 deg/s [urex 5.2]
        "gyro_rw_dps_sqrt_s": 0.003,
        "reset_rate_hz": 0.0,      # PX4 position resets per second (drone 8 after crash: 2-6/flight) [lab]
        "reset_sigma": 0.03,       # residual jump left after the ESP32 removes the reset step
        "dropout_rate_hz": 0.08,   # flow dropout rate while over poor-texture floor
        "dropout_dur_s": [0.5, 3.0],
        "failsafe_after_s": 1.5,   # PX4 position-loss failsafe -> land in place
    },
    "tof": {   # 8 x VL53L5CX ring [urex 3.2.2]
        "max_range": 3.5,          # 8x8 at 15 Hz ranges to ~3.5 m [ds]
        "slam_cutoff": 2.5,        # firmware "no target" beyond 2.5 m [urex 3.3.2]
        "ring_radius": 0.039,      # [urex D.2]
        "fov_deg": 45.0,           # 45 x 45 deg per sensor [ds]
        "rows_used": [2, 3, 4, 5], # centre rows, ~horizontal [urex 3.3.2]
        "noise_a": 0.008, "noise_b": 0.012,   # range std = a + b*d [assume; fits ~5 cm wall spread]
        "p_full_range": 1.5,       # detection prob ~p_max up to this range
        "p_max": 0.97, "p_at_max": 0.25,
        "grazing_exp": 0.6,        # detection prob *= cos(incidence)^exp
        "outlier_p": 0.01,
        "self_hit_range": 0.0,     # >0 to simulate frame/leg returns
    },
    "camera": {  # OV2640 on XIAO ESP32S3 Sense, AprilTag 36h11 [lab 7 Dec]
        "enabled": True,
        "width": 320, "height": 240,
        "fx": 186.84, "fy": 186.64,   # drone 8 calibration [lab]
        "pitch_deg": 40.0,         # camera tilt below horizontal [assume: set to your mount]
        "decimate": 2.0,           # quad_decimate [lab]
        # Minimum foreshortened tag side in pixels = px_per_decimate * decimate.
        # Fitted to the lab simulation: 12 cm floor tag ~0.55 m, 18 cm ~0.75 m (decimate 2.0),
        # 0.65 / 0.85-0.9 m (decimate 1.5), 0.45 m with 3 px blur. [lab]
        "px_per_decimate": 10.3,
        "blur_gain": 1.5,          # +1.5 px threshold per px of motion blur [lab]
        "exposure_s": 0.02,        # [assume]
        "p_detect_max": 0.9,
        "confirm_n": 2,            # detections needed (TAG_CONFIRMED) [lab]
        "confirm_window_s": 2.0,
        "rel_noise_a": 0.03, "rel_noise_b": 0.04,  # relative position noise std = a + b*range
        "max_range": 4.0,
    },
    "uwb": {   # optional hardware (not on the current drone) [lit: Mueller 2015; Pourjabar 2023]
        "enabled": False,
        "anchors": [[1.0, 1.0, 1.5], [17.0, 1.0, 1.5], [1.0, 4.5, 1.5], [17.0, 4.5, 1.5],
                    [0.3, 11.2, 1.5], [10.7, 11.2, 1.5], [17.7, 11.2, 1.5]],
        "rate_hz": 10.0,           # ranges per drone per second (round-robin over anchors)
        "sigma_los": 0.05,
        "nlos_bias_per_wall": 0.25, "nlos_sigma": 0.15,
        "max_range": 25.0, "nlos_drop_p": 0.2,
        "landed_drones_as_anchors": True,   # Land & Localize [lit: Pourjabar 2023]
        "landed_anchor_extra_sigma": 0.10,
    },
    "loc": {
        # odom | nanoslam | mcl | amcl | icp_map | uwb_ekf | hybrid
        "method": "nanoslam",
        "heading_snap": False,     # Manhattan / orthogonal-wall heading correction [lit]
        "snap_gain": 0.25, "snap_max_err_deg": 8.0, "snap_min_line_m": 0.35,
        "hybrid_known": "amcl",    # hybrid: method used outside the Unknown Search Area
        "hybrid_unknown": "nanoslam",
    },
    "nanoslam": {  # [urex Table B.2, lab F2/F4/F5]
        "pose_interval_s": 1.0,
        "scan_window_s": 0.4,      # 5 ring snapshots over 400 ms [urex 3.3.1]
        "max_poses": 128,          # 64 baseline, 128 with incremental ICP [lab]
        "on_full": "stop",         # "stop" (as firmware) or "submap"
        "min_height": 0.30,        # no poses below 30 cm [lab F5]
        "optimise_every": 5,
        "gn_iters": 3,
        "max_newest_shift": 0.5,
        "icp_iters": 30,
        "corr_dist": 0.77, "inlier_dist": 0.15,
        "min_inlier_ratio": 0.5, "min_inliers": 15,
        "max_corr_m": 0.30, "max_corr_deg": 15.0,
        "degeneracy_ratio": 0.04,  # reject single-wall matches
        "loop_min_sep": 5, "loop_max_dist": 1.5, "loop_max_angle": 0.8,
        "odom_sigma_xy": 0.08, "odom_sigma_yaw_deg": 0.1,
        "icp_sigma_xy": 0.03, "icp_sigma_yaw_deg": 3.0,
        "icp_ms_per_match": 23.0,  # ESP32-S3 ICP time per match [urex 4.1]
        "solve_ms_per_pose": 4.5,  # solve 0.11-0.33 s at 18-60 poses [urex Table 4.1]
        "incremental": True,
        "collab": False,           # inter-drone loop closures from shared keyframes [lit: Niculescu 2025]
        "collab_sigma_xy": 0.06, "collab_sigma_yaw_deg": 3.0,
    },
    "mcl": {   # Monte Carlo localisation, likelihood field [lit: Dellaert 1999; Thrun 2005]
        "n_particles": 300,
        "rate_hz": 3.0,
        "beams": 32,
        "sigma_hit": 0.12, "z_hit": 0.85, "z_rand": 0.15,
        "alpha": [0.15, 0.05, 0.08, 0.02],  # odometry motion noise (rot/rot, rot/trans, trans/trans, trans/rot)
        "init_sigma_xy": 0.05, "init_sigma_yaw_deg": 2.0,
        "map_res": 0.05,
    },
    "amcl": {  # KLD-sampling [lit: Fox 2003], augmented MCL recovery [Thrun 2005]
        "min_particles": 100, "max_particles": 1000,
        "kld_err": 0.01, "kld_z": 2.326,   # ROS amcl defaults (kld_err 0.01, kld_z 0.99)
        "bin_xy": 0.25, "bin_yaw_deg": 10.0,
        "update_min_d": 0.2, "update_min_a_deg": 30.0,   # ROS amcl defaults
        "recovery_alpha_slow": 0.0, "recovery_alpha_fast": 0.0,
    },
    "icp_map": {   # scan-to-prior-map ICP (point-to-line) [lit: Censi 2008]
        "rate_hz": 2.0, "gain": 0.5,
        "min_inlier_ratio": 0.45, "min_inliers": 20,
        "max_corr_m": 0.5, "max_corr_deg": 10.0,
    },
    "uwb_ekf": {"q_per_m": 0.03, "gate_chi2": 9.0},
    "map": {
        "res": 0.10,               # occupancy grid cell [m] (laptop map uses 0.05) [urex 3.3.4]
        "l_occ": 0.85, "l_free": -0.4, "l_clamp": 4.0,
        "clear_no_target": True,   # free space along no-target beams to slam_cutoff [urex fix 2]
        "use_prior": True,         # seed maps with the booklet diagram layout (approximate)
        "filter_teammates": True,  # do not mark ToF hits near broadcast teammate positions as walls
        "share": True, "share_period_s": 1.0,
        "plan_res": 0.20,
        "search_res": 0.20,
    },
    "comms": {
        # espnow | espnow_mesh | wifi_ap | none
        "protocol": "espnow",
        "phy_rate_mbps": 1.0,      # ESP-NOW default PHY rate 1 Mbps [Espressif ESP-NOW docs]
        "payload_max": 250,        # ESP-NOW v1.0 (v2.0: 1470 B from IDF 5.4)
        "tx_power_dbm": 15.0,      # ESP32-S3 up to +21 dBm (11b) [ds]; 15 dBm practical
        "pl0_db": 40.05,           # free-space loss at 1 m, 2.44 GHz
        "path_loss_exp": 2.0,      # COST-231 multi-wall: n~2 + explicit wall losses [lit]
        "wall_loss_db": 4.0,       # board wall at 2.4 GHz [assume ~3-5 dB]
        "shadow_sigma_db": 4.0,    # log-normal shadowing [lit: ITU-R P.1238]
        "shadow_tau_s": 2.0,
        "rician_k_db": 6.0,        # LOS small-scale fading; NLOS -> Rayleigh
        "antenna_sigma_db": 2.0,   # per-drone antenna placement/orientation loss [lab: XIAO antenna]
        "landed_loss_db": 6.0,     # antenna near the floor (Fresnel-zone blockage) [assume]
        "noise_floor_dbm": -95.0,
        "interference_dbm": -95.0, # in-band interference level (venue, other teams) [assume]
        "ext_busy_frac": 0.10,     # airtime used by other 2.4 GHz traffic [assume]
        "cs_threshold_dbm": -82.0, # 802.11 carrier sense
        "sir_db": 10.0,
        "overhead_bytes": 43, "preamble_us": 192.0,
        "min_interpacket_s": 0.004,  # driver/send-callback overhead (~214 kbps measured) [Espressif FAQ]
        "queue_len": 40,
        "beacon_hz": 5.0, "beacon_bytes": 40,
        "mesh_ttl": 3, "mesh_jitter_s": 0.02,
        "ap_pos": [9.0, -0.3, 1.5],   # access point / GCS just outside the Start Area
        "ap_max_clients": 32,
        "ap_rate_mbps": 11.0,
        "retries": 4,
        "pl_update_s": 0.5,
        "msg_repeats": 3,          # repeat count for important broadcasts (targets, landings, locks)
    },
    "swarm": {
        "n_drones": 25,            # 10-25 [booklet]
        "start_spacing": 0.8,
        "start_rows": 3,
        "start_y0": 3.4,           # first row distance into the Start Area (toward the Known area)
        "group2_frac": 0.4,        # share of drones in take-off group 2 (max 2 groups) [booklet 3.3.2]
        "group2_time_s": 45.0,
        "takeoff_spread_s": 6.0,   # group spread must be <= 10 s [booklet]
    },
    "strategy": {
        "name": "hybrid",          # hybrid | frontier | sweep | wallfollow
        "n_explorers": 8,          # hybrid: drones sent to the Unknown Search Area
        "explorer_group": 1,
        "explorers_can_land": True,
        "min_explorers_flying": 2,
        "lane_factor": 0.9,        # lane spacing = lane_factor * 2 * camera detection radius
        "search_radius_m": None,   # None -> from camera model
        "goal_spacing": 0.6,
        "teammate_penalty_m": 1.5,
        "cost_weight": 0.6,
        "replan_s": 3.0,
        "wf_side": "alternate",    # wall-follow side
        "wf_dist": 0.6,            # [lab default wall-follow distance]
        "end_when_done_cov": 0.97, # land everyone when coverage >= this and no open tasks
    },
    "nav": {
        "speed": 0.5,              # cruise speed while searching [m/s]
        "transit_speed": 0.7,      # speed for transits to targets / zones
        "lookahead_s": 0.6,
        "wall_margin": 0.30,       # planner clearance beyond drone radius
        "unknown_cost": 2.0,       # planning cost multiplier for unknown cells
        "goal_tol": 0.25,
        "doorway_rule": True,      # give way to drones already in the doorway
    },
    "avoid": {
        "d_stop": 0.35,            # stop if >= min_zones zones closer than this [m]
        "d_slow": 0.80,
        "d_repel": 0.50,
        "k_repel": 0.6,
        "d_emergency": 0.20,       # anything closer -> move straight away (safety layer)
        "min_zones": 2,            # single-zone triggers gave false aborts [lab]
        "sector_deg": 35.0,
        "inter_drone": "repulsive",  # none | repulsive | bvc
        "r_safe": 0.55,            # inter-drone separation target [m]
        "k_inter": 0.8,
        "neighbor_timeout_s": 1.5,
    },
    "tasks": {
        "allocation": "auction",   # auction | nearest | finder_lands | central
        "landing_mode": "visual",  # visual (re-detect tag before touchdown) | blind
        "land_offset_m": 0.45,     # planned landing distance from target (rule: <=1 m) [booklet]
        "land_hover_s": 1.0,
        "visual_search_s": 6.0,
        "lock_dist_m": 2.0,
        "claim_timeout_s": 8.0,
        "time_discount_s": 90.0,
        "extinguish_policy": "needed",   # needed (fires near known victims) | all
        "comms_link": True,
        "n_reporters": 2,          # drones that report the victim count (max 3 score) [booklet 3.4]
        "report_time_s": 500.0,    # when reporters commit to a count
        "report_min_count": 1,
        "report_slot_m": 0.30,     # reporter landing offsets from the zone centre (zone 2 x 2 m)
        "report_count_mode": "claimed",  # claimed | visual (count only visually confirmed landings)
        "fire_check_radius": 2.5,  # [booklet 3.3.3 rule 9]
        "require_area_explored_for_victim": True,  # only land on a victim once 2.5 m around it is searched [urex]
        "explored_frac_needed": 0.8,
        "battery_reserve_s": 25.0,  # land when remaining endurance below this
    },
}


class Cfg(dict):
    """dict with attribute access (cfg.nav.speed)."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v

    def __deepcopy__(self, memo):
        return Cfg({k: copy.deepcopy(v, memo) for k, v in self.items()})


def _wrap(d):
    if isinstance(d, dict):
        return Cfg({k: _wrap(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_wrap(v) for v in d]
    return d


def _unwrap(d):
    if isinstance(d, dict):
        return {k: _unwrap(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_unwrap(v) for v in d]
    return d


def deep_merge(base: dict, upd: dict, path: str = "") -> dict:
    for k, v in upd.items():
        p = f"{path}.{k}" if path else k
        if k not in base:
            raise KeyError(f"unknown config key '{p}'")
        if isinstance(base[k], dict) and isinstance(v, dict):
            deep_merge(base[k], v, p)
        else:
            base[k] = copy.deepcopy(v)
    return base


def parse_value(s: str):
    s = s.strip()
    low = s.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def set_dotted(cfg: dict, key: str, value):
    parts = key.split(".")
    d = cfg
    for p in parts[:-1]:
        if p not in d or not isinstance(d[p], dict):
            raise KeyError(f"unknown config key '{key}'")
        d = d[p]
    if parts[-1] not in d:
        raise KeyError(f"unknown config key '{key}'")
    d[parts[-1]] = value


def get_dotted(cfg: dict, key: str):
    d = cfg
    for p in key.split("."):
        d = d[p]
    return d


def _strip_comments(d):
    if isinstance(d, dict):
        return {k: _strip_comments(v) for k, v in d.items() if not str(k).startswith("_")}
    return d


def load_file(path: str) -> dict:
    with open(path) as f:
        txt = f.read()
    if path.endswith((".yaml", ".yml")):
        import yaml  # optional dependency
        return _strip_comments(yaml.safe_load(txt) or {})
    return _strip_comments(json.loads(txt))


def read_px4_params(path: str) -> dict:
    """Read a QGroundControl .params file (tab separated: vehicle comp name value type)."""
    out = {}
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 4:
                try:
                    out[parts[2]] = float(parts[3])
                except ValueError:
                    pass
    return out


def make_config(files: list[str] | None = None, overrides: dict | None = None,
                sets: list[str] | None = None) -> Cfg:
    cfg = copy.deepcopy(DEFAULTS)
    for f in files or []:
        deep_merge(cfg, load_file(f))
    if overrides:
        for k, v in overrides.items():
            if "." in k:
                set_dotted(cfg, k, v)
            else:
                deep_merge(cfg, {k: v})
    for s in sets or []:
        k, v = s.split("=", 1)
        set_dotted(cfg, k.strip(), parse_value(v))
    pf = cfg["px4"].get("params_file")
    if pf and os.path.exists(pf):
        params = read_px4_params(pf)
        for k in list(cfg["px4"].keys()):
            if k in params:
                cfg["px4"][k] = params[k]
    if cfg.get("arena_seed") is None:
        cfg["arena_seed"] = cfg["seed"]
    return _wrap(cfg)


def to_plain(cfg) -> dict:
    return _unwrap(cfg)


def deg(x):
    return math.radians(x)
