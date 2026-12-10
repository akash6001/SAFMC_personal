"""Every option runs end to end (short missions, 10 drones). Slow: ~2-4 min."""
import pytest

from safmc_sim.config import make_config
from safmc_sim.sim import Simulation

BASE = {"swarm.n_drones": 10, "sim.mission_time_s": 70.0, "swarm.group2_time_s": 10.0, "strategy.n_explorers": 3,
        "sim.tof_hz": 7.5}
CASES = [
    {"loc.method": "odom"}, {"loc.method": "nanoslam", "nanoslam.on_full": "submap", "nanoslam.max_poses": 20},
    {"loc.method": "mcl"}, {"loc.method": "amcl", "amcl.recovery_alpha_slow": 0.001, "amcl.recovery_alpha_fast": 0.1},
    {"loc.method": "icp_map"}, {"loc.method": "uwb_ekf", "uwb.enabled": True},
    {"loc.method": "hybrid"}, {"loc.method": "nanoslam", "loc.heading_snap": True},
    {"loc.method": "nanoslam", "nanoslam.collab": True},
    {"comms.protocol": "espnow_mesh"}, {"comms.protocol": "wifi_ap"}, {"comms.protocol": "none"},
    {"tasks.allocation": "nearest"}, {"tasks.allocation": "finder_lands"}, {"tasks.allocation": "central"},
    {"tasks.landing_mode": "blind", "tasks.report_count_mode": "visual"},
    {"strategy.name": "frontier"}, {"strategy.name": "sweep"}, {"strategy.name": "wallfollow"},
    {"avoid.inter_drone": "bvc"}, {"arena.perimeter_mode": "full", "arena.unknown_wall_angles": "any",
                                   "arena.floor_poor_texture_frac": 0.15, "odom.reset_rate_hz": 0.05},
    {"arena.marker.tag_faces": "both", "arena.marker.height": 0.6},
]


@pytest.mark.parametrize("case", CASES, ids=[",".join(f"{k}={v}" for k, v in c.items()) for c in CASES])
def test_option_runs(case):
    ov = dict(BASE)
    ov.update(case)
    ov["seed"] = 3
    cfg = make_config(overrides=ov)
    sim = Simulation(cfg)
    r = sim.run()
    assert r["run_time_s"] > 0
    assert 0 <= r["score"] <= r["max_possible"]
