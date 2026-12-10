"""Booklet Section 3.4 worked examples."""
import numpy as np

from safmc_sim.arena import Arena, Target, Wall, _zones
from safmc_sim.config import make_config
from safmc_sim.dynamics import LANDED
from safmc_sim.scoring import score


class FakeSwarm:
    def __init__(self, P):
        self.p = np.asarray(P, float)
        self.phase = np.full(len(P), LANDED)
        self.on_drone = np.zeros(len(P), bool)


def make_arena(targets, walls=()):
    a = Arena(W=18, H=18, y_band=5, y_unknown=11.5, x_known=11, door=(2, 4), walls=list(walls), nets=[],
              pillars=np.zeros((0, 4)), targets=targets, zones=_zones(), prior_walls=[],
              marker={"footprint": 0.3, "height": 0.3, "tag_size": 0.2, "tag_faces": "top"},
              pillar_base_h=0.15, wall_h=2.0)
    return a.finalize()


def T(i, tp, x, y):
    return Target(i, tp, x, y, 100 + i)


def test_example_1():
    # 2 regular + 2 bonus rescued, 1 bonus blocked by an un-extinguished fire, comms, 2 drones in 3-4 zone -> 22
    tg = [T(0, "regular", 2, 6), T(1, "regular", 4, 6), T(2, "bonus", 6, 13), T(3, "bonus", 8, 13),
          T(4, "bonus", 14, 15), T(5, "fire", 15, 15.5), T(6, "comms", 3, 14), T(7, "comms", 10, 16)]
    a = make_arena(tg)
    drones = [[2.5, 6], [4.5, 6], [6.5, 13], [8.5, 13], [13.6, 15], [3.5, 14], [10.5, 16],
              [16.0, 9.75], [16.0, 9.75 + 0.0]]
    drones[-1] = [15.6, 9.4]
    cfg = make_config()
    r = score(a, FakeSwarm(drones), cfg)
    assert r["rescue_points"] == 12 and r["comms_link"]
    assert r["report_points"] == 4
    assert r["score"] == 22


def test_example_2_negative_report_floored():
    tg = [T(0, "regular", 2, 6), T(1, "regular", 4, 6), T(2, "bonus", 6, 13), T(3, "bonus", 8, 13),
          T(6, "comms", 3, 14), T(7, "comms", 10, 16)]
    a = make_arena(tg)
    drones = [[2.5, 6], [4.5, 6], [6.5, 13], [8.5, 13], [3.5, 14], [10.5, 16],
              [13.0, 6.75],   # 5-6 zone (wrong)
              [16.0, 9.75]]   # 3-4 zone (correct)
    r = score(a, FakeSwarm(drones), make_config())
    assert r["score"] == 18 and r["report_points"] == 0


def test_los_blocks_rescue_and_combo_landing():
    wall = Wall(5, 5.5, 5, 8, 0.1)
    tg = [T(0, "regular", 4.6, 6.0), T(1, "fire", 3.8, 6.6), T(2, "bonus", 9, 9)]
    a = make_arena(tg, [wall])
    # drone across the wall from victim 0 (0.8 m away) -> no LOS -> not rescued
    r = score(a, FakeSwarm([[5.4, 6.0]]), make_config())
    assert r["regular_rescued"] == 0
    # one drone within 1 m of both victim and fire -> both count
    r = score(a, FakeSwarm([[4.2, 6.2]]), make_config())
    assert r["regular_rescued"] == 1 and r["fires_extinguished"] == 1
    # victim within 2.5 m of a fire that is not extinguished -> 0
    r = score(a, FakeSwarm([[4.6, 5.3]]), make_config())
    assert r["regular_rescued"] == 0 and r["victims_blocked_by_fire"] == 1
