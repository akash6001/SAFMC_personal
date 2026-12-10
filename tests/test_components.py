"""Component checks: geometry rules, ICP, PGO, radio, camera range calibration."""
import math

import numpy as np
import pytest

from safmc_sim import arena as A
from safmc_sim import geometry as G
from safmc_sim.comms import sensitivity
from safmc_sim.config import make_config
from safmc_sim.loc.icp import RefScan, icp_p2l
from safmc_sim.loc.pgo import PoseGraph, info_matrix
from safmc_sim.sensors import Camera


@pytest.mark.parametrize("seed", range(8))
def test_arena_follows_booklet(seed):
    cfg = make_config(overrides={"seed": seed})
    a = A.generate(cfg)
    c = cfg.arena
    unk = [w for w in a.walls if w.kind == "inner" and min(w.y0, w.y1) > a.y_unknown + 0.01]
    # wall-to-wall gaps >= 2 m (attached walls touch their anchor only)
    for i, w in enumerate(unk):
        for o in a.walls:
            if o is w or G.point_segment_dist(w.seg()[None, :2], o.seg()[None])[0, 0] < 0.06:
                continue
            assert G.seg_seg_dist(w.seg(), o.seg()) - w.t >= c.wall_gap_min - 1e-6
    # pillar gaps
    for p in a.pillars:
        dw = (G.point_segment_dist(p[None, :2], a.wall_segs)[0] - a._wall_t / 2 - p[2]).min()
        assert dw >= c.pillar_gap_min - 1e-6
    # target counts and placement
    tp = [t.type for t in a.targets]
    assert c.n_regular[0] <= tp.count("regular") <= c.n_regular[1]
    assert c.n_bonus[0] <= tp.count("bonus") <= c.n_bonus[1]
    assert c.n_fire[0] <= tp.count("fire") <= c.n_fire[1]
    assert tp.count("comms") == 2
    unknown_types = {t.type for t in a.targets if t.y > a.y_unknown}
    assert {"bonus", "fire", "comms"} <= unknown_types          # booklet 3.3.8
    for t in a.targets:
        assert a.area_of(t.p[None])[0] in (1, 3)
        assert len(A._landing_spots(a, t.p, cfg.drone.radius, [])) > 0
    # areas
    assert abs(a.W - 18) < 1e-9 and abs(a.y_band - 5) < 1e-9 and abs(a.x_known - 11) < 1e-9
    assert a.door[1] - a.door[0] >= 2.0 - 1e-9


def _room_scan(pose, rng, n=300):
    pts = []
    for ang in np.linspace(-math.pi, math.pi, n, endpoint=False):
        d = np.array([math.cos(ang + pose[2]), math.sin(ang + pose[2])])
        o = pose[:2]
        ts = []
        for wv, ax in ((0, 0), (4, 0), (0, 1), (3, 1)):
            if abs(d[ax]) > 1e-9:
                t = (wv - o[ax]) / d[ax]
                p = o + t * d
                lim = 3 if ax == 0 else 4
                if t > 0 and -1e-6 <= p[1 - ax] <= lim + 1e-6:
                    ts.append(t)
        t = min(ts)
        if t < 2.5:
            pts.append(np.array([t * math.cos(ang), t * math.sin(ang)]) + rng.normal(0, 0.01, 2))
    return np.array(pts)


def test_icp_point_to_line_recovers_offset():
    rng = np.random.default_rng(0)
    cfg = make_config()
    a = np.array([1.2, 1.0, 0.1])
    b = np.array([1.6, 1.3, 0.25])
    sa, sb = _room_scan(a, rng), _room_scan(b, rng)
    true_rel = G.between(a, b)
    T, ok, info = icp_p2l(sb, RefScan(sa), true_rel + np.array([0.1, -0.08, 0.05]), cfg.nanoslam)
    assert ok
    assert np.hypot(*(T[:2] - true_rel[:2])) < 0.02 and abs(T[2] - true_rel[2]) < math.radians(1)


def test_pgo_loop_closure_reduces_drift():
    rng = np.random.default_rng(1)
    true = [np.zeros(3)]
    for k in range(1, 40):
        step = np.array([0.3, 0, 0]) if k % 10 else np.array([0.3, 0, math.pi / 2])
        true.append(G.compose(true[-1], step))
    true = np.array(true)
    raw = [true[0]]
    for k in range(1, 40):
        z = G.between(true[k - 1], true[k]) + rng.normal(0, [0.03, 0.03, 0.02])
        raw.append(G.compose(raw[-1], z))
    g = PoseGraph()
    for k in range(40):
        g.add_node(raw[k], raw[k])
    for k in range(1, 40):
        g.add_edge(k - 1, k, G.between(raw[k - 1], raw[k]), info_matrix(0.03, 0.02), "odom")
    for i, j in [(0, 39), (5, 35), (10, 30)]:
        g.add_edge(i, j, G.between(true[i], true[j]), info_matrix(0.01, 0.005), "loop")
    X = g.optimise(10)
    before = np.linalg.norm(np.array(raw)[:, :2] - true[:, :2], axis=1).mean()
    after = np.linalg.norm(X[:, :2] - true[:, :2], axis=1).mean()
    assert after < 0.6 * before


def test_radio_sensitivity_table():
    assert sensitivity(1.0) == -98.4      # ESP32-S3 802.11b 1 Mbps
    assert sensitivity(54.0) == -76.5


@pytest.mark.parametrize("dec,size,lo,hi", [(2.0, 0.12, 0.48, 0.62), (2.0, 0.18, 0.68, 0.82),
                                            (1.5, 0.12, 0.58, 0.72), (1.5, 0.18, 0.80, 0.95)])
def test_camera_decode_range_matches_lab(dec, size, lo, hi):
    """Lab tag-range simulation (7 Dec): 12 cm floor tag ~0.5-0.55 m, 18 cm ~0.75 m at
    decimate 2.0; ~0.65 m and ~0.85-0.9 m at 1.5 (0.5 m altitude, horizontal distance)."""
    cfg = make_config(sets=[f"camera.decimate={dec}", f"arena.marker.tag_size={size}", "arena.marker.height=0.0",
                            "camera.pitch_deg=55"])
    a = A.generate(make_config())
    cam = Camera(cfg, a)
    near, far = cam.footprint_radius(speed=0.0)
    assert lo <= far <= hi
