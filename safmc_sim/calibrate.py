"""Calibration against the team's lab flights (logbook, 3-4 Dec 2026).

Reproduces the autonomous rectangle: 4 m forward x 2.5 m right, 0.5 m altitude,
0.3 m/s, 3 s corner holds, takeoff mark 1.2 m from the left surface and 3.7 m from the
right (room 4.9 m wide, ~7 m long with lockers), and scores *landing error* exactly as
the logbook does: final estimate vs true landing position in the frame anchored at the
takeoff mark. Lab reference values:
    PX4 landing error   18, 31, 5.3 cm (+ 5 cm F2#1)    -> typically 5-30 cm
    NanoSLAM (F1/F2)    2.1, 1.7, 2.4, 6 cm             -> typically 2-6 cm
    sequential ICP acceptance 55-65 %, loop closures accepted 12-22 of ~27
"""
from __future__ import annotations

import copy
import math

import numpy as np

from . import geometry as G
from .arena import Arena, Wall, _zones
from .config import make_config
from .dynamics import AIR, LANDED, Swarm
from .loc import LocContext, make_localiser
from .sensors import ToFRing


def lab_room(cfg):
    """Large room: 4.9 m between the left surface and the lockers on the right."""
    t = 0.1
    x0, x1 = -1.2, 3.7        # takeoff mark at x = 0
    y0, y1 = -1.6, 5.8
    walls = [Wall(x0, y0, x1, y0, t), Wall(x1, y0, x1, y1, t), Wall(x1, y1, x0, y1, t), Wall(x0, y1, x0, y0, t),
             # lockers / shelves as short segments on the right side
             Wall(x1 - 0.4, 1.0, x1 - 0.4, 2.0, t), Wall(x1 - 0.35, 3.2, x1 - 0.35, 4.4, t)]
    # shift so all coordinates are positive (the arena grid starts at -0.5)
    dx, dy = 2.0, 2.0
    for w in walls:
        w.x0 += dx
        w.x1 += dx
        w.y0 += dy
        w.y1 += dy
    a = Arena(W=8.0, H=10.0, y_band=0.0, y_unknown=99, x_known=99, door=(0, 0), walls=walls, nets=[],
              pillars=np.zeros((0, 4)), targets=[], zones=_zones(), prior_walls=walls,
              marker=dict(cfg.arena.marker), pillar_base_h=0.15, wall_h=2.0)
    return a.finalize(), np.array([dx, dy])


def fly_rectangle(cfg, method="nanoslam", seed=0, length=4.0, width=2.5, speed=0.3, hold=3.0):
    cfg = copy.deepcopy(cfg)
    cfg.seed = seed
    cfg.drone.placement_pos_sigma = 0.0
    cfg.drone.placement_yaw_sigma_deg = 0.0
    arena, off = lab_room(cfg)
    rng = np.random.default_rng(seed + 12345)
    start = np.array([[off[0], off[1], math.pi / 2]])      # nose along +y ("forward")
    sw = Swarm(cfg, arena, start, rng)
    tof = ToFRing(cfg)
    ctx = LocContext(cfg, arena, tof)
    loc = make_localiser(method, 0, cfg, ctx, start[0])
    # corners: forward (+y) by length, then right (+x) by width, back, home
    c0 = start[0, :2]
    corners = [c0 + [0, length], c0 + [width, length], c0 + [width, 0], c0.copy()]
    dt = cfg.sim.dt
    tof_dt = 1 / cfg.sim.tof_hz
    sw.command_takeoff(0)
    t = 0.0
    next_tof = 0.0
    k = 0
    seg_start = None
    hold_until = None
    sp = c0.copy()
    landed = False
    while t < 200:
        if sw.phase[0] == AIR:
            if seg_start is None:
                seg_start = (t, sp.copy())
                if hold_until is None:
                    hold_until = t + hold
            if t >= hold_until and k < len(corners):
                tgt = corners[k]
                v = tgt - sp
                d = np.linalg.norm(v)
                if d < 1e-3:
                    k += 1
                    hold_until = t + hold
                else:
                    step = min(d, speed * dt)
                    sp = sp + v / d * step
            elif k >= len(corners) and t >= hold_until:
                sw.command_land(0, "done")
            # setpoints are in the PX4 frame (the lab mission is flown on PX4 odometry)
            sw.set_setpoint_L(0, sp, math.pi / 2, speed + 0.1)
        sw.step(dt)
        t = sw.t
        if t >= next_tof:
            next_tof += tof_dt
            if sw.z[0] > 0.1:
                sc = tof.scan(arena, sw, np.array([0]), rng)
                odom = sw.odom_pose(0)
                loc.on_odom(t, odom)
                loc.on_scan(t, odom, sc["med"][0], sw.z[0])
        if sw.phase[0] == LANDED:
            landed = True
            break
    # final optimisation pass after landing (the firmware runs one)
    if hasattr(loc, "graph") and len(loc.graph) > 1:
        X = loc.graph.optimise(cfg.nanoslam.gn_iters)
        loc.graph.commit(X)
        kk = len(loc.graph) - 1
        loc.T_graph = G.compose(np.asarray(loc.graph.x[kk]), G.inverse(np.asarray(loc.graph.raw[kk])))
    odom = sw.odom_pose(0)
    est = loc.estimate(odom)
    true = sw.p[0]
    out = {"px4_err_cm": 100 * float(np.linalg.norm(odom[:2] - true)),
           "est_err_cm": 100 * float(np.linalg.norm(est[:2] - true)),
           "landed": landed, "t": round(t, 1)}
    if hasattr(loc, "stats") and "seq_try" in loc.stats:
        s = loc.stats
        out.update({"poses": s["poses"], "seq": f'{s["seq_ok"]}/{s["seq_try"]}', "loops": f'{s["loop_ok"]}/{s["loop_try"]}',
                    "seq_rate": s["seq_ok"] / max(s["seq_try"], 1), "loop_rate": s["loop_ok"] / max(s["loop_try"], 1)})
    return out


def run_calibration(cfg=None, n=20, method="nanoslam", verbose=True):
    cfg = cfg or make_config()
    rows = [fly_rectangle(cfg, method, seed=s) for s in range(n)]
    px4 = np.array([r["px4_err_cm"] for r in rows])
    est = np.array([r["est_err_cm"] for r in rows])
    summ = {"px4_median_cm": float(np.median(px4)), "px4_p10_p90_cm": (float(np.percentile(px4, 10)), float(np.percentile(px4, 90))),
            f"{method}_median_cm": float(np.median(est)), f"{method}_p10_p90_cm": (float(np.percentile(est, 10)), float(np.percentile(est, 90)))}
    if "seq_rate" in rows[0]:
        summ["seq_accept"] = float(np.mean([r["seq_rate"] for r in rows]))
        summ["loop_accept"] = float(np.mean([r["loop_rate"] for r in rows]))
        summ["poses"] = float(np.mean([r["poses"] for r in rows]))
    if verbose:
        print("Lab reference: PX4 5-31 cm (median ~15), NanoSLAM 2-6 cm, seq ICP 55-65 %, loops ~45-55 %")
        for k, v in summ.items():
            print(f"  {k}: {v}")
    return summ, rows
