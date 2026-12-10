"""Simulation loop: ties arena, swarm physics, sensors, localisation, radio and agents.

Multi-rate schedule (defaults): physics + PX4 30 Hz, ToF 15 Hz, camera 5 Hz,
decisions 5 Hz, radio scheduler 20 Hz. The run clock follows the booklet: the run
starts when any part of any drone leaves the Start Area and ends when all drones have
landed or 10 minutes have passed.
"""
from __future__ import annotations

import math
import time

import numpy as np

from . import arena as AR
from . import geometry as G
from .agent import Agent, MODE_CODES
from .comms import Network
from .config import Cfg
from .dynamics import AIR, CRASHED, LANDED, LANDING, TAKEOFF, WAIT, PHASE_NAMES, Swarm
from .loc import LocContext, make_localiser
from .mapping import Footprint, Knowledge, OCC
from .planning import GridPlanner
from .scoring import score, zone_for_count
from .sensors import UWB, Camera, ToFRing


class Simulation:
    def __init__(self, cfg: Cfg, arena=None):
        self.cfg = cfg
        ss = np.random.SeedSequence(int(cfg.seed) + 1)
        r_dyn, r_sens, r_comm, r_misc = (np.random.default_rng(s) for s in ss.spawn(4))
        self.rng_sens = r_sens
        self.rng_misc = r_misc
        self.arena = arena if arena is not None else AR.generate(cfg)
        N = int(cfg.swarm.n_drones)
        if not 10 <= N <= 25:
            print(f"warning: booklet requires 10-25 drones per run (got {N})")
        self.N = N
        starts = self._start_layout(N)
        self.swarm = Swarm(cfg, self.arena, starts, r_dyn)
        self.tof = ToFRing(cfg)
        self.cam = Camera(cfg, self.arena)
        self.footprint = Footprint(cfg, self.cam)
        self.uwb = UWB(cfg) if cfg.uwb.enabled else None
        self.ctx = LocContext(cfg, self.arena, self.tof)
        self.net = Network(cfg, self.arena, N, r_comm)
        kn0 = Knowledge(self.arena.W, self.arena.H, cfg.map.search_res)
        self.planner = GridPlanner(kn0.ny, kn0.nx, kn0.res, kn0.ox, kn0.oy)
        self.t = 0.0
        self.t_start = None
        self.t_deadline = cfg.sim.mission_time_s + 10.0     # refined at take-off
        self.events = []
        self._assign_roles()
        self.agents = []
        for i in range(N):
            loc = make_localiser(cfg.loc.method, i, cfg, self.ctx, starts[i])
            ag = Agent(i, self, self.roles[i], loc, self.regions[i])
            self.agents.append(ag)
        self._make_lanes()
        self.gcs = GCSAllocator(self) if cfg.tasks.allocation == "central" else None
        # truth coverage grid
        self.truth_kn = Knowledge(self.arena.W, self.arena.H, cfg.map.search_res)
        occ_fine = self.arena.occupancy(0.1)
        self.truth_occ = np.zeros((int(math.ceil((self.arena.H + 1) / 0.1)), int(math.ceil((self.arena.W + 1) / 0.1))), bool)
        self.truth_occ[5:5 + occ_fine.shape[0], 5:5 + occ_fine.shape[1]] = occ_fine
        self.frames = []
        self.loc_err = []
        self.wall_time = 0.0

    # ------------------------------------------------------------------ setup
    def _start_layout(self, N):
        c = self.cfg.swarm
        rows = int(c.start_rows)
        cols = int(math.ceil(N / rows))
        sp = c.start_spacing
        x_c = self.arena.x_known / 2
        poses = []
        for k in range(N):
            r, q = divmod(k, cols)
            x = x_c + (q - (cols - 1) / 2) * sp
            y = c.start_y0 - r * sp
            poses.append([x, y, math.pi / 2])
        return np.array(poses)

    def _assign_roles(self):
        cfg = self.cfg
        st = cfg.strategy
        N = self.N
        n_rep = int(min(cfg.tasks.n_reporters, 3, max(0, N - 1)))
        roles = ["searcher"] * N
        if st.name == "hybrid":
            n_exp = int(min(st.n_explorers, N - n_rep))
            for k in range(n_exp):
                roles[k] = "explorer"
        for k in range(n_rep):
            roles[N - 1 - k] = "reporter"
        self.roles = roles
        # take-off groups (max 2 simultaneous take-offs) [booklet 3.3.2]
        n2 = int(round(cfg.swarm.group2_frac * N))
        self.group = np.ones(N, int)
        order = [k for k in range(N) if roles[k] == "explorer"] + [k for k in range(N) if roles[k] == "searcher"] + \
                [k for k in range(N) if roles[k] == "reporter"]
        for k in order[N - n2:]:
            self.group[k] = 2
        g1 = np.nonzero(self.group == 1)[0]
        g2 = np.nonzero(self.group == 2)[0]
        spread = min(cfg.swarm.takeoff_spread_s, 9.5)
        self.takeoff_at = np.zeros(N)
        for grp, t0 in ((g1, 0.0), (g2, cfg.swarm.group2_time_s)):
            for m, k in enumerate(grp):
                self.takeoff_at[k] = t0 + (spread * m / max(len(grp) - 1, 1) if len(grp) > 1 else 0.0)
        self.regions = [None] * N

    def _make_lanes(self):
        cfg = self.cfg
        st = cfg.strategy
        a = self.arena
        sw_ids = [k for k in range(self.N) if self.roles[k] in ("searcher", "reporter")]
        if st.name not in ("hybrid", "sweep") or not sw_ids:
            return
        hw = self.footprint.half_width(cfg.nav.speed)
        spacing = max(0.4, st.lane_factor * 2 * hw)
        rects = []
        if st.name == "hybrid":
            n = len(sw_ids)
            w = a.x_known / n
            for k in range(n):
                rects.append((k * w, a.y_band, (k + 1) * w, a.y_unknown))
        else:
            A_k = a.x_known * (a.y_unknown - a.y_band)
            A_u = a.W * (a.H - a.y_unknown)
            n = len(sw_ids)
            n_u = int(round(n * A_u / (A_k + A_u)))
            n_k = n - n_u
            for k in range(n_k):
                w = a.x_known / n_k
                rects.append((k * w, a.y_band, (k + 1) * w, a.y_unknown))
            for k in range(n_u):
                w = a.W / n_u
                rects.append((k * w, a.y_unknown, (k + 1) * w, a.H))
        # nearest strips to the drones' start positions (left to right)
        sx = self.swarm.start_assumed[sw_ids, 0]
        order = np.argsort(sx)
        rk = sorted(range(len(rects)), key=lambda q: (rects[q][1] > a.y_band + 1, rects[q][0]))
        for m, idx in enumerate(order):
            ag = self.agents[sw_ids[idx]]
            ag.region = rects[rk[m % len(rects)]]
            ag.make_lanes(ag.region, spacing)
        self.lane_spacing = spacing

    def log_event(self, t, kind, i, data):
        self.events.append((round(t, 2), kind, int(i), data))

    # ------------------------------------------------------------------ main loop
    def run(self, max_t=None, progress=False):
        cfg = self.cfg
        s = cfg.sim
        dt = float(s.dt)
        sw = self.swarm
        N = self.N
        t_wall0 = time.time()
        next_tof = 0.0
        next_cam = 0.0
        next_dec = 0.0
        next_com = 0.0
        next_rep = 0.0
        next_err = 0.0
        next_map = 0.0
        next_uwb = 0.0
        tof_dt = 1.0 / s.tof_hz
        cam_dt = 1.0 / s.camera_hz
        dec_dt = 1.0 / s.decision_hz
        com_dt = 1.0 / s.comms_hz
        rep_dt = 1.0 / s.replay_hz if s.replay_hz > 0 else 1e9
        map_dt = 1.0 / 5.0
        hard_end = max_t if max_t is not None else (s.mission_time_s + float(np.max(self.takeoff_at)) + 60.0)
        while self.t < hard_end:
            t = self.t
            # take-offs
            for i in np.nonzero((sw.phase == WAIT) & (self.takeoff_at <= t))[0]:
                sw.command_takeoff(i)
                if self.agents[i].takeoff_t is None:
                    self.agents[i].takeoff_t = t
            sw.step(dt)
            self.t = sw.t
            t = self.t
            if self.t_start is None and sw.exited_start.any():
                self.t_start = t
                self.t_deadline = t + s.mission_time_s - 5.0
                self.log_event(t, "run_start", -1, None)
            # ToF + localisation
            if t >= next_tof:
                next_tof += tof_dt
                act = np.nonzero(sw.airborne & (sw.z > 0.1))[0]
                if len(act):
                    sc = self.tof.scan(self.arena, sw, act, self.rng_sens)
                    do_map = t >= next_map
                    for k, i in enumerate(act):
                        ag = self.agents[i]
                        odom = sw.odom_pose(i)
                        ag.loc.on_odom(t, odom)
                        ag.on_tof(t, sc["rowmin"][k], sc["med"][k], odom, sw.z[i])
                        if do_map:
                            ag.map_update(sc["med"][k])
                    if do_map:
                        next_map = t + map_dt
            # UWB
            if self.uwb is not None and t >= next_uwb:
                next_uwb += 1.0 / cfg.uwb.rate_hz
                landed_info = [(j, self.agents[j].landed_pos_est) for j in range(N)
                               if sw.phase[j] == LANDED and self.agents[j].landed_pos_est is not None]
                for i in np.nonzero(sw.airborne)[0]:
                    meas = self.uwb.measure(self.arena, sw, i, landed_info, self.rng_sens)
                    self.agents[i].loc.on_uwb(t, sw.odom_pose(i), meas, sw.z[i])
            # camera
            if cfg.camera.enabled and t >= next_cam:
                next_cam += cam_dt
                act = np.nonzero(sw.airborne & (sw.z > 0.2))[0]
                for (i, tid, rel, rh) in self.cam.detect(self.arena, sw, act, self.rng_sens):
                    self.agents[i].on_tag(t, tid, rel, rh)
                self._coverage_update(act)
            # radio
            if t >= next_com:
                next_com += com_dt
                self.net.step(t, com_dt, sw)
                for i in range(N):
                    for m in self.net.receive(i, t):
                        self.agents[i].on_msg(m, t)
                if self.gcs is not None:
                    for m in self.net.receive(self.net.gcs, t):
                        self.gcs.on_msg(m, t)
            # decisions
            if t >= next_dec:
                next_dec += dec_dt
                for ag in self.agents:
                    ag.decide(t)
                if self.gcs is not None:
                    self.gcs.tick(t)
            # metrics
            if t >= next_err:
                next_err += 1.0
                fl = np.nonzero(sw.phase == AIR)[0]
                for i in fl:
                    e = np.linalg.norm(self.agents[i].est[:2] - sw.p[i])
                    self.loc_err.append((t, int(i), float(e)))
            if s.record_replay and t >= next_rep:
                next_rep += rep_dt
                self._record_frame()
            # termination
            if self.t_start is not None:
                if t >= self.t_start + s.mission_time_s:
                    break
                if s.stop_when_all_landed and np.all((sw.phase == LANDED) | (sw.phase == CRASHED) | (sw.phase == WAIT)) \
                        and not np.any(sw.phase == WAIT):
                    break
            elif t > 120 and not sw.airborne.any():
                break
            if progress and int(t * 30) % (30 * 30) == 0:
                print(f"  t={t:6.1f}s  air={int(sw.airborne.sum()):2d}  landed={int((sw.phase == LANDED).sum()):2d}")
        self.wall_time = time.time() - t_wall0
        if s.record_replay:
            self._record_frame()
        return self.results()

    # ------------------------------------------------------------------ metrics
    def _coverage_update(self, act):
        """Truth coverage (true poses, true walls) and each drone's own belief."""
        sw = self.swarm
        for i in act:
            if sw.phase[i] != AIR:
                continue
            sp = float(np.linalg.norm(sw.v[i]))
            P = self.footprint.points(sp)
            if len(P) == 0:
                continue
            # truth
            Wt = sw.p[i] + G.rotate(P, sw.yaw[i])
            vis = _visible(Wt, sw.p[i], self.truth_occ, 0.1, -0.5, -0.5)
            self.truth_kn.mark_searched(Wt[vis])
            # belief (own estimate, own map)
            ag = self.agents[i]
            We = ag.est[:2] + G.rotate(P, ag.est[2])
            vis_b = _visible(We, ag.est[:2], ag.occ.L > 0.5, ag.occ.res, ag.occ.ox, ag.occ.oy)
            ag.kn.mark_searched(We[vis_b])

    def _record_frame(self):
        sw = self.swarm
        self.frames.append({
            "t": round(self.t, 2),
            "p": np.round(sw.p, 2).tolist(),
            "e": np.round(np.array([a.est[:2] for a in self.agents]), 2).tolist(),
            "y": np.round(sw.yaw, 2).tolist(),
            "ph": sw.phase.tolist(),
            "m": [MODE_CODES.get(a.mode, 1) for a in self.agents],
            "g": [None if a.goal is None else np.round(a.goal, 2).tolist() for a in self.agents],
            "b": np.round(sw.battery_frac(), 2).tolist(),
        })

    def results(self):
        cfg = self.cfg
        sw = self.swarm
        sc = score(self.arena, sw, cfg)
        a = self.arena
        t0 = self.t_start if self.t_start is not None else 0.0
        run_time = min(self.t - t0, cfg.sim.mission_time_s)
        crashes = {}
        for i in range(self.N):
            if sw.phase[i] == CRASHED:
                crashes[sw.crash_reason[i]] = crashes.get(sw.crash_reason[i], 0) + 1
        det = {}
        for (t, kind, i, data) in self.events:
            if kind == "detect" and data not in det:
                det[data] = t - t0
        tg = a.targets
        found = {tp: sum(1 for x in tg if x.type == tp and x.id in det) for tp in AR.TARGET_TYPES}
        total = {tp: sum(1 for x in tg if x.type == tp) for tp in AR.TARGET_TYPES}
        # searchable floor: known + unknown area, not inside walls
        kn = self.truth_kn
        X, Y = kn.X, kn.Y
        searchable = (X > 0.15) & (X < a.W - 0.15) & (Y > a.y_band) & (Y < a.H - 0.15) & ~((X >= a.x_known) & (Y < a.y_unknown))
        occ = a.occupancy(kn.res)
        occ_k = np.zeros_like(searchable)
        off = int(round(0.5 / kn.res))
        occ_k[off:off + occ.shape[0], off:off + occ.shape[1]] = occ[: occ_k.shape[0] - off, : occ_k.shape[1] - off]
        searchable &= ~occ_k
        cov = float(kn.searched[searchable].mean())
        cov_unknown = float(kn.searched[searchable & (Y > a.y_unknown)].mean())
        errs = np.array([e for (_, _, e) in self.loc_err]) if self.loc_err else np.zeros(1)
        # task landing accuracy
        land_ok, land_n, land_err = 0, 0, []
        for (t, kind, i, data) in self.events:
            if kind == "landed" and data:
                land_n += 1
                p = sw.p[i]
                good = False
                for tid in data:
                    tt = tg[tid]
                    d = np.linalg.norm(tt.p - p)
                    land_err.append(d)
                    if d <= 1.0 and a.los(p[None], tt.p[None])[0]:
                        good = True
                land_ok += int(good)
        rep = [d for (t, kind, i, d) in self.events if kind == "report"]
        rep_ids = [i for i in range(self.N) if self.roles[i] == "reporter"]
        rep_true_zone = [int(a.zone_index(sw.p[i][None], cfg.drone.radius)[0]) if sw.phase[i] == LANDED else -9 for i in rep_ids]
        n_true = sc["regular_rescued"] + sc["bonus_rescued"]
        out = {
            "seed": int(cfg.seed), "arena_seed": int(cfg.arena_seed),
            "score": sc["score"], "max_possible": sc["max_possible"],
            "rescue_points": sc["rescue_points"], "comms_link": int(sc["comms_link"]),
            "report_points": sc["report_points"],
            "regular_rescued": sc["regular_rescued"], "regular_total": sc["regular_total"],
            "bonus_rescued": sc["bonus_rescued"], "bonus_total": sc["bonus_total"],
            "fires_extinguished": sc["fires_extinguished"], "fires_total": sc["fires_total"],
            "victims_blocked_by_fire": sc["victims_blocked_by_fire"],
            "report_correct_drones": sc["report_correct_drones"], "report_wrong_drones": sc["report_wrong_drones"],
            "reported_count": rep[-1][0] if rep else -1, "true_rescued": n_true,
            "reporter_zones": str(rep_true_zone), "correct_zone": zone_for_count(n_true),
            "run_time_s": round(run_time, 1),
            "coverage": round(cov, 3), "coverage_unknown": round(cov_unknown, 3),
            "found_victims": found["regular"] + found["bonus"], "victims_total": total["regular"] + total["bonus"],
            "found_fires": found["fire"], "found_comms": found["comms"],
            "first_detect_s": round(min(det.values()), 1) if det else -1,
            "crashed": int((sw.phase == CRASHED).sum()), "crash_reasons": crashes,
            "landed": int((sw.phase == LANDED).sum()),
            "task_landings": land_n, "task_landings_ok": land_ok,
            "land_target_err_m": round(float(np.mean(land_err)), 3) if land_err else -1,
            "loc_err_mean_m": round(float(errs.mean()), 3), "loc_err_p95_m": round(float(np.percentile(errs, 95)), 3),
            "battery_landings": sum(1 for i in range(self.N) if "battery" in sw.land_reason[i]),
            "comms_pdr_beacon": round(self.net.pdr().get("beacon", 0.0), 3),
            "comms_latency_ms": round(1000 * self.net.stats["lat_sum"] / max(self.net.stats["lat_n"], 1), 1),
            "comms_airtime_frac": round(self.net.stats["airtime_s"] / max(self.t, 1e-6), 3),
            "wall_time_s": round(self.wall_time, 1),
        }
        nst = [ag.loc.stats for ag in self.agents if hasattr(ag.loc, "stats") and "seq_try" in ag.loc.stats]
        if nst:
            out["slam_seq_accept"] = round(sum(s["seq_ok"] for s in nst) / max(sum(s["seq_try"] for s in nst), 1), 3)
            out["slam_loop_accept"] = round(sum(s["loop_ok"] for s in nst) / max(sum(s["loop_try"] for s in nst), 1), 3)
            out["slam_graph_full_frac"] = round(np.mean([ag.loc.full for ag in self.agents if hasattr(ag.loc, "full")]), 3)
        return out


def _visible(Wpts, origin, occ, res, ox, oy, n=8):
    """Line of sight from origin to each point through an occupancy grid (bool (K,))."""
    s = np.linspace(0.15, 0.95, n)
    P = origin[None, None, :] + s[None, :, None] * (Wpts[:, None, :] - origin[None, None, :])
    j = np.clip(np.floor((P[..., 0] - ox) / res).astype(int), 0, occ.shape[1] - 1)
    i = np.clip(np.floor((P[..., 1] - oy) / res).astype(int), 0, occ.shape[0] - 1)
    return ~occ[i, j].any(axis=1)


class GCSAllocator:
    """Centralised allocation on the ground station (allowed: 'centralised or de-centralised
    fully autonomous control' [booklet 3]). It only knows what reached it by radio."""

    def __init__(self, sim):
        self.sim = sim
        self.targets = {}
        self.nbr = {}
        self.landed = {}
        self.assign = {}       # task -> (drone, t)
        self.next_t = 0.0

    def on_msg(self, m, t):
        p = m.payload
        if m.kind == "beacon":
            self.nbr[m.origin] = {"t": t, "pos": p["pos"], "mode": p["mode"], "task": p["task"]}
        elif m.kind == "target":
            self.targets[p["tid"]] = {"type": p["type"], "pos": np.asarray(p["pos"])}
        elif m.kind == "landed":
            self.landed[p["drone"]] = (np.asarray(p["pos"]), list(p["covers"]))

    def tick(self, t):
        if t < self.next_t:
            return
        self.next_t = t + 1.0
        sim = self.sim
        cov = set()
        for (_, c) in self.landed.values():
            cov.update(c)
        V = {k: d for k, d in self.targets.items() if d["type"] in ("regular", "bonus") and k not in cov}
        F = {k: d for k, d in self.targets.items() if d["type"] == "fire" and k not in cov}
        C = {k: d for k, d in self.targets.items() if d["type"] == "comms" and k not in cov}
        tasks = []
        for k, d in V.items():
            tasks.append((("v", k), 2.0 if d["type"] == "regular" else 4.0, d["pos"]))
        for k, d in F.items():
            val = sum(2.0 for v in V.values() if np.linalg.norm(v["pos"] - d["pos"]) <= 2.5)
            if val > 0:
                tasks.append((("f", k), val, d["pos"]))
        if len(C) >= 1:
            for k, d in C.items():
                tasks.append((("c", k), 3.0 if len(self.targets) else 1.0, d["pos"]))
        busy = {dr for (dr, tt) in self.assign.values()}
        free = [j for j, n in self.nbr.items() if t - n["t"] < 3.0 and n["mode"] == 1
                and sim.roles[j] != "reporter" and j not in busy and j not in self.landed]
        for key in list(self.assign):
            dr, tt = self.assign[key]
            if dr in self.landed or t - self.nbr.get(dr, {"t": -1e9})["t"] > 8.0:
                del self.assign[key]
        tasks.sort(key=lambda x: -x[1])
        for key, val, pos in tasks:
            if key in self.assign or not free:
                continue
            d = [np.linalg.norm(self.nbr[j]["pos"] - pos) for j in free]
            k = int(np.argmin(d))
            j = free.pop(k)
            self.assign[key] = (j, t)
            sim.net.send(sim.net.gcs, "assign", {"task": list(key), "drone": j}, 12, t)
