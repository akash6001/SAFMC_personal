"""Onboard mission logic of one drone (what would run on the ESP32-S3).

Everything here uses only information the real drone would have: its localisation
estimate, its own ToF/camera data, its maps and whatever arrived over the radio.

Roles
  explorer  searches the Unknown Search Area (coverage-frontier goals)
  searcher  sweeps an assigned strip of the Known Search Area (boustrophedon lanes),
            then joins coverage search anywhere
  reporter  searches like a searcher but never takes landing tasks; at the report time
            it lands in the reporting zone for the believed rescued count
Tasks (from tag detections): victim, fire (only if it blocks a known victim, or all),
comms terminal. Allocation: auction (time-discounted value, CBBA-style consensus on
highest bid with locks [Choi 2009; Johnson 2011]), nearest, finder_lands or central (GCS).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter

from . import geometry as G
from .dynamics import AIR, CRASHED, LANDED, LANDING, TAKEOFF, WAIT
from .mapping import FREE, OCC, UNKNOWN, Knowledge, OccGrid
from .planning import carrot_on_path, inter_drone, reactive
from .scoring import zone_for_count

MODE_CODES = {"wait": 0, "search": 1, "goto_task": 2, "approach": 3, "landing": 4, "landed": 5,
              "report": 6, "crashed": 7, "takeoff": 8, "hold": 9, "battery_land": 10, "end_land": 11}
VALUES = {"regular": 2.0, "bonus": 4.0}


class Agent:
    def __init__(self, i, sim, role, loc, region):
        self.i = i
        self.sim = sim
        self.cfg = sim.cfg
        self.role = role
        self.loc = loc
        self.region = region            # for searchers: rect (x0,y0,x1,y1); explorers: "unknown"
        a = sim.arena
        self.occ = OccGrid(a.W, a.H, self.cfg.map.res, self.cfg)
        self.kn = Knowledge(a.W, a.H, self.cfg.map.search_res)
        if self.cfg.map.use_prior:
            self.occ.seed_walls(a.prior_walls)
            self.kn.absorb_own(self.occ)
            self.kn.dirty_state[:] = False
        self.mode = "wait"
        self.est = sim.swarm.start_assumed[i].copy()
        self.targets = {}               # tid -> dict(type, pos, n, t, close)
        self.tag_hits = {}              # tid -> deque[t]
        self.winners = {}               # task -> (bid, drone, t)
        self.locks = {}                 # task -> drone
        self.done = {}                  # task -> drone
        self.landed = {}                # drone -> (pos, covers, t)
        self.landed_visual = {}         # drone -> landed after visual confirmation
        self.nbr = {}                   # j -> dict(t, pos, mode, goal, task)
        self.task = None                # dict(key, value, pos, partner, spot)
        self.my_bid = 0.0
        self.assigned_central = None
        self.path = None
        self.goal = None
        self.next_replan = 0.0
        self.cost_cache_t = -1e9
        self.cost = None
        self.blocked = None
        self.dist = None
        self.lanes = []
        self.lane_k = 0
        self.rowmin = None
        self.blocked_since = None
        self.approach_t = None
        self.last_beacon = -1e9
        self.last_share = 0.0
        self.last_bid_tx = -1e9
        self.last_landed_tx = -1e9
        self.out_msgs = deque()
        self.report_zone = None
        self.report_slot = None
        self.wf_state = "forward"
        self.wf_side = 1 if (i % 2 == 0) else -1
        self.wf_pref = None
        self.wf_since = 0.0
        self.goal_kind = None
        self.goal_t = 0.0
        self.stuck_goals = deque(maxlen=12)
        self.land_target_pos = None
        self.landed_covers = []
        self.landed_pos_est = None
        self.takeoff_t = None
        self.search_done = False
        self.repeat = []               # (t_next, kind, payload, size, n_left)
        self.claim_history = []

    # ================================================================ messages
    def on_msg(self, m, t):
        k, p = m.kind, m.payload
        if k == "beacon":
            self.nbr[m.origin] = {"t": t, "pos": p["pos"], "mode": p["mode"], "goal": p["goal"], "task": p["task"]}
        elif k == "target":
            self._merge_target(p["tid"], p["type"], np.asarray(p["pos"]), p["n"], t, close=False)
        elif k == "bid":
            self._on_bid(tuple(p["task"]), p["bid"], p["drone"], t)
        elif k == "lock":
            key = tuple(p["task"])
            self.locks[key] = p["drone"]
            if self.task is not None and self.task["key"] == key and p["drone"] != self.i and self.mode != "approach":
                self._drop_task()
        elif k == "landed":
            self.landed[p["drone"]] = (np.asarray(p["pos"]), list(p["covers"]), t)
            self.landed_visual[p["drone"]] = bool(p.get("visual", False))
            for tid in p["covers"]:
                for key in (("v", tid), ("f", tid), ("c", tid)):
                    self.done[key] = p["drone"]
            if p.get("task") is not None:
                self.done[tuple(p["task"])] = p["drone"]
            if self.task is not None and self.task["key"] in self.done and self.mode in ("goto_task",):
                self._drop_task()
        elif k == "map":
            self.kn.merge_delta(*p["delta"])
        elif k == "keyframe":
            self.loc.on_keyframe_msg(p, self.sim.swarm.odom_pose(self.i))
        elif k == "assign":
            if p["drone"] == self.i:
                self.assigned_central = p
            else:
                key = tuple(p["task"])
                self.locks[key] = p["drone"]
                if self.task is not None and self.task["key"] == key:
                    self._drop_task()

    def _on_bid(self, key, bid, drone, t):
        w = self.winners.get(key)
        if w is None or drone == w[1] or bid > w[0] + 1e-9 or (abs(bid - w[0]) < 1e-9 and drone < w[1]):
            self.winners[key] = (bid, drone, t)
            if self.task is not None and self.task["key"] == key and drone != self.i and self.mode == "goto_task":
                if key not in self.locks or self.locks[key] != self.i:
                    self._drop_task()

    def _merge_target(self, tid, tp, pos, n, t, close):
        d = self.targets.get(tid)
        if d is None:
            self.targets[tid] = {"type": tp, "pos": pos.copy(), "n": n, "t": t, "close": close}
            return True
        if close and not d["close"]:
            d["pos"] = pos.copy()
            d["n"] = n
            d["close"] = True
        elif close == d["close"]:
            w = n / (d["n"] + n)
            d["pos"] = (1 - w) * d["pos"] + w * pos
            d["n"] = min(d["n"] + n, 50)
        d["t"] = t
        return False

    def send(self, kind, payload, size, repeats=1, t=0.0):
        self.sim.net.send(self.i, kind, payload, size, t)
        if repeats > 1:
            self.repeat.append([t + 0.7, kind, payload, size, repeats - 1])

    def _flush_repeats(self, t):
        keep = []
        for r in self.repeat:
            if t >= r[0]:
                # re-send as a fresh message (new sequence number)
                self.sim.net.send(self.i, r[1], r[2], r[3], t)
                r[4] -= 1
                r[0] = t + 0.9
            if r[4] > 0:
                keep.append(r)
        self.repeat = keep

    # ================================================================ sensing hooks
    def on_tof(self, t, scan_row, scan_med, odom, alt):
        self.rowmin = scan_row
        self.loc.on_scan(t, odom, scan_med, alt)
        self.est = self.loc.estimate(odom)

    def map_update(self, med):
        cr = self.cfg.tof.slam_cutoff if self.cfg.map.clear_no_target else None
        ne = None
        if self.cfg.map.filter_teammates:
            nb = [n["pos"] for j, n in self.nbr.items() if self.sim.t - n["t"] < 1.5]
            if nb:
                ang = self.est[2] + self.sim.tof.beam_ang
                ok = np.isfinite(med)
                E = self.est[:2] + np.column_stack([np.cos(ang), np.sin(ang)]) * np.where(ok, med, 0)[:, None]
                d = np.min(np.linalg.norm(E[:, None, :] - np.array(nb)[None], axis=2), axis=1)
                ne = ok & (d < 0.4)
        self.occ.update(self.est, self.sim.tof.beam_ang, med, cr, no_endpoint=ne)

    def on_tag(self, t, tid, rel_b, rng_h):
        """Camera detection: confirm, then estimate world position from own pose."""
        q = self.tag_hits.setdefault(tid, deque(maxlen=10))
        q.append(t)
        c = self.cfg.camera
        recent = [x for x in q if x >= t - c.confirm_window_s]
        if len(recent) < c.confirm_n:
            return
        est = self.est
        pos = est[:2] + G.rotate(rel_b, est[2])
        tp = self.sim.arena.targets[tid].type     # tag ID encodes the marker type
        close = rng_h < 1.0
        new = self._merge_target(tid, tp, pos, 1 if not close else 3, t, close)
        d = self.targets[tid]
        if new:
            self.sim.log_event(t, "detect", self.i, tid)
            self.send("target", {"tid": tid, "type": tp, "pos": d["pos"].copy(), "n": d["n"]}, 18,
                      repeats=self.cfg.comms.msg_repeats, t=t)
            if self.cfg.tasks.allocation == "finder_lands" and self._may_land():
                key = self._task_key(tid, tp)
                if key and key not in self.done and key not in self.locks and self.task is None:
                    tk = self._make_task(key, t)
                    if tk is not None:
                        self._claim(tk, 1.0, t, lock=True)

    # ================================================================ main tick
    def decide(self, t):
        sw = self.sim.swarm
        i = self.i
        ph = sw.phase[i]
        self._flush_repeats(t)
        if ph == WAIT:
            self.mode = "wait"
            return
        odom = sw.odom_pose(i)
        if ph == CRASHED:
            self.mode = "crashed"
            return
        if ph == LANDED:
            if self.mode != "landed":
                self._on_landed(t)
            if t - self.last_landed_tx > 3.0:
                self._tx_landed(t)
            self.mode = "landed"
            return
        self.est = self.loc.estimate(odom)
        if t - self.last_beacon >= 1.0 / self.cfg.comms.beacon_hz:
            self._beacon(t)
        if ph == TAKEOFF:
            self.mode = "takeoff"
            if self.takeoff_t is None:
                self.takeoff_t = t
            return
        if ph == LANDING:
            return
        # ---------------- AIR
        if t - self.last_share >= self.cfg.map.share_period_s:
            self._share_map(t)
        if self._battery_or_deadline(t):
            return
        if self.role == "reporter" and t >= self._report_time():
            if self._do_report(t):
                return
        if self.mode == "approach":
            self._approach(t)
            return
        if self._may_land():
            self._allocate(t)
        if self.task is not None:
            self.mode = "goto_task"
            spot = self.task["spot"]
            if np.linalg.norm(self.est[:2] - spot) < self.cfg.tasks.lock_dist_m and self.locks.get(self.task["key"]) != self.i:
                self.locks[self.task["key"]] = self.i
                self.send("lock", {"task": list(self.task["key"]), "drone": self.i}, 10,
                          repeats=self.cfg.comms.msg_repeats, t=t)
            if np.linalg.norm(self.est[:2] - spot) < 0.25:
                self.mode = "approach"
                self.approach_t = t
                self._approach(t)
                return
            self._fly_to(spot, t, self.cfg.nav.transit_speed, face=self.task["pos"] if np.linalg.norm(self.est[:2] - spot) < 1.2 else None)
            return
        self.mode = "search"
        self._search(t)

    # ================================================================ roles / search
    def _may_land(self):
        if self.role == "reporter":
            return False
        if self.role == "explorer" and not self.cfg.strategy.explorers_can_land:
            return False
        if self.role == "explorer":
            flying = sum(1 for j, n in self.nbr.items() if n["mode"] in (1, 2) and self.sim.roles[j] == "explorer"
                         and self.sim.t - n["t"] < 3.0)
            if flying + 1 <= self.cfg.strategy.min_explorers_flying and not self.search_done:
                return False
        return True

    def _search(self, t):
        st = self.cfg.strategy
        if st.name == "wallfollow":
            self._wallfollow(t)
            return
        if self.role in ("searcher", "reporter") and self.lanes and self.lane_k < len(self.lanes) and st.name in ("hybrid", "sweep"):
            wp = self.lanes[self.lane_k]
            if np.linalg.norm(self.est[:2] - wp) < self.cfg.nav.goal_tol + 0.1:
                self.lane_k += 1
                self.path = None
                return
            ok = self._fly_to(wp, t, self.cfg.nav.speed)
            if not ok:
                self.lane_k += 1
                self.path = None
            return
        region = "unknown" if (self.role == "explorer" and not self.search_done) else "all"
        self._coverage(t, region)

    def _region_mask(self, region):
        kn = self.kn
        a = self.sim.arena
        X, Y = kn.X, kn.Y
        inside = (X > 0.15) & (X < a.W - 0.15) & (Y > a.y_band + 0.15) & (Y < a.H - 0.15)
        vra = (X >= a.x_known) & (Y < a.y_unknown)
        m = inside & ~vra
        if region == "unknown":
            m &= Y > a.y_unknown + 0.1
        elif region == "known":
            m &= Y < a.y_unknown - 0.1
        return m

    def _coverage(self, t, region):
        """Coverage-frontier goal: maximise unsearched floor near the goal per travel cost."""
        need_new = (self.goal is None or self.goal_kind != "cov" or self.path is None
                    or np.linalg.norm(self.est[:2] - self.goal) < self.cfg.nav.goal_tol + 0.15
                    or t - self.goal_t > 25.0)
        if not need_new and self.kn.searched[self.kn.cell(self.goal[None])][0]:
            # goal already searched (by us or a teammate): pick another unless area around still unsearched
            need_new = self._gain_at(self.goal) < 3
        if need_new:
            g = self._pick_cov_goal(t, region)
            if g is None:
                if self._region_gain_left(region) < 3:
                    if region == "unknown":
                        self.search_done = True
                        g = self._pick_cov_goal(t, "all")
                    elif self._region_gain_left("all") < 3:
                        self.search_done = True
                if g is None:
                    # something left but unreachable right now: head for the doorway / hold
                    if region == "unknown" and self.est[1] < self.sim.arena.y_unknown:
                        g = self.sim.arena.doorway_center() + np.array([0.0, 0.8])
                    else:
                        self._hold(t)
                        return
            self.goal = g
            self.goal_kind = "cov"
            self.goal_t = t
            self.path = None
        ok = self._fly_to(self.goal, t, self.cfg.nav.speed)
        if not ok:
            self.stuck_goals.append(self.goal.copy())
            self.goal = None

    def _gain_map(self, region):
        kn = self.kn
        occ = kn.state == OCC
        mask = self._region_mask(region)
        uns = (~kn.searched) & (~occ) & mask
        r_fp = max(0.3, self.sim.footprint.radius(self.cfg.nav.speed))
        k = max(3, int(round(2 * r_fp / kn.res)) | 1)
        gain = uniform_filter(uns.astype(float), size=k, mode="constant") * k * k
        unk = (kn.state == UNKNOWN) & mask
        k2 = int(round(2.0 / kn.res)) | 1
        gain += 0.25 * uniform_filter(unk.astype(float), size=k2, mode="constant") * k2 * k2 / 4
        return gain

    def _region_gain_left(self, region):
        kn = self.kn
        uns = (~kn.searched) & (kn.state != OCC) & self._region_mask(region)
        return int(uns.sum())

    def _gain_at(self, p):
        i, j = self.kn.cell(np.asarray(p)[None])
        g = self._gain_map("all")
        return float(g[i[0], j[0]])

    def _pick_cov_goal(self, t, region):
        st = self.cfg.strategy
        kn = self.kn
        gain = self._gain_map(region)
        self._ensure_dist(t, force=True)
        if self.dist is None:
            return None
        step = max(1, int(round(st.goal_spacing / kn.res)))
        mask = np.zeros_like(gain, bool)
        mask[::step, ::step] = True
        mask &= self._region_mask(region) & np.isfinite(self.dist) & (gain >= 3)
        mask &= ~self.blocked
        if not mask.any():
            return None
        g = np.where(mask, gain, 0.0)
        # teammate goals / positions: utility discount (Burgard et al. 2005)
        pen = np.ones_like(g)
        R = st.teammate_penalty_m
        for j, n in self.nbr.items():
            if self.sim.t - n["t"] > 3.0 or n["mode"] in (5, 7):
                continue
            for p in (n["goal"], n["pos"]):
                if p is None:
                    continue
                d2 = (kn.X - p[0]) ** 2 + (kn.Y - p[1]) ** 2
                pen = np.where(d2 < R * R, pen * 0.3, pen)
        for p in self.stuck_goals:
            d2 = (kn.X - p[0]) ** 2 + (kn.Y - p[1]) ** 2
            pen = np.where(d2 < 0.36, 0.0, pen)
        util = g * pen / (1.0 + st.cost_weight * self.dist)
        util[~mask] = -1
        k = int(np.argmax(util))
        if util.ravel()[k] <= 0:
            return None
        ii, jj = divmod(k, kn.nx)
        return kn.center([ii], [jj])[0]

    def make_lanes(self, rect, spacing):
        x0, y0, x1, y1 = rect
        a = self.sim.arena
        lanes = []
        xs = np.arange(x0 + spacing / 2, x1 - 1e-6, spacing)
        if len(xs) == 0:
            xs = np.array([(x0 + x1) / 2])
        flip = False
        for x in xs:
            ys = np.arange(y0 + 0.35, y1 - 0.35 + 1e-6, 0.8)
            if flip:
                ys = ys[::-1]
            pts = np.column_stack([np.full(len(ys), x), ys])
            pts = pts[(pts[:, 0] > 0.6) & (pts[:, 0] < a.W - 0.6) & (pts[:, 1] < a.H - 0.6)]
            # drop waypoints the prior map says are inside/near walls
            if a.prior_walls:
                from .geometry import point_segment_dist
                segs = np.array([w.seg() for w in a.prior_walls])
                d = point_segment_dist(pts, segs).min(axis=1)
                pts = pts[d > 0.45]
            lanes.extend(list(pts))
            flip = not flip
        self.lanes = lanes
        self.lane_k = 0

    def _hold(self, t):
        """Hover at a fixed point (set on entry) so turbulence does not random-walk the drone."""
        if getattr(self, "hold_pt", None) is None or np.linalg.norm(self.hold_pt - self.est[:2]) > 1.0:
            self.hold_pt = self.est[:2].copy()
        self._send_setpoint(self.hold_pt, None, 0.2)

    # ---------------------------------------------------------------- wall following (SGBA-like)
    def _wallfollow(self, t):
        st = self.cfg.strategy
        pos = self.est[:2]
        yaw = self.est[2]
        if self.wf_pref is None:
            self.wf_pref = math.radians(30 + (self.i * 137.5) % 120)   # spread preferred headings
        r = self.rowmin
        if r is None:
            self._send_setpoint(pos + 0.5 * np.array([math.cos(self.wf_pref), math.sin(self.wf_pref)]), self.wf_pref, self.cfg.nav.speed)
            return
        ang = yaw + self.sim.tof.beam_ang
        dirs = np.column_stack([np.cos(ang), np.sin(ang)])
        rr = np.where(np.isfinite(r), r, 9.0)

        def free_dir(th, rng_):
            c = dirs @ np.array([math.cos(th), math.sin(th)])
            sel = c > math.cos(math.radians(25))
            return (rr[sel].min() if sel.any() else 9.0) > rng_

        d = st.wf_dist
        if self.wf_state == "forward":
            if not free_dir(self.wf_pref, d + 0.25):
                self.wf_state = "follow"
                self.wf_since = t
            else:
                tgt = pos + 0.8 * np.array([math.cos(self.wf_pref), math.sin(self.wf_pref)])
                self._send_setpoint(tgt, self.wf_pref, self.cfg.nav.speed)
                return
        # follow the wall on side wf_side (+1 = wall on the right)
        side_dirs = dirs
        close = rr < 1.5
        if not close.any():
            self.wf_state = "forward"
            return
        k = int(np.argmin(rr))
        wall_dir = side_dirs[k]
        tang = np.array([-wall_dir[1], wall_dir[0]]) * self.wf_side
        err = rr[k] - d
        move = tang * 0.8 + wall_dir * np.clip(err, -0.3, 0.3)
        th = math.atan2(move[1], move[0])
        if not free_dir(th, 0.45):
            self.wf_side *= -1 if t - self.wf_since > 8 else 1
            tang = -tang
            move = tang * 0.8
            th = math.atan2(move[1], move[0])
        self._send_setpoint(pos + move, th, self.cfg.nav.speed)
        if t - self.wf_since > 3.0 and free_dir(self.wf_pref, 1.5):
            self.wf_state = "forward"
        if t - self.wf_since > 40:
            self.wf_pref = (self.wf_pref + math.radians(97)) % (2 * math.pi)
            self.wf_since = t

    # ================================================================ tasks
    def _task_key(self, tid, tp):
        if tp in ("regular", "bonus"):
            return ("v", tid)
        if tp == "fire":
            return ("f", tid)
        if tp == "comms":
            return ("c", tid)
        return None

    def _covered_tids(self):
        cov = set()
        for (pos, covers, tt) in self.landed.values():
            cov.update(covers)
        if self.landed_covers:
            cov.update(self.landed_covers)
        return cov

    def _searched_frac(self, p, R):
        kn = self.kn
        d2 = (kn.X - p[0]) ** 2 + (kn.Y - p[1]) ** 2
        m = (d2 <= R * R) & (kn.state != OCC) & self._region_mask("all")
        if not m.any():
            return 1.0
        return float(kn.searched[m].mean())

    def open_tasks(self, t):
        cfgt = self.cfg.tasks
        cov = self._covered_tids()
        V = {tid: d for tid, d in self.targets.items() if d["type"] in ("regular", "bonus")}
        F = {tid: d for tid, d in self.targets.items() if d["type"] == "fire"}
        C = {tid: d for tid, d in self.targets.items() if d["type"] == "comms"}
        tasks = []
        exp_score = sum(VALUES[d["type"]] for d in V.values())
        combo_fires = set()
        late = t >= self._report_time() - 90
        for tid, d in V.items():
            if tid in cov:
                continue
            near = [(f, np.linalg.norm(fd["pos"] - d["pos"])) for f, fd in F.items() if np.linalg.norm(fd["pos"] - d["pos"]) <= cfgt.fire_check_radius]
            partner = None
            for f, dist in sorted(near, key=lambda x: x[1]):
                if f not in cov and dist <= 1.75:
                    partner = f
                    combo_fires.add(f)
                    break
            if cfgt.require_area_explored_for_victim and not late:
                if self._searched_frac(d["pos"], cfgt.fire_check_radius) < cfgt.explored_frac_needed:
                    continue
            tasks.append({"key": ("v", tid), "value": VALUES[d["type"]], "pos": d["pos"], "partner": partner})
        for f, fd in F.items():
            if f in cov or f in combo_fires:
                continue
            blocked = [tid for tid, d in V.items() if np.linalg.norm(fd["pos"] - d["pos"]) <= cfgt.fire_check_radius]
            val = sum(VALUES[V[v]["type"]] for v in blocked)
            if cfgt.extinguish_policy == "all":
                val = max(val, 1.0)
            if val > 0:
                tasks.append({"key": ("f", f), "value": val, "pos": fd["pos"], "partner": None})
        if cfgt.comms_link:
            for c, cd in C.items():
                if c in cov:
                    continue
                both = len(C) == 2
                val = (0.25 * max(exp_score, 4.0) + 1.0) if both else 0.8
                tasks.append({"key": ("c", c), "value": val, "pos": cd["pos"], "partner": None})
        return tasks

    def _make_task(self, key, t):
        for tk in self.open_tasks(t):
            if tk["key"] == key:
                spot = self.landing_spot(tk)
                if spot is None:
                    return None
                tk["spot"] = spot
                return tk
        return None

    def _travel(self, p):
        sp = self.cfg.nav.transit_speed
        if self.dist is not None:
            i, j = self.kn.cell(np.asarray(p)[None])
            d = self.dist[i[0], j[0]]
            if np.isfinite(d):
                return d / sp
        return 1.4 * float(np.linalg.norm(np.asarray(p) - self.est[:2])) / sp

    def _allocate(self, t):
        cfgt = self.cfg.tasks
        meth = cfgt.allocation
        if meth == "central":
            a = self.assigned_central
            if a is not None and (self.task is None or tuple(a["task"]) != self.task["key"]):
                key = tuple(a["task"])
                if key not in self.done:
                    tk = self._make_task(key, t)
                    if tk is not None:
                        self.task = tk
                        self.goal = None
                        self.path = None
                self.assigned_central = None
            return
        if meth == "finder_lands":
            return
        if self.task is not None and self.task["key"] in self.done:
            self._drop_task()
        if self.task is not None and self.locks.get(self.task["key"]) == self.i:
            return   # committed
        tasks = self.open_tasks(t)
        if not tasks:
            if self.task is not None:
                self._drop_task()
            return
        self._ensure_dist(t)
        best, best_bid = None, 0.0
        cur_bid = 0.0
        for tk in tasks:
            key = tk["key"]
            if key in self.done:
                continue
            lk = self.locks.get(key)
            if lk is not None and lk != self.i:
                if self._fresh(lk, t):
                    continue
            tt = self._travel(tk["pos"])
            if meth == "nearest":
                bid = 1.0 / (1.0 + tt)
            else:
                bid = tk["value"] * math.exp(-tt / cfgt.time_discount_s)
            bid += 1e-6 * (self.sim.N - self.i)
            if self.task is not None and key == self.task["key"]:
                cur_bid = bid
            w = self.winners.get(key)
            can = (w is None or w[1] == self.i or bid > w[0] + 1e-9
                   or (t - w[2] > cfgt.claim_timeout_s and not self._fresh(w[1], t)))
            if can and bid > best_bid:
                best, best_bid = tk, bid
        if best is None:
            if self.task is not None and self.winners.get(self.task["key"], (0, self.i))[1] != self.i:
                self._drop_task()
            return
        if self.task is not None and best["key"] != self.task["key"] and best_bid < 1.2 * cur_bid:
            best, best_bid = None, cur_bid
        if best is not None and (self.task is None or best["key"] != self.task["key"]):
            spot = self.landing_spot(best)
            if spot is None:
                return
            best["spot"] = spot
            self._claim(best, best_bid, t)
        elif self.task is not None and t - self.last_bid_tx > 2.0:
            self.send("bid", {"task": list(self.task["key"]), "bid": self.my_bid, "drone": self.i}, 14, t=t)
            self.last_bid_tx = t

    def _fresh(self, j, t):
        n = self.nbr.get(j)
        return n is not None and t - n["t"] < self.cfg.tasks.claim_timeout_s

    def _claim(self, tk, bid, t, lock=False):
        if self.task is not None:
            self._drop_task(silent=True)
        self.task = tk
        self.my_bid = bid
        self.winners[tk["key"]] = (bid, self.i, t)
        self.send("bid", {"task": list(tk["key"]), "bid": bid, "drone": self.i}, 14, t=t)
        self.last_bid_tx = t
        if lock:
            self.locks[tk["key"]] = self.i
            self.send("lock", {"task": list(tk["key"]), "drone": self.i}, 10, repeats=self.cfg.comms.msg_repeats, t=t)
        self.goal = None
        self.path = None
        self.claim_history.append((t, tk["key"]))

    def _drop_task(self, silent=False):
        if self.task is not None:
            key = self.task["key"]
            w = self.winners.get(key)
            if w is not None and w[1] == self.i:
                del self.winners[key]
            if self.locks.get(key) == self.i:
                del self.locks[key]
        self.task = None
        self.path = None
        self.goal = None
        if self.mode in ("goto_task", "approach"):
            self.mode = "search"

    def landing_spot(self, tk):
        """Spot <= land_offset from the target (and within 1 m of a fire partner), clear of
        walls in the drone's own map, with line of sight, away from other drones/markers."""
        cfgt = self.cfg.tasks
        q = np.asarray(tk["pos"])
        partner = tk.get("partner")
        rd = self.cfg.drone.radius
        cands = []
        ang = np.linspace(0, 2 * math.pi, 24, endpoint=False)
        if partner is not None:
            f = self.targets[partner]["pos"]
            mid = (q + f) / 2
            for r in (0.0, 0.2, 0.35, 0.5):
                cands.append(mid + r * np.column_stack([np.cos(ang), np.sin(ang)]))
            C = np.vstack(cands)
            C = C[(np.linalg.norm(C - q, axis=1) <= 0.85) & (np.linalg.norm(C - f, axis=1) <= 0.85)]
        else:
            for r in (cfgt.land_offset_m - 0.1, cfgt.land_offset_m, cfgt.land_offset_m + 0.15):
                cands.append(q + max(r, 0.3) * np.column_stack([np.cos(ang), np.sin(ang)]))
            C = np.vstack(cands)
        if len(C) == 0:
            return None
        # own-map clearance and LOS
        g = self.occ
        win = 1.8
        x0, y0 = q[0] - win, q[1] - win
        i0, j0 = g.cell(np.array([[x0, y0]]))
        i0, j0 = max(0, i0[0]), max(0, j0[0])
        n = int(2 * win / g.res) + 2
        sub = g.L[i0:i0 + n, j0:j0 + n] > 0.5
        ok = np.ones(len(C), bool)
        if sub.any():
            dt = distance_transform_edt(~sub) * g.res
            ci, cj = g.cell(C)
            ii, jj = np.clip(ci - i0, 0, sub.shape[0] - 1), np.clip(cj - j0, 0, sub.shape[1] - 1)
            ok &= dt[ii, jj] >= rd + 0.12
            # LOS: sample the segment
            for k in np.nonzero(ok)[0]:
                s = np.linspace(0, 1, 12)[1:-1]
                P = C[k][None] + s[:, None] * (q - C[k])[None]
                pi, pj = g.cell(P)
                pi, pj = np.clip(pi - i0, 0, sub.shape[0] - 1), np.clip(pj - j0, 0, sub.shape[1] - 1)
                if sub[pi, pj].any():
                    ok[k] = False
        # other landed drones / markers / reporting zones
        others = [v[0] for v in self.landed.values()]
        if others:
            O = np.array(others)
            ok &= np.min(np.linalg.norm(C[:, None, :] - O[None], axis=2), axis=1) >= 2 * rd + 0.15
        mk = [d["pos"] for tid, d in self.targets.items()]
        if mk:
            M = np.array(mk)
            ok &= np.min(np.linalg.norm(C[:, None, :] - M[None], axis=2), axis=1) >= 0.32
        zi = self.sim.arena.zone_index(C, -0.3)
        ok &= zi < 0
        if not ok.any():
            return None
        C = C[ok]
        d_me = np.linalg.norm(C - self.est[:2], axis=1)
        k = int(np.argmin(d_me + 0.5 * np.abs(np.linalg.norm(C - q, axis=1) - cfgt.land_offset_m)))
        return C[k]

    def _approach(self, t):
        """Hover at the landing spot facing the target; visual mode refines the spot."""
        cfgt = self.cfg.tasks
        tk = self.task
        if tk is None:
            self.mode = "search"
            return
        tid = tk["key"][1]
        spot = tk["spot"]
        if cfgt.landing_mode == "visual":
            hits = self.tag_hits.get(tid)
            fresh = hits is not None and len(hits) and hits[-1] > t - 0.6
            if fresh and self.targets.get(tid, {}).get("close"):
                newtk = dict(tk)
                newtk["pos"] = self.targets[tid]["pos"]
                if tk.get("partner") is not None:
                    newtk["partner"] = tk["partner"]
                ns = self.landing_spot(newtk)
                if ns is not None and np.linalg.norm(ns - spot) > 0.12:
                    tk["spot"] = ns
                    tk["pos"] = newtk["pos"]
                    spot = ns
                    self.approach_t = t
            near = np.linalg.norm(self.est[:2] - spot) < 0.15
            if near and fresh and t - self.approach_t >= cfgt.land_hover_s:
                self._land(t, "task")
                return
            if t - self.approach_t > cfgt.visual_search_s:
                self._land(t, "task-blind")
                return
            # face the target to keep it in view; small search if not seen
            face = tk["pos"]
            if not fresh and t - self.approach_t > 2.0:
                wob = 0.6 * math.sin((t - self.approach_t) * 1.2)
                dirv = np.asarray(face) - self.est[:2]
                th = math.atan2(dirv[1], dirv[0]) + wob
                self._send_setpoint(spot, th, 0.25)
                return
            self._fly_to(spot, t, 0.3, face=face, direct=True)
        else:
            if np.linalg.norm(self.est[:2] - spot) < 0.15 and t - self.approach_t >= cfgt.land_hover_s:
                self._land(t, "task")
                return
            if t - self.approach_t > 8.0:
                self._land(t, "task")
                return
            self._fly_to(spot, t, 0.3, face=tk["pos"], direct=True)

    def _land(self, t, reason):
        self.sim.swarm.command_land(self.i, reason)
        self.mode = "landing"
        self.land_target_pos = self.est[:2].copy()

    def _on_landed(self, t):
        """Decide which targets we believe we cover (own estimate) and announce."""
        est = self.est[:2]
        covers = []
        for tid, d in self.targets.items():
            if np.linalg.norm(d["pos"] - est) <= 0.95:
                covers.append(tid)
        self.landed_covers = covers
        self.landed_pos_est = est.copy()
        self.sim.log_event(t, "landed", self.i, covers)
        self._tx_landed(t)

    def _tx_landed(self, t):
        if self.landed_pos_est is None:
            self.landed_pos_est = self.est[:2].copy()
        key = list(self.task["key"]) if self.task is not None else None
        vis = self.sim.swarm.land_reason[self.i] == "task"
        self.send("landed", {"drone": self.i, "pos": self.landed_pos_est.copy(), "covers": list(self.landed_covers), "task": key,
                             "visual": vis}, 12 + 2 * len(self.landed_covers), t=t)
        self.last_landed_tx = t

    # ================================================================ reporting / battery
    def _report_time(self):
        cfgt = self.cfg.tasks
        t0 = self.takeoff_t if self.takeoff_t is not None else 0.0
        sw = self.sim.swarm
        endur = sw.endurance[self.i] * (1 - self.cfg.drone.battery_land_frac)
        return min(cfgt.report_time_s, t0 + endur - 70.0, self.sim.t_deadline - 60.0)

    def believed_rescued(self):
        if self.cfg.tasks.report_count_mode == "visual":
            cov = set()
            for j, (pos, covers, tt) in self.landed.items():
                if self.landed_visual.get(j, False):
                    cov.update(covers)
        else:
            cov = self._covered_tids()
        V = {tid: d for tid, d in self.targets.items() if d["type"] in ("regular", "bonus")}
        F = {tid: d for tid, d in self.targets.items() if d["type"] == "fire"}
        n = 0
        for tid, d in V.items():
            if tid not in cov:
                continue
            if any(np.linalg.norm(fd["pos"] - d["pos"]) <= 2.5 and f not in cov for f, fd in F.items()):
                continue
            n += 1
        return n

    def _do_report(self, t):
        if self.report_zone is None:
            n = self.believed_rescued()
            z = zone_for_count(n)
            if n < self.cfg.tasks.report_min_count or z < 0:
                self.role = "searcher"
                return False
            self.report_zone = z
            reps = sorted(j for j in range(self.sim.N) if self.sim.roles[j] == "reporter")
            self.report_slot = reps.index(self.i) if self.i in reps else 0
            self.sim.log_event(t, "report", self.i, (n, z))
        else:
            z = zone_for_count(self.believed_rescued())
            if z >= 0 and z != self.report_zone:
                self.report_zone = z
                self.approach_t = None
                self.sim.log_event(t, "report", self.i, (self.believed_rescued(), z))
        lab, x0, y0, x1, y1 = self.sim.arena.zones[self.report_zone]
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        o = self.cfg.tasks.report_slot_m
        offs = [np.array([-o, -o]), np.array([o, o]), np.array([o, -o])]
        spot = c + offs[self.report_slot % 3]
        self.mode = "report"
        if np.linalg.norm(self.est[:2] - spot) < 0.15:
            if self.approach_t is None or self.goal_kind != "report":
                self.approach_t = t
                self.goal_kind = "report"
            if t - self.approach_t > 1.0:
                self._land(t, "report")
            self._send_setpoint(spot, None, 0.2)
            return True
        self._fly_to(spot, t, self.cfg.nav.transit_speed)
        return True

    def _battery_or_deadline(self, t):
        sw = self.sim.swarm
        cfgt = self.cfg.tasks
        remaining = sw.energy[self.i] - self.cfg.drone.battery_land_frac * sw.endurance[self.i]
        deadline = self.sim.t_deadline - t
        lim = min(remaining, deadline)
        need = cfgt.battery_reserve_s
        if self.task is not None:
            need += self._travel(self.task["spot"]) * 0.5
        if lim > need:
            return False
        if self.mode in ("approach", "goto_task") and self.task is not None and lim > 8.0:
            return False
        if self.role == "reporter" and self.mode == "report" and lim > 6.0:
            return False
        # land here unless inside a reporting zone or the doorway
        a = self.sim.arena
        p = self.est[:2]
        bad = a.zone_index(p[None], -0.4)[0] >= 0 or np.linalg.norm(p - a.doorway_center()) < 1.5
        if bad and lim > 5.0:
            away = p + np.array([-1.5, -1.5]) if a.zone_index(p[None], -0.4)[0] >= 0 else p + np.array([0, -2.0])
            self._fly_to(away, t, self.cfg.nav.transit_speed)
            return True
        self._land(t, "battery/deadline")
        self.mode = "battery_land"
        return True

    # ================================================================ motion
    def _ensure_dist(self, t, force=False):
        if self.cost is None or t - self.cost_cache_t > 1.0:
            infl = int(math.ceil((self.cfg.drone.radius + self.cfg.nav.wall_margin) / self.kn.res - 0.25))
            self.cost, self.blocked = self.sim.planner.cost_map(self.kn.state, infl, self.cfg.nav.unknown_cost)
            self.cost_cache_t = t
            force = True
        fresh = (self.dist is not None and t - getattr(self, "dist_t", -1e9) < 0.6
                 and np.linalg.norm(self.est[:2] - self.dist_origin) < 0.3)
        if (force and not fresh) or self.dist is None or t >= self.next_replan:
            self.dist_t = t
            self.dist, self.pred = self.sim.planner.distances(self.cost, self.est[:2])
            self.dist_origin = self.est[:2].copy()
            self.next_replan = t + self.cfg.strategy.replan_s
            self._plan_cost_counter = getattr(self, "_plan_cost_counter", 0) + 1

    def _fly_to(self, goal, t, speed, face=None, direct=False):
        """Plan (if needed) and command a carrot setpoint. Returns False if unreachable."""
        self.hold_pt = None
        goal = np.asarray(goal, float)
        pos = self.est[:2]
        if direct or np.linalg.norm(goal - pos) < 0.6:
            path = np.array([pos, goal])
        else:
            need = (self.path is None or self.goal is None or np.linalg.norm(self.goal - goal) > 0.05
                    or t >= self.next_replan)
            if need:
                self._ensure_dist(t, force=True)
                path = self.sim.planner.path_to(self.pred, goal, pos, self.blocked)
                if path is None:
                    return False
                self.path = path
                self.goal = goal.copy()
            path = self.path
        look = speed * self.cfg.nav.lookahead_s + 0.25
        carrot, k = carrot_on_path(path, pos, look)
        if carrot is None:
            return False
        yaw = None
        if face is not None:
            dv = np.asarray(face) - pos
            if np.linalg.norm(dv) > 0.05:
                yaw = math.atan2(dv[1], dv[0])
        self._send_setpoint(carrot, yaw, speed)
        return True

    def _send_setpoint(self, carrot, yaw_w, speed):
        av = self.cfg.avoid
        pos = self.est[:2]
        carrot = np.asarray(carrot, float)
        new, spd, blocked = reactive(carrot, pos, self.est[2], self.rowmin, self.sim.tof.beam_ang, av, speed)
        if blocked:
            if self.blocked_since is None:
                self.blocked_since = self.sim.t
            elif self.sim.t - self.blocked_since > 3.0:
                self.path = None
                if self.goal is not None:
                    self.stuck_goals.append(self.goal.copy())
                self.goal = None
                self.blocked_since = None
                if self.task is not None and self.mode == "goto_task":
                    self.next_replan = 0
        else:
            self.blocked_since = None
        # inter-drone separation from broadcast positions
        nb = [n["pos"] for j, n in self.nbr.items()
              if self.sim.t - n["t"] < av.neighbor_timeout_s and n["mode"] not in (0, 5, 7)]
        if nb:
            new = inter_drone(new, pos, np.array(nb), av)
        # doorway give-way rule
        if self.cfg.nav.doorway_rule:
            new = self._doorway(new, pos)
        if yaw_w is None:
            dv = new - pos
            yaw_w = math.atan2(dv[1], dv[0]) if np.linalg.norm(dv) > 0.15 else None
        # world -> PX4 frame
        spL = self.loc.world_to_L(new[None])[0]
        yawL = None
        if yaw_w is not None:
            yawL = G.wrap(yaw_w - (self.est[2] - self.sim.swarm.yawL[self.i]))
        self.sim.swarm.set_setpoint_L(self.i, spL, yawL, max(spd, 0.05))

    def _doorway(self, carrot, pos):
        a = self.sim.arena
        dc = a.doorway_center()
        if np.linalg.norm(pos - dc) > 1.8 or np.linalg.norm(pos - dc) < 0.5:
            return carrot
        going_in = carrot[1] > pos[1]
        for j, n in self.nbr.items():
            if self.sim.t - n["t"] > 1.0 or n["mode"] in (0, 5, 7):
                continue
            p = n["pos"]
            in_door = abs(p[0] - dc[0]) < (a.door[1] - a.door[0]) / 2 and abs(p[1] - dc[1]) < 0.6
            if in_door and j != self.i:
                # yield to a drone already in the doorway coming the other way
                g = n["goal"]
                their_in = (g is not None and g[1] > p[1])
                if their_in != going_in:
                    return pos + (pos - dc) / max(np.linalg.norm(pos - dc), 1e-6) * 0.2
        return carrot

    # ================================================================ comms
    def _beacon(self, t):
        g = self.goal if self.goal is not None else (self.task["spot"] if self.task is not None else None)
        self.send("beacon", {"pos": self.est[:2].copy(), "mode": MODE_CODES.get(self.mode, 1),
                             "goal": None if g is None else np.asarray(g).copy(),
                             "task": None if self.task is None else list(self.task["key"])},
                  self.cfg.comms.beacon_bytes, t=t)
        self.last_beacon = t

    def _share_map(self, t):
        self.last_share = t
        self.kn.absorb_own(self.occ)
        if not self.cfg.map.share:
            self.kn.export_delta()
            return
        delta = self.kn.export_delta()
        if sum(len(x) for x in delta) == 0:
            return
        self.send("map", {"delta": delta}, Knowledge.delta_bytes(delta), t=t)
        if self.cfg.nanoslam.collab and hasattr(self.loc, "kf_out"):
            while self.loc.kf_out:
                kf = self.loc.kf_out.popleft()
                self.send("keyframe", kf, 24 + 4 * len(kf["pts"]), t=t)
