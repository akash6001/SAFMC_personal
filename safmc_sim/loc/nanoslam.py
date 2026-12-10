"""NanoSLAM as adapted to the ESP32-S3 drone [urex 3.3, Table B.2; lab F1-F5].

  * a pose every pose_interval_s (above min_height), scan = ring snapshots over the
    last 400 ms de-skewed with PX4 odometry (up to 320 points within 2.5 m);
  * raw-odometry edge (8 cm, 0.1 deg) + point-to-line ICP edge (3 cm, 3 deg) between
    consecutive poses; one loop-closure attempt per pose (nearest pose >= 5 back,
    within 1.5 m and 0.8 rad);
  * Gauss-Newton pass every 5 poses (3 iterations), accepted only if the newest pose
    moves < 0.5 m; the result becomes available after the modelled ESP32 pass time;
  * graph capacity max_poses (64 / 128); when full the firmware stops recording
    ("stop") - or start a new submap ("submap", not yet on the drone).
Optional collaborative constraints from teammates' keyframes [Niculescu et al., IEEE
Access 2025; Friess et al., IEEE IoT-J 2024].
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .. import geometry as G
from .base import Localiser
from .icp import RefScan, icp_p2l
from .pgo import PoseGraph, info_matrix


def scan_points_normals(med, beam_ang, beam_origin, cutoff, max_gap=0.35, max_turn_deg=20.0):
    """Body-frame points of one ring snapshot with line normals from the two adjacent
    columns of the same sensor (scan-ordered neighbours, as in point-to-line ICP).
    A normal is only given where both neighbours exist, are close and nearly collinear
    (straight wall); corner/end points get a zero normal (weight 0 as reference)."""
    ok = np.isfinite(med) & (med <= cutoff) & (med > 0.05)
    r = np.where(ok, med, 0.0)
    P = beam_origin + np.column_stack([r * np.cos(beam_ang), r * np.sin(beam_ang)])
    P8 = P.reshape(8, 8, 2)
    ok8 = ok.reshape(8, 8)
    prev = np.roll(P8, 1, axis=1)
    nxt = np.roll(P8, -1, axis=1)
    okp = np.roll(ok8, 1, axis=1)
    okn = np.roll(ok8, -1, axis=1)
    okp[:, 0] = False
    okn[:, -1] = False
    d1 = P8 - prev
    d2 = nxt - P8
    l1 = np.linalg.norm(d1, axis=2)
    l2 = np.linalg.norm(d2, axis=2)
    cosang = np.sum(d1 * d2, axis=2) / np.maximum(l1 * l2, 1e-9)
    has = ok8 & okp & okn & (l1 < max_gap) & (l2 < max_gap) & (l1 > 1e-4) & (l2 > 1e-4) \
        & (cosang > np.cos(np.radians(max_turn_deg)))
    d = nxt - prev
    L = np.linalg.norm(d, axis=2)
    n = np.stack([-d[..., 1], d[..., 0]], axis=-1) / np.maximum(L, 1e-9)[..., None]
    n = np.where(has[..., None], n, 0.0).reshape(-1, 2)
    return P[ok], n[ok]


class NanoSLAM(Localiser):
    name = "nanoslam"

    def __init__(self, i, cfg, ctx):
        super().__init__(i, cfg, ctx)
        p = cfg.nanoslam
        self.p = p
        self.buf = deque()                 # (t, odom, pts_body)
        self.graph = PoseGraph()
        self.scans = []                    # body-frame points per node
        self.normals = []                  # per-point line normals (from adjacent columns)
        self.refs = []                     # RefScan per node (lazy)
        self.next_kf = None
        self.T_base = np.zeros(3)          # submap chaining
        self.T_graph = np.zeros(3)         # X_last (+) raw_last^-1 of current graph (applied)
        self.pending = None                # (t_ready, X) result of an optimisation pass
        self.new_since_opt = 0
        self.icp_since_opt = 0
        self.full = False
        self.om_odom = info_matrix(p.odom_sigma_xy, math.radians(p.odom_sigma_yaw_deg))
        self.om_icp = info_matrix(p.icp_sigma_xy, math.radians(p.icp_sigma_yaw_deg))
        self.om_collab = info_matrix(p.collab_sigma_xy, math.radians(p.collab_sigma_yaw_deg))
        self.stats.update({"poses": 0, "seq_try": 0, "seq_ok": 0, "loop_try": 0, "loop_ok": 0,
                           "passes": 0, "pass_rejected": 0, "submaps": 0, "collab_ok": 0,
                           "max_pass_s": 0.0})
        self.kf_out = deque(maxlen=4)      # keyframes to share (collab)

    # ---------------------------------------------------------------- frames
    def _inner(self):
        return G.compose(self.T_base, self.T_graph)

    def estimate(self, odom):
        return G.compose(self.T, G.compose(self._inner(), odom))

    def set_estimate(self, est, odom):
        # outer correction only (used by heading snap)
        self.T = G.compose(est, G.inverse(G.compose(self._inner(), odom)))

    def world_to_L(self, P):
        Tw = G.compose(self.T, self._inner())
        return G.transform_points(G.inverse(Tw), np.atleast_2d(P))

    # ---------------------------------------------------------------- scans
    def on_scan(self, t, odom, med, alt):
        super().on_scan(t, odom, med, alt)
        self._apply_pending(t)
        pts, nrm = scan_points_normals(med, self.ctx.beam_ang, self.ctx.beam_origin, self.cfg.tof.slam_cutoff)
        self.buf.append((t, np.array(odom), pts, nrm))
        while self.buf and self.buf[0][0] < t - self.p.scan_window_s - 1e-6:
            self.buf.popleft()
        if self.next_kf is None:
            self.next_kf = t + self.p.pose_interval_s
        if t >= self.next_kf:
            self.next_kf = t + self.p.pose_interval_s
            if alt >= self.p.min_height:
                self._keyframe(t, odom)

    def _assemble(self, odom):
        parts, nparts = [], []
        for (ts, od, pts, nrm) in self.buf:
            if len(pts) == 0:
                continue
            rel = G.between(odom, od)
            parts.append(G.transform_points(rel, pts))
            nparts.append(G.rotate(nrm, rel[2]))
        if not parts:
            return np.zeros((0, 2)), np.zeros((0, 2))
        return np.vstack(parts), np.vstack(nparts)

    def _keyframe(self, t, odom):
        p = self.p
        if self.full:
            return
        if len(self.graph) >= p.max_poses:
            if p.on_full == "submap":
                self._new_submap(odom)
            else:
                self.full = True
                return
        scan, nrm = self._assemble(odom)
        g = self.graph
        est0 = G.compose(self.T_graph, odom)
        k = g.add_node(est0, odom)
        self.scans.append(scan)
        self.normals.append(nrm)
        self.refs.append(None)
        self.stats["poses"] += 1
        self.new_since_opt += 1
        if k > 0:
            zod = G.between(g.raw[k - 1], g.raw[k])
            g.add_edge(k - 1, k, zod, self.om_odom, "odom")
            self.stats["seq_try"] += 1
            T, ok, info = icp_p2l(scan, self._ref(k - 1), zod, p)
            self.icp_since_opt += 1
            if ok:
                g.add_edge(k - 1, k, T, self.om_icp, "icp")
                self.stats["seq_ok"] += 1
            # loop closure: nearest earlier pose
            if k >= p.loop_min_sep:
                X = np.array(g.x[: k - p.loop_min_sep + 1])
                dxy = np.linalg.norm(X[:, :2] - g.x[k][:2], axis=1)
                dth = np.abs(G.wrap(X[:, 2] - g.x[k][2]))
                cand = np.nonzero((dxy <= p.loop_max_dist) & (dth <= p.loop_max_angle))[0]
                if len(cand):
                    j = int(cand[np.argmin(dxy[cand])])
                    self.stats["loop_try"] += 1
                    init = G.between(g.x[j], g.x[k])
                    T, ok, info = icp_p2l(scan, self._ref(j), init, p)
                    self.icp_since_opt += 1
                    if ok:
                        g.add_edge(j, k, T, self.om_icp, "loop")
                        self.stats["loop_ok"] += 1
        if self.cfg.nanoslam.collab and len(scan) >= 20 and k % 2 == 0:
            st = max(1, len(scan) // 64)
            self.kf_out.append({"pose": self.estimate(odom), "pts": scan[::st], "nrm": nrm[::st], "from": self.i})
        if self.new_since_opt >= p.optimise_every:
            self._optimise(t)

    def _ref(self, k):
        if self.refs[k] is None:
            self.refs[k] = RefScan(self.scans[k], self.normals[k])
        return self.refs[k]

    def _optimise(self, t):
        p = self.p
        g = self.graph
        X = g.optimise(p.gn_iters)
        n_icp = self.icp_since_opt if p.incremental else sum(1 for e in g.edges if e[4] != "odom") + 2 * len(g)
        pass_s = (n_icp * p.icp_ms_per_match + len(g) * p.solve_ms_per_pose) / 1000.0
        self.stats["max_pass_s"] = max(self.stats["max_pass_s"], pass_s)
        self.new_since_opt = 0
        self.icp_since_opt = 0
        self.stats["passes"] += 1
        shift = np.linalg.norm(X[-1, :2] - np.asarray(g.x[-1])[:2])
        if shift > p.max_newest_shift:
            self.stats["pass_rejected"] += 1
            return
        self.pending = (t + pass_s, X)

    def _apply_pending(self, t):
        if self.pending is None or t < self.pending[0]:
            return
        X = self.pending[1]
        g = self.graph
        n = len(X)
        g.x[:n] = [np.array(r) for r in X]
        # nodes added while the pass was running are re-anchored on the new correction
        k = n - 1
        self.T_graph = G.compose(np.asarray(g.x[k]), G.inverse(np.asarray(g.raw[k])))
        for m in range(n, len(g)):
            g.x[m] = G.compose(self.T_graph, np.asarray(g.raw[m]))
        self.pending = None

    def _new_submap(self, odom):
        self.T_base = G.compose(self.T_base, self.T_graph)
        self.T_graph = np.zeros(3)
        self.graph = PoseGraph()
        self.scans, self.refs, self.normals = [], [], []
        self.pending = None
        self.new_since_opt = 0
        self.stats["submaps"] += 1

    # ---------------------------------------------------------------- collaboration
    def on_keyframe_msg(self, msg, odom):
        """Teammate keyframe: try to align our newest scan to theirs -> unary anchor."""
        if not self.cfg.nanoslam.collab or len(self.graph) == 0 or self.full:
            return
        k = len(self.graph) - 1
        my_world = G.compose(self.T, G.compose(self.T_base, self.graph.x[k]))
        their = np.asarray(msg["pose"])
        if np.linalg.norm(my_world[:2] - their[:2]) > self.p.loop_max_dist:
            return
        init = G.between(their, my_world)
        ref = RefScan(msg["pts"], msg.get("nrm"))
        T, ok, info = icp_p2l(self.scans[k], ref, init, self.p)
        if not ok:
            return
        z_world = G.compose(their, T)
        z_graph = G.compose(G.inverse(G.compose(self.T, self.T_base)), z_world)
        self.graph.add_unary(k, z_graph, self.om_collab)
        self.stats["collab_ok"] += 1
