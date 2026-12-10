"""ICP scan-to-prior-map, UWB EKF and the hybrid switcher."""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .. import geometry as G
from .base import Localiser
from .icp import RefScan, icp_p2l


def prior_map_refscan(walls, spacing=0.05):
    """Sample both faces of every prior-map wall with outward normals."""
    pts, nrm = [], []
    for w in walls:
        d = np.array([w.x1 - w.x0, w.y1 - w.y0])
        L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        u = d / L
        n = np.array([-u[1], u[0]])
        s = np.arange(0, L + 1e-9, spacing)
        base = np.array([w.x0, w.y0]) + s[:, None] * u
        for sign in (1, -1):
            pts.append(base + sign * n * w.t / 2)
            nrm.append(np.repeat((sign * n)[None], len(s), 0))
    return RefScan(np.vstack(pts), np.vstack(nrm))


class ICPMap(Localiser):
    """Scan-to-map point-to-line ICP against the prior map, blended into the estimate."""
    name = "icp_map"

    def __init__(self, i, cfg, ctx):
        super().__init__(i, cfg, ctx)
        self.buf = deque()
        self.next_t = 0.0

    def on_scan(self, t, odom, med, alt):
        super().on_scan(t, odom, med, alt)
        cut = self.cfg.tof.slam_cutoff
        ok = np.isfinite(med) & (med <= cut) & (med > 0.05)
        ang = self.ctx.beam_ang[ok]
        r = med[ok]
        pts = self.ctx.beam_origin[ok] + np.column_stack([r * np.cos(ang), r * np.sin(ang)])
        self.buf.append((t, np.array(odom), pts))
        while self.buf and self.buf[0][0] < t - 0.4:
            self.buf.popleft()
        if t < self.next_t or alt < 0.25:
            return
        c = self.cfg.icp_map
        self.next_t = t + 1.0 / c.rate_hz
        parts = [G.transform_points(G.between(odom, od), p) for (_, od, p) in self.buf if len(p)]
        if not parts:
            return
        scan = np.vstack(parts)
        est = self.estimate(odom)

        class P:  # ICP parameters
            pass
        prm = P()
        n = self.cfg.nanoslam
        prm.corr_dist, prm.inlier_dist, prm.icp_iters = n.corr_dist, n.inlier_dist, n.icp_iters
        prm.min_inlier_ratio, prm.min_inliers = c.min_inlier_ratio, c.min_inliers
        prm.max_corr_m, prm.max_corr_deg, prm.degeneracy_ratio = c.max_corr_m, c.max_corr_deg, n.degeneracy_ratio
        T, ok, info = icp_p2l(scan, self.ctx.prior_ref, est, prm)
        if not ok:
            self.stats["rejects"] += 1
            return
        g = c.gain
        new = np.array([est[0] + g * (T[0] - est[0]), est[1] + g * (T[1] - est[1]),
                        G.wrap(est[2] + g * G.wrap(T[2] - est[2]))])
        self.set_estimate(new, odom)
        self.stats["updates"] += 1


class UWBEKF(Localiser):
    """2D position EKF: odometry prediction + UWB range updates with NLOS gating.

    [Mueller, Hamer, D'Andrea, ICRA 2015; Pourjabar et al., DCOSS-IoT 2023 for landed
    drones acting as anchors]. Heading comes from PX4 (gyro).
    """
    name = "uwb_ekf"

    def __init__(self, i, cfg, ctx, init_pose):
        super().__init__(i, cfg, ctx)
        self.x = np.asarray(init_pose, float)[:2].copy()
        self.Pc = np.eye(2) * 0.05 ** 2
        self.odom_prev = None

    def estimate(self, odom):
        th = G.wrap(self.T[2] + odom[2])
        return np.array([self.x[0], self.x[1], th])

    def on_odom(self, t, odom):
        odom = np.asarray(odom)
        if self.odom_prev is not None:
            d = odom[:2] - self.odom_prev[:2]
            dw = G.rotate(d, self.T[2])
            self.x += dw
            q = self.cfg.uwb_ekf.q_per_m * np.linalg.norm(dw)
            self.Pc += np.eye(2) * q * q + np.eye(2) * 1e-6
        self.odom_prev = odom.copy()
        self.T[:2] = self.x - G.rotate(odom[:2], self.T[2])
        super().on_odom(t, odom)

    def on_uwb(self, t, odom, meas, z):
        g = self.cfg.uwb_ekf.gate_chi2
        for anc, r, sig in meas:
            dxy = self.x - anc[:2]
            dz = z - anc[2]
            h = math.sqrt(dxy @ dxy + dz * dz)
            if h < 1e-3:
                continue
            H = dxy / h
            S = H @ self.Pc @ H + sig * sig
            nu = r - h
            if nu * nu / S > g:
                self.stats["rejects"] += 1
                continue
            K = self.Pc @ H / S
            self.x = self.x + K * nu
            self.Pc = (np.eye(2) - np.outer(K, H)) @ self.Pc
            self.stats["updates"] += 1
        self.T[:2] = self.x - G.rotate(np.asarray(odom)[:2], self.T[2])

    def set_estimate(self, est, odom):
        self.x = np.asarray(est[:2], float).copy()
        self.T = np.array([0, 0, G.wrap(est[2] - odom[2])])
        self.T[:2] = self.x - G.rotate(np.asarray(odom)[:2], self.T[2])

    def uncertainty(self):
        return float(math.sqrt(np.trace(self.Pc)))


class Hybrid(Localiser):
    """Prior-map method outside the Unknown Search Area, SLAM inside it."""
    name = "hybrid"

    def __init__(self, i, cfg, ctx, known, unknown, arena_y_unknown):
        super().__init__(i, cfg, ctx)
        self.known = known
        self.unknown = unknown
        self.yb = arena_y_unknown
        self.active = known
        self.snap = None

    def _pick(self, odom):
        est = self.active.estimate(odom)
        want = self.unknown if est[1] > self.yb + 0.5 else (self.known if est[1] < self.yb - 0.5 else self.active)
        if want is not self.active:
            want.set_estimate(est, odom)
            if hasattr(want, "P"):          # particle filter: re-seed around the hand-over pose
                n = len(want.P)
                want.P = np.column_stack([est[0] + want.rng.normal(0, 0.1, n), est[1] + want.rng.normal(0, 0.1, n),
                                          G.wrap(est[2] + want.rng.normal(0, 0.03, n))])
                want.w = np.full(n, 1.0 / n)
                want.est = est.copy()
            self.active = want

    def on_odom(self, t, odom):
        self.known.on_odom(t, odom)
        self.unknown.on_odom(t, odom)

    def on_scan(self, t, odom, med, alt):
        self._pick(odom)
        self.known.on_scan(t, odom, med, alt)
        self.unknown.on_scan(t, odom, med, alt)

    def on_uwb(self, t, odom, meas, z):
        self.known.on_uwb(t, odom, meas, z)
        self.unknown.on_uwb(t, odom, meas, z)

    def on_keyframe_msg(self, msg, odom):
        self.unknown.on_keyframe_msg(msg, odom)

    def estimate(self, odom):
        return self.active.estimate(odom)

    def set_estimate(self, est, odom):
        self.active.set_estimate(est, odom)

    def world_to_L(self, P):
        return self.active.world_to_L(P)

    @property
    def stats_all(self):
        return {"known": self.known.stats, "unknown": self.unknown.stats}
