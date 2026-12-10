"""Monte Carlo localisation against the team's prior map.

MCL  : particle filter with odometry motion model and likelihood-field sensor model
       [Dellaert, Fox, Burgard, Thrun, ICRA 1999; Thrun, Burgard, Fox, Probabilistic
       Robotics, 2005].
AMCL : MCL + KLD-sampling adaptive particle count [Fox, IJRR 2003] + optional augmented
       MCL random-particle recovery (w_slow / w_fast), update thresholds as ROS amcl.

The prior map is the booklet diagram's nominal layout (inner-wall positions are not
given, so it is off by the arena jitter) plus the Unknown Search Area perimeter only.
Beams that hit unmapped walls/pillars/drones are absorbed by the z_rand term.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import distance_transform_edt

from .. import geometry as G
from ..arena import rasterize_wall
from .base import Localiser


class LikelihoodField:
    def __init__(self, walls, W, H, res=0.05, max_d=1.0):
        self.res = res
        self.ox, self.oy = -0.5, -0.5
        nx = int(math.ceil((W + 1) / res))
        ny = int(math.ceil((H + 1) / res))
        occ = np.zeros((ny, nx), bool)

        class _W:  # shift walls into grid coordinates
            pass
        for w in walls:
            ww = _W()
            ww.x0, ww.y0, ww.x1, ww.y1, ww.t = w.x0 - self.ox, w.y0 - self.oy, w.x1 - self.ox, w.y1 - self.oy, w.t
            rasterize_wall(occ, ww, res, 0.0)
        self.dist = np.minimum(distance_transform_edt(~occ) * res, max_d).astype(np.float32)
        self.nx, self.ny = nx, ny
        self.max_d = max_d

    def lookup(self, X, Y):
        j = np.floor((X - self.ox) / self.res).astype(np.int64)
        i = np.floor((Y - self.oy) / self.res).astype(np.int64)
        ok = (i >= 0) & (i < self.ny) & (j >= 0) & (j < self.nx)
        out = np.full(X.shape, self.max_d, np.float32)
        out[ok] = self.dist[i[ok], j[ok]]
        return out


class MCL(Localiser):
    name = "mcl"
    adaptive = False

    def __init__(self, i, cfg, ctx, init_pose):
        super().__init__(i, cfg, ctx)
        m = cfg.mcl
        self.m = m
        self.rng = np.random.default_rng((cfg.seed * 7919 + i * 104729) % (2 ** 32))
        n = cfg.amcl.max_particles if self.adaptive else m.n_particles
        n0 = cfg.amcl.max_particles // 2 if self.adaptive else n
        sx = m.init_sigma_xy
        sy = math.radians(m.init_sigma_yaw_deg)
        init = np.asarray(init_pose, float)
        self.P = np.column_stack([init[0] + self.rng.normal(0, sx, n0), init[1] + self.rng.normal(0, sx, n0),
                                  G.wrap(init[2] + self.rng.normal(0, sy, n0))])
        self.w = np.full(n0, 1.0 / n0)
        self.odom_prev = None
        self.odom_at_update = None
        self.next_t = 0.0
        self.est = init.copy()
        beams = np.linspace(0, 63, m.beams).round().astype(int)
        self.beam_sel = np.unique(beams)
        self.w_slow = 0.0
        self.w_fast = 0.0
        self.stats.update({"n_particles": len(self.P), "neff_min": 1.0})

    def estimate(self, odom):
        return G.compose(self.T, odom)

    def _motion(self, odom):
        if self.odom_prev is None:
            self.odom_prev = odom
            return
        d = G.between(self.odom_prev, odom)
        self.odom_prev = odom
        a1, a2, a3, a4 = self.m.alpha
        tr = math.hypot(d[0], d[1])
        rt = abs(d[2])
        if tr < 1e-5 and rt < 1e-6:
            return
        n = len(self.P)
        st = a3 * tr + a4 * rt
        sr = a1 * rt + a2 * tr
        noisy = np.column_stack([d[0] + self.rng.normal(0, st + 1e-4, n), d[1] + self.rng.normal(0, st + 1e-4, n),
                                 d[2] + self.rng.normal(0, sr + 1e-5, n)])
        self.P = G.compose(self.P, noisy)

    def on_scan(self, t, odom, med, alt):
        self._motion(np.asarray(odom))
        if t >= self.next_t and alt > 0.25:
            if self._should_update(odom):
                self._measure(med)
                self.odom_at_update = np.asarray(odom).copy()
            self.next_t = t + 1.0 / self.m.rate_hz
        # estimate = weighted mean
        w = self.w
        x = np.sum(w * self.P[:, 0])
        y = np.sum(w * self.P[:, 1])
        th = math.atan2(np.sum(w * np.sin(self.P[:, 2])), np.sum(w * np.cos(self.P[:, 2])))
        self.est = np.array([x, y, th])
        self.T = G.compose(self.est, G.inverse(odom))
        Localiser.on_scan(self, t, odom, med, alt)   # heading snap (rotates particles)

    def _should_update(self, odom):
        return True

    def _measure(self, med):
        m = self.m
        sel = self.beam_sel
        r = med[sel]
        ok = np.isfinite(r) & (r <= self.cfg.tof.slam_cutoff) & (r > 0.1)
        if ok.sum() < 6:
            return
        ang = self.ctx.beam_ang[sel][ok]
        rr = r[ok]
        off = self.ctx.beam_origin[sel][ok]
        pb = off + np.column_stack([rr * np.cos(ang), rr * np.sin(ang)])      # body pts (B,2)
        c = np.cos(self.P[:, 2])[:, None]
        s = np.sin(self.P[:, 2])[:, None]
        X = self.P[:, 0:1] + c * pb[None, :, 0] - s * pb[None, :, 1]
        Y = self.P[:, 1:2] + s * pb[None, :, 0] + c * pb[None, :, 1]
        dist = self.ctx.lf.lookup(X, Y)
        sh = m.sigma_hit
        p = m.z_hit * np.exp(-0.5 * (dist / sh) ** 2) + m.z_rand / self.cfg.tof.max_range
        logw = np.sum(np.log(p), axis=1)
        avg_lik = float(np.mean(np.exp((logw - logw.max()) / max(len(rr), 1))))
        logw += np.log(np.maximum(self.w, 1e-300))
        logw -= logw.max()
        w = np.exp(logw)
        w /= w.sum()
        self.w = w
        self.stats["updates"] += 1
        neff = 1.0 / np.sum(w * w) / len(w)
        self.stats["neff_min"] = min(self.stats["neff_min"], neff)
        self._recovery_track(np.mean(np.exp(np.mean(np.log(p), axis=1))))
        if neff < 0.5:
            self._resample()

    def _recovery_track(self, avg):
        pass

    def _resample(self):
        n = len(self.P)
        u = (self.rng.random() + np.arange(n)) / n
        idx = np.searchsorted(np.cumsum(self.w), u)
        idx = np.minimum(idx, n - 1)
        self.P = self.P[idx]
        self.w = np.full(n, 1.0 / n)

    def apply_heading_correction(self, dth, odom):
        mx, my = self.est[0], self.est[1]
        d = self.P[:, :2] - np.array([mx, my])
        self.P[:, :2] = np.array([mx, my]) + G.rotate(d, dth)
        self.P[:, 2] = G.wrap(self.P[:, 2] + dth)
        self.est[2] = G.wrap(self.est[2] + dth)
        self.T = G.compose(self.est, G.inverse(odom))

    def uncertainty(self):
        w = self.w
        mx = np.sum(w * self.P[:, 0])
        my = np.sum(w * self.P[:, 1])
        return float(math.sqrt(np.sum(w * ((self.P[:, 0] - mx) ** 2 + (self.P[:, 1] - my) ** 2))))


class AMCL(MCL):
    name = "amcl"
    adaptive = True

    def _should_update(self, odom):
        a = self.cfg.amcl
        if self.odom_at_update is None:
            return True
        d = G.between(self.odom_at_update, np.asarray(odom))
        return math.hypot(d[0], d[1]) >= a.update_min_d or abs(d[2]) >= math.radians(a.update_min_a_deg)

    def _recovery_track(self, avg):
        a = self.cfg.amcl
        if a.recovery_alpha_slow <= 0:
            return
        if self.w_slow == 0:
            self.w_slow = self.w_fast = avg
        self.w_slow += a.recovery_alpha_slow * (avg - self.w_slow)
        self.w_fast += a.recovery_alpha_fast * (avg - self.w_fast)

    def _resample(self):
        a = self.cfg.amcl
        nmax = a.max_particles
        u = (self.rng.random() + np.arange(nmax)) / nmax
        idx = np.minimum(np.searchsorted(np.cumsum(self.w), u), len(self.P) - 1)
        self.rng.shuffle(idx)
        cand = self.P[idx].copy()
        # augmented MCL: random injection
        if a.recovery_alpha_slow > 0 and self.w_slow > 0:
            p_rand = max(0.0, 1.0 - self.w_fast / self.w_slow)
            k = self.rng.random(nmax) < p_rand
            if k.any():
                cand[k, 0] = self.est[0] + self.rng.normal(0, 1.0, k.sum())
                cand[k, 1] = self.est[1] + self.rng.normal(0, 1.0, k.sum())
                cand[k, 2] = self.rng.uniform(-math.pi, math.pi, k.sum())
        # KLD-sampling: smallest n with n >= chi2 bound for the occupied bins of the first n
        bx = np.floor(cand[:, 0] / a.bin_xy).astype(np.int64)
        by = np.floor(cand[:, 1] / a.bin_xy).astype(np.int64)
        bt = np.floor((cand[:, 2] + math.pi) / math.radians(a.bin_yaw_deg)).astype(np.int64)
        key = (bx * 100003 + by) * 1009 + bt
        _, first = np.unique(key, return_index=True)
        first = np.sort(first)
        ns = np.arange(1, nmax + 1)
        k = np.searchsorted(first, ns, side="left")          # bins among first n samples
        k = np.maximum(k, 2)
        z = a.kld_z
        b = 2.0 / (9.0 * (k - 1))
        need = (k - 1) / (2 * a.kld_err) * (1 - b + np.sqrt(b) * z) ** 3
        okn = ns >= np.maximum(need, a.min_particles)
        n = int(ns[np.argmax(okn)]) if okn.any() else nmax
        self.P = cand[:n]
        self.w = np.full(n, 1.0 / n)
        self.stats["n_particles"] = n
