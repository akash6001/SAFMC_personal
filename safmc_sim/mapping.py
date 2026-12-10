"""Occupancy mapping, camera search coverage and map sharing.

Each drone keeps
  * a fine log-odds occupancy grid (0.1 m) built from its ToF columns using its own
    *estimated* pose (so localisation error corrupts its map, as on the real drone);
  * a coarse knowledge grid (0.2 m) = own + teammates' shared cells, used by the planner:
      state 0 unknown / 1 free / 2 occupied, plus "searched" = floor area that has been
      inside the camera's tag-decoding footprint (what actually finds victims).
Sharing sends only cells that changed since the last share (grow-only, order independent),
the "set-union" merge proposed in the UREx design [urex 5.6].
"""
from __future__ import annotations

import math

import numpy as np

from . import geometry as G

UNKNOWN, FREE, OCC = 0, 1, 2


class OccGrid:
    def __init__(self, W, H, res, cfg):
        self.res = res
        self.ox, self.oy = -0.5, -0.5
        self.nx = int(math.ceil((W + 1.0) / res))
        self.ny = int(math.ceil((H + 1.0) / res))
        self.L = np.zeros((self.ny, self.nx), np.float32)
        m = cfg.map
        self.l_occ, self.l_free, self.clamp = m.l_occ, m.l_free, m.l_clamp
        self.step = res * 0.7

    def cell(self, P):
        P = np.atleast_2d(P)
        j = np.floor((P[:, 0] - self.ox) / self.res).astype(int)
        i = np.floor((P[:, 1] - self.oy) / self.res).astype(int)
        return i, j

    def valid(self, i, j):
        return (i >= 0) & (i < self.ny) & (j >= 0) & (j < self.nx)

    def update(self, pose, beam_ang, ranges, clear_range=None, no_endpoint=None):
        """pose (x,y,th) world estimate; ranges (B,) nan = no target.
        no_endpoint: beams whose hit is a teammate (clear up to it, do not mark occupied)."""
        x, y, th = pose
        ang = th + beam_ang
        ok = np.isfinite(ranges)
        r_free = np.where(ok, ranges - self.res * 0.5, (clear_range if clear_range else 0.0))
        r_free = np.maximum(r_free, 0)
        smax = float(np.max(r_free)) if len(r_free) else 0.0
        if smax <= 0 and not ok.any():
            return
        ns = int(smax / self.step) + 1
        s = np.arange(ns) * self.step
        mask = s[None, :] <= r_free[:, None]
        dx, dy = np.cos(ang), np.sin(ang)
        fx = (x + dx[:, None] * s[None, :])[mask]
        fy = (y + dy[:, None] * s[None, :])[mask]
        fi = np.floor((fy - self.oy) / self.res).astype(int)
        fj = np.floor((fx - self.ox) / self.res).astype(int)
        v = self.valid(fi, fj)
        free_idx = np.unique(fi[v] * self.nx + fj[v])
        okE = ok if no_endpoint is None else (ok & ~no_endpoint)
        ex = x + dx[okE] * ranges[okE]
        ey = y + dy[okE] * ranges[okE]
        oi, oj = self.cell(np.column_stack([ex, ey]))
        v2 = self.valid(oi, oj)
        occ_idx = np.unique(oi[v2] * self.nx + oj[v2])
        free_idx = np.setdiff1d(free_idx, occ_idx, assume_unique=True)
        Lf = self.L.ravel()
        Lf[free_idx] = np.maximum(Lf[free_idx] + self.l_free, -self.clamp)
        Lf[occ_idx] = np.minimum(Lf[occ_idx] + self.l_occ, self.clamp)

    def seed_walls(self, walls, level=1.2):
        """Weakly occupied prior (team's diagram layout); own free evidence can clear it."""
        from .arena import rasterize_wall

        class _W:
            pass
        occ = np.zeros_like(self.L, bool)
        for w in walls:
            ww = _W()
            ww.x0, ww.y0, ww.x1, ww.y1, ww.t = w.x0 - self.ox, w.y0 - self.oy, w.x1 - self.ox, w.y1 - self.oy, w.t
            rasterize_wall(occ, ww, self.res, self.res / 2)
        self.L[occ] = np.maximum(self.L[occ], level)

    def occupied(self, thr=0.5):
        return self.L > thr

    def free(self, thr=-0.5):
        return self.L < thr


class Knowledge:
    """Coarse team knowledge grid (plan/search resolution)."""

    def __init__(self, W, H, res):
        self.res = res
        self.ox, self.oy = -0.5, -0.5
        self.nx = int(math.ceil((W + 1.0) / res))
        self.ny = int(math.ceil((H + 1.0) / res))
        self.state = np.zeros((self.ny, self.nx), np.int8)
        self.searched = np.zeros((self.ny, self.nx), bool)
        self.dirty_state = np.zeros((self.ny, self.nx), bool)
        self.dirty_search = np.zeros((self.ny, self.nx), bool)
        xs = self.ox + (np.arange(self.nx) + 0.5) * res
        ys = self.oy + (np.arange(self.ny) + 0.5) * res
        self.X, self.Y = np.meshgrid(xs, ys)

    def cell(self, P):
        P = np.atleast_2d(P)
        j = np.floor((P[:, 0] - self.ox) / self.res).astype(int)
        i = np.floor((P[:, 1] - self.oy) / self.res).astype(int)
        return np.clip(i, 0, self.ny - 1), np.clip(j, 0, self.nx - 1)

    def center(self, i, j):
        return np.column_stack([self.ox + (np.asarray(j) + 0.5) * self.res, self.oy + (np.asarray(i) + 0.5) * self.res])

    def absorb_own(self, occ: OccGrid):
        """Downsample own fine grid into the coarse state (occupied wins)."""
        f = int(round(self.res / occ.res))
        ny, nx = self.ny, self.nx
        L = occ.L[: ny * f, : nx * f]
        if L.shape[0] < ny * f or L.shape[1] < nx * f:
            pad = np.zeros((ny * f, nx * f), np.float32)
            pad[: L.shape[0], : L.shape[1]] = L
            L = pad
        Lb = L.reshape(ny, f, nx, f)
        occ_b = (Lb > 0.5).sum(axis=(1, 3)) >= 1
        free_b = (Lb < -0.5).sum(axis=(1, 3)) >= (f * f) // 2
        new = np.where(occ_b, OCC, np.where(free_b, FREE, UNKNOWN)).astype(np.int8)
        # own observations override (so occupied cells, e.g. a misplaced prior wall or a
        # teammate seen as an obstacle, are cleared by repeated free evidence)
        upd = (new != UNKNOWN) & (new != self.state)
        self.dirty_state |= upd
        self.state[upd] = new[upd]

    def mark_searched(self, P):
        i, j = self.cell(P)
        newm = ~self.searched[i, j]
        self.searched[i, j] = True
        self.dirty_search[i[newm], j[newm]] = True

    def export_delta(self):
        """Cells changed since last export: (idx_free, idx_occ, idx_searched)."""
        ds = np.flatnonzero(self.dirty_state)
        st = self.state.ravel()[ds]
        out = (ds[st == FREE].astype(np.int32), ds[st == OCC].astype(np.int32),
               np.flatnonzero(self.dirty_search).astype(np.int32))
        self.dirty_state[:] = False
        self.dirty_search[:] = False
        return out

    def merge_delta(self, free_idx, occ_idx, srch_idx):
        s = self.state.ravel()
        s[free_idx[s[free_idx] == UNKNOWN]] = FREE
        s[occ_idx] = OCC
        self.searched.ravel()[srch_idx] = True

    @staticmethod
    def delta_bytes(delta):
        return 8 + 2 * (len(delta[0]) + len(delta[1]) + len(delta[2]))


class Footprint:
    """Floor cells (body frame) where a marker's tag would be decoded, per speed bucket."""

    def __init__(self, cfg, camera):
        self.cfg = cfg
        self.cam = camera
        self.cache = {}

    def points(self, speed):
        b = round(min(speed, 1.5) / 0.25) * 0.25
        if b not in self.cache:
            self.cache[b] = self._compute(b)
        return self.cache[b]

    def _compute(self, speed):
        cfg = self.cfg
        c = cfg.camera
        m = cfg.arena.marker
        s = m["tag_size"]
        alt = cfg.drone.flight_alt
        pitch = math.radians(c.pitch_deg)
        res = 0.1
        xs = np.arange(0.0, 3.5, res) + res / 2
        ys = np.arange(-3.0, 3.0, res) + res / 2
        X, Y = np.meshgrid(xs, ys)
        X, Y = X.ravel(), Y.ravel()
        ok = np.zeros(len(X), bool)
        th = self.cam.px_th
        faces = []
        if m["tag_faces"] in ("top", "both"):
            faces.append(("top", m["height"]))
        if m["tag_faces"] in ("sides", "both"):
            faces.append(("side", max(m["height"] / 2, s / 2 + 0.02)))
        for kind, zt in faces:
            dz = zt - alt
            r = np.sqrt(X ** 2 + Y ** 2 + dz ** 2)
            # camera frame angles
            fwd = np.array([math.cos(pitch), 0, -math.sin(pitch)])
            right = np.array([0, -1, 0.0])
            down = np.cross(fwd, right)
            Dv = np.column_stack([X, Y, np.full(len(X), dz)])
            zf = Dv @ fwd
            xi = np.arctan2(Dv @ right, zf)
            yi = np.arctan2(Dv @ down, zf)
            half = np.arctan2(s / 2, r)
            infov = (zf > 0) & (np.abs(xi) < self.cam.hfov / 2 - half) & (np.abs(yi) < self.cam.vfov / 2 - half)
            dn = Dv / r[:, None]
            if kind == "top":
                cosn = np.abs(dn[:, 2])
                px = c.fx * s * cosn / r
            else:
                # best-facing of 4 vertical faces: horizontal angle to its normal <= 45 deg,
                # use a typical 30 deg. Projected axes: vertical -> horiz, horizontal -> sqrt(1-h^2 sin^2 a)
                horiz = np.sqrt(dn[:, 0] ** 2 + dn[:, 1] ** 2)
                p_vert = horiz
                p_hor = np.sqrt(np.maximum(1 - (horiz * math.sin(math.radians(30))) ** 2, 0))
                px = c.fx * s * np.minimum(p_vert, p_hor) / r
            blur = c.fx * speed * c.exposure_s / r
            ok |= infov & (px >= th + c.blur_gain * blur + 1.0)
        return np.column_stack([X[ok], Y[ok]])

    def radius(self, speed):
        P = self.points(speed)
        if len(P) == 0:
            return 0.3
        return float(np.percentile(np.linalg.norm(P, axis=1), 90))

    def half_width(self, speed):
        P = self.points(speed)
        if len(P) == 0:
            return 0.2
        return float(np.percentile(np.abs(P[:, 1]), 95))


def frontier_cells(state):
    """Free cells adjacent (4-neighbourhood) to unknown cells."""
    free = state == FREE
    unk = state == UNKNOWN
    nb = np.zeros_like(unk)
    nb[1:, :] |= unk[:-1, :]
    nb[:-1, :] |= unk[1:, :]
    nb[:, 1:] |= unk[:, :-1]
    nb[:, :-1] |= unk[:, 1:]
    return free & nb
