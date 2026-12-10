"""Grid path planning on a drone's knowledge map, plus reactive avoidance.

Planner: 8-connected Dijkstra (scipy csgraph) over the coarse knowledge grid.
Occupied cells are inflated by the drone radius + margin; unknown cells are allowed
at a higher cost (optimistic exploration). Paths are shortened by line-of-sight
string pulling on the inflated grid.

Reactive layer (runs on raw ToF zones, independent of the map):
  stop   if >= min_zones zones in the travel sector are closer than d_stop
  slow   linearly between d_stop and d_slow
  repel  push away from any zone closer than d_repel
Inter-drone: repulsive field or Buffered Voronoi Cells [Zhou et al., RA-L 2017] on the
neighbours' broadcast positions (which carry their localisation error and latency).
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.sparse.csgraph import dijkstra

from . import geometry as G
from .mapping import FREE, OCC, UNKNOWN

BIG = 1e9


class GridPlanner:
    def __init__(self, ny, nx, res, ox, oy):
        self.ny, self.nx, self.res, self.ox, self.oy = ny, nx, res, ox, oy
        n = ny * nx
        ii, jj = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        rows, cols, lens = [], [], []
        for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1), (0, -1), (-1, 0), (-1, -1), (-1, 1)):
            a_i, a_j = ii, jj
            b_i, b_j = ii + di, jj + dj
            ok = (b_i >= 0) & (b_i < ny) & (b_j >= 0) & (b_j < nx)
            rows.append((a_i * nx + a_j)[ok])
            cols.append((b_i * nx + b_j)[ok])
            lens.append(np.full(ok.sum(), math.hypot(di, dj) * res))
        self.rows = np.concatenate(rows)
        self.cols = np.concatenate(cols)
        self.lens = np.concatenate(lens)
        order = np.lexsort((self.cols, self.rows))
        self.rows, self.cols, self.lens = self.rows[order], self.cols[order], self.lens[order]
        self.mat = sp.csr_matrix((self.lens.copy(), (self.rows, self.cols)), shape=(n, n))
        # csr keeps our sorted order -> data aligns with self.lens
        self.n = n

    def cell(self, p):
        j = int(np.clip(math.floor((p[0] - self.ox) / self.res), 0, self.nx - 1))
        i = int(np.clip(math.floor((p[1] - self.oy) / self.res), 0, self.ny - 1))
        return i, j

    def center(self, idx):
        idx = np.atleast_1d(idx)
        i, j = idx // self.nx, idx % self.nx
        return np.column_stack([self.ox + (j + 0.5) * self.res, self.oy + (i + 0.5) * self.res])

    def cost_map(self, state, inflate_cells, unknown_cost, soft_cells=2, extra_block=None):
        occ = state == OCC
        if extra_block is not None:
            occ = occ | extra_block
        if inflate_cells > 0 and occ.any():
            yy, xx = np.mgrid[-inflate_cells:inflate_cells + 1, -inflate_cells:inflate_cells + 1]
            st = (xx ** 2 + yy ** 2) <= inflate_cells ** 2 + 0.5
            blocked = binary_dilation(occ, structure=st)
        else:
            blocked = occ.copy()
        cost = np.where(state == UNKNOWN, unknown_cost, 1.0).astype(float)
        if soft_cells > 0 and occ.any():
            d = distance_transform_edt(~occ)
            near = (d > inflate_cells) & (d <= inflate_cells + soft_cells)
            cost = cost + near * 1.5
        cost[blocked] = BIG
        self._occ = occ
        return cost, blocked

    def distances(self, cost, start_p):
        """Dijkstra from start. Returns (dist (ny,nx), predecessors)."""
        i, j = self.cell(start_p)
        if cost[i, j] >= BIG:
            # start inside the inflation band: open nearby inflated (not occupied) cells
            cost = cost.copy()
            r = 3
            i0, i1, j0, j1 = max(0, i - r), min(self.ny, i + r + 1), max(0, j - r), min(self.nx, j + r + 1)
            sub = cost[i0:i1, j0:j1]
            occ = self._occ[i0:i1, j0:j1]
            sub[(sub >= BIG) & ~occ] = 20.0
        c = cost.ravel()
        self.mat.data = self.lens * 0.5 * (c[self.rows] + c[self.cols])
        s = i * self.nx + j
        d, pred = dijkstra(self.mat, directed=True, indices=s, return_predecessors=True)
        d = d.reshape(self.ny, self.nx)
        d[d >= BIG / 10] = np.inf
        return d, pred

    def path_to(self, pred, goal_p, start_p, blocked=None):
        """Walk the predecessor tree from the goal back to its root (the cell the
        distances were computed from) and prepend the current start position."""
        gi, gj = self.cell(goal_p)
        g = gi * self.nx + gj
        cells = [g]
        k = g
        guard = 0
        while pred[k] >= 0 and guard < self.n:
            k = pred[k]
            cells.append(k)
            guard += 1
        if len(cells) == 1:
            si, sj = self.cell(start_p)
            if g != si * self.nx + sj and np.linalg.norm(np.asarray(goal_p) - np.asarray(start_p)) > self.res * 1.5:
                return None
        cells.reverse()
        pts = self.center(np.array(cells))
        pts = np.vstack([np.asarray(start_p)[None], pts[1:], np.asarray(goal_p)[None]]) if len(pts) > 1 \
            else np.vstack([np.asarray(start_p)[None], np.asarray(goal_p)[None]])
        if blocked is not None:
            pts = self.shortcut(pts, blocked)
        return pts

    def shortcut(self, pts, blocked, window=40, ns=24):
        """Greedy line-of-sight string pulling (vectorised over candidate end points)."""
        if len(pts) <= 2:
            return pts
        out = [pts[0]]
        k = 0
        n = len(pts)
        s = np.linspace(0, 1, ns)[1:-1]
        while k < n - 1:
            M = np.arange(k + 1, min(n, k + window + 1))
            a = pts[k]
            B = pts[M]
            P = a[None, None, :] + s[None, :, None] * (B[:, None, :] - a[None, None, :])
            j = np.clip(np.floor((P[..., 0] - self.ox) / self.res).astype(int), 0, self.nx - 1)
            i = np.clip(np.floor((P[..., 1] - self.oy) / self.res).astype(int), 0, self.ny - 1)
            free = ~blocked[i, j].any(axis=1)
            free[0] = True
            far = M[np.nonzero(free)[0][-1]]
            out.append(pts[far])
            k = int(far)
        return np.array(out)

    def segment_free(self, a, b, blocked):
        L = float(np.linalg.norm(b - a))
        n = max(2, int(L / (self.res * 0.5)) + 1)
        s = np.linspace(0, 1, n)
        P = a[None, :] + s[:, None] * (b - a)[None, :]
        j = np.clip(np.floor((P[:, 0] - self.ox) / self.res).astype(int), 0, self.nx - 1)
        i = np.clip(np.floor((P[:, 1] - self.oy) / self.res).astype(int), 0, self.ny - 1)
        return not blocked[i, j][1:-1].any() if n > 2 else True


def carrot_on_path(path, pos, lookahead):
    """Point on the polyline at arc length `lookahead` beyond the closest point to pos."""
    if path is None or len(path) == 0:
        return None, 0
    if len(path) == 1:
        return path[0], 0
    seg = path[1:] - path[:-1]
    L2 = np.maximum(np.sum(seg * seg, axis=1), 1e-12)
    u = np.clip(np.sum((pos - path[:-1]) * seg, axis=1) / L2, 0, 1)
    proj = path[:-1] + u[:, None] * seg
    d = np.linalg.norm(proj - pos, axis=1)
    k = int(np.argmin(d))
    rem = lookahead
    p = proj[k]
    while k < len(seg):
        to_end = np.linalg.norm(path[k + 1] - p)
        if to_end >= rem:
            return p + (path[k + 1] - p) / max(to_end, 1e-9) * rem, k
        rem -= to_end
        k += 1
        p = path[k]
    return path[-1], len(seg)


def reactive(carrot, pos, yaw_est, rowmin, beam_ang, av, speed):
    """Apply ToF stop/slow/repel. Returns (carrot, speed, blocked)."""
    if rowmin is None:
        return carrot, speed, False
    ang = yaw_est + beam_ang
    dirs = np.column_stack([np.cos(ang), np.sin(ang)])
    r = np.where(np.isfinite(rowmin), rowmin, np.inf)
    # repulsion from anything closer than d_repel (always applied, also when hovering)
    close = r < av.d_repel
    push = np.zeros(2)
    if close.any():
        w = (av.d_repel - r[close]) / av.d_repel
        push = -np.sum(dirs[close] * w[:, None], axis=0) / max(close.sum() ** 0.5, 1.0)
        push *= av.k_repel
    # emergency: something within d_emergency -> move straight away from it
    d_em = getattr(av, "d_emergency", 0.0)
    if d_em > 0 and np.sum(r < d_em) >= 1:
        k = np.argsort(r)[: max(1, av.min_zones)]
        away = -np.mean(dirs[k], axis=0)
        nrm = np.linalg.norm(away)
        if nrm > 1e-6:
            return pos + away / nrm * 0.35, max(speed, 0.3), True
    v = carrot - pos
    dist = float(np.linalg.norm(v))
    if dist < 1e-6:
        return pos + push, speed, False
    u = v / dist
    cosang = dirs @ u
    sector = cosang >= math.cos(math.radians(av.sector_deg))
    blocked = np.sum(sector & (r < av.d_stop)) >= av.min_zones
    rs = np.sort(r[sector])
    rmin = rs[min(av.min_zones - 1, len(rs) - 1)] if len(rs) else np.inf
    scale = 1.0
    if np.isfinite(rmin) and rmin < av.d_slow:
        scale = float(np.clip((rmin - av.d_stop) / max(av.d_slow - av.d_stop, 1e-3), 0.15, 1.0))
    if blocked:
        return pos + push, speed * 0.3, True
    return pos + u * dist * scale + push, speed * scale, False


def inter_drone(carrot, pos, nbrs, av):
    """nbrs: (K,2) neighbour positions (world, as broadcast)."""
    if nbrs is None or len(nbrs) == 0 or av.inter_drone == "none":
        return carrot
    d = nbrs - pos
    dist = np.linalg.norm(d, axis=1)
    near = dist < 2.5 * av.r_safe
    if not near.any():
        return carrot
    d, dist = d[near], np.maximum(dist[near], 1e-3)
    if av.inter_drone == "repulsive":
        close = dist < av.r_safe
        if close.any():
            w = (av.r_safe - dist[close]) / av.r_safe
            carrot = carrot - av.k_inter * np.sum(d[close] / dist[close, None] * w[:, None], axis=0)
        return carrot
    # Buffered Voronoi cell: n.(x - pos) <= |d|/2 - r_safe/2 for each neighbour
    x = carrot.copy()
    n = d / dist[:, None]
    b = dist / 2 - av.r_safe / 2
    for _ in range(10):
        viol = n @ (x - pos) - b
        k = int(np.argmax(viol))
        if viol[k] <= 1e-4:
            break
        x = x - viol[k] * n[k]
    return x
