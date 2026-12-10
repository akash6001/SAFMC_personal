"""Point-to-line ICP (Censi, ICRA 2008) as used by the team's NanoSLAM port.

Acceptance rules follow the firmware [urex Table B.2]: correspondence distance 0.77 m,
inlier distance 0.15 m, >= 50 % inliers and >= 15 points, correction <= 0.30 m / 15 deg,
single-wall (degenerate) matches rejected.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree


class RefScan:
    """Reference point set with per-point line normals (PCA of 5 neighbours)."""

    def __init__(self, pts, normals=None, k=5, planarity_max=0.25):
        pts = np.asarray(pts, float)
        if normals is not None:
            n = np.asarray(normals, float)
            keep = np.linalg.norm(n, axis=1) > 0.5 if len(n) else np.zeros(0, bool)
            self.pts = pts[keep]
            self.n = n[keep]
            self.w = np.ones(len(self.pts))
            self.tree = cKDTree(self.pts) if len(self.pts) else None
        else:
            self.pts = pts
            self.tree = cKDTree(self.pts) if len(self.pts) else None
            self.n, self.w = self._normals(k, planarity_max)

    def _normals(self, k, planarity_max):
        P = self.pts
        if len(P) < 3:
            return np.zeros((len(P), 2)), np.zeros(len(P))
        kk = min(k, len(P))
        d, j = self.tree.query(P, k=kk)
        nb = P[j]                                  # (N,k,2)
        c = nb - nb.mean(axis=1, keepdims=True)
        cxx = np.mean(c[..., 0] ** 2, axis=1)
        cyy = np.mean(c[..., 1] ** 2, axis=1)
        cxy = np.mean(c[..., 0] * c[..., 1], axis=1)
        ang = 0.5 * np.arctan2(2 * cxy, cxx - cyy)        # principal direction
        n = np.column_stack([-np.sin(ang), np.cos(ang)])
        tr = cxx + cyy
        det = cxx * cyy - cxy ** 2
        disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
        l1 = tr / 2 + disc
        l2 = tr / 2 - disc
        plan = l2 / np.maximum(l1, 1e-12)
        w = (plan < planarity_max).astype(float)
        w[d[:, -1] > 0.4] = 0.0                    # isolated points
        return n, w


def icp_p2l(src, ref: RefScan, init, prm, max_iters=None):
    """Align src (body pts) onto ref. Returns (T, ok, info).

    T = pose of the src frame expressed in the ref frame (x, y, th).
    prm: object with corr_dist, inlier_dist, min_inlier_ratio, min_inliers,
         max_corr_m, max_corr_deg, degeneracy_ratio, icp_iters.
    """
    src = np.asarray(src, float)
    T = np.array(init, float)
    info = {"inliers": 0, "ratio": 0.0, "iters": 0, "reason": ""}
    if ref.tree is None or len(src) < prm.min_inliers or len(ref.pts) < prm.min_inliers:
        info["reason"] = "too few points"
        return T, False, info
    iters = prm.icp_iters if max_iters is None else max_iters
    corr = prm.corr_dist
    inl_d = prm.inlier_dist
    A = None
    for it in range(iters):
        c, s = math.cos(T[2]), math.sin(T[2])
        q = np.column_stack([c * src[:, 0] - s * src[:, 1] + T[0], s * src[:, 0] + c * src[:, 1] + T[1]])
        d, j = ref.tree.query(q, distance_upper_bound=corr)
        v = np.isfinite(d)
        if v.sum() < prm.min_inliers:
            info["reason"] = "no correspondences"
            return T, False, info
        jj = j[v]
        n = ref.n[jj]
        w = ref.w[jj]
        e = np.sum(n * (q[v] - ref.pts[jj]), axis=1)
        # Huber-like robust weights; points beyond the inlier distance get small weight
        aw = np.abs(e)
        w = w * np.where(aw < inl_d, 1.0, inl_d / np.maximum(aw, 1e-9) * 0.2)
        sp = src[v]
        dq = np.column_stack([-s * sp[:, 0] - c * sp[:, 1], c * sp[:, 0] - s * sp[:, 1]])
        J = np.column_stack([n[:, 0], n[:, 1], np.sum(n * dq, axis=1)])
        JW = J * w[:, None]
        H = JW.T @ J + np.diag([1e-6, 1e-6, 1e-6])
        g = JW.T @ e
        try:
            delta = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            info["reason"] = "singular"
            return T, False, info
        T += delta
        T[2] = (T[2] + math.pi) % (2 * math.pi) - math.pi
        info["iters"] = it + 1
        A = (n, w, aw)
        if abs(delta[0]) < 5e-4 and abs(delta[1]) < 5e-4 and abs(delta[2]) < 2e-4:
            break
    # final evaluation
    c, s = math.cos(T[2]), math.sin(T[2])
    q = np.column_stack([c * src[:, 0] - s * src[:, 1] + T[0], s * src[:, 0] + c * src[:, 1] + T[1]])
    d, j = ref.tree.query(q, distance_upper_bound=corr)
    v = np.isfinite(d)
    jj = j[v]
    e = np.abs(np.sum(ref.n[jj] * (q[v] - ref.pts[jj]), axis=1))
    good = (e < inl_d) & (ref.w[jj] > 0)
    n_in = int(good.sum())
    ratio = n_in / max(len(src), 1)
    info["inliers"] = n_in
    info["ratio"] = ratio
    dT = T - np.asarray(init, float)
    dT[2] = (dT[2] + math.pi) % (2 * math.pi) - math.pi
    if n_in < prm.min_inliers or ratio < prm.min_inlier_ratio:
        info["reason"] = "low overlap"
        return T, False, info
    if math.hypot(dT[0], dT[1]) > prm.max_corr_m or abs(dT[2]) > math.radians(prm.max_corr_deg):
        info["reason"] = "correction too large"
        return T, False, info
    nn = ref.n[jj][good]
    M = nn.T @ nn
    ev = np.linalg.eigvalsh(M)
    if ev[0] / max(ev[1], 1e-9) < prm.degeneracy_ratio:
        info["reason"] = "single wall"
        return T, False, info
    info["reason"] = "ok"
    return T, True, info
