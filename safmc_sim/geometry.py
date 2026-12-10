"""Vectorised 2D geometry: rays, segments, circles, SE(2) helpers."""
from __future__ import annotations

import math

import numpy as np

INF = np.inf


def wrap(a):
    """Wrap angle(s) to (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def rot(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


def rotate(v, th):
    """Rotate (...,2) vectors by angle(s) th (broadcast)."""
    v = np.asarray(v, float)
    c, s = np.cos(th), np.sin(th)
    x, y = v[..., 0], v[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], axis=-1)


# ---------------------------------------------------------------- SE(2)
def compose(a, b):
    """a (+) b for poses (x, y, th); broadcasts over leading dims."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.ndim == 1 and b.ndim == 1:
        c, s = math.cos(a[2]), math.sin(a[2])
        th = (a[2] + b[2] + math.pi) % (2 * math.pi) - math.pi
        return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], th])
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    x = a[..., 0] + c * b[..., 0] - s * b[..., 1]
    y = a[..., 1] + s * b[..., 0] + c * b[..., 1]
    return np.stack([x, y, wrap(a[..., 2] + b[..., 2])], axis=-1)


def inverse(a):
    a = np.asarray(a, float)
    if a.ndim == 1:
        c, s = math.cos(a[2]), math.sin(a[2])
        return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], (-a[2] + math.pi) % (2 * math.pi) - math.pi])
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    x = -c * a[..., 0] - s * a[..., 1]
    y = s * a[..., 0] - c * a[..., 1]
    return np.stack([x, y, wrap(-a[..., 2])], axis=-1)


def between(a, b):
    """Relative pose of b in a's frame: a^-1 (+) b."""
    return compose(inverse(a), b)


def transform_points(pose, pts):
    pts = np.asarray(pts, float)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.column_stack([pose[0] + c * pts[:, 0] - s * pts[:, 1],
                            pose[1] + s * pts[:, 0] + c * pts[:, 1]])


# ---------------------------------------------------------------- rays
def ray_segments(O, D, S):
    """Distances along rays to segments.

    O (R,2) origins, D (R,2) unit directions, S (M,4) segments [x0,y0,x1,y1].
    Returns t (R,M) with inf where no hit (t>1e-6, 0<=u<=1).
    """
    if len(S) == 0:
        return np.full((len(O), 0), INF)
    P = S[None, :, 0:2]
    E = S[None, :, 2:4] - S[None, :, 0:2]
    d = D[:, None, :]
    w = P - O[:, None, :]
    denom = d[..., 0] * E[..., 1] - d[..., 1] * E[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[..., 0] * E[..., 1] - w[..., 1] * E[..., 0]) / denom
        u = (w[..., 0] * d[..., 1] - w[..., 1] * d[..., 0]) / denom
    ok = (np.abs(denom) > 1e-12) & (t > 1e-6) & (u >= 0) & (u <= 1)
    return np.where(ok, t, INF)


def ray_circles(O, D, C):
    """Distances along rays to circles C (K,3) [cx,cy,r]. Returns (R,K)."""
    if len(C) == 0:
        return np.full((len(O), 0), INF)
    oc = O[:, None, :] - C[None, :, 0:2]
    b = np.einsum("rkj,rj->rk", oc, D)
    c = np.einsum("rkj,rkj->rk", oc, oc) - C[None, :, 2] ** 2
    disc = b * b - c
    with np.errstate(invalid="ignore"):
        sq = np.sqrt(np.maximum(disc, 0))
    t1 = -b - sq
    t2 = -b + sq
    t = np.where(t1 > 1e-6, t1, np.where(t2 > 1e-6, 0.0 * t2 + 1e-6, INF))  # inside circle -> ~0
    return np.where(disc >= 0, t, INF)


def segments_cross_any(P0, P1, S, eps=1e-9):
    """For each pair (P0[i],P1[i]) count crossings with segments S. Returns (N,) int."""
    if len(S) == 0 or len(P0) == 0:
        return np.zeros(len(P0), int)
    d = P1 - P0
    L = np.linalg.norm(d, axis=1)
    L = np.where(L < 1e-12, 1e-12, L)
    D = d / L[:, None]
    t = ray_segments(P0, D, S)
    return np.sum(t < (L[:, None] - eps), axis=1)


def segments_hit_circles(P0, P1, C):
    """True where segment P0->P1 passes through any circle in C."""
    if len(C) == 0 or len(P0) == 0:
        return np.zeros(len(P0), bool)
    d = P1 - P0
    L2 = np.maximum(np.sum(d * d, axis=1), 1e-12)
    w = C[None, :, 0:2] - P0[:, None, :]
    u = np.clip(np.einsum("nkj,nj->nk", w, d) / L2[:, None], 0, 1)
    closest = P0[:, None, :] + u[..., None] * d[:, None, :]
    dist = np.linalg.norm(closest - C[None, :, 0:2], axis=2)
    return np.any(dist < C[None, :, 2], axis=1)


def point_segment_dist(P, S):
    """Distance from points P (N,2) to segments S (M,4). Returns (N,M)."""
    if len(S) == 0:
        return np.full((len(P), 0), INF)
    A = S[None, :, 0:2]
    E = S[None, :, 2:4] - A
    L2 = np.maximum(np.sum(E * E, axis=2), 1e-12)
    w = P[:, None, :] - A
    u = np.clip(np.sum(w * E, axis=2) / L2, 0, 1)
    closest = A + u[..., None] * E
    return np.linalg.norm(P[:, None, :] - closest, axis=2)


def seg_seg_dist(a, b):
    """Minimum distance between two segments a, b given as (4,) arrays."""
    def pd(p, s):
        return point_segment_dist(np.asarray([p]), np.asarray([s]))[0, 0]
    A = np.asarray(a, float)
    B = np.asarray(b, float)
    if segments_cross_any(A[None, :2], A[None, 2:], B[None, :])[0] > 0:
        return 0.0
    return min(pd(A[:2], B), pd(A[2:], B), pd(B[:2], A), pd(B[2:], A))


def wall_to_rect_segments(x0, y0, x1, y1, thick):
    """Convert a wall centre-line + thickness into its 4 boundary segments."""
    d = np.array([x1 - x0, y1 - y0], float)
    L = np.linalg.norm(d)
    if L < 1e-9:
        return np.zeros((0, 4))
    u = d / L
    n = np.array([-u[1], u[0]]) * thick / 2
    e = u * thick / 2
    p0 = np.array([x0, y0]) - e
    p1 = np.array([x1, y1]) + e
    a, b, c, dd = p0 + n, p1 + n, p1 - n, p0 - n
    return np.array([[*a, *b], [*b, *c], [*c, *dd], [*dd, *a]])


def poly_contains(poly, P):
    """Points-in-axis-aligned-rect helper: poly = (xmin, ymin, xmax, ymax)."""
    P = np.atleast_2d(P)
    return (P[:, 0] >= poly[0]) & (P[:, 0] <= poly[2]) & (P[:, 1] >= poly[1]) & (P[:, 1] <= poly[3])
