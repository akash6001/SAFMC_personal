"""Play field generation following the SAFMC 2027 Category Swarm booklet (Section 3.2).

World frame: origin at the Start Area's outer-left corner, x to the right (0-18 m),
y towards the Unknown Search Area (0-18 m).

    y 18 +-----------------------------------------+  perimeter wall (2.0 m)
         |          Unknown Search Area 18 x 6.5    |  random inner walls + pillars
  y 11.5 +==door==+==================================+  inner wall with one doorway
         |  Known Search Area 11 x 6.5  |  VRA 7x6.5 |  room with two openings, wall at x~11
   y 5.0 +------------------------------+------------+
         |            Start Area 18 x 5              |  (netting on all sides)
   y 0.0 +-----------------------------------------+

The layout inside the Known Search Area follows the diagram with jitter (exact
positions are not given). The Unknown Search Area layout is randomised within the
booklet's constraints: walls >= 2 m apart, pillars >= 1 m from walls and each other.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import geometry as G

TARGET_TYPES = ("regular", "bonus", "fire", "comms")
ZONE_LABELS = ("1-2", "3-4", "5-6", "7+")


@dataclass
class Wall:
    x0: float
    y0: float
    x1: float
    y1: float
    t: float = 0.10
    kind: str = "inner"   # inner | perimeter | net

    def seg(self):
        return np.array([self.x0, self.y0, self.x1, self.y1])


@dataclass
class Target:
    id: int
    type: str
    x: float
    y: float
    tag_id: int
    area: str = ""

    @property
    def p(self):
        return np.array([self.x, self.y])


@dataclass
class Arena:
    W: float
    H: float
    y_band: float            # start/known boundary (5.0)
    y_unknown: float         # known/unknown boundary wall y (~11.5)
    x_known: float           # known/VRA boundary (11.0)
    door: tuple              # (x0, x1) of the doorway gap in the boundary wall
    walls: list
    nets: list
    pillars: np.ndarray      # (K,4) cx, cy, r, base_r
    targets: list
    zones: list              # [(label, xmin, ymin, xmax, ymax)]
    prior_walls: list        # walls the team "knows" (nominal diagram layout)
    marker: dict
    pillar_base_h: float
    wall_h: float
    poor_floor: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # circles x,y,r
    # caches
    _wall_segs: np.ndarray = None
    _wall_rect_segs: np.ndarray = None
    _wall_t: np.ndarray = None

    # ------------------------------------------------------------ geometry caches
    def finalize(self):
        self._wall_segs = np.array([w.seg() for w in self.walls]) if self.walls else np.zeros((0, 4))
        self._wall_t = np.array([w.t for w in self.walls]) if self.walls else np.zeros(0)
        rs = [G.wall_to_rect_segments(w.x0, w.y0, w.x1, w.y1, w.t) for w in self.walls]
        self._wall_rect_segs = np.vstack(rs) if rs else np.zeros((0, 4))
        self.net_segs = np.array([w.seg() for w in self.nets]) if self.nets else np.zeros((0, 4))
        # ToF "tall" segments: wall faces (kind 0) + nets (kind 1)
        self.tof_segs = np.vstack([self._wall_rect_segs, self.net_segs])
        self.tof_seg_kind = np.concatenate([np.zeros(len(self._wall_rect_segs), int),
                                            np.ones(len(self.net_segs), int)])
        d = self.tof_segs[:, 2:4] - self.tof_segs[:, 0:2]
        L = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        self.tof_seg_dir = d / L[:, None]
        # LOS blockers: wall faces and pillar bodies
        self.pillar_circles = (self.pillars[:, :3].copy() if len(self.pillars) else np.zeros((0, 3)))
        # low objects: pillar bases + markers (x, y, r, z_top)
        low = [[p[0], p[1], p[3], self.pillar_base_h] for p in self.pillars]
        mr = self.marker["footprint"] / 2 * 1.13  # square -> circle of equal area
        for t in self.targets:
            low.append([t.x, t.y, mr, self.marker["height"]])
        self.low_objs = np.array(low) if low else np.zeros((0, 4))
        return self

    @property
    def wall_segs(self):
        return self._wall_segs

    @property
    def wall_rect_segs(self):
        return self._wall_rect_segs

    def wall_clearance(self, P):
        """Distance from points to the nearest wall surface or pillar surface (N,)."""
        P = np.atleast_2d(np.asarray(P, float))
        d = np.full(len(P), np.inf)
        if len(self._wall_segs):
            dw = G.point_segment_dist(P, self._wall_segs) - self._wall_t[None, :] / 2
            d = np.minimum(d, dw.min(axis=1))
        if len(self.pillars):
            dp = np.linalg.norm(P[:, None, :] - self.pillars[None, :, :2], axis=2) - self.pillars[None, :, 2]
            d = np.minimum(d, dp.min(axis=1))
        return d

    def ground_clearance(self, P):
        """Like wall_clearance but uses pillar bases (for landing spots)."""
        P = np.atleast_2d(np.asarray(P, float))
        d = np.full(len(P), np.inf)
        if len(self._wall_segs):
            dw = G.point_segment_dist(P, self._wall_segs) - self._wall_t[None, :] / 2
            d = np.minimum(d, dw.min(axis=1))
        if len(self.pillars):
            dp = np.linalg.norm(P[:, None, :] - self.pillars[None, :, :2], axis=2) - self.pillars[None, :, 3]
            d = np.minimum(d, dp.min(axis=1))
        return d

    def los(self, P0, P1):
        """Line of sight per booklet: no wall or pillar on the straight line. (N,) bool."""
        P0 = np.atleast_2d(np.asarray(P0, float))
        P1 = np.atleast_2d(np.asarray(P1, float))
        blocked = G.segments_cross_any(P0, P1, self._wall_rect_segs) > 0
        blocked |= G.segments_hit_circles(P0, P1, self.pillar_circles)
        return ~blocked

    def walls_crossed(self, P0, P1):
        """Number of wall *walls* (not faces) crossed, for radio loss. (N,)"""
        n = G.segments_cross_any(np.atleast_2d(P0), np.atleast_2d(P1), self._wall_segs)
        return n

    def area_of(self, P):
        """0 start, 1 known, 2 vra, 3 unknown, -1 outside."""
        P = np.atleast_2d(P)
        a = np.full(len(P), -1)
        inside = (P[:, 0] >= 0) & (P[:, 0] <= self.W) & (P[:, 1] >= 0) & (P[:, 1] <= self.H)
        a[inside & (P[:, 1] < self.y_band)] = 0
        band = inside & (P[:, 1] >= self.y_band) & (P[:, 1] < self.y_unknown)
        a[band & (P[:, 0] < self.x_known)] = 1
        a[band & (P[:, 0] >= self.x_known)] = 2
        a[inside & (P[:, 1] >= self.y_unknown)] = 3
        return a

    def in_field(self, P):
        P = np.atleast_2d(P)
        return (P[:, 0] > 0) & (P[:, 0] < self.W) & (P[:, 1] > 0) & (P[:, 1] < self.H)

    def zone_index(self, P, r=0.0):
        """Index of the reporting zone that fully contains a disc of radius r, else -1."""
        P = np.atleast_2d(P)
        idx = np.full(len(P), -1)
        for k, (_, x0, y0, x1, y1) in enumerate(self.zones):
            inside = (P[:, 0] - r >= x0) & (P[:, 0] + r <= x1) & (P[:, 1] - r >= y0) & (P[:, 1] + r <= y1)
            idx[inside] = k
        return idx

    def poor_floor_at(self, P):
        P = np.atleast_2d(P)
        if len(self.poor_floor) == 0:
            return np.zeros(len(P), bool)
        d = np.linalg.norm(P[:, None, :] - self.poor_floor[None, :, :2], axis=2)
        return np.any(d < self.poor_floor[None, :, 2], axis=1)

    def doorway_center(self):
        return np.array([(self.door[0] + self.door[1]) / 2, self.y_unknown])

    # ------------------------------------------------------------ rasterisation
    def occupancy(self, res=0.05, inflate=0.0, use_base=False, walls=None, include_pillars=True):
        """Boolean grid (ny, nx) of occupied cells; cell (i,j) centre = ((j+.5)res, (i+.5)res)."""
        nx, ny = int(round(self.W / res)), int(round(self.H / res))
        xs = (np.arange(nx) + 0.5) * res
        ys = (np.arange(ny) + 0.5) * res
        occ = np.zeros((ny, nx), bool)
        for w in (self.walls if walls is None else walls):
            rasterize_wall(occ, w, res, inflate + res / 2)   # conservative: any overlap
        if include_pillars:
            for p in self.pillars:
                r = (p[3] if use_base else p[2]) + inflate
                i0, i1 = max(0, int((p[1] - r) / res)), min(ny, int((p[1] + r) / res) + 2)
                j0, j1 = max(0, int((p[0] - r) / res)), min(nx, int((p[0] + r) / res) + 2)
                X, Y = np.meshgrid(xs[j0:j1], ys[i0:i1])
                occ[i0:i1, j0:j1] |= (X - p[0]) ** 2 + (Y - p[1]) ** 2 <= r * r
        return occ


def rasterize_wall(occ, w, res, inflate=0.0):
    ny, nx = occ.shape
    p0 = np.array([w.x0, w.y0])
    p1 = np.array([w.x1, w.y1])
    d = p1 - p0
    L = np.linalg.norm(d)
    if L < 1e-9:
        return
    u = d / L
    n = np.array([-u[1], u[0]])
    half_t = w.t / 2 + inflate
    ext = half_t + 0.0
    xmin, xmax = min(w.x0, w.x1) - ext - res, max(w.x0, w.x1) + ext + res
    ymin, ymax = min(w.y0, w.y1) - ext - res, max(w.y0, w.y1) + ext + res
    j0, j1 = max(0, int(xmin / res)), min(nx, int(xmax / res) + 2)
    i0, i1 = max(0, int(ymin / res)), min(ny, int(ymax / res) + 2)
    if j1 <= j0 or i1 <= i0:
        return
    X, Y = np.meshgrid((np.arange(j0, j1) + 0.5) * res, (np.arange(i0, i1) + 0.5) * res)
    rx, ry = X - p0[0], Y - p0[1]
    along = rx * u[0] + ry * u[1]
    across = rx * n[0] + ry * n[1]
    m = (along >= -inflate - w.t / 2) & (along <= L + inflate + w.t / 2) & (np.abs(across) <= half_t)
    occ[i0:i1, j0:j1] |= m


# ====================================================================== generator
def _u(rng, lohi):
    lo, hi = lohi
    return float(rng.uniform(lo, hi))


def _ui(rng, lohi):
    lo, hi = lohi
    return int(rng.integers(lo, hi + 1))


def _nominal_layout(c, mode, jitter, rng):
    """Walls of the diagram layout. jitter=0 -> nominal (prior map)."""
    W, H = c.field_w, c.field_h
    yb = c.start_depth + c.band_depth                      # 11.5
    j = (lambda s=1.0: float(rng.uniform(-jitter, jitter)) * s) if jitter > 0 else (lambda s=1.0: 0.0)
    t = c.wall_thickness
    walls = []
    y_unk = yb + j(0.5)
    if jitter > 0:
        dc = _u(rng, c.doorway_center_x)
        dw = _u(rng, c.doorway_width)
    else:
        dc = float(np.mean(c.doorway_center_x))
        dw = float(c.doorway_width[0])
    door = (dc - dw / 2, dc + dw / 2)
    walls.append(Wall(0.0, y_unk, door[0], y_unk, t, "inner"))
    walls.append(Wall(door[1], y_unk, W, y_unk, t, "inner"))
    # perimeter
    walls.append(Wall(0.0, H, W, H, t, "perimeter"))
    if mode == "full":
        walls.append(Wall(0.0, 0.0, 0.0, H, t, "perimeter"))
        walls.append(Wall(W, 0.0, W, H, t, "perimeter"))
    else:
        walls.append(Wall(0.0, y_unk, 0.0, H, t, "perimeter"))
        walls.append(Wall(W, y_unk, W, H, t, "perimeter"))
    # Known-area room (diagram: x 2.0-8.6, y 6.9-9.5, openings x 4.0-6.5 top and bottom)
    rx0 = 2.0 + j()
    rx1 = 8.6 + j()
    ry0 = 6.9 + j(0.5)
    ry1 = 9.5 + j(0.5)
    rx0 = max(rx0, 2.0 if mode == "full" else 1.2)
    ry1 = min(ry1, y_unk - c.wall_gap_min)
    ry0 = min(ry0, ry1 - c.wall_gap_min)
    xv = c.known_w + j(0.3)                                # VRA side wall x ~ 11
    rx1 = min(rx1, xv - c.wall_gap_min)
    gc = 5.25 + j()
    gw = max(c.wall_gap_min, 2.5 + j(0.5))
    g0, g1 = gc - gw / 2, gc + gw / 2
    for yy in (ry0, ry1):
        walls.append(Wall(rx0, yy, g0, yy, t, "inner"))
        walls.append(Wall(g1, yy, rx1, yy, t, "inner"))
    walls.append(Wall(rx0, ry0, rx0, ry1, t, "inner"))
    walls.append(Wall(rx1, ry0, rx1, ry1, t, "inner"))
    # VRA partial wall (diagram: x ~11, y 7.0-9.5)
    vy0, vy1 = 7.0 + j(0.5), 9.5 + j(0.5)
    walls.append(Wall(xv, vy0, xv, vy1, t, "inner"))
    return walls, y_unk, door


def _zones():
    z = []
    rows = [(8.75, 10.75), (5.75, 7.75)]   # upper row (1-2, 3-4), lower row (5-6, 7+)
    cols = [(12.0, 14.0), (15.0, 17.0)]
    k = 0
    for (y0, y1) in rows:
        for (x0, x1) in cols:
            z.append((ZONE_LABELS[k], x0, y0, x1, y1))
            k += 1
    return z


def generate(cfg, seed=None) -> Arena:
    c = cfg.arena
    rng = np.random.default_rng(cfg.arena_seed if seed is None else seed)
    for attempt in range(60):
        try:
            a = _generate_once(cfg, rng)
            return a
        except _Retry:
            continue
    raise RuntimeError("arena generation failed")


class _Retry(Exception):
    pass


def _generate_once(cfg, rng) -> Arena:
    c = cfg.arena
    mode = c.perimeter_mode
    W, H = c.field_w, c.field_h
    walls, y_unk, door = _nominal_layout(c, mode, c.layout_jitter_m, rng)
    prior_walls, _, _ = _nominal_layout(c, mode, 0.0, rng)
    t = c.wall_thickness
    # ------------------------------------------------- unknown-area walls
    n_w = _ui(rng, c.unknown_walls)
    door_c = np.array([(door[0] + door[1]) / 2, y_unk])
    door_box = (door[0] - 0.3, y_unk, door[1] + 0.3, y_unk + 2.2)   # keep entrance clear
    ux0, ux1, uy0, uy1 = 0.0, W, y_unk, H
    new_walls = []
    for k in range(n_w):
        ok = False
        for _ in range(300):
            L = _u(rng, c.unknown_wall_len)
            ang_mode = c.unknown_wall_angles
            if rng.random() < c.unknown_wall_attached_p:
                side = rng.choice(["top", "left", "right", "bottom"])
                if side == "top":
                    x = rng.uniform(ux0 + 2.0, ux1 - 2.0)
                    w = Wall(x, uy1, x, uy1 - L, t)
                elif side == "bottom":
                    x = rng.uniform(ux0 + 2.0, ux1 - 2.0)
                    w = Wall(x, uy0, x, uy0 + L, t)
                elif side == "left":
                    y = rng.uniform(uy0 + 2.0, uy1 - 2.0)
                    w = Wall(ux0, y, ux0 + L, y, t)
                else:
                    y = rng.uniform(uy0 + 2.0, uy1 - 2.0)
                    w = Wall(ux1, y, ux1 - L, y, t)
                attached = True
            else:
                cx = rng.uniform(ux0 + 2.0, ux1 - 2.0)
                cy = rng.uniform(uy0 + 2.0, uy1 - 2.0)
                if ang_mode == "any":
                    th = rng.uniform(0, math.pi)
                else:
                    th = 0.0 if rng.random() < 0.5 else math.pi / 2
                dx, dy = math.cos(th) * L / 2, math.sin(th) * L / 2
                w = Wall(cx - dx, cy - dy, cx + dx, cy + dy, t)
                attached = False
            s = w.seg()
            if not (ux0 - 1e-6 <= min(s[0], s[2]) and max(s[0], s[2]) <= ux1 + 1e-6 and
                    uy0 - 1e-6 <= min(s[1], s[3]) and max(s[1], s[3]) <= uy1 + 1e-6):
                continue
            # entrance clear
            pts = np.linspace(s[:2], s[2:], 20)
            if np.any(G.poly_contains(door_box, pts)):
                continue
            # gaps >= wall_gap_min to every other wall (the anchor wall it meets end-on is exempt)
            good = True
            for o in walls + new_walls:
                if attached and G.point_segment_dist(s[None, :2], o.seg()[None])[0, 0] < 0.06:
                    continue
                dd = G.seg_seg_dist(s, o.seg()) - t
                if dd < c.wall_gap_min - 1e-6:
                    good = False
                    break
            if good:
                new_walls.append(w)
                ok = True
                break
        if not ok:
            break
    walls = walls + new_walls
    # ------------------------------------------------- pillars (Unknown area)
    n_p = _ui(rng, c.pillars)
    pillars = []
    pr, pbr = c.pillar_radius, c.pillar_base_radius
    wsegs = np.array([w.seg() for w in walls])
    wts = np.array([w.t for w in walls])
    for k in range(n_p):
        for _ in range(400):
            p = np.array([rng.uniform(ux0 + 1.2, ux1 - 1.2), rng.uniform(uy0 + 1.2, uy1 - 1.2)])
            if G.poly_contains(door_box, p[None])[0]:
                continue
            dw = (G.point_segment_dist(p[None], wsegs)[0] - wts / 2 - pr).min()
            if dw < c.pillar_gap_min:
                continue
            if pillars:
                dp = np.linalg.norm(np.array(pillars)[:, :2] - p, axis=1) - 2 * pr
                if dp.min() < c.pillar_gap_min:
                    continue
            pillars.append([p[0], p[1], pr, pbr])
            break
    pillars = np.array(pillars) if pillars else np.zeros((0, 4))
    nets = [Wall(0, 0, W, 0, 0.0, "net"), Wall(W, 0, W, H, 0.0, "net"),
            Wall(W, H, 0, H, 0.0, "net"), Wall(0, H, 0, 0, 0.0, "net")]
    prior_walls = prior_walls + [Wall(n.x0, n.y0, n.x1, n.y1, 0.1, "net") for n in nets]
    arena = Arena(W=W, H=H, y_band=c.start_depth, y_unknown=y_unk, x_known=c.known_w,
                  door=door, walls=walls, nets=nets, pillars=pillars, targets=[],
                  zones=_zones(), prior_walls=prior_walls, marker=dict(c.marker),
                  pillar_base_h=c.pillar_base_height, wall_h=c.wall_height)
    arena.finalize()
    # ------------------------------------------------- poor-texture floor patches
    if c.floor_poor_texture_frac > 0:
        patches = []
        area_left = c.floor_poor_texture_frac * W * (H - c.start_depth)
        while area_left > 0:
            r = rng.uniform(0.7, 2.0)
            patches.append([rng.uniform(0, W), rng.uniform(c.start_depth, H), r])
            area_left -= math.pi * r * r
        arena.poor_floor = np.array(patches)
    # ------------------------------------------------- targets
    _place_targets(arena, cfg, rng)
    arena.finalize()
    return arena


def _landing_spots(arena, q, r_drone, others, n=24, rmin=0.35, rmax=0.85):
    ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
    spots = []
    for rr in (rmin + 0.1, (rmin + rmax) / 2, rmax):
        spots.append(np.column_stack([q[0] + rr * np.cos(ang), q[1] + rr * np.sin(ang)]))
    S = np.vstack(spots)
    ok = arena.ground_clearance(S) >= r_drone + 0.08
    ok &= arena.in_field(S)
    if len(others):
        d = np.linalg.norm(S[:, None, :] - np.asarray(others)[None, :, :], axis=2)
        ok &= np.all(d >= 0.35 + r_drone, axis=1)
    ok &= arena.los(S, np.repeat(q[None], len(S), 0))
    return S[ok]


def _place_targets(arena: Arena, cfg, rng):
    c = cfg.arena
    rd = cfg.drone.radius
    W, H = arena.W, arena.H
    yb = arena.y_unknown
    dc = arena.doorway_center()
    placed: list[Target] = []
    tag = [100]

    def region_box(region):
        if region == "known":
            return (0.4, arena.y_band + 0.4, arena.x_known - 0.4, yb - 0.4)
        return (0.4, yb + 0.4, W - 0.4, H - 0.4)

    def valid(p, region):
        if not arena.in_field(p[None])[0]:
            return False
        a = arena.area_of(p[None])[0]
        if (region == "known" and a != 1) or (region == "unknown" and a != 3):
            return False
        if arena.ground_clearance(p[None])[0] < c.target_wall_clearance:
            return False
        if np.linalg.norm(p - dc) < 1.6:
            return False
        if placed:
            d = np.linalg.norm(np.array([t.p for t in placed]) - p, axis=1)
            if d.min() < c.target_min_spacing:
                return False
        others = [t.p for t in placed]
        if len(_landing_spots(arena, p, rd, others)) < 3:
            return False
        return True

    def sample(region, near=None, hard=False):
        box = region_box(region)
        cands = []
        for _ in range(600):
            if near is not None:
                ang = rng.uniform(0, 2 * math.pi)
                r = rng.uniform(0.6, 2.4)
                p = near + r * np.array([math.cos(ang), math.sin(ang)])
            else:
                p = np.array([rng.uniform(box[0], box[2]), rng.uniform(box[1], box[3])])
            if valid(p, region):
                cands.append(p)
                if not hard or len(cands) >= 25:
                    break
        if not cands:
            raise _Retry()
        if not hard:
            return cands[0]
        C = np.array(cands)
        # "harder to rescue": near walls / corners, far from the entrance
        clr = arena.ground_clearance(C)
        far = np.linalg.norm(C - dc, axis=1) / 10.0
        score = 1.5 * (clr < 0.8) + 0.8 * far + rng.normal(0, 0.3, len(C))
        return C[int(np.argmax(score))]

    def add(tp, p, region):
        placed.append(Target(len(placed), tp, float(p[0]), float(p[1]), tag[0], region))
        tag[0] += 1

    n_reg = _ui(rng, c.n_regular)
    n_bon = _ui(rng, c.n_bonus)
    n_fire = _ui(rng, c.n_fire)
    for k in range(n_bon):
        region = "unknown" if (k == 0 or rng.random() < c.p_bonus_in_unknown) else "known"
        add("bonus", sample(region, hard=True), region)
    for k in range(n_reg):
        region = "unknown" if rng.random() < c.p_regular_in_unknown else "known"
        add("regular", sample(region), region)
    victims = [t for t in placed if t.type in ("regular", "bonus")]
    for k in range(n_fire):
        if k == 0:
            uv = [v for v in victims if v.area == "unknown"]
            if uv and rng.random() < c.p_fire_near_victim:
                v = uv[rng.integers(len(uv))]
                add("fire", sample("unknown", near=v.p), "unknown")
            else:
                add("fire", sample("unknown"), "unknown")
            continue
        if victims and rng.random() < c.p_fire_near_victim:
            v = victims[rng.integers(len(victims))]
            add("fire", sample(v.area, near=v.p), v.area)
        else:
            region = "unknown" if rng.random() < 0.5 else "known"
            add("fire", sample(region), region)
    # comms link: two terminals, >=1 in the Unknown area
    pa = sample("unknown")
    add("comms", pa, "unknown")
    region_b = "unknown" if rng.random() < c.p_comms_both_unknown else "known"
    for _ in range(50):
        pb = sample(region_b)
        if np.linalg.norm(pb - pa) >= 1.0:
            break
    add("comms", pb, region_b)
    arena.targets = placed


def describe(arena: Arena) -> str:
    cnt = {k: sum(1 for t in arena.targets if t.type == k) for k in TARGET_TYPES}
    inner_unknown = sum(1 for w in arena.walls if w.kind == "inner" and min(w.y0, w.y1) > arena.y_unknown + 0.01)
    return (f"door x=[{arena.door[0]:.2f},{arena.door[1]:.2f}] y={arena.y_unknown:.2f}; "
            f"{inner_unknown} unknown-area walls, {len(arena.pillars)} pillars; "
            f"victims {cnt['regular']} regular + {cnt['bonus']} bonus, {cnt['fire']} fires, 2 comms terminals")


def render_png(arena: Arena, path: str, extra=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.add_patch(plt.Rectangle((0, 0), arena.W, arena.y_band, color="#cfe8c0"))
    ax.add_patch(plt.Rectangle((0, arena.y_band), arena.x_known, arena.y_unknown - arena.y_band, color="#d9d9d9"))
    ax.add_patch(plt.Rectangle((arena.x_known, arena.y_band), arena.W - arena.x_known, arena.y_unknown - arena.y_band, color="#a9c7e8"))
    ax.add_patch(plt.Rectangle((0, arena.y_unknown), arena.W, arena.H - arena.y_unknown, color="#fff1bf"))
    for (lab, x0, y0, x1, y1) in arena.zones:
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, color="#dbe9f7", ec="#4a78b0"))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, lab, ha="center", va="center", fontsize=8)
    for w in arena.prior_walls:
        ax.plot([w.x0, w.x1], [w.y0, w.y1], color="#e07a5f", lw=1, ls="--", alpha=0.7)
    for w in arena.walls:
        ax.plot([w.x0, w.x1], [w.y0, w.y1], color="#e8742c" if w.kind == "perimeter" else "k", lw=2.5)
    for p in arena.pillars:
        ax.add_patch(plt.Circle(p[:2], p[3], color="#999", alpha=0.5))
        ax.add_patch(plt.Circle(p[:2], p[2], color="#333"))
    for pf in arena.poor_floor:
        ax.add_patch(plt.Circle(pf[:2], pf[2], color="#000", alpha=0.08))
    sty = {"regular": ("^", "#2a9df4"), "bonus": ("^", "#e63946"), "fire": ("o", "#f4a261"), "comms": ("s", "#2a9d8f")}
    for t in arena.targets:
        m, col = sty[t.type]
        ax.plot(t.x, t.y, m, color=col, ms=9, mec="k")
        if t.type == "fire":
            ax.add_patch(plt.Circle((t.x, t.y), 2.5, color=col, fill=False, ls=":", alpha=0.6))
    if extra:
        extra(ax)
    ax.set_xlim(-0.3, arena.W + 0.3)
    ax.set_ylim(-0.3, arena.H + 0.3)
    ax.set_aspect("equal")
    ax.set_title(describe(arena), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
