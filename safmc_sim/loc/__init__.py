"""Localisation methods. make_localiser(method, ...) builds one per drone."""
from __future__ import annotations

from .base import Localiser, OdomOnly
from .mcl import AMCL, MCL, LikelihoodField
from .nanoslam import NanoSLAM
from .others import ICPMap, UWBEKF, Hybrid, prior_map_refscan

METHODS = ("odom", "nanoslam", "mcl", "amcl", "icp_map", "uwb_ekf", "hybrid")


class LocContext:
    """Shared, read-only resources for all localisers."""

    def __init__(self, cfg, arena, tof):
        self.beam_ang = tof.beam_ang
        self.beam_origin = tof.origin_off
        self.arena_y_unknown = arena.y_unknown
        self._prior_walls = [w for w in arena.prior_walls if w.kind != "net"]
        self._W, self._H = arena.W, arena.H
        self._lf = None
        self._ref = None
        self.cfg = cfg

    @property
    def lf(self):
        if self._lf is None:
            self._lf = LikelihoodField(self._prior_walls, self._W, self._H, self.cfg.mcl.map_res)
        return self._lf

    @property
    def prior_ref(self):
        if self._ref is None:
            self._ref = prior_map_refscan(self._prior_walls)
        return self._ref


def make_localiser(method, i, cfg, ctx, init_pose):
    if method == "odom":
        return OdomOnly(i, cfg, ctx)
    if method == "nanoslam":
        return NanoSLAM(i, cfg, ctx)
    if method == "mcl":
        return MCL(i, cfg, ctx, init_pose)
    if method == "amcl":
        return AMCL(i, cfg, ctx, init_pose)
    if method == "icp_map":
        return ICPMap(i, cfg, ctx)
    if method == "uwb_ekf":
        return UWBEKF(i, cfg, ctx, init_pose)
    if method == "hybrid":
        k = make_localiser(cfg.loc.hybrid_known, i, cfg, ctx, init_pose)
        u = make_localiser(cfg.loc.hybrid_unknown, i, cfg, ctx, init_pose)
        return Hybrid(i, cfg, ctx, k, u, ctx.arena_y_unknown)
    raise ValueError(f"unknown localisation method '{method}' (choose from {METHODS})")
