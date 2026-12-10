"""Localiser interface.

All methods estimate the drone's world pose as  est = T (+) odom,  where odom is the
PX4 EKF2 pose in its local frame L (L == the *assumed* start frame) and T is the
method's current correction. Behaviour code plans in the world frame and converts
setpoints into PX4's frame with T^-1, exactly like the ESP32 would.
"""
from __future__ import annotations

import math

import numpy as np

from .. import geometry as G
from . import manhattan


class Localiser:
    name = "odom"

    def __init__(self, i, cfg, ctx):
        self.i = i
        self.cfg = cfg
        self.ctx = ctx
        self.T = np.zeros(3)
        self.last_odom = None
        self.stats = {"updates": 0, "rejects": 0}
        self.snap = manhattan.HeadingSnap(cfg) if cfg.loc.heading_snap else None

    # ------------------------------------------------------------------ API
    def on_odom(self, t, odom):
        self.last_odom = odom

    def on_scan(self, t, odom, med, alt):
        """med: (64,) firmware median ranges, nan = no target (body frame beams)."""
        if self.snap is not None and alt > 0.25:
            est = self.estimate(odom)
            err = self.snap.error(med, self.ctx.beam_ang, est[2])
            if err is not None:
                self.apply_heading_correction(self.cfg.loc.snap_gain * err, odom)

    def on_uwb(self, t, odom, meas, z):
        pass

    def on_keyframe_msg(self, msg, odom):
        pass

    def estimate(self, odom):
        return G.compose(self.T, odom)

    def set_estimate(self, est, odom):
        self.T = G.compose(est, G.inverse(odom))

    def apply_heading_correction(self, dth, odom):
        est = self.estimate(odom)
        est = np.array([est[0], est[1], G.wrap(est[2] + dth)])
        self.set_estimate(est, odom)

    def world_to_L(self, P):
        """Convert world points (N,2) into PX4 local-frame points."""
        return G.transform_points(G.inverse(self.T), np.atleast_2d(P))

    def uncertainty(self):
        return float("nan")


class OdomOnly(Localiser):
    name = "odom"
