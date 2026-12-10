"""Orthogonal-wall (Manhattan) heading correction.

Lines fitted to consecutive ToF columns of one sensor give wall directions; under the
Manhattan assumption the arena walls are at multiples of 90 deg, so the residual angle
is heading error. References: Coughlan & Yuille, ICCV 1999 (Manhattan World);
Stueckler & Behnke, ICRA 2008 (orthogonal wall correction); Peasley et al., IROS 2012.
Fails gracefully (returns None) when too few clean lines are visible. If the arena has
non-orthogonal walls (arena.unknown_wall_angles = "any") it can mis-correct: test it.
"""
from __future__ import annotations

import math

import numpy as np


class HeadingSnap:
    def __init__(self, cfg):
        self.max_err = math.radians(cfg.loc.snap_max_err_deg)
        self.min_len = cfg.loc.snap_min_line_m

    def error(self, med, beam_ang, yaw_est):
        """Weighted median heading error [rad] or None."""
        errs, wts = [], []
        for s in range(8):
            r = med[s * 8:(s + 1) * 8]
            a = beam_ang[s * 8:(s + 1) * 8]
            ok = np.isfinite(r) & (r < 2.5)
            if ok.sum() < 4:
                continue
            # longest run of consecutive valid columns
            runs = np.split(np.arange(8), np.where(~ok)[0])
            best = max((x[ok[x]] for x in runs), key=len, default=np.array([], int))
            if len(best) < 4:
                continue
            p = np.column_stack([r[best] * np.cos(a[best]), r[best] * np.sin(a[best])])
            c = p - p.mean(axis=0)
            u, sv, vt = np.linalg.svd(c, full_matrices=False)
            d = vt[0]
            length = float(np.ptp(c @ d))
            rms = sv[1] / math.sqrt(len(p)) if len(sv) > 1 else 0.0
            if length < self.min_len or rms > 0.03:
                continue
            ang_w = yaw_est + math.atan2(d[1], d[0])
            e = (ang_w + math.pi / 4) % (math.pi / 2) - math.pi / 4   # residual to nearest 90 deg
            errs.append(-e)
            wts.append(length)
        if not errs:
            return None
        errs = np.array(errs)
        wts = np.array(wts)
        o = np.argsort(errs)
        cw = np.cumsum(wts[o])
        med = errs[o][np.searchsorted(cw, cw[-1] / 2)]
        if abs(med) > self.max_err or cw[-1] < 1.5 * self.min_len:
            return None
        return float(med)
