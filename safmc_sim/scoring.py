"""Mission scoring exactly as SAFMC 2027 booklet Section 3.4 (final state of the field).

  victim rescued   : a landed drone within 1 m of the victim with line of sight
                     (no wall or pillar on the straight line)               +2 / +4 (bonus)
  fire rule        : a victim within 2.5 m of a fire scores only if every such fire is
                     extinguished (landed drone within 1 m, LOS)
  comms link       : a landed drone within 1 m (LOS) of EACH terminal -> victim score x 1.5
  victim reporting : drones fully inside the correct zone (+1/+2/+3/+4 each, at most 3)
                     drones fully inside a wrong zone -4 each; not on top of another drone;
                     reporting total floored at 0; added after the comms multiplier.
"""
from __future__ import annotations

import numpy as np

from .dynamics import LANDED, CRASHED

ZONE_POINTS = [1, 2, 3, 4]


def zone_for_count(n):
    if n <= 0:
        return -1
    if n <= 2:
        return 0
    if n <= 4:
        return 1
    if n <= 6:
        return 2
    return 3


def covering(arena, P, q, radius=1.0):
    """Indices of positions P within radius of q with line of sight."""
    if len(P) == 0:
        return np.zeros(0, int)
    d = np.linalg.norm(P - q, axis=1)
    k = np.nonzero(d <= radius)[0]
    if len(k) == 0:
        return k
    los = arena.los(P[k], np.repeat(q[None], len(k), 0))
    return k[los]


def score(arena, swarm, cfg):
    d = cfg.drone
    ok_phase = (swarm.phase == LANDED)
    if d.crashed_count_as_landed:
        ok_phase |= (swarm.phase == CRASHED)
    landed_idx = np.nonzero(ok_phase)[0]
    P = swarm.p[landed_idx]
    T = arena.targets
    res = {"regular_rescued": 0, "bonus_rescued": 0, "fires_extinguished": 0,
           "victims_blocked_by_fire": 0, "comms_link": False}
    fires = [t for t in T if t.type == "fire"]
    ext = {}
    for f in fires:
        ext[f.id] = len(covering(arena, P, f.p)) > 0
    res["fires_extinguished"] = int(sum(ext.values()))
    rescued_ids = []
    for t in T:
        if t.type not in ("regular", "bonus"):
            continue
        if len(covering(arena, P, t.p)) == 0:
            continue
        near_f = [f for f in fires if np.linalg.norm(f.p - t.p) <= 2.5]
        if any(not ext[f.id] for f in near_f):
            res["victims_blocked_by_fire"] += 1
            continue
        rescued_ids.append(t.id)
        res["regular_rescued" if t.type == "regular" else "bonus_rescued"] += 1
    rescue = 2 * res["regular_rescued"] + 4 * res["bonus_rescued"]
    comms = [t for t in T if t.type == "comms"]
    link = len(comms) == 2 and all(len(covering(arena, P, c.p)) > 0 for c in comms)
    res["comms_link"] = bool(link)
    rescue_mult = rescue * (1.5 if link else 1.0)
    n_resc = res["regular_rescued"] + res["bonus_rescued"]
    correct = zone_for_count(n_resc)
    zi = arena.zone_index(P, d.radius) if len(P) else np.zeros(0, int)
    on_floor = ~swarm.on_drone[landed_idx]
    in_correct = int(np.sum((zi == correct) & on_floor)) if correct >= 0 else 0
    in_wrong = int(np.sum((zi >= 0) & (zi != correct) & on_floor))
    rep = min(in_correct, 3) * (ZONE_POINTS[correct] if correct >= 0 else 0) - 4 * in_wrong
    rep = max(0, rep)
    res.update({
        "victims_total": sum(1 for t in T if t.type in ("regular", "bonus")),
        "regular_total": sum(1 for t in T if t.type == "regular"),
        "bonus_total": sum(1 for t in T if t.type == "bonus"),
        "fires_total": len(fires),
        "rescue_points": rescue,
        "rescue_points_mult": rescue_mult,
        "report_correct_drones": in_correct,
        "report_wrong_drones": in_wrong,
        "report_points": rep,
        "score": rescue_mult + rep,
        "rescued_ids": rescued_ids,
        "max_possible": _max_possible(arena),
    })
    return res


def _max_possible(arena):
    reg = sum(1 for t in arena.targets if t.type == "regular")
    bon = sum(1 for t in arena.targets if t.type == "bonus")
    n = reg + bon
    z = zone_for_count(n)
    return (2 * reg + 4 * bon) * 1.5 + (3 * ZONE_POINTS[z] if z >= 0 else 0)
