"""Monte Carlo runs, parameter sweeps and optimisation.

All comparisons use common random numbers: configuration A and B are evaluated on the
same arena seeds and noise seeds, so differences are not masked by arena luck.

Objective helpers
  mean score               plain expectation over randomised arenas
  best-of-two              E[max(S1, S2)]: the booklet keeps the higher of the two runs
  ties broken by run time  (shorter wins) - reported alongside
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .config import make_config, parse_value


def run_one(args):
    """args = (files, overrides dict, seed, replay_path or None). Returns result dict."""
    files, overrides, seed, replay = args
    from .sim import Simulation
    ov = dict(overrides)
    ov["seed"] = seed
    if "arena_seed" not in ov or ov["arena_seed"] is None:
        ov["arena_seed"] = seed
    if replay:
        ov["sim.record_replay"] = True
    cfg = make_config(files, overrides=ov)
    sim = Simulation(cfg)
    res = sim.run()
    if replay:
        from .replay import write_html
        write_html(sim, res, replay)
    flat = {k: v for k, v in res.items() if not isinstance(v, (dict, list))}
    flat["crash_reasons"] = json.dumps(res.get("crash_reasons", {}))
    for k, v in overrides.items():
        flat[f"param:{k}"] = v
    return flat


def run_many(files, overrides, seeds, workers=None, progress=True):
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    jobs = [(files, overrides, s, None) for s in seeds]
    out = []
    t0 = time.time()
    if workers == 1:
        for j in jobs:
            out.append(run_one(j))
            if progress:
                print(f"  seed {j[2]}: score {out[-1]['score']}  ({time.time() - t0:.0f}s)")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(run_one, jobs):
                out.append(r)
                if progress:
                    print(f"  seed {r['seed']}: score {r['score']}  ({time.time() - t0:.0f}s)")
    return out


def best_of_two(scores):
    s = np.asarray(scores, float)
    if len(s) < 2:
        return float(s.mean()) if len(s) else float("nan")
    m = [max(a, b) for a, b in itertools.combinations(s, 2)]
    return float(np.mean(m))


def summarise(rows, keys=("score", "rescue_points", "report_points", "comms_link", "coverage", "crashed",
                          "loc_err_mean_m", "run_time_s", "found_victims", "task_landings_ok")):
    out = {"n": len(rows)}
    for k in keys:
        v = np.array([r[k] for r in rows if k in r and r[k] is not None], float)
        if len(v) == 0:
            continue
        out[f"{k}_mean"] = float(v.mean())
        out[f"{k}_ci95"] = float(1.96 * v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0
    sc = [r["score"] for r in rows]
    out["score_best_of_two"] = best_of_two(sc)
    out["score_frac_of_max"] = float(np.mean([r["score"] / max(r["max_possible"], 1e-9) for r in rows]))
    return out


def write_csv(rows, path):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def parse_grid(items):
    """['swarm.n_drones=10,15,20', 'nav.speed=0.3,0.5'] -> dict of lists."""
    grid = {}
    for it in items or []:
        k, v = it.split("=", 1)
        vals = []
        for x in _split_top(v):
            vals.append(parse_value(x))
        grid[k.strip()] = vals
    return grid


def _split_top(s):
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur:
        parts.append(cur)
    return parts


def sweep(files, base, grid, seeds, workers=None, out_csv=None, progress=True):
    keys = list(grid)
    combos = list(itertools.product(*[grid[k] for k in keys]))
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    jobs = []
    for c in combos:
        ov = dict(base)
        ov.update(dict(zip(keys, c)))
        for s in seeds:
            jobs.append((files, ov, s, None))
    print(f"sweep: {len(combos)} configurations x {len(seeds)} seeds = {len(jobs)} runs on {workers} workers")
    rows = []
    t0 = time.time()
    if workers == 1:
        it = map(run_one, jobs)
        for r in it:
            rows.append(r)
            if progress and len(rows) % max(1, len(seeds)) == 0:
                print(f"  {len(rows)}/{len(jobs)} runs ({time.time() - t0:.0f}s)")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(run_one, jobs, chunksize=1):
                rows.append(r)
                if progress and len(rows) % max(1, len(seeds)) == 0:
                    print(f"  {len(rows)}/{len(jobs)} runs ({time.time() - t0:.0f}s)")
    if out_csv:
        write_csv(rows, out_csv)
    table = []
    for c in combos:
        sel = [r for r in rows if all(_eq(r.get(f"param:{k}"), v) for k, v in zip(keys, c))]
        s = summarise(sel)
        s.update(dict(zip(keys, c)))
        table.append(s)
    return rows, table


def _eq(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) < 1e-9
        except (TypeError, ValueError):
            return False
    return a == b


def print_table(table, keys, metric="score_mean"):
    hdr = keys + ["n", "score", "±95%", "best-of-2", "rescue", "report", "comms", "cover", "crash", "loc_err", "t_run"]
    print("  ".join(f"{h:>10}" for h in hdr))
    for s in sorted(table, key=lambda r: -r.get(metric, 0)):
        vals = [s[k] for k in keys] + [s["n"], s.get("score_mean", 0), s.get("score_ci95", 0), s.get("score_best_of_two", 0),
                                       s.get("rescue_points_mean", 0), s.get("report_points_mean", 0), s.get("comms_link_mean", 0),
                                       s.get("coverage_mean", 0), s.get("crashed_mean", 0), s.get("loc_err_mean_m_mean", 0),
                                       s.get("run_time_s_mean", 0)]
        print("  ".join(f"{v:>10.3g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else f"{str(v):>10}" for v in vals))


def optimise(files, base, space, budget=40, seeds0=4, workers=None, eta=3, rng_seed=0, objective="best_of_two",
             out_csv=None):
    """Random search + successive halving over a box/categorical space.

    space: {key: (lo, hi) | (lo, hi, 'int') | [choices]}.
    Round 1 evaluates `budget` random configurations on `seeds0` seeds; each round keeps
    the top 1/eta and multiplies the seed count by eta (same seeds for everyone).
    """
    rng = np.random.default_rng(rng_seed)
    cands = []
    for _ in range(budget):
        ov = dict(base)
        for k, sp in space.items():
            if isinstance(sp, list):
                ov[k] = sp[rng.integers(len(sp))]
            elif len(sp) == 3 and sp[2] == "int":
                ov[k] = int(rng.integers(int(sp[0]), int(sp[1]) + 1))
            else:
                ov[k] = round(float(rng.uniform(sp[0], sp[1])), 3)
        cands.append(ov)
    n_seeds = seeds0
    all_rows = []
    rnd = 0
    history = []
    while True:
        rnd += 1
        seeds = list(range(1000, 1000 + n_seeds))
        print(f"round {rnd}: {len(cands)} candidates x {n_seeds} seeds")
        scored = []
        for ov in cands:
            rows = run_many(files, ov, seeds, workers, progress=False)
            all_rows.extend(rows)
            s = summarise(rows)
            val = s["score_best_of_two"] if objective == "best_of_two" else s["score_mean"]
            scored.append((val, -s.get("run_time_s_mean", 0), ov, s))
            pretty = {k: ov[k] for k in space}
            print(f"   {val:7.2f}  mean {s['score_mean']:6.2f}  {pretty}")
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        history.append(scored)
        if len(scored) <= 1 or n_seeds >= 64:
            break
        keep = max(1, len(scored) // eta)
        cands = [x[2] for x in scored[:keep]]
        n_seeds *= eta
    if out_csv:
        write_csv(all_rows, out_csv)
    best = scored[0]
    return best[2], best[3], history
