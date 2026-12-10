"""Command line interface.

  python -m safmc_sim run       [--config f.json] [--set k=v ...] [--seed 3] [--replay out.html]
  python -m safmc_sim mc        --seeds 0-19 [--workers 8] [--out results/mc.csv]
  python -m safmc_sim sweep     --grid swarm.n_drones=10,15,20,25 --grid nav.speed=0.3,0.5,0.8 --seeds 0-9
  python -m safmc_sim optimise  --space nav.speed=0.2:1.0 --space avoid.d_stop=0.2:0.6 --space tasks.allocation=[auction,nearest]
  python -m safmc_sim calibrate [--method nanoslam] [--n 20]
  python -m safmc_sim arena     --seed 3 --png arena.png
  python -m safmc_sim show-config
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import DEFAULTS, make_config, parse_value, to_plain


def _seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def _overrides(sets):
    ov = {}
    for s in sets or []:
        k, v = s.split("=", 1)
        ov[k.strip()] = parse_value(v)
    return ov


def main(argv=None):
    ap = argparse.ArgumentParser(prog="safmc_sim", description="SAFMC 2027 swarm search-and-rescue simulator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--config", action="append", default=[], help="JSON/YAML config file(s), applied in order")
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override, e.g. nav.speed=0.6")
        p.add_argument("--fast", action="store_true", help="lighter sensor rates for quick sweeps")
        p.add_argument("--workers", type=int, default=None)

    p = sub.add_parser("run")
    common(p)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--replay", default=None, help="write an HTML replay to this path")
    p = sub.add_parser("mc")
    common(p)
    p.add_argument("--seeds", default="0-9")
    p.add_argument("--out", default=None)
    p = sub.add_parser("sweep")
    common(p)
    p.add_argument("--grid", action="append", default=[], metavar="KEY=v1,v2,...")
    p.add_argument("--seeds", default="0-9")
    p.add_argument("--out", default=None)
    p = sub.add_parser("optimise")
    common(p)
    p.add_argument("--space", action="append", default=[], metavar="KEY=lo:hi | KEY=lo:hi:int | KEY=[a,b]")
    p.add_argument("--budget", type=int, default=27)
    p.add_argument("--seeds0", type=int, default=3)
    p.add_argument("--objective", default="best_of_two", choices=["best_of_two", "mean"])
    p.add_argument("--out", default=None)
    p = sub.add_parser("calibrate")
    common(p)
    p.add_argument("--method", default="nanoslam")
    p.add_argument("--n", type=int, default=20)
    p = sub.add_parser("arena")
    common(p)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--png", default="arena.png")
    p = sub.add_parser("show-config")
    common(p)
    a = ap.parse_args(argv)

    ov = _overrides(a.set)
    if getattr(a, "fast", False):
        ov.setdefault("sim.tof_hz", 7.5)
        ov.setdefault("sim.decision_hz", 4.0)
        ov.setdefault("sim.comms_hz", 10.0)

    if a.cmd == "show-config":
        print(json.dumps(to_plain(make_config(a.config, overrides=ov)), indent=2))
        return 0
    if a.cmd == "arena":
        from . import arena as AR
        ov["seed"] = a.seed
        cfg = make_config(a.config, overrides=ov)
        ar = AR.generate(cfg)
        AR.render_png(ar, a.png)
        print(AR.describe(ar))
        print(f"wrote {a.png}")
        return 0
    if a.cmd == "calibrate":
        from .calibrate import run_calibration
        run_calibration(make_config(a.config, overrides=ov), n=a.n, method=a.method)
        return 0
    if a.cmd == "run":
        from .experiment import run_one
        r = run_one((a.config, ov, a.seed, a.replay))
        print(json.dumps(r, indent=1))
        if a.replay:
            print(f"replay written to {a.replay}")
        return 0
    from . import experiment as E
    if a.cmd == "mc":
        rows = E.run_many(a.config, ov, _seeds(a.seeds), a.workers)
        if a.out:
            E.write_csv(rows, a.out)
        print(json.dumps(E.summarise(rows), indent=1))
        return 0
    if a.cmd == "sweep":
        grid = E.parse_grid(a.grid)
        rows, table = E.sweep(a.config, ov, grid, _seeds(a.seeds), a.workers, a.out)
        E.print_table(table, list(grid))
        return 0
    if a.cmd == "optimise":
        space = {}
        for s in a.space:
            k, v = s.split("=", 1)
            v = v.strip()
            if v.startswith("["):
                space[k] = [parse_value(x) for x in v.strip("[]").split(",")]
            else:
                parts = v.split(":")
                space[k] = (float(parts[0]), float(parts[1]), "int") if len(parts) == 3 else (float(parts[0]), float(parts[1]))
        best, summ, hist = E.optimise(a.config, ov, space, a.budget, a.seeds0, a.workers, objective=a.objective, out_csv=a.out)
        print("best configuration:", json.dumps({k: best[k] for k in space}))
        print(json.dumps(summ, indent=1))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
