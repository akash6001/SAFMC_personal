"""Compare localisation methods on the same arenas (common random numbers).

usage: python experiments/compare_localisation.py --seeds 0-5 --workers 8
"""
import argparse, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from safmc_sim import experiment as E
from safmc_sim.__main__ import _seeds

CONFIGS = {
    "nanoslam (firmware now: 128 poses, stops when full)": {"loc.method": "nanoslam"},
    "nanoslam + submaps": {"loc.method": "nanoslam", "nanoslam.on_full": "submap"},
    "nanoslam + submaps + wall heading snap": {"loc.method": "nanoslam", "nanoslam.on_full": "submap", "loc.heading_snap": True},
    "amcl on prior map": {"loc.method": "amcl"},
    "hybrid: amcl known / nanoslam+submaps unknown": {"loc.method": "hybrid", "loc.hybrid_known": "amcl",
                                                       "loc.hybrid_unknown": "nanoslam", "nanoslam.on_full": "submap"},
    "px4 odometry only": {"loc.method": "odom"},
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-5")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default="results/localisation_compare.json")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    base = {}
    for s in a.set:
        k, v = s.split("=", 1)
        from safmc_sim.config import parse_value
        base[k] = parse_value(v)
    seeds = _seeds(a.seeds)
    out = {}
    allrows = []
    for name, ov in CONFIGS.items():
        o = dict(base); o.update(ov)
        print(f"== {name}")
        rows = E.run_many([], o, seeds, a.workers, progress=False)
        for r in rows:
            r["config"] = name
        allrows += rows
        s = E.summarise(rows)
        out[name] = s
        print(f"   score {s['score_mean']:.1f} ±{s['score_ci95']:.1f}  best-of-2 {s['score_best_of_two']:.1f}  "
              f"loc err {s['loc_err_mean_m_mean']:.2f} m  report {s['report_points_mean']:.1f}  crashes {s['crashed_mean']:.1f}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    E.write_csv(allrows, a.out.replace(".json", ".csv"))
