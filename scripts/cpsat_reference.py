"""Offline CP-SAT reference on the static 10x10 test instances (and their makespan gap).

CP-SAT is clairvoyant and offline (needs the full instance up front, minutes of compute
on large instances); it is a quality reference, not a competing online dispatcher.
  python scripts/cpsat_reference.py --time-limit 10
"""
import argparse
import os
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

from jssp.cpsat import solve_cpsat  # noqa: E402
from jssp.suites import main_suite  # noqa: E402


def solve(args):
    meta, sc, tl = args
    r = solve_cpsat(sc, time_limit=tl, workers=4, tardiness_weight=0.0)
    return dict(meta, method="CP-SAT (offline, makespan)", seed=0, makespan=r["makespan"],
                optimal=r["optimal"], wall_s=r["wall"], instance=sc.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-limit", type=float, default=10.0)
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    items = [(m, s, args.time_limit) for m, s in main_suite() if m["scenario"] == "static"]
    with Pool(args.procs) as p:
        rows = p.map(solve, items)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "results", "raw"), exist_ok=True)
    df.to_csv(os.path.join(ROOT, "results", "raw", "cpsat_static.csv"), index=False)
    print(f"CP-SAT: mean makespan {df.makespan.mean():.1f}, optimal {df.optimal.mean():.0%}, "
          f"mean time {df.wall_s.mean():.2f}s")


if __name__ == "__main__":
    main()
