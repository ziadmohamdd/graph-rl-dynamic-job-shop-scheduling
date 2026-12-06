"""Evaluate every rule and every trained checkpoint on the test suites.

  python scripts/evaluate_all.py --suites main size robust benchmark
Each (method, seed, suite) result is cached in results/raw/parts/ (so finished checkpoints can be
evaluated while others still train; use --force to recompute). The parts are merged into
results/raw/<suite>.csv (one row per method x seed x instance).
"""
import argparse
import functools
import os
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from jssp.evaluate import run_model, run_rule  # noqa: E402
from jssp.models import ActorCritic, graph_mode_for  # noqa: E402
from jssp.rules import RULES  # noqa: E402
from jssp.suites import SUITES  # noqa: E402

LEARNED = {  # method dir -> display name
    "gnn_ppo": "GNN-PPO (proposed)",
    "mlp_ppo": "MLP-PPO (no GNN)",
    "gnn_bc": "GNN-BC (no RL)",
    "abl_disjunctive": "Ablation: disjunctive graph",
    "abl_static": "Ablation: static training",
}
EVAL_RULES = ["FIFO", "SPT", "MWKR", "MOR", "EDD", "CR", "Random"]


def _rows(meta_list, res, method, seed):
    rows = []
    for meta, r in zip(meta_list, res):
        rows.append(dict(meta, method=method, seed=seed, **r))
    return rows


PARTS = os.path.join(ROOT, "results", "raw", "parts")


def _cached(fn):
    @functools.wraps(fn)  # keeps the function picklable for multiprocessing
    def wrapper(args):
        name, seed, suite = args[:3]
        path = os.path.join(PARTS, f"{suite}__{name}__s{seed}.csv")
        if os.path.exists(path) and os.environ.get("EVAL_FORCE") != "1":
            return path
        rows = fn(args)
        pd.DataFrame(rows).to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
        return path
    return wrapper


@_cached
def eval_learned(args):
    method, seed, suite = args
    torch.set_num_threads(2)
    ck = os.path.join(ROOT, "checkpoints", method, f"seed{seed}")
    import json
    cfg = json.load(open(os.path.join(ck, "config.json")))
    model = ActorCritic(cfg["encoder"], cfg["hidden"], cfg["layers"], cfg["heads"])
    model.load_state_dict(torch.load(os.path.join(ck, "best.pt"), map_location="cpu"))
    items = SUITES[suite]()
    metas = [m for m, _ in items]
    scs = [s for _, s in items]
    t0 = time.time()
    res = run_model(model, scs, "cpu", 0.1, graph_mode_for(cfg["encoder"]), batch=50)
    print(f"  {method} s{seed} {suite}: {time.time() - t0:.0f}s", flush=True)
    return _rows(metas, res, LEARNED[method], seed)


@_cached
def eval_rule(args):
    rule, seed, suite = args
    items = SUITES[suite]()
    res = run_rule(RULES[rule], [s for _, s in items], 0.1, seed=seed)
    return _rows([m for m, _ in items], res, rule, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=["main", "size", "robust", "benchmark"])
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.force:
        os.environ["EVAL_FORCE"] = "1"  # inherited by the worker processes
    conf = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiments.yaml")))
    os.makedirs(PARTS, exist_ok=True)
    for suite in args.suites:
        t0 = time.time()
        tasks_r = [(r, (s if r == "Random" else 0), suite) for r in EVAL_RULES
                   for s in (conf["seeds"] if r == "Random" else [0])]
        tasks_l = [(m, s, suite) for m in LEARNED for s in conf["seeds"]
                   if os.path.exists(os.path.join(ROOT, "checkpoints", m, f"seed{s}", "train_info.json"))]
        with Pool(args.procs) as pool:
            parts = pool.map(eval_rule, tasks_r) + pool.map(eval_learned, tasks_l, chunksize=1)
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        out = os.path.join(ROOT, "results", "raw", f"{suite}.csv")
        df.to_csv(out, index=False)
        print(f"{suite}: {len(df)} rows -> {out} ({time.time() - t0:.0f}s); "
              f"feasible rate {df['feasible'].mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
