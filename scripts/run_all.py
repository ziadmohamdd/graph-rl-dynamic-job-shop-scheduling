"""Train every method x seed in parallel subprocesses (logs in logs/).

  python scripts/run_all.py                 # everything in configs/experiments.yaml
  python scripts/run_all.py --methods gnn_ppo mlp_ppo --seeds 0 1 --parallel 4
Already finished runs (train_info.json present) are skipped, so the script can resume.
"""
import argparse
import os
import subprocess
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL = ["gnn_ppo", "mlp_ppo", "abl_disjunctive", "abl_static", "gnn_bc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=ALL)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2, help="torch threads per run")
    ap.add_argument("--log-suffix", default="", help="suffix for log names (second launcher)")
    args = ap.parse_args()
    conf = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiments.yaml")))
    seeds = args.seeds if args.seeds is not None else conf["seeds"]
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)

    # build the CP-SAT expert dataset once before the BC runs start
    if "gnn_bc" in args.methods and not os.path.exists(os.path.join(ROOT, "data", "expert_dataset.pkl")):
        print("building expert dataset ...", flush=True)
        subprocess.run([sys.executable, "-c",
                        "import sys; sys.path.insert(0, r'%s'); import yaml;"
                        "from jssp.bc import build_dataset; c=yaml.safe_load(open(r'%s'))['bc'];"
                        "build_dataset(r'%s', c['instances'], c['cpsat_time_limit'], c['procs'], c['cpsat_workers'])" % (
                            ROOT, os.path.join(ROOT, "configs", "experiments.yaml"),
                            os.path.join(ROOT, "data", "expert_dataset.pkl"))], check=True)

    jobs = [(m, s) for s in seeds for m in args.methods
            if not os.path.exists(os.path.join(ROOT, "checkpoints", m, f"seed{s}", "train_info.json"))
            and not os.path.exists(os.path.join(ROOT, "checkpoints", m, f"seed{s}", "RUNNING.lock"))]
    # start the slowest runs first (disjunctive graphs are the most expensive)
    cost = {"abl_disjunctive": 0, "gnn_ppo": 1, "abl_static": 1, "gnn_bc": 2, "mlp_ppo": 3}
    jobs.sort(key=lambda x: (cost.get(x[0], 9), x[1]))
    print(f"{len(jobs)} runs to do", flush=True)
    running = []
    t0 = time.time()
    while jobs or running:
        while jobs and len(running) < args.parallel:
            m, s = jobs.pop(0)
            log = open(os.path.join(ROOT, "logs", f"{m}_seed{s}{args.log_suffix}.log"), "w")
            p = subprocess.Popen([sys.executable, os.path.join(ROOT, "scripts", "train.py"), "--method", m,
                                  "--seed", str(s), "--threads", str(args.threads)], stdout=log,
                                 stderr=subprocess.STDOUT)
            running.append((p, m, s, log))
            print(f"started {m} seed {s}", flush=True)
        time.sleep(5)
        for item in list(running):
            p, m, s, log = item
            if p.poll() is not None:
                log.close()
                running.remove(item)
                print(f"finished {m} seed {s} rc={p.returncode} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print("all done")


if __name__ == "__main__":
    main()
