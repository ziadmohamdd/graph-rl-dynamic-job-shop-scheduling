"""Online latency: wall time per instance / per decision with batch size 1.

  python scripts/benchmark_runtime.py
Writes results/raw/runtime.csv
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import json  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from jssp.env import JobShopSim  # noqa: E402
from jssp.evaluate import time_model_single  # noqa: E402
from jssp.instances import SCENARIOS, random_scenario  # noqa: E402
from jssp.models import ActorCritic, graph_mode_for  # noqa: E402
from jssp.rules import RULES  # noqa: E402

SIZES = [(10, 10), (20, 15), (30, 20), (50, 20)]
METHODS = {"gnn_ppo": "GNN-PPO (proposed)", "mlp_ppo": "MLP-PPO (no GNN)",
           "abl_disjunctive": "Ablation: disjunctive graph"}


def main():
    torch.set_num_threads(4)
    rows = []
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for (n, m) in SIZES:
        scs = [random_scenario(n, m, SCENARIOS["combined"], 400_000 + i) for i in range(5)]
        for rule in ["MWKR", "CR"]:
            t0 = time.perf_counter()
            dec = 0
            for sc in scs:
                sim = JobShopSim()
                sim.reset(sc)
                while not sim.done:
                    sim.step(RULES[rule](sim))
                    dec += 1
            w = time.perf_counter() - t0
            rows.append(dict(method=rule, device="cpu", size=f"{n}x{m}", s_per_instance=w / len(scs),
                             ms_per_decision=1000 * w / dec))
        for key, name in METHODS.items():
            ck = os.path.join(ROOT, "checkpoints", key, "seed0")
            if not os.path.exists(os.path.join(ck, "best.pt")):
                continue
            cfg = json.load(open(os.path.join(ck, "config.json")))
            for dev in devices:
                model = ActorCritic(cfg["encoder"], cfg["hidden"], cfg["layers"], cfg["heads"]).to(dev)
                model.load_state_dict(torch.load(os.path.join(ck, "best.pt"), map_location=dev))
                time_model_single(model, scs[0], dev, graph_mode=graph_mode_for(cfg["encoder"]))  # warm-up
                tot, dec = 0.0, 0
                for sc in scs:
                    w, d = time_model_single(model, sc, dev, graph_mode=graph_mode_for(cfg["encoder"]))
                    tot += w
                    dec += d
                rows.append(dict(method=name, device=dev, size=f"{n}x{m}", s_per_instance=tot / len(scs),
                                 ms_per_decision=1000 * tot / dec))
        print(n, m, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "raw", "runtime.csv"), index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
