"""Train one learned method for one seed.

Methods (see configs/experiments.yaml):
  gnn_ppo          proposed: heterogeneous op-machine GNN + PPO, disruption-randomised training
  mlp_ppo          RL baseline without a GNN encoder (per-node MLP)
  abl_disjunctive  ablation: classic disjunctive graph (no machine nodes) + PPO
  abl_static       ablation: proposed model trained on static (undisrupted) shops only
  gnn_bc           GNN non-RL baseline: behaviour cloning of a CP-SAT expert

Example:
  python scripts/train.py --method gnn_ppo --seed 0
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
import yaml  # noqa: E402

from jssp.ppo import PPOConfig, train_ppo  # noqa: E402

METHODS = {
    "gnn_ppo": dict(encoder="hetero", disruption_training=True),
    "mlp_ppo": dict(encoder="mlp", disruption_training=True),
    "abl_disjunctive": dict(encoder="disjunctive", disruption_training=True),
    "abl_static": dict(encoder="hetero", disruption_training=False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(METHODS) + ["gnn_bc"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "experiments.yaml"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--decisions", type=int, default=None, help="override training budget")
    args = ap.parse_args()

    with open(args.config) as f:
        conf = yaml.safe_load(f)
    if args.threads:
        torch.set_num_threads(args.threads)
    out = os.path.join(ROOT, "checkpoints", args.method, f"seed{args.seed}")
    device = args.device or conf.get("device", "cpu")
    # skip finished runs and runs another launcher is already training (atomic lock file)
    os.makedirs(out, exist_ok=True)
    lock = os.path.join(out, "RUNNING.lock")
    if os.path.exists(os.path.join(out, "train_info.json")):
        print("already trained - skipping")
        return
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        print("run is being trained by another process - skipping")
        return
    try:
        _train(args, conf, out, device)
    finally:
        os.remove(lock)


def _train(args, conf, out, device):

    if args.method == "gnn_bc":
        from jssp.bc import build_dataset, train_bc
        bcc = conf["bc"]
        data = build_dataset(os.path.join(ROOT, "data", "expert_dataset.pkl"), bcc["instances"],
                             bcc["cpsat_time_limit"], bcc["procs"], bcc["cpsat_workers"])
        train_bc(data, args.seed, out, bcc["epochs"], bcc["batch"], bcc["lr"], device)
        return

    ppo = dict(conf["ppo"])
    ppo.update(METHODS[args.method])
    ppo["seed"] = args.seed
    ppo["device"] = device
    if args.decisions:
        ppo["total_decisions"] = args.decisions
    cfg = PPOConfig(**ppo)
    train_ppo(cfg, out)


if __name__ == "__main__":
    main()
