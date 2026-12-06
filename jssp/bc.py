"""GNN-based non-RL baseline: behaviour cloning of a clairvoyant CP-SAT expert.

1. For each training scenario, CP-SAT solves the full (clairvoyant: knows all arrival
   times, uses nominal durations) problem minimising C_max + lambda * TWT.
2. The scenario is simulated; at every decision the expert picks the candidate with the
   earliest start time in the CP-SAT plan.  (observation, expert choice) pairs are stored.
3. The *same* heterogeneous GNN actor is trained with cross-entropy (supervised).
"""
from __future__ import annotations

import json
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np
import torch

from .cpsat import expert_action, solve_cpsat
from .env import JobShopSim
from .evaluate import run_model
from .models import ActorCritic, collate
from .ppo import PPOConfig, train_scenario_sampler, validation_set


def _expert_episode(args):
    seed, cfg, time_limit, workers = args
    rng = np.random.default_rng([777, seed])
    sc = train_scenario_sampler(cfg, rng, counter=[seed])
    sol = solve_cpsat(sc, time_limit=time_limit, workers=workers, tardiness_weight=cfg.tardiness_weight)
    if sol is None:
        return [], None, False
    sim = JobShopSim(cfg.tardiness_weight)
    sim.reset(sc)
    data = []
    while not sim.done:
        o = sim.observe()
        a = expert_action(sim, sol["start"])
        idx = int(np.where(o["cand_ops"] == a)[0][0])
        data.append((o, idx))
        sim.step(a)
    return data, sol["makespan"], sol["optimal"]


def build_dataset(path, n_instances=500, time_limit=5.0, procs=2, workers=2):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    cfg = PPOConfig()
    # seeds 20,000,000+ : disjoint from PPO training, validation and test seeds
    args = [(20_000_000 + i, cfg, time_limit, workers) for i in range(n_instances)]
    t0 = time.time()
    with Pool(procs) as pool:
        eps = pool.map(_expert_episode, args, chunksize=4)
    data = [x for e in eps for x in e[0]]
    gaps = [e[1] for e in eps if e[1] is not None]
    with open(path.replace(".pkl", "_info.json"), "w") as f:
        json.dump(dict(instances=n_instances, decisions=len(data), time_limit=time_limit, workers=workers,
                       optimal_frac=float(np.mean([e[2] for e in eps])), wall_s=time.time() - t0), f, indent=2)
    with open(path, "wb") as f:
        pickle.dump(data, f)
    print(f"expert dataset: {len(data)} decisions from {n_instances} instances in {time.time() - t0:.0f}s")
    return data


def train_bc(data, seed, out_dir, epochs=30, batch=256, lr=1e-3, device="cpu", log=print):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = PPOConfig(seed=seed)
    model = ActorCritic("hetero", cfg.hidden, cfg.layers, cfg.heads).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    val = validation_set()
    best, t0, curve = -np.inf, time.time(), []
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(data))
        losses, accs = [], []
        for s in range(0, len(data), batch):
            idx = perm[s:s + batch]
            d = collate([data[i][0] for i in idx], device)
            y = torch.as_tensor([data[i][1] for i in idx], device=device)
            logits, _ = model(d)
            loss = torch.nn.functional.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
            accs.append((logits.argmax(-1) == y).float().mean().item())
        res = run_model(model, val, device, cfg.tardiness_weight, check=False)
        vr = float(np.mean([r["return"] for r in res]))
        curve.append(dict(epoch=ep, loss=float(np.mean(losses)), acc=float(np.mean(accs)), val_return=vr,
                          val_makespan=float(np.mean([r["makespan"] for r in res])), wall_s=time.time() - t0))
        if vr > best:
            best = vr
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
        log(f"[bc s{seed}] ep {ep} loss {np.mean(losses):.3f} acc {np.mean(accs):.3f} val_ret {vr:.3f}")
    with open(os.path.join(out_dir, "curve.json"), "w") as f:
        json.dump(curve, f, indent=1)
    with open(os.path.join(out_dir, "train_info.json"), "w") as f:
        json.dump(dict(train_wall_s=time.time() - t0, best_val_return=best, epochs=epochs,
                       samples=len(data)), f, indent=2)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(dict(encoder="hetero", method="behaviour_cloning", seed=seed, epochs=epochs,
                       batch=batch, lr=lr, hidden=cfg.hidden, layers=cfg.layers, heads=cfg.heads), f, indent=2)
    return model
