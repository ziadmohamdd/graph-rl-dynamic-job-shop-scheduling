"""Roll out rules or learned policies on lists of scenarios and collect metrics."""
from __future__ import annotations

import time

import numpy as np
import torch

from .env import JobShopSim
from .validate import validate_schedule


def _finish(sim, sc, wall, check=True):
    m = sim.metrics()
    m["wall_s"] = wall
    m["lb0"] = sim.lb0
    m["objective"] = m["makespan"] + sim.lam * m["twt"]
    m["return"] = -(m["makespan"] - sim.lb0) / sim.S - sim.lam * m["twt"] / sim.S
    if check:
        ok, _ = validate_schedule(sc, **sim.schedule())
        m["feasible"] = float(ok)
    m["instance"] = sc.name
    return m


def run_rule(rule_fn, scenarios, lam=0.1, seed=0, check=True):
    out = []
    rng = np.random.default_rng(seed)
    for sc in scenarios:
        t0 = time.perf_counter()
        sim = JobShopSim(lam)
        sim.reset(sc)
        while not sim.done:
            sim.step(rule_fn(sim, rng))
        out.append(_finish(sim, sc, time.perf_counter() - t0, check))
    return out


@torch.no_grad()
def run_model(model, scenarios, device="cpu", lam=0.1, graph_mode="hetero", greedy=True,
              batch=32, check=True):
    """Batched greedy rollout. wall_s is the per-instance share of batch wall time."""
    model.eval()
    out = [None] * len(scenarios)
    for b0 in range(0, len(scenarios), batch):
        chunk = list(range(b0, min(b0 + batch, len(scenarios))))
        sims = {}
        t0 = time.perf_counter()
        for i in chunk:
            s = JobShopSim(lam, graph_mode)
            s.reset(scenarios[i])
            sims[i] = s
        live = [i for i in chunk if not sims[i].done]
        while live:
            obs = [sims[i].observe() for i in live]
            a, _, _ = model.act(obs, device, greedy=greedy)
            for i, ai, o in zip(live, a, obs):
                sims[i].step(int(o["cand_ops"][ai]))
            live = [i for i in live if not sims[i].done]
        wall = (time.perf_counter() - t0) / len(chunk)
        for i in chunk:
            out[i] = _finish(sims[i], scenarios[i], wall, check)
    return out


@torch.no_grad()
def time_model_single(model, scenario, device="cpu", lam=0.1, graph_mode="hetero"):
    """Unbatched wall time for one instance (realistic online-dispatching latency)."""
    model.eval()
    sim = JobShopSim(lam, graph_mode)
    t0 = time.perf_counter()
    sim.reset(scenario)
    n = 0
    while not sim.done:
        o = sim.observe()
        a, _, _ = model.act([o], device, greedy=True)
        sim.step(int(o["cand_ops"][a[0]]))
        n += 1
    wall = time.perf_counter() - t0
    return wall, n
