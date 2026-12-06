"""Proximal Policy Optimisation (Schulman et al. 2017) with GAE, for graph observations.

Written from scratch (rather than Stable-Baselines3) because the observation is a
variable-size heterogeneous graph and the action set changes every step; SB3 requires
fixed-size spaces.  The algorithm follows the standard clipped-objective PPO.
"""
from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch

from .env import JobShopSim
from .evaluate import run_model
from .instances import ScenarioConfig, random_scenario, randomized_training_cfg
from .models import ActorCritic, collate, graph_mode_for


@dataclass
class PPOConfig:
    encoder: str = "hetero"  # hetero | disjunctive | mlp
    disruption_training: bool = True  # False = ablation: train on static shops only
    seed: int = 0
    total_decisions: int = 300_000
    n_envs: int = 16
    rollout_len: int = 64  # decisions per env per update -> 1024 transitions
    epochs: int = 4
    minibatch: int = 256
    lr: float = 3e-4
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 64
    layers: int = 3
    heads: int = 2
    tardiness_weight: float = 0.1
    n_min: int = 8
    n_max: int = 15
    m_min: int = 5
    m_max: int = 10
    eval_every: int = 10  # updates
    device: str = "cpu"


def train_scenario_sampler(cfg: PPOConfig, rng: np.random.Generator, counter=[0]):
    """Training distribution: random sizes and (optionally) randomised disruptions.

    Seeds start at 10,000,000 + 1,000,000*run_seed, disjoint from validation/test."""
    n = int(rng.integers(cfg.n_min, cfg.n_max + 1))
    m = int(rng.integers(cfg.m_min, min(cfg.m_max, n) + 1))
    scfg = randomized_training_cfg(rng) if cfg.disruption_training else ScenarioConfig()
    counter[0] += 1
    seed = 10_000_000 + 1_000_000 * cfg.seed + counter[0]
    return random_scenario(n, m, scfg, seed)


class _Env:
    def __init__(self, cfg, rng):
        self.cfg, self.rng = cfg, rng
        self.sim = JobShopSim(cfg.tardiness_weight, graph_mode_for(cfg.encoder))
        self.ep_ret, self.ep_metrics = 0.0, []
        self.reset()

    def reset(self):
        while True:
            self.sim.reset(train_scenario_sampler(self.cfg, self.rng))
            if not self.sim.done:
                break
        self.pre = self.sim.initial_reward()
        self.ep_ret = 0.0
        self.obs = self.sim.observe()

    def step(self, a_idx):
        op = int(self.obs["cand_ops"][a_idx])
        r, done = self.sim.step(op)
        if self.pre:
            r += self.pre
            self.pre = 0.0
        self.ep_ret += r
        info = None
        if done:
            info = dict(ret=self.ep_ret, **{k: v for k, v in self.sim.metrics().items()
                                             if k in ("makespan", "twt")})
            self.reset()
        else:
            self.obs = self.sim.observe()
        return r, done, info


def validation_set(n=64):
    """Fixed validation scenarios (seeds 900000+): mixed sizes and disruption levels."""
    from .instances import SCENARIOS
    names = ["static", "breakdown", "arrival", "combined"]
    out = []
    for i in range(n):
        out.append(random_scenario(10, 10, SCENARIOS[names[i % 4]], 900_000 + i))
    return out


def train_ppo(cfg: PPOConfig, out_dir: str, log=print):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    device = torch.device(cfg.device)
    model = ActorCritic(cfg.encoder, cfg.hidden, cfg.layers, cfg.heads).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    envs = [_Env(cfg, np.random.default_rng([cfg.seed, i])) for i in range(cfg.n_envs)]
    val = validation_set()
    gm = graph_mode_for(cfg.encoder)

    n_updates = cfg.total_decisions // (cfg.n_envs * cfg.rollout_len)
    best = -np.inf
    t_start = time.time()
    curve_f = open(os.path.join(out_dir, "curve.csv"), "w", newline="")
    curve = csv.writer(curve_f)
    curve.writerow(["update", "decisions", "wall_s", "train_return", "train_makespan", "val_return",
                    "val_makespan", "val_twt", "pi_loss", "v_loss", "entropy"])
    recent = []
    try:  # optional TensorBoard logging (tensorboard --logdir checkpoints)
        import sys
        sys.modules.setdefault("tensorflow", None)  # use TensorBoard's TF-free writer (saves ~1 GB RAM)
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(os.path.join(out_dir, "tb"))
    except Exception:  # pragma: no cover
        tb = None
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    for upd in range(1, n_updates + 1):
        # anneal learning rate linearly
        for gparam in opt.param_groups:
            gparam["lr"] = cfg.lr * (1 - (upd - 1) / n_updates)
        T, E = cfg.rollout_len, cfg.n_envs
        obs_buf = [[None] * E for _ in range(T)]
        act = np.zeros((T, E), dtype=np.int64)
        logp = np.zeros((T, E), dtype=np.float32)
        val_b = np.zeros((T + 1, E), dtype=np.float32)
        rew = np.zeros((T, E), dtype=np.float32)
        done = np.zeros((T, E), dtype=np.float32)
        model.eval()
        for t in range(T):
            obs = [e.obs for e in envs]
            a, lp, v = model.act(obs, device)
            for i, e in enumerate(envs):
                obs_buf[t][i] = obs[i]
                r, d, info = e.step(a[i])
                rew[t, i], done[t, i] = r, d
                if info:
                    recent.append(info)
            act[t], logp[t], val_b[t] = a, lp, v
        _, _, val_b[T] = model.act([e.obs for e in envs], device)

        # GAE ---------------------------------------------------------------------
        adv = np.zeros((T, E), dtype=np.float32)
        last = np.zeros(E, dtype=np.float32)
        for t in reversed(range(T)):
            nonterm = 1.0 - done[t]
            delta = rew[t] + cfg.gamma * val_b[t + 1] * nonterm - val_b[t]
            last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
            adv[t] = last
        ret = adv + val_b[:T]

        flat_obs = [obs_buf[t][i] for t in range(T) for i in range(E)]
        f_act = torch.as_tensor(act.reshape(-1), device=device)
        f_logp = torch.as_tensor(logp.reshape(-1), device=device)
        f_adv = torch.as_tensor(adv.reshape(-1), device=device)
        f_ret = torch.as_tensor(ret.reshape(-1), device=device)
        N = len(flat_obs)

        model.train()
        stats = []
        for _ in range(cfg.epochs):
            perm = rng.permutation(N)
            for s in range(0, N, cfg.minibatch):
                idx = perm[s:s + cfg.minibatch]
                d = collate([flat_obs[i] for i in idx], device)
                logits, v = model(d)
                dist = torch.distributions.Categorical(logits=logits)
                it = torch.as_tensor(idx, device=device)
                nlp = dist.log_prob(f_act[it])
                a_ = f_adv[it]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                ratio = torch.exp(nlp - f_logp[it])
                pl = -torch.min(ratio * a_, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a_).mean()
                vl = 0.5 * ((v - f_ret[it]) ** 2).mean()
                # entropy only over valid actions (masked logits have ~0 probability)
                ent = dist.entropy().mean()
                loss = pl + cfg.vf_coef * vl - cfg.ent_coef * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()
                stats.append((pl.item(), vl.item(), ent.item()))

        # logging / validation -------------------------------------------------------
        if upd % cfg.eval_every == 0 or upd == n_updates:
            res = run_model(model, val, device, cfg.tardiness_weight, gm, check=False)
            vr = float(np.mean([r["return"] for r in res]))
            vm = float(np.mean([r["makespan"] for r in res]))
            vt = float(np.mean([r["twt"] for r in res]))
            tr = recent[-200:]
            ps = np.mean(stats, 0)
            curve.writerow([upd, upd * T * E, round(time.time() - t_start, 1),
                            np.mean([x["ret"] for x in tr]) if tr else np.nan,
                            np.mean([x["makespan"] for x in tr]) if tr else np.nan,
                            vr, vm, vt, *ps])
            curve_f.flush()
            if tb is not None:
                step = upd * T * E
                tb.add_scalar("val/return", vr, step)
                tb.add_scalar("val/makespan", vm, step)
                tb.add_scalar("val/twt", vt, step)
                tb.add_scalar("loss/policy", ps[0], step)
                tb.add_scalar("loss/value", ps[1], step)
                tb.add_scalar("policy/entropy", ps[2], step)
                if tr:
                    tb.add_scalar("train/return", np.mean([x["ret"] for x in tr]), step)
            if vr > best:
                best = vr
                torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
            log(f"[{cfg.encoder}{'' if cfg.disruption_training else '-static'} s{cfg.seed}] upd {upd}/{n_updates} "
                f"val_ret {vr:.3f} (best {best:.3f}) val_Cmax {vm:.1f} TWT {vt:.0f} "
                f"ent {ps[2]:.3f} {time.time() - t_start:.0f}s")
    torch.save(model.state_dict(), os.path.join(out_dir, "last.pt"))
    curve_f.close()
    if tb is not None:
        tb.close()
    info = dict(train_wall_s=time.time() - t_start, best_val_return=best, updates=n_updates,
                decisions=n_updates * cfg.rollout_len * cfg.n_envs,
                params=sum(p.numel() for p in model.parameters()))
    with open(os.path.join(out_dir, "train_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    return model, info
