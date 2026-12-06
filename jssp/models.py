"""Policies: heterogeneous GNN (proposed), disjunctive-graph GNN (ablation), MLP (no GNN).

All three share the same actor-critic head so that differences come from the encoder:

    actor:  logit_i = MLP([h_op_i, h_machine_focus, context])   for candidate ops i
    critic: V       = MLP(context)
    context = [mean(h_op), max(h_op), mean(h_mach), W g]

Invalid actions are removed by restricting the softmax to the candidate set
(invalid action masking; Huang & Ontanon 2022).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, HeteroConv
from torch_geometric.utils import scatter

from .env import OP_FEATS, MACH_FEATS, GLOBAL_FEATS


# --------------------------------------------------------------------------------------
# Collation of numpy observations into one big disjoint-union graph
# --------------------------------------------------------------------------------------
def collate(obs_list, device):
    op_x, mach_x, g, prec, opm, disj = [], [], [], [], [], []
    op_batch, mach_batch, cand, cand_graph, cand_pos, focus = [], [], [], [], [], []
    oo = mo = 0
    for b, o in enumerate(obs_list):
        n_op, n_m = len(o["op_x"]), len(o["mach_x"])
        op_x.append(o["op_x"])
        mach_x.append(o["mach_x"])
        g.append(o["g"])
        prec.append(o["prec"] + oo)
        opm.append(o["op_mach"] + np.array([[oo], [mo]]))
        if "disj" in o:
            disj.append(o["disj"] + oo)
        op_batch.append(np.full(n_op, b))
        mach_batch.append(np.full(n_m, b))
        c = o["cand"]
        cand.append(c + oo)
        cand_graph.append(np.full(len(c), b))
        cand_pos.append(np.arange(len(c)))
        focus.append(int(o["focus"]) + mo)
        oo += n_op
        mo += n_m
    t = lambda a, dt=torch.long: torch.as_tensor(np.concatenate(a), dtype=dt, device=device)
    out = dict(
        op_x=t(op_x, torch.float32), mach_x=t(mach_x, torch.float32),
        g=torch.as_tensor(np.stack(g), dtype=torch.float32, device=device),
        prec=torch.as_tensor(np.concatenate(prec, 1), dtype=torch.long, device=device),
        op_mach=torch.as_tensor(np.concatenate(opm, 1), dtype=torch.long, device=device),
        op_batch=t(op_batch), mach_batch=t(mach_batch), cand=t(cand), cand_graph=t(cand_graph),
        cand_pos=t(cand_pos), focus=torch.as_tensor(focus, dtype=torch.long, device=device),
        B=len(obs_list), kmax=max(len(o["cand"]) for o in obs_list),
    )
    if disj:
        out["disj"] = torch.as_tensor(np.concatenate(disj, 1), dtype=torch.long, device=device)
    return out


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n - 1):
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


# --------------------------------------------------------------------------------------
# Encoders: each returns (h_op [N_op, H], h_mach [N_m, H])
# --------------------------------------------------------------------------------------
class HeteroEncoder(nn.Module):
    """Proposed: heterogeneous operation-machine graph with GATv2 message passing.

    Relations: op -next-> op, op -prev-> op (job precedence, both directions),
               op -uses-> machine, machine -serves-> op."""

    def __init__(self, hid=64, layers=3, heads=2):
        super().__init__()
        self.op_in, self.m_in = nn.Linear(OP_FEATS, hid), nn.Linear(MACH_FEATS, hid)
        self.convs, self.norm_op, self.norm_m = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for _ in range(layers):
            gat = lambda: GATv2Conv((hid, hid), hid // heads, heads=heads, add_self_loops=False)
            self.convs.append(HeteroConv({
                ("op", "next", "op"): gat(), ("op", "prev", "op"): gat(),
                ("op", "uses", "mach"): gat(), ("mach", "serves", "op"): gat()}, aggr="sum"))
            self.norm_op.append(nn.LayerNorm(hid))
            self.norm_m.append(nn.LayerNorm(hid))

    def forward(self, d):
        x = {"op": torch.relu(self.op_in(d["op_x"])), "mach": torch.relu(self.m_in(d["mach_x"]))}
        ei = {("op", "next", "op"): d["prec"], ("op", "prev", "op"): d["prec"].flip(0),
              ("op", "uses", "mach"): d["op_mach"], ("mach", "serves", "op"): d["op_mach"].flip(0)}
        for conv, no, nm in zip(self.convs, self.norm_op, self.norm_m):
            y = conv(x, ei)
            x = {"op": no(x["op"] + torch.relu(y["op"])), "mach": nm(x["mach"] + torch.relu(y["mach"]))}
        return x["op"], x["mach"]


class DisjunctiveEncoder(nn.Module):
    """Ablation: classic disjunctive graph, op nodes only (no machine nodes).

    Machine state is appended to each op's features; relations are job precedence
    (both directions) and disjunctive arcs between ops that share a machine."""

    def __init__(self, hid=64, layers=3, heads=2):
        super().__init__()
        self.op_in = nn.Linear(OP_FEATS + MACH_FEATS, hid)
        self.m_out = nn.Linear(MACH_FEATS, hid)
        self.convs, self.norms = nn.ModuleList(), nn.ModuleList()
        for _ in range(layers):
            gat = lambda: GATv2Conv(hid, hid // heads, heads=heads, add_self_loops=False)
            self.convs.append(HeteroConv({("op", "next", "op"): gat(), ("op", "prev", "op"): gat(),
                                          ("op", "disj", "op"): gat()}, aggr="sum"))
            self.norms.append(nn.LayerNorm(hid))

    def forward(self, d):
        own_m = d["mach_x"][d["op_mach"][1]]
        x = {"op": torch.relu(self.op_in(torch.cat([d["op_x"], own_m], -1)))}
        ei = {("op", "next", "op"): d["prec"], ("op", "prev", "op"): d["prec"].flip(0),
              ("op", "disj", "op"): d["disj"]}
        for conv, n in zip(self.convs, self.norms):
            x = {"op": n(x["op"] + torch.relu(conv(x, ei)["op"]))}
        # machine embedding = mean of embeddings of ops on that machine (no learned machine nodes)
        h_m = scatter(x["op"], d["op_mach"][1], 0, dim_size=len(d["mach_x"]), reduce="mean")
        return x["op"], h_m


class MLPEncoder(nn.Module):
    """Baseline without a GNN: per-node MLPs, no message passing.

    Each op sees its own features + its machine's features (hand-crafted context)."""

    def __init__(self, hid=64, layers=3, heads=None):
        super().__init__()
        self.op = mlp(OP_FEATS + MACH_FEATS, hid, hid, n=layers)
        self.m = mlp(MACH_FEATS, hid, hid, n=layers)

    def forward(self, d):
        own_m = d["mach_x"][d["op_mach"][1]]
        return torch.relu(self.op(torch.cat([d["op_x"], own_m], -1))), torch.relu(self.m(d["mach_x"]))


ENCODERS = {"hetero": HeteroEncoder, "disjunctive": DisjunctiveEncoder, "mlp": MLPEncoder}


class ActorCritic(nn.Module):
    def __init__(self, encoder="hetero", hid=64, layers=3, heads=2):
        super().__init__()
        self.encoder_name = encoder
        self.enc = ENCODERS[encoder](hid, layers, heads)
        self.g_in = nn.Linear(GLOBAL_FEATS, hid)
        ctx = 4 * hid
        self.actor = mlp(2 * hid + ctx, hid, 1, n=3)
        self.critic = mlp(ctx, hid, 1, n=3)

    def forward(self, d):
        h_op, h_m = self.enc(d)
        B = d["B"]
        ctx = torch.cat([
            scatter(h_op, d["op_batch"], 0, dim_size=B, reduce="mean"),
            scatter(h_op, d["op_batch"], 0, dim_size=B, reduce="max"),
            scatter(h_m, d["mach_batch"], 0, dim_size=B, reduce="mean"),
            torch.relu(self.g_in(d["g"]))], -1)
        cg = d["cand_graph"]
        feats = torch.cat([h_op[d["cand"]], h_m[d["focus"]][cg], ctx[cg]], -1)
        logit = self.actor(feats).squeeze(-1)
        logits = torch.full((B, d["kmax"]), -1e9, device=logit.device)
        logits[cg, d["cand_pos"]] = logit
        value = self.critic(ctx).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act(self, obs_list, device, greedy=False):
        d = collate(obs_list, device)
        logits, value = self(d)
        dist = torch.distributions.Categorical(logits=logits)
        a = logits.argmax(-1) if greedy else dist.sample()
        return a.cpu().numpy(), dist.log_prob(a).cpu().numpy(), value.cpu().numpy()


def graph_mode_for(encoder):
    return "disjunctive" if encoder == "disjunctive" else "hetero"
