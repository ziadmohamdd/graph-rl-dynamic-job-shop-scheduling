"""Explanatory figures: graph example, architecture diagram, Gantt charts.

  python scripts/illustrations.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from jssp.env import JobShopSim, READY, RUNNING, WAITING  # noqa: E402
from jssp.instances import SCENARIOS, ScenarioConfig, random_scenario  # noqa: E402
from jssp.models import ActorCritic  # noqa: E402
from jssp.rules import RULES  # noqa: E402

FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG, exist_ok=True)
JOBC = plt.get_cmap("tab20")


def graph_example():
    """Heterogeneous op-machine graph of a 4x4 instance in the middle of an episode
    (seed/step chosen so that one machine is broken and one operation is running)."""
    sc = random_scenario(4, 4, ScenarioConfig(breakdown_rate=2.0), 2, name="example")
    sim = JobShopSim()
    sim.reset(sc)
    for _ in range(2):
        if not sim.done:
            sim.step(RULES["MWKR"](sim))
    o = sim.observe()
    active = np.where((sim.op_status != 0) & (sim.op_status != 4))[0]
    G = nx.DiGraph()
    pos, colors, labels, shapes = {}, {}, {}, {}
    for i, op in enumerate(active):
        j, k = sim.op_job[op], sim.op_idx[op]
        n = f"o{i}"
        G.add_node(n)
        pos[n] = (k * 1.5, -j * 1.25)
        st = sim.op_status[op]
        colors[n] = {READY: "#f5b041", RUNNING: "#58d68d", WAITING: "#d6eaf8"}[st]
        labels[n] = f"O{j + 1},{k + 1}\nM{sim.op_mach[op] + 1}"
    for k in range(sim.m):
        n = f"M{k}"
        G.add_node(n)
        pos[n] = (7.6, -0.1 - k * 1.25)
        b = o["mach_x"][k]
        colors[n] = "#ec7063" if b[2] else ("#58d68d" if b[1] else "#f8f9f9")
        labels[n] = f"M{k + 1}"
    fig, ax = plt.subplots(figsize=(11, 4.8))
    prec = [(f"o{a}", f"o{b}") for a, b in o["prec"].T]
    om = [(f"o{a}", f"M{b}") for a, b in o["op_mach"].T]
    nx.draw_networkx_edges(G, pos, edgelist=om, ax=ax, edge_color="#aab7b8", style="dashed", arrows=False,
                           alpha=0.7, connectionstyle="arc3,rad=0.08")
    nx.draw_networkx_edges(G, pos, edgelist=prec, ax=ax, edge_color="#1b2631", width=1.6, arrowsize=14)
    opn = [n for n in G if n.startswith("o")]
    mn = [n for n in G if n.startswith("M")]
    nx.draw_networkx_nodes(G, pos, nodelist=opn, node_color=[colors[n] for n in opn], node_size=1100,
                           edgecolors="#17202a", ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=mn, node_color=[colors[n] for n in mn], node_shape="s",
                           node_size=1300, edgecolors="#17202a", ax=ax)
    nx.draw_networkx_labels(G, pos, labels, font_size=7, ax=ax)
    leg = [mpatches.Patch(color="#58d68d", label="running op / busy machine"),
           mpatches.Patch(color="#f5b041", label="ready op (candidate if its machine is free)"),
           mpatches.Patch(color="#d6eaf8", label="waiting op (predecessor unfinished)"),
           mpatches.Patch(color="#ec7063", label="broken machine"),
           plt.Line2D([], [], color="#1b2631", lw=1.6, label="job precedence (op → op)"),
           plt.Line2D([], [], color="#aab7b8", ls="--", label="op ↔ machine (uses / serves)")]
    ax.legend(handles=leg, loc="center left", fontsize=8, frameon=False, bbox_to_anchor=(1.0, 0.5))
    ax.set_title(f"Heterogeneous state graph at t={sim.t:.0f} (finished ops are removed from the graph)")
    ax.axis("off")
    fig.savefig(os.path.join(FIG, "graph_example.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.axis("off")
    boxes = [
        (0.0, "Dynamic job-shop\nsimulator\n(events: completion,\nbreakdown, repair,\narrival)", "#d6eaf8"),
        (2.15, "Heterogeneous graph\nop nodes (13 feats)\nmachine nodes (9 feats)\nglobal vector (6)", "#fdebd0"),
        (4.3, "3 x HeteroConv\nGATv2 per relation\nop→op (next/prev)\nop↔machine\n+ residual + LayerNorm", "#e8daef"),
        (6.45, "Actor: MLP per\ncandidate op\n[h_op, h_focus-machine,\ncontext] → masked softmax", "#d5f5e3"),
        (8.6, "Critic: MLP(context)\ncontext = mean/max\npooled embeddings\n+ global features", "#fadbd8"),
    ]
    for x, txt, c in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((x, 0.15), 1.85, 0.7, boxstyle="round,pad=0.03", fc=c, ec="#2c3e50"))
        ax.text(x + 0.925, 0.5, txt, ha="center", va="center", fontsize=8)
    for x in [1.85, 4.0, 6.15]:  # simulator -> graph -> GNN -> actor
        ax.annotate("", xy=(x + 0.3, 0.5), xytext=(x, 0.5), arrowprops=dict(arrowstyle="->", lw=1.5))
    # GNN embeddings also feed the critic (routed above the actor box)
    ax.plot([5.225, 5.225, 9.525], [0.85, 0.93, 0.93], color="#2c3e50", lw=1.2)
    ax.annotate("", xy=(9.525, 0.85), xytext=(9.525, 0.93), arrowprops=dict(arrowstyle="->", lw=1.2))
    # feedback loop: chosen action goes back to the simulator (drawn below the boxes)
    ax.plot([7.375, 7.375, 0.925], [0.15, -0.02, -0.02], color="#c0392b", lw=1.4)
    ax.annotate("", xy=(0.925, 0.15), xytext=(0.925, -0.02),
                arrowprops=dict(arrowstyle="->", lw=1.4, color="#c0392b"))
    ax.text(4.15, -0.08, "action = operation to start now on the focus machine (masked: only its queue)",
            ha="center", va="top", fontsize=8.5, color="#c0392b")
    ax.text(5.2, 1.04, "PPO (clipped objective, GAE λ=0.95, γ=1) on reward  r = -ΔLB/S - λ·w·T/S",
            ha="center", fontsize=9, style="italic")
    ax.set_xlim(-0.1, 10.6)
    ax.set_ylim(-0.2, 1.12)
    fig.savefig(os.path.join(FIG, "architecture.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def gantt(sim, ax, title):
    sc = sim.sc
    for o in range(sim.N):
        j, k = sim.op_job[o], sim.op_mach[o]
        c = JOBC(j % 20)
        ax.barh(k, sim.op_end[o] - sim.op_start[o], left=sim.op_start[o], color=c, edgecolor="k", lw=0.3,
                hatch="//" if sc.weight[j] > 1 else None)
    for k, ivs in enumerate(sim.down_intervals):
        for a, b in ivs:
            ax.barh(k, b - a, left=a, color="none", edgecolor="red", lw=1.2)
            ax.barh(k, b - a, left=a, color="red", alpha=0.25)
    ax.set_yticks(range(sim.m))
    ax.set_yticklabels([f"M{k + 1}" for k in range(sim.m)], fontsize=7)
    ax.invert_yaxis()
    mt = sim.metrics()
    ax.set_title(f"{title}: C_max={mt['makespan']:.0f}, TWT={mt['twt']:.0f}", fontsize=9)


def gantt_compare():
    ck = os.path.join(ROOT, "checkpoints", "gnn_ppo", "seed0")
    sc = random_scenario(10, 10, SCENARIOS["combined"], 100_003, name="gantt")
    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    sim = JobShopSim()
    sim.reset(sc)
    while not sim.done:
        sim.step(RULES["MWKR"](sim))
    gantt(sim, axs[0], "MWKR rule")
    if os.path.exists(os.path.join(ck, "best.pt")):
        cfg = json.load(open(os.path.join(ck, "config.json")))
        model = ActorCritic(cfg["encoder"], cfg["hidden"], cfg["layers"], cfg["heads"])
        model.load_state_dict(torch.load(os.path.join(ck, "best.pt"), map_location="cpu"))
        sim2 = JobShopSim()
        sim2.reset(sc)
        while not sim2.done:
            o = sim2.observe()
            a, _, _ = model.act([o], "cpu", greedy=True)
            sim2.step(int(o["cand_ops"][a[0]]))
        gantt(sim2, axs[1], "GNN-PPO (proposed, seed 0)")
    axs[1].set_xlabel("time")
    fig.legend(handles=[mpatches.Patch(color="red", alpha=0.3, label="machine breakdown"),
                        mpatches.Patch(fc="white", ec="k", hatch="//", label="urgent (inserted) job")],
               loc="upper right", fontsize=8, frameon=False)
    fig.suptitle("Combined-disruption 10x10 test instance #3 (colour = job)", fontsize=10)
    fig.savefig(os.path.join(FIG, "gantt_combined.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    graph_example()
    architecture()
    gantt_compare()
    print("figures ->", FIG)
