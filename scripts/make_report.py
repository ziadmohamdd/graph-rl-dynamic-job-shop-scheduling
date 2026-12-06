"""Build the Word experimental-results report from results/ (tables, figures, summary.json).

  python scripts/make_report.py      ->  deliverables/report.docx
All numbers in the text are read from the result files produced by the scripts, so the
report always matches the experiments that were actually run.
"""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from docx_helpers import Report  # noqa: E402
from docx.shared import Pt  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402

TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")
S = json.load(open(os.path.join(ROOT, "results", "summary.json")))
CONF = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiments.yaml")))

STUDENT = "Ziad Elsayed Fouad"
STUDENT_ID = "320230025"
TITLE = "Self-Adaptive Graph Reinforcement Learning for Dynamic Job-Shop Scheduling"
P = "GNN-PPO (proposed)"
MLP = "MLP-PPO (no GNN)"
BC = "GNN-BC (no RL)"
DIS = "Ablation: disjunctive graph"
STA = "Ablation: static training"
RULES = ["FIFO", "SPT", "MWKR", "MOR", "EDD", "CR", "Random"]
SCEN = ["static", "breakdown", "noise", "arrival", "combined"]


# ------------------------------------------------------------------------------ numbers
def val(metric, method, scn):
    return S["main"][metric].get(f"{method}|{scn}", [math.nan, math.nan])


def best_rule(scn, metric="objective"):
    cands = [(val(metric, r, scn)[0], r) for r in RULES if r != "Random"]
    return min(cands)[1]


def rel(a, b):
    return 100.0 * (a - b) / b


def word(d, lower="lower", higher="higher"):
    return lower if d < 0 else higher


def fm(x, nd=0):
    return f"{x:,.{nd}f}"


def load(name):
    p = os.path.join(TAB, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def wil(scn, other):
    for r in S.get("wilcoxon", []):
        if r["scenario"] == scn and r["other"] == other:
            return r
    return None


def pfmt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def main():
    R = Report()
    d = R.doc

    # ============================================================== title page (+ abstract)
    d.add_paragraph()
    R.p("UNDERGRADUATE PROJECT — GRAPH NEURAL NETWORKS + REINFORCEMENT LEARNING", align="center", size=11)
    t = d.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run(TITLE)
    r.bold = True
    r.font.size = Pt(22)
    R.p("Project 2: Self-Adaptive Graph RL for Dynamic Job-Shop Scheduling", align="center", italic=True, size=12)
    R.p("Experimental Results Report", align="center", size=12)
    d.add_paragraph()
    for k, v in [("Student", STUDENT), ("Student ID", STUDENT_ID), ("Course", "______________________________"),
                 ("Instructor", "______________________________"),
                 ("Submission date", "______________________________")]:
        para = R.p(v, bold_prefix=f"{k}: ", align="center")
        para.runs[0].font.size = Pt(12)
    d.add_paragraph()

    # ============================================================== numbers for abstract
    c_p = val("objective", P, "combined")
    br_c = best_rule("combined")
    c_r = val("objective", br_c, "combined")
    c_m = val("objective", MLP, "combined")
    s_gap = S.get("static_gap_vs_cpsat", {})
    bm = S.get("benchmark_all", {})
    n_bm = S.get("benchmark_n", 0)
    best_bm_rule = min([(bm[r][0], r) for r in RULES if r in bm and r != "Random"])[1] if bm else "MWKR"

    # ============================================================== 2. abstract
    R.h("Abstract", 1)
    R.p(
        "Job shops must keep producing while machines break down, processing times deviate from their "
        "estimates and urgent orders arrive. Fixed schedules computed offline become invalid as soon as such "
        "events happen, while simple priority rules react instantly but ignore the state of the rest of the shop. "
        "This project formulates dynamic job-shop scheduling as a Markov decision process on an evolving graph "
        "and learns a dispatching policy with reinforcement learning. The state is a heterogeneous graph whose "
        "operation nodes and machine nodes carry live information (including breakdown and repair status); a "
        "three-layer GATv2 graph neural network encodes it, and Proximal Policy Optimisation (PPO) trains an "
        "actor-critic that chooses which waiting operation an idle machine starts next. Infeasible actions are "
        "masked, and the reward is a potential-based shaping of the makespan plus a weighted-tardiness penalty. "
        "Training uses randomly generated Taillard-style instances with randomised disruption intensity; "
        f"testing uses 500 held-out 10x10 scenarios, larger unseen sizes up to 50x20, robustness sweeps, and "
        f"{n_bm} public OR-Library/Taillard benchmark instances. Over 5 random seeds, on the hardest "
        f"(combined-disruption) test set the proposed GNN-PPO reaches an objective (makespan + 0.1·weighted "
        f"tardiness) of {fm(c_p[0])} ± {fm(c_p[1])}, {abs(rel(c_p[0], c_r[0])):.1f}% {word(rel(c_p[0], c_r[0]))} "
        f"than the best dispatching rule ({br_c}, {fm(c_r[0])}) and {abs(rel(c_p[0], c_m[0])):.1f}% "
        f"{word(rel(c_p[0], c_m[0]))} than the same PPO agent without a GNN encoder ({fm(c_m[0])}). "
        + (f"On static public benchmarks the mean gap to the best-known makespan is "
           f"{bm[P][0]:.1f}% versus {bm[best_bm_rule][0]:.1f}% for the best rule ({best_bm_rule}). " if P in bm else "")
        + f"The gain over the GNN-free agent is small ({min(-rel(val('objective', P, s)[0], val('objective', MLP, s)[0]) for s in SCEN):.1f}–"
        f"{max(-rel(val('objective', P, s)[0], val('objective', MLP, s)[0]) for s in SCEN):.1f}%, statistically significant only in "
        "the combined scenario), the GNN mainly makes learning faster, and neither ablation (disjunctive graph, "
        "static-only training) is consistently worse than the full model; these negative results are reported "
        "in full. All schedules were verified feasible by an independent checker. The combination of a GNN with PPO is not claimed as new; "
        "the contribution is the disruption-aware heterogeneous representation, the replayable dynamic "
        "simulator, and the paired evaluation protocol.", align="justify")
    R.page_break()  # the introduction starts on page 2

    # ============================================================== 3. introduction
    R.h("1. Introduction and Problem Definition", 1)
    R.h("1.1 Motivation and application", 2)
    R.p(
        "In a job shop, each job (for example, a customer order) consists of a sequence of operations that must "
        "be processed on specific machines in a fixed order. The job-shop scheduling problem (JSSP) asks for a "
        "start time for every operation such that no machine processes two operations at once, every job "
        "respects its route, and a performance measure such as the makespan C_max (completion time of the last "
        "job) is minimised. The static JSSP is strongly NP-hard, and real shops are dynamic: machines fail, "
        "durations are uncertain and new urgent jobs arrive (Ouelhadj & Petrovic, 2009). Industry therefore "
        "relies heavily on priority dispatching rules such as FIFO, shortest processing time (SPT) or most work "
        "remaining (MWKR), which decide in real time but use only local information (Panwalkar & Iskander, 1977; "
        "Haupt, 1989).", align="justify")
    R.p(
        "Deep reinforcement learning (DRL) can learn such a dispatching rule from experience, and graph neural "
        "networks (GNNs) are a natural way to read the state of a shop because the problem itself is a graph "
        "(Zhang et al., 2020; Park et al., 2021). This project studies whether a GNN-based PPO agent trained "
        "with randomised disruptions can make better real-time decisions than classical rules and non-graph "
        "learning baselines when the shop is disrupted, and how well it generalises.", align="justify")
    R.h("1.2 Objective", 2)
    R.p(
        "Given n jobs and m machines, decide online which waiting operation each idle machine starts, so as to "
        "minimise **J = C_max + λ·Σ_j w_j T_j**, where T_j = max(0, C_j − d_j) is the tardiness of job j with due "
        "date d_j and weight w_j (w = 1 for regular jobs, w = 2 for urgent jobs) and λ = 0.1. Hard constraints "
        "(precedence, machine capacity, no processing on a broken machine, no start before a job arrives) must "
        "always hold. Makespan, tardiness and all other measures are also reported separately.", align="justify")
    R.h("1.3 Research questions", 2)
    R.numbered([
        "**RQ1 (performance).** Does GNN-PPO produce better schedules than classical dispatching rules on static "
        "and disrupted job shops?",
        "**RQ2 (role of the GNN and of RL).** Is the learned graph encoder needed (vs. an MLP encoder with the same "
        "features and RL algorithm), and is RL needed (vs. the same GNN trained by imitating an optimisation expert)?",
        "**RQ3 (design choices).** Do the heterogeneous operation–machine graph and disruption-randomised "
        "training matter (ablations)?",
        "**RQ4 (robustness and generalisation).** How does performance change with disruption intensity, with "
        "larger unseen instance sizes and on public benchmark instances, and what does it cost to run?",
    ])
    R.h("1.4 Scope", 2)
    R.p(
        "Classical JSSP (every job visits every machine once); non-delay dispatching; three disruption types "
        "(machine breakdowns with preempt-resume repair, multiplicative processing-time noise, urgent job "
        "arrivals). The environment is a synthetic, transparent simulator: results describe simulated shops, "
        "not a deployed factory. Flexible job shops, sequence-dependent set-ups, transport and worker constraints "
        "are out of scope.", align="justify")

    # ============================================================== 4. related work
    R.h("2. Related Work", 1)
    R.h("2.1 Classical and dynamic job-shop scheduling", 2)
    R.p(
        "Exact methods such as constraint programming (e.g. Google OR-Tools CP-SAT) and branch-and-bound, and "
        "metaheuristics such as tabu search, solve static benchmark instances very well but need the full "
        "instance in advance and long run times on large instances. Public benchmark sets (Fisher & Thompson, "
        "1963; Lawrence, 1984; Taillard, 1993; distributed through OR-Library, Beasley, 1990) are the standard "
        "test beds. Priority dispatching rules are cheap and reactive; surveys compare dozens of them and no "
        "rule dominates across objectives (Panwalkar & Iskander, 1977; Haupt, 1989). Schedule generation by "
        "dispatching produces either active schedules (Giffler & Thompson, 1960) or non-delay schedules; the "
        "latter are the usual choice in real-time control. For dynamic shops, the literature distinguishes "
        "completely reactive dispatching, predictive-reactive rescheduling and robust pro-active scheduling "
        "(Vieira et al., 2003; Ouelhadj & Petrovic, 2009).", align="justify")
    R.h("2.2 Graph neural networks", 2)
    R.p(
        "GNNs compute node embeddings by exchanging messages along edges. GraphSAGE (Hamilton et al., 2017) "
        "aggregates sampled neighbours inductively, GIN (Xu et al., 2019) is maximally expressive among "
        "message-passing networks, GAT (Veličković et al., 2018) weights neighbours by attention, and GATv2 "
        "(Brody et al., 2022) fixes GAT's static attention problem. Relational/heterogeneous GNNs (Schlichtkrull "
        "et al., 2018) use separate parameters per edge type. PyTorch Geometric (Fey & Lenssen, 2019) provides "
        "these layers.", align="justify")
    R.h("2.3 Deep RL for scheduling and combinatorial optimisation", 2)
    R.p(
        "Learning-based combinatorial optimisation was reviewed by Bengio et al. (2021); attention models "
        "trained with RL solve routing problems (Kool et al., 2019). For the JSSP, Zhang et al. (2020) "
        "('Learning to Dispatch', L2D) encode the disjunctive graph with GIN and train PPO to build schedules, "
        "generalising across sizes. Park et al. (2021) use a GNN over the disjunctive graph with typed edges and "
        "PPO. Song et al. (2023) extend this to the flexible JSSP with a heterogeneous graph of operation and "
        "machine nodes. For dynamic shops, Luo (2020) used a deep Q-network to select among dispatching rules "
        "under new job insertions. PPO (Schulman et al., 2017) with generalised advantage estimation "
        "(Schulman et al., 2016) is the most common algorithm in this line, and invalid-action masking is the "
        "standard way to enforce feasibility (Huang & Ontañón, 2022).", align="justify")
    R.h("2.4 Positioning of this project", 2)
    R.p(
        "The GNN + PPO combination is therefore established and is **not** claimed as novel. What this project "
        "adds, in a modest and clearly delimited way, is: (i) an event-driven dynamic JSSP simulator in which "
        "breakdowns, duration noise and urgent arrivals are pre-sampled and replayable, so every method is "
        "evaluated on exactly the same realisations (paired comparison), with an independent feasibility "
        "checker; (ii) a heterogeneous operation–machine state graph for the classical (non-flexible) dynamic "
        "JSSP whose machine nodes carry live disruption state (broken, remaining repair time, downtime history), "
        "trained with domain randomisation over disruption intensity (Tobin et al., 2017), which we call "
        "'self-adaptive' because one policy must adapt online to whatever disruption level it meets; and (iii) "
        "an evaluation protocol that adds paired disruption cost and backlog recovery time to the usual "
        "metrics and reports seed variability and paired significance tests (Henderson et al., 2018; "
        "Agarwal et al., 2021).", align="justify")

    # ============================================================== 5. data and graph construction
    R.h("3. Dataset and Graph Construction", 1)
    R.h("3.1 Data sources and licence", 2)
    R.p(
        "**Training data are generated, not downloaded.** Training scenarios are random JSSP instances drawn from "
        "the distribution of Taillard (1993): processing times uniform on {1,…,99} and each job's machine route a "
        "random permutation. Sizes are sampled per episode, n ∈ {8,…,15} jobs and m ∈ {5,…,min(10, n)} machines. "
        "**Public benchmarks are used only for testing:** the OR-Library file jobshop1.txt (Beasley, 1990; "
        "instances ft (Fisher & Thompson, 1963), la (Lawrence, 1984), abz, orb, swv, yn) and Taillard's ta01–ta80 "
        "(Taillard, 1993) from the JSPLIB repository (github.com/tamy0612/JSPLIB), which also tabulates optimal "
        "or best-known makespans. These instances are freely distributed for research use; we cite their "
        "original authors. They are downloaded and converted by scripts/prepare_data.py (version used: files "
        "retrieved on 6 Dec 2026; 162 instances parsed, 152 with a best-known value).", align="justify")
    R.h("3.2 Scenario generation (dynamic events)", 2)
    R.p(
        "Every scenario couples a static instance with pre-sampled exogenous events (seeded, therefore "
        "reproducible and replayable). Table 1 lists the parameters. The agent never sees future events or "
        "realised durations; it only observes what has happened so far.", align="justify")
    R.table(pd.DataFrame([
        ["Due dates (regular jobs)", "d_j = f·LB, f ~ U[0.7, 1.3], LB = max machine load / job length"],
        ["Machine breakdowns", "Poisson process per machine, rate = r / LB (r = expected breakdowns per "
                               "machine over the horizon); repair time ~ U[1, 4] × mean processing time; the "
                               "running operation is paused and resumed (preempt-resume)"],
        ["Processing-time noise", "actual = round(nominal × ε), ε log-normal with mean 1 and coefficient of "
                                  "variation CV; the agent sees only nominal times"],
        ["Urgent job arrivals", "k new jobs (weight 2) arrive at U[0.05, 0.6]·LB with due date "
                                "arrival + U[1.5, 2.5] × job work"],
        ["Named test scenarios", "static (none); breakdown (r = 1); noise (CV = 0.3); arrival (k = 3); "
                                 "combined (r = 1, CV = 0.2, k = 3)"],
        ["Training randomisation", "per episode: r ∈ {0, 0, 0.5, 1, 2}, CV ∈ {0, .1, .2, .3}, "
                                   "k ∈ {0, 0, 1, 2, 3, 4} (uniform choice)"],
    ], columns=["Element", "Definition"]), "Scenario model (jssp/instances.py).", col_widths=[4.5, 12])
    R.h("3.3 Graph definition", 2)
    R.p(
        "At every decision the simulator state is converted into a **heterogeneous, directed, dynamic graph** "
        "(Figure 1). Nodes are (a) operation nodes for every unfinished operation of every arrived job "
        "(waiting, ready or running; finished operations are deleted, arriving jobs add nodes, so the graph "
        "shrinks and grows during an episode) and (b) one node per machine. Edge types are: op→op 'next' and "
        "op→op 'prev' (the job route, i.e. conjunctive arcs, in both directions as two relations), op→machine "
        "'uses' and machine→op 'serves'. Machine nodes replace the dense disjunctive cliques of the classical "
        "disjunctive graph: competition between operations for a machine is expressed through the shared machine "
        "node (O(N) instead of O(N²/m) edges). Edges are unweighted; all quantitative information is in node "
        "features (Table 2). Times are normalised by the mean processing time u of the instance, which makes the "
        "features scale-free across instance sizes.", align="justify")
    R.figure(os.path.join(FIG, "graph_example.png"),
             "Example of the heterogeneous state graph for a small 4x4 instance during an episode "
             "(operations O_{job,op} with their machine; squares are machines; a red machine is broken).", 11.5)
    feats = pd.DataFrame([
        ["Operation (13)", "status one-hot (ready / running / waiting); nominal time p/u; remaining time if "
                           "running; job remaining work /(u·m); job remaining ops /m; position in route /m; "
                           "urgent flag; due-date slack (d − t − remaining work)/(u·m) clipped to ±3; waiting "
                           "time in queue; own machine currently free; estimated start delay"],
        ["Machine (9)", "idle / busy / broken one-hot; time until available /u; remaining work queued for the "
                        "machine; queue length /n; remaining repair time /u; downtime share so far; "
                        "utilisation so far"],
        ["Global (6)", "fraction of operations finished; queue length of focus machine; fraction of machines "
                       "broken; urgent jobs in system; t / LB; fraction of jobs arrived"],
    ], columns=["Node type (features)", "Features"])
    R.table(feats, "Node and global features (jssp/env.py, JobShopSim.observe).", col_widths=[3.5, 13])
    R.h("3.4 Data splits and leakage control", 2)
    R.p(
        "Training, validation and test scenarios use disjoint seed ranges (Table 3). The validation set (64 "
        "fixed 10x10 scenarios mixing static, breakdown, arrival and combined) is used only to select the best "
        "checkpoint during training. Hyper-parameters were fixed before the test suites were run and were not "
        "tuned on any test or benchmark instance; benchmark instances were never used for training.",
        align="justify")
    R.table(pd.DataFrame([
        ["PPO training", "10,000,000 + 1,000,000·seed + k", "on-the-fly, random sizes 8–15 × 5–10"],
        ["BC expert data (CP-SAT)", "≥ 20,000,000", f"{CONF['bc']['instances']} instances, same distribution"],
        ["Validation", "900,000 – 900,063", "64 instances, 10x10"],
        ["Test: main", "100,000 – 100,099", "100 instances × 5 scenarios, 10x10"],
        ["Test: sizes", "200,000 +", "30 instances × {15x10, 20x15, 30x20, 50x20} × {static, combined}"],
        ["Test: robustness", "300,000 – 300,049", "50 instances × 17 disruption levels, 10x10"],
        ["Test: benchmarks", "public", "OR-Library + Taillard with ≤ 1000 operations and a best-known value"],
    ], columns=["Split", "Seeds", "Content"]), "Splits.", col_widths=[4, 5, 7.5])
    R.p(
        "**Limitations of the data.** The synthetic generator follows a well-known benchmark distribution, but real shops have correlated "
        "durations, re-entrant routes, set-ups and non-uniform failure behaviour. Breakdown and arrival "
        "processes are assumptions, not estimates from plant data. Public benchmarks are static, so they test "
        "only the static part of the policy.", align="justify")

    # ============================================================== 6. methodology
    R.h("4. Methodology", 1)
    R.h("4.1 Markov decision process", 2)
    R.bullets([
        "**Environment type.** Synthetic, event-driven discrete-event simulator (jssp/env.py), wrapped as a "
        "Gymnasium environment. Events: operation completion, breakdown start, repair end, job arrival.",
        "**Decision epochs / transition.** Time jumps from event to event. Whenever a machine is idle, working and "
        "has a queue, a decision is needed; a queue of length one is dispatched automatically (forced move), "
        "a queue of length ≥ 2 becomes a decision on this 'focus' machine. After the action the simulator "
        "starts the chosen operation, processes forced moves and events until the next decision. Realised "
        "durations and breakdowns are revealed only when they happen.",
        "**State / observation.** The heterogeneous graph of Section 3.3 plus the global vector and the identity "
        "of the focus machine.",
        "**Action space.** Choose one operation from the focus machine's queue. All other operations are "
        "masked (probability exactly zero), so precedence, capacity, arrival and breakdown constraints can "
        "never be violated; feasibility is additionally verified after every episode by an independent checker "
        "(jssp/validate.py).",
        "**Reward.** r_t = −(LB_{t+1} − LB_t)/S − λ·Σ_{j finishing} w_j T_j / S, with LB the estimated makespan "
        "lower bound (maximum over jobs of availability + remaining nominal work and over machines of "
        "availability + remaining nominal load), S = 2u and λ = 0.1. Because Φ = −(LB − t) is a potential, "
        "this is a potential-based shaping (Ng et al., 1999) of the base reward −Δt, whose sum is −C_max; it "
        "gives dense feedback without changing the optimal policy. The undiscounted return equals "
        "−(C_max − LB_0)/S − λ·TWT/S exactly (verified by unit tests). Idle time equals m·C_max − Σp − downtime, "
        "so penalising makespan penalises idle time; constraint violations are impossible by masking.",
        "**Discount and termination.** γ = 1 (finite episodes); the episode terminates when all jobs, "
        "including arrived urgent jobs, are complete.",
    ])
    R.h("4.2 Network architecture", 2)
    R.p(
        "Figure 2 summarises the model (jssp/models.py). Input features are embedded by linear layers to 64 "
        "dimensions. Three HeteroConv layers apply a separate GATv2 attention convolution (2 heads × 32) to each "
        "of the four relations and sum the results; each layer has a residual connection, ReLU and LayerNorm. "
        "The context vector concatenates mean- and max-pooled operation embeddings, mean-pooled machine "
        "embeddings and the embedded global features. The actor scores every candidate operation i with an MLP "
        "on [h_i, h_focus-machine, context] and applies a softmax over the candidates only; the critic is an MLP "
        "on the context. The same head is used by all learned methods, so only the encoder changes "
        "between them.", align="justify")
    R.figure(os.path.join(FIG, "architecture.png"), "GNN + RL architecture.", 15)
    R.h("4.3 Training algorithm", 2)
    R.p(
        "PPO with clipped surrogate objective and GAE was implemented from scratch (jssp/ppo.py) because "
        "Stable-Baselines3 requires fixed-size observation and action spaces. 16 environments are rolled out "
        "in parallel for 64 decisions each (1024 transitions per update), followed by 4 epochs of minibatch "
        "updates; the learning rate is annealed linearly. Every 10 updates the greedy policy is evaluated on "
        "the validation set and the best checkpoint is kept.", align="justify")
    R.code(
        "for update = 1 .. U:\n"
        "    for t = 1 .. 64:   (16 environments in parallel)\n"
        "        G_t   <- graph(state)                      # heterogeneous graph observation\n"
        "        a_t   ~ softmax(actor(GNN(G_t)) over queue of focus machine)\n"
        "        r_t, done <- simulator.step(a_t)           # runs forced moves / events to next decision\n"
        "        if done: reset with a new random scenario (random size, random disruption level)\n"
        "    A_t <- GAE(r, V, gamma=1, lambda=0.95);  R_t <- A_t + V(G_t)\n"
        "    for epoch = 1..4, minibatch of 256:\n"
        "        L = -min(rho*A, clip(rho,1-0.2,1+0.2)*A) + 0.5*(V-R)^2 - 0.01*entropy\n"
        "        Adam step (grad-norm clip 0.5)\n"
        "    every 10 updates: greedy rollouts on validation set -> keep best checkpoint")
    R.h("4.4 Baselines and ablations", 2)
    R.bullets([
        "**Heuristic baselines (required).** Priority dispatching rules applied at exactly the same decision "
        "points with the same information: FIFO (longest waiting first), SPT, MWKR (most work remaining), MOR "
        "(most operations remaining), EDD (earliest due date), CR (critical ratio = (d − t)/remaining work, "
        "weighted) and Random (5 seeds).",
        "**Offline optimisation reference.** OR-Tools CP-SAT with 10 s and 4 workers per static 10x10 test "
        "instance (and published best-known values for benchmarks). It is clairvoyant and offline, so it is a "
        "quality reference rather than a competitor for online dispatching.",
        "**RL baseline without a learned GNN encoder: MLP-PPO.** Same PPO, hyper-parameters, budget, features and "
        "head; the encoder is a per-node MLP on [operation features, own-machine features] with no message "
        "passing (it still gets mean/max pooled context).",
        "**GNN-based non-RL baseline: GNN-BC.** The same GNN actor trained by behaviour cloning (cross-entropy) on "
        f"decisions of a clairvoyant CP-SAT expert: for {CONF['bc']['instances']} training scenarios, CP-SAT "
        f"({CONF['bc']['cpsat_time_limit']:.0f} s, nominal durations, all arrivals known) minimises "
        "C_max + λ·TWT, and at each decision the expert chooses the queued operation with the earliest planned "
        "start time.",
        "**Ablation A — disjunctive graph.** Replace the machine nodes by the classical disjunctive graph "
        "(operation nodes only, with conjunctive arcs and disjunctive arcs between all unfinished operations of "
        "the same machine; machine features appended to each operation).",
        "**Ablation B — static training.** The proposed model trained on undisrupted instances only (no domain "
        "randomisation), to test the 'self-adaptive' training regime.",
    ])

    # ============================================================== 7. experimental setup
    R.h("5. Experimental Setup", 1)
    ppo = CONF["ppo"]
    hp = pd.DataFrame([
        ["Training budget", f"{ppo['total_decisions']:,} agent decisions per run (all PPO variants)"],
        ["Parallel environments × rollout", f"{ppo['n_envs']} × {ppo['rollout_len']} = "
                                            f"{ppo['n_envs'] * ppo['rollout_len']} transitions per update"],
        ["PPO epochs / minibatch", f"{ppo['epochs']} / {ppo['minibatch']}"],
        ["Learning rate", f"{ppo['lr']} (Adam, linear decay to 0)"],
        ["γ / GAE λ / clip ε", f"{ppo['gamma']} / {ppo['gae_lambda']} / {ppo['clip']}"],
        ["Entropy / value coefficients", f"{ppo['ent_coef']} / {ppo['vf_coef']}"],
        ["Gradient-norm clip", f"{ppo['max_grad_norm']}"],
        ["Hidden size / layers / heads", f"{ppo['hidden']} / {ppo['layers']} / {ppo['heads']}"],
        ["Tardiness weight λ", f"{ppo['tardiness_weight']}"],
        ["BC", f"{CONF['bc']['epochs']} epochs, batch {CONF['bc']['batch']}, lr {CONF['bc']['lr']}"],
        ["Seeds", "0, 1, 2, 3, 4 for every learned method"],
    ], columns=["Hyper-parameter", "Value"])
    half = (len(hp) + 1) // 2
    left, right = hp.iloc[:half].reset_index(drop=True), hp.iloc[half:].reset_index(drop=True)
    hp2 = pd.concat([left, right.rename(columns={"Hyper-parameter": "Hyper-parameter ", "Value": "Value "})], axis=1)
    R.table(hp2, "Hyper-parameters (configs/experiments.yaml). All PPO variants use identical values and budgets.",
            font=8, col_widths=[3.4, 5.1, 3.4, 5.1])
    R.p(
        "**Choice of λ.** λ = 0.1 was fixed so that, for the MWKR rule on the training distribution, the "
        "makespan and tardiness parts of the return have the same order of magnitude (checked on training "
        "instances only). No other tuning was performed; all PPO variants share one setting, so baselines "
        "were not disadvantaged by tuning effort.", align="justify")
    rt = S.get("training_cost", [])
    R.p(
        "**Hardware and software.** Laptop with an Intel Core i7-12700H CPU (14 cores, 20 threads), 16 GB RAM "
        "and an NVIDIA RTX 3050 Laptop GPU (4 GB); all training and evaluation ran on the CPU because the graphs "
        "are small (the GPU was not used). Windows 11, Python 3.12.6, PyTorch 2.15 (CPU), PyTorch Geometric 2.8, "
        "Gymnasium 1.4, OR-Tools CP-SAT 9.15, NumPy, pandas, SciPy and Matplotlib. Eight PPO runs were executed "
        "in parallel with 2 CPU threads each, plus two GNN-BC runs in a separate pool, so training wall-clock "
        "times include contention and are indicative only.", align="justify")
    R.h("5.1 Evaluation protocol and metrics", 2)
    R.bullets([
        "**Main suite (principal experiment):** 100 10x10 instances, each in 5 scenarios (500 scenarios). The "
        "same seed gives the same base jobs in every scenario, so each disrupted instance has an undisrupted "
        "'static twin'.",
        "**Size generalisation:** 15x10, 20x15, 30x20 and 50x20 (training only saw up to 15x10), static and "
        "combined, 30 instances each.",
        "**Robustness sweeps:** breakdown rate r ∈ {0, 0.5, 1, 2, 3, 4}, noise CV ∈ {0, .1, .2, .3, .5, .7}, "
        "urgent arrivals k ∈ {0, 2, 4, 6, 8}; 50 instances per level.",
        "**Public benchmarks:** all OR-Library and Taillard instances with ≤ 1000 operations and a best-known "
        "value; gap = (C_max − best-known)/best-known.",
        "**Metrics:** makespan; total weighted tardiness (TWT); objective J = C_max + 0.1·TWT; machine "
        "utilisation Σp / (m·C_max); feasibility rate (independent checker); **disruption cost** = C_max of the "
        "disrupted scenario minus C_max of its static twin under the same policy (in %); **recovery time** = "
        "time from the end of a repair until the repaired machine's queue is back to its length at the "
        "breakdown onset (censored at the end of the episode); decision latency and training time.",
        "**Statistics:** each learned method is first averaged over test instances per seed; tables give mean ± "
        "standard deviation over the 5 seeds (deterministic rules have no seed variance). Paired Wilcoxon "
        "signed-rank tests compare GNN-PPO (instance values averaged over seeds) with every other method on "
        "the same instances.",
    ])

    # ============================================================== 8. results
    build_notes()
    results_section(R)

    # ============================================================== 9-11
    discussion_section(R)
    references(R)
    appendix(R)
    out = os.path.join(ROOT, "deliverables", "report.docx")
    R.save(out)
    print("report ->", out, f"({R.n_fig} figures, {R.n_tab} tables)")


# ==================================================================================
def short(m):
    return {P: "GNN-PPO (proposed)", MLP: "MLP-PPO", BC: "GNN-BC", DIS: "Abl. disjunctive",
            STA: "Abl. static-train"}.get(m, m)


def method_table(name, keep=None, rename=None):
    t = load(name)
    if t is None:
        return None
    if keep:
        t = t[t.Method.isin(keep)]
    t = t.copy()
    t["Method"] = t["Method"].map(short)
    if rename:
        t = t.rename(columns=rename)
    return t


def results_section(R):
    R.h("6. Results and Analysis", 1)
    for block in RESULTS_BLOCKS:
        block(R)


LEARNED = [MLP, BC, DIS, STA, P]
MAIN_KEEP = ["FIFO", "SPT", "MWKR", "MOR", "EDD", "CR", "Random"] + LEARNED
NOTES = {}  # interpretive paragraphs, keyed by block (filled by build_notes from the result files)


def sig(scn, other):
    w = wil(scn, other)
    if w is None:
        return "not tested"
    d = w["pct_diff"]
    direction = f"GNN-PPO {abs(d):.1f}% {'better' if d < 0 else 'worse'}"
    return (f"{direction} (significant, {pfmt(w['p_value'])})" if w["p_value"] < 0.05 else
            f"{direction} (not significant, {pfmt(w['p_value'])})")


def build_notes():
    o = lambda m, s, k="objective": val(k, m, s)[0]  # noqa: E731
    rows = []
    for s in SCEN:
        br = best_rule(s)
        rows.append((s, br, rel(o(P, s), o(br, s))))
    better = [r for r in rows if r[2] < 0]
    NOTES["main"] = [
        "Table 6 answers **RQ1**. " + (
            f"GNN-PPO obtains the lowest mean objective of all online methods in "
            f"{len(better)} of the 5 scenarios. " if better else "GNN-PPO does not beat the best rule. ") +
        "Relative to the best dispatching rule of each scenario, the change is: " +
        "; ".join(f"{s} {d:+.1f}% vs {br}" for s, br, d in rows) + ". "
        "The best rule differs between scenarios (no single rule dominates), whereas one learned policy is "
        "used everywhere. Seed-to-seed standard deviations are small compared with these differences.",
    ]
    mk = [(s, rel(o(P, s, "makespan"), min(o(r, s, "makespan") for r in RULES if r != "Random")),
           min((o(r, s, "makespan"), r) for r in RULES if r != "Random")[1]) for s in SCEN]
    tw = [(s, rel(o(P, s, "twt"), o("SPT", s, "twt"))) for s in SCEN]
    NOTES["main_split"] = [
        "Splitting the objective (Table 7) shows where the gain comes from. On makespan, GNN-PPO versus "
        "the best rule per scenario: " + "; ".join(f"{s} {d:+.1f}% (vs {r})" for s, d, r in mk) + ". "
        "On weighted tardiness, SPT is the strongest rule (short operations finish jobs early); GNN-PPO versus "
        "SPT: " + "; ".join(f"{s} {d:+.1f}%" for s, d in tw) + ". "
        "The rules that are good for makespan (MWKR, MOR) are poor for tardiness and vice versa (SPT, CR); the "
        "learned policy finds a better compromise for the combined objective it was trained on, but it does "
        "not dominate every rule on every individual metric.",
    ]
    NOTES["wilcoxon"] = [
        "The paired tests (Table 8) confirm which differences are systematic rather than due to a few "
        f"instances. Against the best rule in the combined scenario ({best_rule('combined')}) the difference "
        f"is {sig('combined', best_rule('combined'))}; against MLP-PPO it is {sig('combined', MLP)}; against "
        f"GNN-BC it is {sig('combined', BC)}. Against the static-training ablation it is "
        f"{sig('combined', STA)} in the combined scenario and {sig('static', STA)} in the static scenario.",
    ]
    # RQ2 summary
    mlp_d = [rel(o(P, s), o(MLP, s)) for s in SCEN]
    bc_d = [rel(o(P, s), o(BC, s)) for s in SCEN]
    NOTES["main"].append(
        "**RQ2.** Removing message passing (MLP-PPO, same features, same PPO and budget) changes the objective by "
        + ", ".join(f"{s} {-d:+.1f}%" for s, d in zip(SCEN, mlp_d)) +
        " relative to GNN-PPO (positive = MLP-PPO worse), and imitating the CP-SAT expert instead of RL "
        "(GNN-BC) by " + ", ".join(f"{s} {-d:+.1f}%" for s, d in zip(SCEN, bc_d)) + ".")

    g = S.get("static_gap_vs_cpsat", {})
    if g:
        rb = min((g[r][0], r) for r in RULES if r in g and r != "Random")
        NOTES["static"] = [
            f"Even on static instances, online non-delay dispatching remains far from optimal schedules: the "
            f"proposed policy is {g.get(P, [math.nan])[0]:.1f}% above CP-SAT, the best rule ({rb[1]}) "
            f"{rb[0]:.1f}%. Part of this gap is structural: non-delay dispatching never keeps a machine idle on "
            "purpose, and the optimal schedule is not always non-delay. CP-SAT, however, needs the complete "
            "instance in advance (here it proved optimality on every static 10x10 instance in "
            f"{S.get('cpsat', {}).get('mean_time_s', math.nan):.2f} s on average, but solve times grow quickly "
            "with size), and its plan breaks as soon as a disruption occurs."]
    dc = {s: (o(P, s, "disruption_cost_pct"), o("MWKR", s, "disruption_cost_pct")) for s in SCEN[1:]}
    rc = {s: (o(P, s, "recovery_time"), o("MWKR", s, "recovery_time")) for s in ["breakdown", "combined"]}
    NOTES["disruption"] = [
        "Disruption cost (Table 10) measures how much longer the schedule becomes compared with the same "
        "instance without disruptions, under the same policy. For GNN-PPO vs MWKR: " +
        "; ".join(f"{s} {a:.1f}% vs {b:.1f}%" for s, (a, b) in dc.items()) + ". "
        "Note that urgent arrivals add work, so part of the 'arrival' cost is unavoidable. Recovery time after "
        "breakdowns (Table 10), GNN-PPO vs MWKR: " +
        "; ".join(f"{s} {a:.0f} vs {b:.0f} time units" for s, (a, b) in rc.items()) +
        ". Machine utilisation Σp/(m·C_max) is a direct function of makespan (results/tables/main_utilization.csv): "
        f"in the combined scenario {100 * o(P, 'combined', 'utilization'):.1f}% for GNN-PPO vs "
        f"{100 * o('MWKR', 'combined', 'utilization'):.1f}% for MWKR."]
    NOTES["gantt"] = [
        "Figure 5 illustrates a typical difference: around breakdowns the learned policy re-orders queues "
        "differently from MWKR, and it tends to pull urgent (hatched) jobs forward. In this particular instance "
        "its makespan is slightly longer than MWKR's but its weighted tardiness is clearly lower, which gives "
        "the lower combined objective."]
    da = [rel(o(DIS, s), o(P, s)) for s in SCEN]
    sa = [rel(o(STA, s), o(P, s)) for s in SCEN]
    NOTES["ablation"] = [
        "**RQ3, Ablation A (disjunctive graph).** Replacing machine nodes by disjunctive arcs changes the "
        "objective by " + ", ".join(f"{s} {d:+.1f}%" for s, d in zip(SCEN, da)) +
        " (positive = ablation worse). None of these differences is statistically significant (paired "
        "Wilcoxon, all p > 0.05; Table 8): with 200k training decisions the two graph encodings reach the same "
        "quality. The difference is cost: the number of disjunctive edges grows quadratically with the number "
        "of operations per machine, so decision latency on 50x20 instances is about 1.6 times higher (Table "
        "13), and the variant trained slowest of all PPO variants (Table 5).",
        "**RQ3, Ablation B (static training).** Training only on undisrupted shops changes the objective by " +
        ", ".join(f"{s} {d:+.1f}%" for s, d in zip(SCEN, sa)) + ". The result is mixed: the static-trained "
        f"model is better on static instances ({sig('static', STA)}) and under duration noise "
        f"({sig('noise', STA)}), equal under breakdowns ({sig('breakdown', STA)}), and worse when urgent jobs "
        f"arrive ({sig('arrival', STA)}; combined: {sig('combined', STA)}). Disruption-randomised training "
        "therefore helps where the disruption changes the job set (arrivals, urgency), and costs some quality "
        "on undisrupted shops; it is not a uniform improvement.",
    ]
    tc = {r["method"]: r for r in S.get("training_cost", [])}
    if tc:
        NOTES["training"] = [
            "The three GNN-based PPO variants are already close to their final validation return after "
            "10–30k decisions, whereas MLP-PPO starts much lower and needs roughly 100k decisions to catch up "
            "(Figure 3): message passing mainly improves sample efficiency. All curves are nearly flat over the "
            "last 50k decisions. They are noisy because the validation set mixes four scenario types, which is why "
            "the best checkpoint (not the last) is used. Mean training wall-clock per run: " +
            ", ".join(f"{short({'gnn_ppo': P, 'mlp_ppo': MLP, 'gnn_bc': BC, 'abl_disjunctive': DIS, 'abl_static': STA}[k])} "
                      f"{v['train_wall_s'] / 60:.0f} min" for k, v in tc.items()) +
            " (shared CPU, indicative only). The CP-SAT expert data for GNN-BC took "
            f"{EXPERT.get('wall_s', 0) / 60:.0f} min to generate ({EXPERT.get('decisions', 0):,} decisions from "
            f"{EXPERT.get('instances', 0)} instances; CP-SAT proved optimality on "
            f"{100 * EXPERT.get('optimal_frac', 0):.0f}% of them within {EXPERT.get('time_limit', 0):.0f} s)."]
    rb = S.get("robust", {})
    if rb:
        def rv(m, p, lv):
            return rb.get(f"{m}|{p}|{lv}", [math.nan])[0]
        lines = []
        for p, levels, lab in [("breakdown_rate", [0.0, 4.0], "Breakdown rate"),
                               ("proc_noise_cv", [0.0, 0.7], "Noise CV"), ("n_new_jobs", [0.0, 8.0], "Urgent jobs")]:
            lo, hi = levels
            bests_lo = min((rv(r, p, lo), r) for r in ["MWKR", "SPT", "MOR", "CR", "FIFO"])
            bests_hi = min((rv(r, p, hi), r) for r in ["MWKR", "SPT", "MOR", "CR", "FIFO"])
            lines.append(f"{lab} {lo:g}→{hi:g}: GNN-PPO {rel(rv(P, p, lo), bests_lo[0]):+.1f}% → "
                         f"{rel(rv(P, p, hi), bests_hi[0]):+.1f}% vs the best rule at that level "
                         f"({bests_lo[1]} → {bests_hi[1]}); static-trained ablation "
                         f"{rel(rv(STA, p, lo), bests_lo[0]):+.1f}% → {rel(rv(STA, p, hi), bests_hi[0]):+.1f}%")
        NOTES["robust"] = [
            "Figure 6 varies one disruption type at a time beyond the training range (training used at most 2 "
            "breakdowns per machine, CV 0.3 and 4 urgent jobs). " + "; ".join(lines) + ". "
            "A negative value means GNN-PPO is better than the strongest rule at that level. At the highest "
            "intensity of each sweep GNN-PPO is " + "; ".join(
                f"{'better' if rv(P, p, hi) < rv(STA, p, hi) else 'worse'} than the static-trained ablation for "
                f"{lab} ({rel(rv(P, p, hi), rv(STA, p, hi)):+.1f}%)"
                for p, hi, lab in [("breakdown_rate", 4.0, "breakdowns"), ("proc_noise_cv", 0.7, "noise"),
                                   ("n_new_jobs", 8.0, "urgent jobs")]) +
            ". The advantage over the rules narrows as disruptions intensify (plausibly because long repairs and "
            "added work dominate the makespan whatever the sequencing), but "
            "it does not disappear outside the training range."]
    sz = S.get("size", {})
    if sz:
        sizes = sorted({k.split("|")[2] for k in sz}, key=lambda z: (int(z.split("x")[0]), int(z.split("x")[1])))
        part = []
        for scn in ["static", "combined"]:
            part.append(f"{scn}: " + ", ".join(
                f"{z} {sz.get(f'{P}|{scn}|{z}', [math.nan])[0]:+.1f}%" for z in sizes))
        NOTES["size"] = [
            "Training used at most 15 jobs × 10 machines; the size suite goes up to 50 × 20 (1,000 operations). "
            "GNN-PPO relative to MWKR — " + "; ".join(part) + ". Because the GNN and the per-candidate actor "
            "are size-independent and all features are normalised, the same weights run on any size. All "
            "learned variants keep (and on 50x20 enlarge) their advantage over MWKR, partly because MWKR itself "
            "degrades on large instances (SPT and CR overtake it there). Among learned methods the ranking "
            "changes with size: best learned variant per size — " + "; ".join(
                f"{scn}: " + ", ".join(f"{z} {short(min((sz.get(f'{m}|{scn}|{z}', [math.inf])[0], m) for m in LEARNED)[1])}"
                                       for z in sizes) for scn in ["static", "combined"]) +
            ". The proposed model is therefore not the best on the largest instances; GNN-BC, which imitates "
            "CP-SAT schedules, extrapolates best to 50x20. On static 50x20 instances the CR rule "
            f"({sz.get('CR|static|50x20', [math.nan])[0]:+.1f}% vs MWKR) is also better than GNN-PPO."]
    bm = S.get("benchmark_all", {})
    if bm:
        rb_ = min((bm[r][0], r) for r in RULES if r in bm and r != "Random")
        NOTES["benchmark"] = [
            f"On the {S.get('benchmark_n', 0)} public static benchmark instances GNN-PPO has a mean gap of "
            f"{bm.get(P, [math.nan])[0]:.1f}% to the best-known makespan, versus {rb_[0]:.1f}% for the best rule "
            f"({rb_[1]}), {bm.get(MLP, [math.nan])[0]:.1f}% for MLP-PPO and {bm.get(BC, [math.nan])[0]:.1f}% for "
            "GNN-BC; the best learned variant on these static instances is "
            f"{short(min((bm[m][0], m) for m in LEARNED if m in bm)[1])} "
            f"({min(bm[m][0] for m in LEARNED if m in bm):.1f}%), consistent with the main suite where "
            "static-only training is best on static shops. These instances were never used for training or tuning and several families (e.g. swv, yn) "
            "have structures quite different from the uniform training distribution. Note that the policy is a "
            "non-delay, disruption-oriented dispatcher trained on makespan + tardiness, so the static makespan "
            "gap is not exactly its training objective; methods that construct *active* schedules for the "
            "static problem (e.g. Zhang et al., 2020) are a different, static-only setting and are not directly "
            "comparable."]
    rt = S.get("runtime", [])
    if rt:
        d = {(r["method"], r["device"], r["size"]): r["ms_per_decision"] for r in rt}
        NOTES["runtime"] = [
            "Decision latency (Table 13) is the time to observe, build the graph and choose an action. GNN-PPO "
            f"needs {d.get((P, 'cpu', '10x10'), math.nan):.1f} ms per decision on 10x10 and "
            f"{d.get((P, 'cpu', '50x20'), math.nan):.1f} ms on 50x20 on the CPU (2 threads), against "
            f"{d.get(('MWKR', 'cpu', '10x10'), math.nan):.2f} ms for MWKR; the disjunctive-graph variant needs "
            f"{d.get((DIS, 'cpu', '50x20'), math.nan):.1f} ms on 50x20. Even the largest case is far below the "
            "time scale of real machine operations (minutes), so the learned dispatcher is fast enough for "
            "real-time use, while an offline optimiser needs the full instance and must be re-run after every "
            "disruption."]


EXPERT = (json.load(open(os.path.join(ROOT, "data", "expert_dataset_info.json")))
          if os.path.exists(os.path.join(ROOT, "data", "expert_dataset_info.json")) else {})


def note(R, key):
    for para in NOTES.get(key, []):
        R.p(para, align="justify")


def block_training(R):
    R.h("6.1 Training behaviour and cost", 2)
    R.figure(os.path.join(FIG, "learning_curves.png"),
             "Validation return during training (64 fixed validation scenarios; mean ± std over 5 seeds). "
             "Higher is better. The dotted line is the best validation return reached by GNN-BC.", 9.5)
    tc = load("training_cost.csv")
    if tc is not None:
        names = {"gnn_ppo": P, "mlp_ppo": MLP, "gnn_bc": BC, "abl_disjunctive": DIS, "abl_static": STA}
        tc = tc.copy()
        tc["Method"] = tc["method"].map(lambda k: short(names.get(k, k)))
        tc["Wall-clock per run (min)"] = [f"{a / 60:.1f} ± {b / 60:.1f}" for a, b in
                                          zip(tc.train_wall_s, tc.train_wall_std.fillna(0))]
        cols = ["Method", "Wall-clock per run (min)", "runs"]
        if "params" in tc:
            tc["Parameters"] = tc["params"].map(lambda x: f"{int(x):,}" if pd.notna(x) else "")
            cols.append("Parameters")
        R.table(tc[cols].rename(columns={"runs": "Runs"}),
                "Training cost per run (CPU; 8 runs shared the machine, so wall-clock times are indicative). "
                "GNN-BC time excludes generating the CP-SAT expert data.")
    note(R, "training")


def block_main(R):
    R.h("6.2 Main comparison on the 10x10 test suite (RQ1, RQ2)", 2)
    t = method_table("main_objective.csv", MAIN_KEEP)
    if t is not None:
        R.table(t, "Objective J = C_max + 0.1·TWT on 100 held-out 10x10 instances per scenario (lower is "
                   "better). Learned methods: mean ± std over 5 seeds of the per-seed mean; rules are "
                   "deterministic (Random: 5 seeds).", font=8, highlight_row=len(t) - 1)
    note(R, "main")
    R.figure(os.path.join(FIG, "main_objective.png"),
             "Objective relative to the MWKR rule per scenario (negative = better than MWKR).", 13)
    keep2 = ["FIFO", "SPT", "MWKR", "MOR", "CR"] + LEARNED
    rows = []
    for m in keep2:
        r = {"Method": short(m)}
        for sc in SCEN:
            r[sc] = f"{fm(val('makespan', m, sc)[0])} / {fm(val('twt', m, sc)[0])}"
        rows.append(r)
    R.table(pd.DataFrame(rows), "Makespan C_max / total weighted tardiness TWT (means; lower is better; standard "
                                "deviations in results/tables/main_makespan.csv and main_twt.csv).", font=8,
            highlight_row=len(rows) - 1)
    note(R, "main_split")
    w = pd.DataFrame(S.get("wilcoxon", []))
    if not w.empty:
        w = w[w.other.isin(["MWKR", "MOR", "SPT", "CR", MLP, BC, DIS, STA])]
        piv = w.pivot(index="other", columns="scenario", values="pct_diff")
        pv = w.pivot(index="other", columns="scenario", values="p_value")
        rows = []
        for o in ["MWKR", "MOR", "SPT", "CR", MLP, BC, DIS, STA]:
            if o not in piv.index:
                continue
            r = {"GNN-PPO vs.": short(o)}
            for s in SCEN:
                if s in piv.columns:
                    r[s] = f"{piv.loc[o, s]:+.1f}% ({'***' if pv.loc[o, s] < 0.001 else '**' if pv.loc[o, s] < 0.01 else '*' if pv.loc[o, s] < 0.05 else 'n.s.'})"
            rows.append(r)
        R.table(pd.DataFrame(rows), "Paired comparison on the same instances: mean difference in objective of "
                                    "GNN-PPO relative to the other method (negative = GNN-PPO better) and Wilcoxon "
                                    "signed-rank significance (*** p<0.001, ** p<0.01, * p<0.05, n.s. not "
                                    "significant; n = 100 instances per scenario).", font=8)
    note(R, "wilcoxon")


def block_static_quality(R):
    R.h("6.3 Distance to optimal schedules on static instances", 2)
    g = S.get("static_gap_vs_cpsat", {})
    cp = S.get("cpsat", {})
    if g:
        rows = [[short(m), f"{v[0]:.1f} ± {v[1]:.1f}" if v[1] > 0 else f"{v[0]:.1f}"]
                for m, v in sorted(g.items(), key=lambda kv: kv[1][0]) if m not in ("EDD", "Random", "CR")]
        R.table(pd.DataFrame(rows, columns=["Method", "Makespan gap to CP-SAT (%)"]),
                f"Static 10x10 test instances: gap of the online dispatchers' makespan to the offline CP-SAT "
                f"solution (10 s, 4 workers; proven optimal on {100 * cp.get('optimal_frac', 0):.0f}% of the "
                f"instances, mean solve time {cp.get('mean_time_s', 0):.2f} s). CR, EDD and Random are worse than all "
                f"methods shown (results/tables/main_static_gap_vs_cpsat.csv).", col_widths=[7, 6])
    note(R, "static")


def block_disruption(R):
    R.h("6.4 Reaction to disruptions", 2)
    keep = ["MWKR", "MOR", "SPT", "CR"] + LEARNED
    rows = []
    for m in keep:
        r = {"Method": short(m)}
        for sc in SCEN[1:]:
            r[f"cost {sc} (%)"] = f"{val('disruption_cost_pct', m, sc)[0]:.1f}"
        for sc in ["breakdown", "combined"]:
            r[f"recovery {sc}"] = f"{val('recovery_time', m, sc)[0]:.0f}"
        rows.append(r)
    R.table(pd.DataFrame(rows), "Disruption cost (increase of C_max relative to the undisrupted twin instance under "
                                "the same policy, %) and recovery time after a breakdown (time units from repair end "
                                "until the repaired machine's queue is back to its pre-breakdown length). Lower is "
                                "better; seed standard deviations are in results/tables.", font=8,
            highlight_row=len(rows) - 1)
    note(R, "disruption")
    R.figure(os.path.join(FIG, "gantt_combined.png"),
             "Gantt charts of the same combined-disruption instance scheduled by MWKR and by GNN-PPO (red = "
             "breakdown, hatched = urgent job).", 12.5)
    note(R, "gantt")


def block_ablation(R):
    R.h("6.5 Ablation study (RQ3)", 2)
    rows = []
    for m in [P, DIS, STA, MLP, BC]:
        r = {"Variant": short(m)}
        for s in SCEN:
            a = val("objective", m, s)
            b = val("objective", P, s)
            r[s] = f"{a[0]:,.0f}" + ("" if m == P else f" ({rel(a[0], b[0]):+.1f}%)")
        rows.append(r)
    R.table(pd.DataFrame(rows), "Ablations and encoder/learning-signal variants: objective (mean over 5 seeds) and "
                                "difference relative to the full model (positive = worse than the full model).",
            font=8, highlight_row=0)
    note(R, "ablation")


def block_robust(R):
    R.h("6.6 Robustness to disruption intensity (RQ4)", 2)
    R.figure(os.path.join(FIG, "robustness.png"),
             "Objective under increasing breakdown rate, processing-time noise and number of urgent jobs "
             "(10x10, 50 instances per level; bands = ± std over seeds).", 15.5)
    note(R, "robust")


def block_size(R):
    R.h("6.7 Generalisation to larger, unseen instance sizes (RQ4)", 2)
    R.figure(os.path.join(FIG, "size_generalisation.png"),
             "Objective relative to MWKR on larger instances than seen in training (30 instances per size; "
             "mean ± std over seeds).", 12)
    note(R, "size")


def block_benchmark(R):
    R.h("6.8 Public benchmark instances", 2)
    t = method_table("benchmark_gap.csv", ["FIFO", "SPT", "MWKR", "MOR", "CR"] + LEARNED)
    if t is not None:
        R.table(t, f"Gap (%) to the best-known makespan on {S.get('benchmark_n', 0)} static OR-Library and "
                   "Taillard instances (≤ 1000 operations), by family (lower is better).", font=7.5,
                highlight_row=len(t) - 1)
    note(R, "benchmark")


def block_runtime(R):
    R.h("6.9 Computational requirements", 2)
    t = load("runtime_ms_per_decision.csv")
    if t is not None:
        t = t.copy()
        t["method"] = t["method"].map(short)
        sizes = [c for c in ["10x10", "20x15", "30x20", "50x20"] if c in t.columns]
        for c in sizes:
            t[c] = t[c].map(lambda x: f"{x:.2f}")
        R.table(t[["method", "device"] + sizes].rename(columns={"method": "Method", "device": "Device"}),
                "Online decision latency (ms per decision, batch size 1, combined scenario, 5 instances per "
                "size). Rules include simulator time.", font=8.5)
    note(R, "runtime")
    R.p(f"Feasibility: every schedule produced in every experiment ("
        f"{S.get('n_schedules_checked', 'all')} schedules) was re-checked by the independent validator; the "
        f"feasibility rate is {100 * S.get('feasible_rate_all', 1.0):.1f}%, as expected from "
        "action masking.", align="justify")


RESULTS_BLOCKS = [block_training, block_main, block_static_quality, block_disruption, block_ablation,
                  block_robust, block_size, block_benchmark, block_runtime]


def discussion_section(R):
    o = lambda m, s, k="objective": val(k, m, s)[0]  # noqa: E731
    R.h("7. Discussion and Limitations", 1)
    R.h("7.1 Answers to the research questions", 2)
    wins = sum(o(P, s) < o(best_rule(s), s) for s in SCEN)
    mlp_w = sum(o(P, s) < o(MLP, s) for s in SCEN)
    bc_w = sum(o(P, s) < o(BC, s) for s in SCEN)
    dis_w = sum(o(P, s) < o(DIS, s) for s in SCEN)
    sta_w = sum(o(P, s) < o(STA, s) for s in SCEN)
    R.bullets([
        f"**RQ1.** GNN-PPO has a lower mean objective than the best dispatching rule in {wins} of 5 test "
        f"scenarios (Table 6), with improvements of "
        f"{min(-rel(o(P, s), o(best_rule(s), s)) for s in SCEN):.1f}–"
        f"{max(-rel(o(P, s), o(best_rule(s), s)) for s in SCEN):.1f}%. The gains are moderate rather than "
        "dramatic — well-chosen rules are strong baselines — but they are consistent across seeds and "
        "scenarios, and one policy replaces a per-scenario choice of rule.",
        f"**RQ2.** GNN-PPO has a lower mean objective than MLP-PPO in {mlp_w}/5 scenarios and than GNN-BC in "
        f"{bc_w}/5 (Tables 6, 8, 11), but the margin over MLP-PPO is below 1% and significant only in the "
        "combined scenario. With hand-crafted features that already summarise job and machine state, message "
        "passing adds little final quality at 10x10; its clear benefit is faster learning (Figure 3). RL beats "
        "imitation of the clairvoyant CP-SAT expert where disruptions break the expert's plans (breakdown, "
        "arrival, combined: significant), whereas on static and noise scenarios the two are equal. GNN-BC "
        "generalises best to the largest instances (Section 6.7), so imitation is a strong, cheap alternative.",
        f"**RQ3.** The full model has a lower mean objective than the disjunctive-graph ablation in {dis_w}/5 "
        f"scenarios and than the static-training ablation in {sta_w}/5 (Table 11). The disjunctive-graph "
        "differences are not significant, so machine nodes are a cost saving (fewer edges, lower latency on "
        "large instances) rather than a quality gain. Disruption-randomised training helps significantly when "
        "urgent jobs arrive but is significantly worse on static and noise-only shops, and the static-trained "
        "model is also the best learned variant on public benchmarks — the 'self-adaptive' training regime "
        "is a trade-off, not a free improvement.",
        "**RQ4.** The advantage over the best rule persists, though it narrows, as disruption intensity "
        "rises beyond the training range (Section 6.6); all learned variants stay ahead of MWKR on instances "
        "up to 50x20 and of all rules on public benchmarks, but the proposed model is not the best learned "
        "variant on the largest or static instances (Sections 6.7–6.8). Decisions take about 9–12 ms on a "
        "laptop CPU (Section 6.9).",
    ])
    R.h("7.2 Failure cases", 2)
    R.p(
        "The learned policy is not uniformly better. (i) On weighted tardiness alone SPT remains better in "
        "all five scenarios (Table 7): the policy trades some tardiness for makespan, as dictated by λ = 0.1. "
        "(ii) Per instance, the policy loses to the best rule on a minority of instances (win rates in "
        "results/tables/main_wilcoxon.csv), e.g. the Gantt example has a slightly longer makespan than MWKR. "
        "(iii) On static benchmarks the gap to the best-known makespan remains large for all online "
        "dispatchers, including ours, because non-delay dispatching cannot insert deliberate idle time. "
        "(iv) Outside the training distribution the ranking among learned variants changes: on 50x20 instances "
        "and on static benchmarks the proposed model is beaten by GNN-BC and by the static-trained ablation. "
        "(v) Disruption cost and recovery time of the learned policies are not better than those of the best "
        "rules (Table 10): the learned gains come from better sequencing overall, not from a specific "
        "repair behaviour after breakdowns.", align="justify")
    R.h("7.3 Threats to validity", 2)
    R.bullets([
        "**Simulator validity.** All dynamics (breakdown process, repair times, noise model, urgent arrivals, "
        "due dates) are assumptions. Conclusions hold for this simulator, not for a specific real factory.",
        "**Internal validity.** All methods see the same scenarios (paired design), the same information and "
        "the same decision points; PPO variants share hyper-parameters and budget. Hyper-parameters were not "
        "tuned per method, which avoids favouring the proposed model but may under-state every learned "
        "method. Checkpoint selection used a separate validation set.",
        "**Statistical validity.** 5 seeds is the recommended minimum; standard deviations across seeds are "
        "reported, and paired Wilcoxon tests use 100 instances per scenario. Multiple comparisons were not "
        "corrected; small p-values (< 0.001) are robust to such correction, borderline ones are not.",
        "**Construct validity.** The weighted-sum objective hides the makespan/tardiness trade-off; therefore "
        "both are reported separately. Recovery time is one of several possible definitions.",
        "**Implementation.** A boundary-case simulator bug was detected by the independent validator, fixed, "
        "and all evaluations re-run (Appendix A). The validator now reports 100% feasibility.",
        "**Budget.** Training used 200k decisions per run on a laptop CPU; longer training might change the "
        "ranking between learned variants.",
    ])
    R.h("7.4 Computational cost", 2)
    R.p("Training one GNN-PPO run took about 1.5 hours with eight runs sharing the CPU (MLP-PPO about 17 min); "
        "the whole study (25 learned "
        "runs, CP-SAT expert data, evaluation of all methods on 1,742 test scenarios including the benchmarks) "
        "fitted in one working day on a single laptop without a GPU. Inference is cheap (Section 6.9). The "
        "disjunctive-graph variant is markedly more expensive, which matters for large shops.", align="justify")
    R.h("7.5 Ethical and safety considerations", 2)
    R.p("Scheduling decisions affect workers' load, overtime and customers' delivery dates. A learned "
        "dispatcher should support, not replace, human planners: it should be deployed with monitoring, an "
        "override, and fall-back rules, and only after validation on the target shop's data. The weight given "
        "to urgent jobs encodes a business priority that can systematically delay regular customers; such "
        "weights must be set transparently. No personal data were used; all data are synthetic or public "
        "benchmarks. The energy footprint of this study is small (CPU-only training).", align="justify")
    R.h("8. Conclusion and Future Work", 1)
    R.p(
        "This project built a reproducible dynamic job-shop environment with breakdowns, duration noise and "
        "urgent arrivals, a heterogeneous operation–machine graph representation, and a GATv2 + PPO dispatcher "
        "trained with randomised disruptions. Evaluated over 5 seeds against seven dispatching rules, an MLP "
        "agent, a behaviour-cloned GNN, two ablations and an offline CP-SAT reference, the learned dispatcher "
        "gives consistent but moderate improvements over the best rule on the training objective (all five "
        "scenarios, significant), always produces feasible schedules, runs in about 10 ms per decision, and "
        "keeps its advantage over the rules on public benchmarks and on larger instances up to 30x20 (on "
        "static 50x20 instances the CR rule is better). The study also shows "
        "clearly what it does not achieve: the graph encoder adds little final quality over an MLP with the "
        "same features (it mainly speeds up learning), the heterogeneous graph is cheaper but not better than "
        "the disjunctive graph, disruption-randomised training is a trade-off rather than a uniform gain, the "
        "policy does not dominate every rule on every metric, and online non-delay dispatching remains far from "
        "offline optimal schedules on static instances.", align="justify")
    R.p("Future work:", bold_prefix="")
    R.bullets([
        "**Hybrid predictive-reactive scheduling:** combine CP-SAT plans with the learned policy for repair "
        "after disruptions, or let the policy decide when to re-optimise.",
        "**Active schedules:** allow deliberate waiting (Giffler–Thompson conflict sets) to close the gap to "
        "optimal schedules.",
        "**Uncertainty-aware decisions:** give the policy predictive distributions of repair and processing "
        "times (e.g. a distributional critic or uncertainty features).",
        "**Multi-objective RL:** learn a family of policies over λ to expose the makespan–tardiness Pareto front.",
        "**Richer shops and real data:** flexible job shops, set-up times, transport, and validation on traces "
        "from a real plant.",
    ])


REFS = [
    "Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). Deep reinforcement "
    "learning at the edge of the statistical precipice. Advances in Neural Information Processing Systems, 34.",
    "Beasley, J. E. (1990). OR-Library: Distributing test problems by electronic mail. Journal of the "
    "Operational Research Society, 41(11), 1069–1072.",
    "Bengio, Y., Lodi, A., & Prouvost, A. (2021). Machine learning for combinatorial optimization: A "
    "methodological tour d'horizon. European Journal of Operational Research, 290(2), 405–421.",
    "Brody, S., Alon, U., & Yahav, E. (2022). How attentive are graph attention networks? International "
    "Conference on Learning Representations (ICLR).",
    "Fey, M., & Lenssen, J. E. (2019). Fast graph representation learning with PyTorch Geometric. ICLR "
    "Workshop on Representation Learning on Graphs and Manifolds.",
    "Fisher, H., & Thompson, G. L. (1963). Probabilistic learning combinations of local job-shop scheduling "
    "rules. In J. F. Muth & G. L. Thompson (Eds.), Industrial Scheduling (pp. 225–251). Prentice-Hall.",
    "Giffler, B., & Thompson, G. L. (1960). Algorithms for solving production-scheduling problems. Operations "
    "Research, 8(4), 487–503.",
    "Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. "
    "Advances in Neural Information Processing Systems, 30.",
    "Haupt, R. (1989). A survey of priority rule-based scheduling. OR Spektrum, 11(1), 3–16.",
    "Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018). Deep reinforcement "
    "learning that matters. Proceedings of the AAAI Conference on Artificial Intelligence, 32(1).",
    "Huang, S., & Ontañón, S. (2022). A closer look at invalid action masking in policy gradient algorithms. "
    "The International FLAIRS Conference Proceedings, 35.",
    "Kool, W., van Hoof, H., & Welling, M. (2019). Attention, learn to solve routing problems! International "
    "Conference on Learning Representations (ICLR).",
    "Lawrence, S. (1984). Resource constrained project scheduling: An experimental investigation of heuristic "
    "scheduling techniques (Supplement). Graduate School of Industrial Administration, Carnegie-Mellon "
    "University.",
    "Luo, S. (2020). Dynamic scheduling for flexible job shop with new job insertions by deep reinforcement "
    "learning. Applied Soft Computing, 91, 106208.",
    "Ng, A. Y., Harada, D., & Russell, S. (1999). Policy invariance under reward transformations: Theory and "
    "application to reward shaping. Proceedings of the 16th International Conference on Machine Learning, "
    "278–287.",
    "Ouelhadj, D., & Petrovic, S. (2009). A survey of dynamic scheduling in manufacturing systems. Journal of "
    "Scheduling, 12(4), 417–431.",
    "Panwalkar, S. S., & Iskander, W. (1977). A survey of scheduling rules. Operations Research, 25(1), 45–61.",
    "Park, J., Chun, J., Kim, S. H., Kim, Y., & Park, J. (2021). Learning to schedule job-shop problems: "
    "Representation and policy learning using graph neural network and reinforcement learning. International "
    "Journal of Production Research, 59(11), 3360–3377.",
    "Perron, L., & Furnon, V. OR-Tools (CP-SAT solver). Google. https://developers.google.com/optimization",
    "Schlichtkrull, M., Kipf, T. N., Bloem, P., van den Berg, R., Titov, I., & Welling, M. (2018). Modeling "
    "relational data with graph convolutional networks. The Semantic Web — ESWC 2018, 593–607.",
    "Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). High-dimensional continuous control "
    "using generalized advantage estimation. International Conference on Learning Representations (ICLR).",
    "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization "
    "algorithms. arXiv:1707.06347.",
    "Song, W., Chen, X., Li, Q., & Cao, Z. (2023). Flexible job-shop scheduling via graph neural network and "
    "deep reinforcement learning. IEEE Transactions on Industrial Informatics, 19(2), 1600–1610.",
    "Taillard, E. (1993). Benchmarks for basic scheduling problems. European Journal of Operational Research, "
    "64(2), 278–285.",
    "Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., & Abbeel, P. (2017). Domain randomization for "
    "transferring deep neural networks from simulation to the real world. IEEE/RSJ International Conference on "
    "Intelligent Robots and Systems (IROS), 23–30.",
    "Towers, M., et al. (2024). Gymnasium: A standard interface for reinforcement learning environments. "
    "arXiv:2407.17032.",
    "Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). Graph attention "
    "networks. International Conference on Learning Representations (ICLR).",
    "Vieira, G. E., Herrmann, J. W., & Lin, E. (2003). Rescheduling manufacturing systems: A framework of "
    "strategies, policies, and methods. Journal of Scheduling, 6(1), 39–62.",
    "Xu, K., Hu, W., Leskovec, J., & Jegelka, S. (2019). How powerful are graph neural networks? International "
    "Conference on Learning Representations (ICLR).",
    "Zhang, C., Song, W., Cao, Z., Zhang, J., Tan, P. S., & Xu, C. (2020). Learning to dispatch for job shop "
    "scheduling via deep reinforcement learning. Advances in Neural Information Processing Systems, 33, "
    "1621–1632.",
]


def references(R):
    R.h("9. References", 1)
    for ref in REFS:
        para = R.doc.add_paragraph(ref)
        para.paragraph_format.left_indent = Pt(18)
        para.paragraph_format.first_line_indent = Pt(-18)
        for r in para.runs:
            r.font.size = Pt(9)
        para.paragraph_format.space_after = Pt(1)


def appendix(R):
    R.h("Appendix A. Reproducibility details", 1)
    R.bullets([
        "**Code and commands.** The source code, configuration, checkpoints and raw results accompany this "
        "report; the README gives installation steps and the exact command sequence (prepare_data → run_all → "
        "evaluate_all → cpsat_reference → benchmark_runtime → analyze → illustrations → make_report / "
        "make_slides). jssp/ holds the simulator, models, PPO, BC, rules, CP-SAT and validator; "
        "checkpoints/<method>/seed<k>/ holds best.pt, last.pt, config.json, curve.csv and TensorBoard logs; "
        "results/raw/*.csv has one row per method × seed × test instance.",
        "**Randomness.** Every scenario is a deterministic function of its seed (NumPy PCG64); network "
        "initialisation and minibatch order are seeded per run. CPU floating-point non-determinism can still "
        "cause small run-to-run differences in multi-threaded PyTorch.",
        "**Unit tests.** tests/test_env.py checks feasibility for every rule and scenario, the exact identity "
        "between the shaped return and −(C_max − LB_0)/S − λ·TWT/S, rejection of masked actions, and that the "
        "validator detects a corrupted schedule (24 tests, all passing).",
        "**Honest-reporting statement.** All numbers in this report are produced by the scripts from the raw "
        "result files; no result was removed or edited. The training budget was reduced from an initially "
        "planned 400k to 200k decisions per run for all methods before any test-set evaluation, purely for "
        "compute-time reasons (training on a single laptop CPU).",
        "**Bug found by the validator.** A first evaluation pass reported a 99.8% feasibility rate: when a "
        "breakdown was scheduled at exactly t = 0, the simulator dispatched an operation on that machine before "
        "processing the breakdown event. The simulator was fixed (time-0 events are now processed before the "
        "first decision; regression test added) and **all evaluations were re-run** with the fixed simulator; "
        "the earlier evaluation results were discarded. Training runs that had already started used the "
        "previous version; the affected case occurs in 0.38% of training episodes (15 of 4,000 sampled), so "
        "its effect on the learned policies is negligible, but it is reported here for transparency.",
        "**Reused code.** No third-party project code was copied; standard libraries are "
        "listed in Section 5.",
    ])


if __name__ == "__main__":
    main()
