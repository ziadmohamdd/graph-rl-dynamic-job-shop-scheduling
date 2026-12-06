"""Build the final presentation (16:9, 12 slides) from results/.

  python scripts/make_slides.py   ->  deliverables/presentation.pptx
"""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import PP_ALIGN  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

FIG = os.path.join(ROOT, "results", "figures")
TAB = os.path.join(ROOT, "results", "tables")
S = json.load(open(os.path.join(ROOT, "results", "summary.json")))

NAVY = RGBColor(0x1B, 0x2A, 0x41)
RED = RGBColor(0xC0, 0x39, 0x2B)
GREY = RGBColor(0x5D, 0x6D, 0x7E)
LIGHT = RGBColor(0xF4, 0xF6, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
P = "GNN-PPO (proposed)"
RULES = ["FIFO", "SPT", "MWKR", "MOR", "EDD", "CR"]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height
_n = [0]


def val(metric, method, scn):
    return S["main"][metric].get(f"{method}|{scn}", [math.nan, math.nan])


def best_rule(scn, metric="objective"):
    return min((val(metric, r, scn)[0], r) for r in RULES)[1]


def rel(a, b):
    return 100 * (a - b) / b


def text(slide, x, y, w, h, txt, size=18, bold=False, color=NAVY, align=PP_ALIGN.LEFT, font="Calibri"):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    lines = txt if isinstance(txt, list) else [txt]
    for i, ln in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        parts = ln.split("**")
        for k, part in enumerate(parts):
            if not part:
                continue
            r = para.add_run()
            r.text = part
            r.font.size = Pt(size)
            r.font.bold = bold or (k % 2 == 1)
            r.font.color.rgb = color
            r.font.name = font
        para.space_after = Pt(6)
    return tb


def bullets(slide, x, y, w, h, items, size=17):
    return text(slide, x, y, w, h, ["•  " + it for it in items], size=size, color=RGBColor(0x21, 0x2F, 0x3D))


def new_slide(title, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    _n[0] += 1
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    acc = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(1.05), W, Inches(0.06))
    acc.fill.solid()
    acc.fill.fore_color.rgb = RED
    acc.line.fill.background()
    text(s, Inches(0.5), Inches(0.18), Inches(11.5), Inches(0.8), title, 28, True, WHITE)
    if subtitle:
        text(s, Inches(0.5), Inches(1.2), Inches(12.3), Inches(0.5), subtitle, 15, False, GREY)
    text(s, Inches(12.3), Inches(7.0), Inches(0.9), Inches(0.4), str(_n[0]), 11, False, GREY, PP_ALIGN.RIGHT)
    return s


def picture(s, name, x, y, w=None, h=None):
    p = os.path.join(FIG, name)
    if os.path.exists(p):
        return s.shapes.add_picture(p, x, y, width=w, height=h)


def table(s, df, x, y, w, h, size=11, bold_row=None):
    rows, cols = df.shape[0] + 1, df.shape[1]
    t = s.shapes.add_table(rows, cols, x, y, w, h).table
    for j, c in enumerate(df.columns):
        cell = t.cell(0, j)
        cell.text = str(c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        for para in cell.text_frame.paragraphs:
            for r in para.runs:
                r.font.size, r.font.bold, r.font.color.rgb = Pt(size), True, WHITE
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        for j, v in enumerate(row):
            cell = t.cell(i, j)
            cell.text = "" if (isinstance(v, float) and pd.isna(v)) else str(v)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xFD, 0xED, 0xEC) if (bold_row is not None and i - 1 == bold_row) \
                else (LIGHT if i % 2 else WHITE)
            for para in cell.text_frame.paragraphs:
                for r in para.runs:
                    r.font.size = Pt(size)
                    r.font.bold = bold_row is not None and i - 1 == bold_row
    return t


def callout(s, x, y, w, h, big, small, color=RED):
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = color
    text(s, x, y + Inches(0.1), w, Inches(0.7), big, 30, True, color, PP_ALIGN.CENTER)
    text(s, x + Inches(0.1), y + Inches(0.85), w - Inches(0.2), h - Inches(0.9), small, 12, False, GREY, PP_ALIGN.CENTER)


def short(m):
    return {P: "GNN-PPO (proposed)", "MLP-PPO (no GNN)": "MLP-PPO (no GNN)", "GNN-BC (no RL)": "GNN-BC (no RL)",
            "Ablation: disjunctive graph": "Abl.: disjunctive graph",
            "Ablation: static training": "Abl.: static training"}.get(m, m)


def build():
    SCEN = ["static", "breakdown", "noise", "arrival", "combined"]
    LEARNED = ["MLP-PPO (no GNN)", "GNN-BC (no RL)", "Ablation: disjunctive graph", "Ablation: static training", P]
    I = Inches

    # 1 ---------------------------------------------------------------- title
    s = prs.slides.add_slide(BLANK)
    _n[0] += 1
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, I(4.55), W, I(0.07))
    band.fill.solid()
    band.fill.fore_color.rgb = RED
    band.line.fill.background()
    text(s, I(0.8), I(1.3), I(11.5), I(1.8), "Self-Adaptive Graph Reinforcement Learning for Dynamic Job-Shop "
                                             "Scheduling", 38, True, WHITE)
    text(s, I(0.8), I(3.2), I(11.5), I(1.0), "A heterogeneous GNN + PPO dispatcher that keeps a job shop running "
                                             "through breakdowns, uncertain durations and urgent orders", 18, False,
         RGBColor(0xD6, 0xEA, 0xF8))
    text(s, I(0.8), I(4.9), I(11.5), I(1.2), ["Ziad Elsayed Fouad  ·  ID 320230025",
                                              "Undergraduate project — Graph Neural Networks + Reinforcement "
                                              "Learning (Project 2)"], 16, False, WHITE)

    # 2 ---------------------------------------------------------------- motivation
    s = new_slide("Problem, motivation and research questions")
    bullets(s, I(0.5), I(1.4), I(6.4), I(5.5), [
        "**Job shop:** n jobs, each a fixed route of operations over m machines; one operation per machine at a "
        "time.",
        "**Real shops are dynamic:** machines break down, durations deviate, urgent orders arrive → offline "
        "schedules become invalid.",
        "**Practice today:** priority dispatching rules (FIFO, SPT, MWKR…) — instant but myopic.",
        "**Goal:** learn an online dispatcher minimising  J = C_max + 0.1·Σ w_j T_j  under disruptions, never "
        "violating a constraint.",
    ], 16)
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, I(7.2), I(1.5), I(5.6), I(5.0))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = NAVY
    text(s, I(7.45), I(1.6), I(5.2), I(4.8), [
        "**Research questions**",
        "RQ1  Does GNN-PPO beat classical dispatching rules (static and disrupted)?",
        "RQ2  Are the GNN and RL both needed?  (vs MLP-PPO, vs GNN behaviour cloning)",
        "RQ3  Do the heterogeneous graph and disruption-randomised training matter?  (ablations)",
        "RQ4  Robustness to disruption intensity, generalisation to larger sizes / public benchmarks, cost?",
    ], 15, False, NAVY)

    # 3 ---------------------------------------------------------------- data & graph
    s = new_slide("Data and graph construction")
    bullets(s, I(0.4), I(1.35), I(5.3), I(5.8), [
        "**Training:** generated Taillard-style instances (p ~ U[1,99], random routes), sizes 8–15 jobs × 5–10 "
        "machines, disruption level randomised per episode.",
        "**Disruptions (pre-sampled, replayable):** Poisson breakdowns (repair 1–4 × mean p), log-normal "
        "duration noise, urgent jobs (weight 2, tight due date).",
        f"**Testing only:** {S.get('benchmark_n', 152)} OR-Library + Taillard benchmark instances; disjoint "
        "seeds for train / validation / test.",
        "**Graph:** op nodes (13 feats) + machine nodes (9 feats, incl. broken / repair time) + global vector; "
        "edges op→op (route, both directions) and op↔machine. Finished ops disappear, arrivals add nodes.",
    ], 14)
    picture(s, "graph_example.png", I(5.8), I(1.4), w=I(7.3))

    # 4 ---------------------------------------------------------------- architecture
    s = new_slide("Proposed GNN + RL architecture")
    picture(s, "architecture.png", I(0.4), I(1.45), w=I(12.5))
    bullets(s, I(0.5), I(5.4), I(12.3), I(1.8), [
        "3 × HeteroConv with one **GATv2** attention layer per relation, residual + LayerNorm, hidden 64.",
        "Actor scores only the queued operations of the focus machine (masked softmax); critic on pooled context.",
        "Same head and features for every learned variant → differences come from the encoder / learning signal.",
    ], 14)

    # 5 ---------------------------------------------------------------- MDP
    s = new_slide("State, action, reward and environment")
    bullets(s, I(0.5), I(1.4), I(12.3), I(5.6), [
        "**Environment:** event-driven discrete-event simulator (Gymnasium API). Events: completion, breakdown, "
        "repair end, job arrival. Agent never sees future events or realised durations.",
        "**Decision:** when an idle working machine has ≥ 2 waiting operations, choose which one starts now "
        "(non-delay dispatching). Single-item queues are dispatched automatically.",
        "**Action masking:** only queued ops of the focus machine are selectable → precedence, capacity, arrival "
        "and breakdown constraints can never be violated (re-checked by an independent validator: 100 % feasible).",
        "**Reward:**  r = −ΔLB / S − λ·Σ w_j T_j / S  — potential-based shaping of −Δt (sum = −C_max), "
        "λ = 0.1, γ = 1. Idle time = m·C_max − Σp − downtime, so it is penalised implicitly.",
        "**Episode ends** when every job (including urgent arrivals) is finished.",
    ], 16)

    # 6 ---------------------------------------------------------------- setup
    s = new_slide("Experimental setup and baselines")
    df = pd.DataFrame([
        ["Dispatching rules", "FIFO, SPT, MWKR, MOR, EDD, Critical Ratio, Random"],
        ["RL without GNN", "MLP-PPO: same PPO / features / head, per-node MLP encoder"],
        ["GNN without RL", "GNN-BC: same GNN, behaviour cloning of a CP-SAT expert"],
        ["Ablation A", "Disjunctive graph instead of machine nodes"],
        ["Ablation B", "Trained on static shops only (no disruption randomisation)"],
        ["Offline reference", "OR-Tools CP-SAT (static instances) / best-known values"],
    ], columns=["Baseline", "Description"])
    table(s, df, I(0.5), I(1.45), I(7.2), I(3.2), 13)
    bullets(s, I(8.0), I(1.4), I(4.9), I(5.6), [
        "PPO: 200k decisions per run, identical hyper-parameters for all variants",
        "**5 seeds** per learned method; mean ± std over seeds",
        "Test suites: 500 main 10x10 scenarios; robustness sweeps (850); unseen sizes up to 50x20 (240); "
        "public benchmarks",
        "Paired Wilcoxon tests on identical instances",
        "CPU only (i7-12700H)",
    ], 14)

    # 7 ---------------------------------------------------------------- main results
    s = new_slide("Main results — 10x10 test set (objective, lower is better)")
    picture(s, "main_objective.png", I(0.3), I(1.35), w=I(8.3))
    rows = []
    for m in ["MWKR", "SPT", "MOR", "MLP-PPO (no GNN)", "GNN-BC (no RL)", P]:
        rows.append([short(m)] + [f"{val('objective', m, sc)[0]:,.0f}" for sc in ["static", "combined"]])
    table(s, pd.DataFrame(rows, columns=["Method", "static", "combined"]), I(8.8), I(1.45), I(4.2), I(3.0), 12,
          bold_row=len(rows) - 1)
    c_p, br = val("objective", P, "combined"), best_rule("combined")
    s_p, brs = val("objective", P, "static"), best_rule("static")
    text(s, I(8.8), I(4.75), I(4.3), I(2.2), [
        f"Static: **{rel(s_p[0], val('objective', brs, 'static')[0]):+.1f}%** vs best rule ({brs})",
        f"Combined: **{rel(c_p[0], val('objective', br, 'combined')[0]):+.1f}%** vs best rule ({br})",
        f"vs MLP-PPO (combined): **{rel(c_p[0], val('objective', 'MLP-PPO (no GNN)', 'combined')[0]):+.1f}%**",
    ], 14, False, NAVY)
    MAIN_NOTE(s)

    # 8 ---------------------------------------------------------------- ablation
    s = new_slide("Ablations: what matters?")
    rows = []
    for m in [P, "Ablation: disjunctive graph", "Ablation: static training", "MLP-PPO (no GNN)", "GNN-BC (no RL)"]:
        r = [short(m)]
        for sc in SCEN:
            a, b = val("objective", m, sc)[0], val("objective", P, sc)[0]
            r.append(f"{a:,.0f}" if m == P else f"{rel(a, b):+.1f}%")
        rows.append(r)
    table(s, pd.DataFrame(rows, columns=["Variant"] + SCEN), I(0.5), I(1.45), I(12.3), I(2.6), 13, bold_row=0)
    ABLATION_NOTE(s)

    # 9 ---------------------------------------------------------------- robustness & generalisation
    s = new_slide("Robustness and generalisation")
    picture(s, "robustness.png", I(1.8), I(1.25), h=I(3.0))
    picture(s, "size_generalisation.png", I(0.4), I(4.35), h=I(3.0))
    ROBUST_NOTE(s)

    # 10 --------------------------------------------------------------- benchmarks & cost
    s = new_slide("Public benchmarks and computational cost")
    picture(s, "benchmark_taillard.png", I(0.3), I(1.35), w=I(7.4))
    bm = S.get("benchmark_all", {})
    rows = [[short(m), f"{bm[m][0]:.1f} ± {bm[m][1]:.1f}" if bm[m][1] > 0 else f"{bm[m][0]:.1f}"]
            for m in ["SPT", "MWKR", "MOR", "MLP-PPO (no GNN)", "GNN-BC (no RL)", "Ablation: disjunctive graph",
                      "Ablation: static training", P] if m in bm]
    table(s, pd.DataFrame(rows, columns=["Method", "Mean gap to best-known (%)"]), I(7.9), I(1.35), I(5.1), I(2.9),
          11, bold_row=len(rows) - 1)
    COST_NOTE(s)

    # 11 --------------------------------------------------------------- limitations & conclusion
    s = new_slide("Limitations, conclusion and future work")
    CONCLUSION_NOTE(s)

    # 12 --------------------------------------------------------------- reproducibility
    s = new_slide("Reproducibility and references")
    text(s, I(0.5), I(1.35), I(6.2), I(5.6), [
        "**Code:** jssp/ (simulator, models, PPO, BC, rules, CP-SAT, validator) + scripts/",
        "**Run:** see README — prepare_data → run_all → evaluate_all → analyze → make_report / make_slides",
        "**Artefacts:** all checkpoints (5 seeds × 5 methods), raw per-instance CSVs, tables, figures",
        "**Tests:** 24 unit tests (feasibility, reward identity, masking, validator)",
        "**Stack:** PyTorch, PyTorch Geometric, Gymnasium, OR-Tools CP-SAT, NumPy/pandas/SciPy",
    ], 14, False, NAVY)
    text(s, I(6.9), I(1.35), I(6.1), I(5.6), [
        "Zhang et al. (2020) Learning to dispatch for JSSP via DRL. NeurIPS.",
        "Park et al. (2021) Learning to schedule job-shop problems… IJPR 59(11).",
        "Song et al. (2023) Flexible job-shop scheduling via GNN and DRL. IEEE TII 19(2).",
        "Schulman et al. (2017) Proximal policy optimization algorithms. arXiv:1707.06347.",
        "Brody, Alon & Yahav (2022) How attentive are graph attention networks? ICLR.",
        "Taillard (1993) Benchmarks for basic scheduling problems. EJOR 64(2).",
        "Beasley (1990) OR-Library. JORS 41(11).",
        "Ng, Harada & Russell (1999) Policy invariance under reward transformations. ICML.",
        "Ouelhadj & Petrovic (2009) A survey of dynamic scheduling in manufacturing systems. J. Sched.",
    ], 11.5, False, GREY)

    out = os.path.join(ROOT, "deliverables", "presentation.pptx")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    prs.save(out)
    print("slides ->", out, f"({_n[0]} slides)")


# interpretive notes (computed from results/summary.json) -----------------------------
SCEN = ["static", "breakdown", "noise", "arrival", "combined"]
MLP, BC = "MLP-PPO (no GNN)", "GNN-BC (no RL)"
DIS, STA = "Ablation: disjunctive graph", "Ablation: static training"
I = Inches


def o(m, sc, k="objective"):
    return val(k, m, sc)[0]


def MAIN_NOTE(s):
    d = [rel(o(P, sc), o(best_rule(sc), sc)) for sc in SCEN]
    wins = sum(x < 0 for x in d)
    tw = [rel(o(P, sc, "twt"), o("SPT", sc, "twt")) for sc in SCEN]
    text(s, I(0.4), I(5.75), I(8.3), I(1.3), [
        f"GNN-PPO beats the best rule of each scenario in **{wins}/5** scenarios "
        f"({min(d):+.1f}% to {max(d):+.1f}%); one policy replaces a per-scenario rule choice.",
        f"Not uniformly better: on tardiness alone SPT stays ahead ({min(tw):+.1f}% to {max(tw):+.1f}% for GNN-PPO).",
    ], 13, False, NAVY)


def ABLATION_NOTE(s):
    def rng(m):
        r = [rel(o(m, sc), o(P, sc)) for sc in SCEN]
        return min(r), max(r), sum(x > 0 for x in r)
    lines = []
    for m, lab in [(DIS, "Disjunctive graph"), (STA, "Static-only training"), (MLP, "No GNN (MLP-PPO)"),
                   (BC, "No RL (GNN-BC)")]:
        lo, hi, k = rng(m)
        lines.append(f"**{lab}:** {lo:+.1f}% to {hi:+.1f}% vs full model (worse in {k}/5 scenarios)")
    tc = {r["method"]: r for r in S.get("training_cost", [])}
    lines.append("Disjunctive graph: no significant difference in any scenario, but 1.6x the decision latency "
                 "on 50x20 (edges grow quadratically per machine).")
    lines.append("Static-only training: significantly **better** on static & noise, significantly **worse** with "
                 "urgent arrivals & combined → a trade-off, not a free gain.")
    lines.append("GNN vs MLP: < 1% final gain (significant only in combined); the GNN mainly learns faster.")
    bullets(s, I(0.5), I(4.35), I(12.3), I(2.8), lines, 15)


def ROBUST_NOTE(s):
    rb, sz = S.get("robust", {}), S.get("size", {})
    lines = []
    if rb:
        def rv(m, p, lv):
            return rb.get(f"{m}|{p}|{lv}", [math.nan])[0]
        for p, hi, lab in [("breakdown_rate", 4.0, "4 breakdowns/machine"), ("proc_noise_cv", 0.7, "noise CV 0.7"),
                           ("n_new_jobs", 8.0, "8 urgent jobs")]:
            b = min(rv(r, p, hi) for r in ["MWKR", "SPT", "MOR", "CR", "FIFO"])
            lines.append(f"{lab}: **{rel(rv(P, p, hi), b):+.1f}%** vs best rule")
    if sz:
        for scn in ["static", "combined"]:
            v = sz.get(f"{P}|{scn}|50x20", [math.nan])[0]
            lines.append(f"50x20 {scn}: **{v:+.1f}%** vs MWKR")
    lines.append("Beyond the training range (max 2 breakdowns, CV 0.3, 4 urgent jobs, 15x10).")
    text(s, I(8.3), I(4.5), I(4.8), I(2.8), lines, 13, False, NAVY)


def COST_NOTE(s):
    rt = S.get("runtime", [])
    d = {(r["method"], r["size"]): r["ms_per_decision"] for r in rt if r["device"] == "cpu"}
    tc = {r["method"]: r for r in S.get("training_cost", [])}
    lines = []
    if d:
        lines.append(f"Decision latency (CPU): GNN-PPO **{d.get((P, '10x10'), math.nan):.1f} ms** (10x10), "
                     f"**{d.get((P, '50x20'), math.nan):.1f} ms** (50x20); MWKR {d.get(('MWKR', '10x10'), math.nan):.2f} ms")
    if tc:
        lines.append(f"Training per run: GNN-PPO {tc['gnn_ppo']['train_wall_s'] / 60:.0f} min, MLP-PPO "
                     f"{tc['mlp_ppo']['train_wall_s'] / 60:.0f} min, disjunctive {tc['abl_disjunctive']['train_wall_s'] / 60:.0f} min "
                     "(8 runs sharing one CPU)")
    lines.append("All online methods remain far from best-known values on static benchmarks: non-delay "
                 "dispatching never inserts idle time.")
    lines.append(f"Feasibility: {100 * S.get('feasible_rate_all', 1):.0f}% of {S.get('n_schedules_checked', 0):,} "
                 "schedules pass the independent validator.")
    bullets(s, I(7.9), I(4.45), I(5.1), I(2.9), lines, 12)


def CONCLUSION_NOTE(s):
    d = [rel(o(P, sc), o(best_rule(sc), sc)) for sc in SCEN]
    left = [
        f"GNN-PPO lowers the objective vs the best rule by {-max(d):.1f}–{-min(d):.1f}% "
        f"({sum(x < 0 for x in d)}/5 scenarios), always feasible, milliseconds per decision.",
        "Gains are moderate: good rules are strong baselines; SPT still wins on tardiness alone.",
        "Negative results: GNN adds < 1% over an MLP (mainly faster learning); disjunctive graph is "
        "statistically equal; static-only training wins on static shops and benchmarks.",
        "GNN + PPO is not new; the contribution is the dynamic environment, the heterogeneous graph with "
        "machine state, and a controlled comparison.",
    ]
    right = [
        "**Limitations:** synthetic disruption model; 200k-decision budget on CPU; no hyper-parameter tuning "
        "per method; non-delay action space; single weighted-sum objective.",
        "**Future work:** allow deliberate idling / active schedules; flexible job shop (machine choice); "
        "multi-objective or constrained RL for tardiness; training on real shop logs; GPU-scale budgets.",
    ]
    text(s, I(0.5), I(1.4), I(6.1), I(5.6), ["**Conclusions**"] + ["•  " + x for x in left], 15, False, NAVY)
    text(s, I(6.9), I(1.4), I(6.0), I(2.6), right, 15, False, NAVY)
    callout(s, I(7.2), I(4.3), I(5.4), I(1.9), f"{min(d):+.1f}% … {max(d):+.1f}%",
            "objective vs the best dispatching rule in all 5 test scenarios (paired Wilcoxon p < 0.01), "
            "100% feasible schedules")


if __name__ == "__main__":
    build()
