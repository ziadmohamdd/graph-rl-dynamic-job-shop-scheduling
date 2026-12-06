"""Aggregate raw results into tables (results/tables) and figures (results/figures).

Statistics: learned methods are first averaged over test instances per seed; we report
mean +- std across the 5 seeds and a 95% t-interval.  Paired Wilcoxon signed-rank tests
compare the proposed method (instance values averaged over seeds) against each other
method on the same instances.
  python scripts/analyze.py
"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

RAW = os.path.join(ROOT, "results", "raw")
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

PROPOSED = "GNN-PPO (proposed)"
ORDER = ["FIFO", "SPT", "MWKR", "MOR", "EDD", "CR", "Random", "MLP-PPO (no GNN)", "GNN-BC (no RL)",
         "Ablation: disjunctive graph", "Ablation: static training", PROPOSED]
LEARNED = ["MLP-PPO (no GNN)", "GNN-BC (no RL)", "Ablation: disjunctive graph", "Ablation: static training",
           PROPOSED]
COLORS = {PROPOSED: "#c0392b", "MLP-PPO (no GNN)": "#2980b9", "GNN-BC (no RL)": "#8e44ad",
          "Ablation: disjunctive graph": "#e67e22", "Ablation: static training": "#16a085",
          "MWKR": "#7f8c8d", "CR": "#95a5a6", "FIFO": "#bdc3c7", "SPT": "#34495e", "MOR": "#566573",
          "EDD": "#aab7b8", "Random": "#d5dbdb"}
SCEN = ["static", "breakdown", "noise", "arrival", "combined"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
summary = {}


def ordered(methods):
    return [m for m in ORDER if m in set(methods)]


def seed_level(df, keys, metric):
    """Mean over instances per (method, seed, keys) then mean/std/CI over seeds."""
    a = df.groupby(["method", "seed"] + keys)[metric].mean().reset_index()
    g = a.groupby(["method"] + keys)[metric]
    out = g.agg(["mean", "std", "count"]).reset_index()
    out["std"] = out["std"].fillna(0.0)
    out["ci95"] = [stats.t.ppf(0.975, c - 1) * s / np.sqrt(c) if c > 1 else 0.0
                   for s, c in zip(out["std"], out["count"])]
    return out


def fmt(mean, std, nd=1):
    return f"{mean:.{nd}f} ± {std:.{nd}f}" if std > 0 else f"{mean:.{nd}f}"


def pivot_table(stat, keys_col, nd=1):
    rows = []
    for m in ordered(stat.method.unique()):
        r = {"Method": m}
        for _, x in stat[stat.method == m].iterrows():
            r[x[keys_col]] = fmt(x["mean"], x["std"], nd)
        rows.append(r)
    return pd.DataFrame(rows)


# ======================================================================================
def analyse_main():
    p = os.path.join(RAW, "main.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    summary["feasible_rate_main"] = float(df.feasible.mean())
    # disruption cost: paired with the static twin (same method, seed, idx)
    st = df[df.scenario == "static"][["method", "seed", "idx", "makespan", "objective"]]
    df = df.merge(st, on=["method", "seed", "idx"], suffixes=("", "_static"))
    df["disruption_cost"] = df["makespan"] - df["makespan_static"]
    df["disruption_cost_pct"] = 100 * df["disruption_cost"] / df["makespan_static"]

    tables = {}
    for metric, nd in [("makespan", 1), ("twt", 0), ("objective", 1), ("utilization", 3),
                       ("recovery_time", 1), ("disruption_cost_pct", 1), ("feasible", 3), ("wall_s", 4)]:
        s = seed_level(df, ["scenario"], metric)
        s["scenario"] = pd.Categorical(s["scenario"], SCEN)
        t = pivot_table(s, "scenario", nd)
        cols = ["Method"] + [c for c in SCEN if c in t.columns]
        t = t[cols]
        t.to_csv(os.path.join(TAB, f"main_{metric}.csv"), index=False)
        tables[metric] = s
    # CP-SAT optimality reference on static
    cp = os.path.join(RAW, "cpsat_static.csv")
    if os.path.exists(cp):
        c = pd.read_csv(cp)
        summary["cpsat"] = dict(mean_makespan=float(c.makespan.mean()), optimal_frac=float(c.optimal.mean()),
                                mean_time_s=float(c.wall_s.mean()))
        stat = df[df.scenario == "static"].merge(c[["idx", "makespan"]], on="idx", suffixes=("", "_cp"))
        stat["gap"] = 100 * (stat.makespan - stat.makespan_cp) / stat.makespan_cp
        g = seed_level(stat, [], "gap")
        g.to_csv(os.path.join(TAB, "main_static_gap_vs_cpsat.csv"), index=False)
        summary["static_gap_vs_cpsat"] = {r.method: [float(r["mean"]), float(r["std"])] for _, r in g.iterrows()}

    # key summary numbers
    summary["main"] = {}
    for metric in ["makespan", "twt", "objective", "utilization", "recovery_time", "disruption_cost_pct"]:
        s = tables[metric]
        summary["main"][metric] = {f"{r.method}|{r.scenario}": [float(r["mean"]), float(r["std"])]
                                   for _, r in s.iterrows()}

    # Wilcoxon tests (proposed vs others), objective, per scenario
    rows = []
    inst = df.groupby(["method", "scenario", "idx"])["objective"].mean().reset_index()
    for scn in SCEN:
        a = inst[(inst.method == PROPOSED) & (inst.scenario == scn)].set_index("idx")["objective"]
        if a.empty:
            continue
        for m in ordered(inst.method.unique()):
            if m == PROPOSED:
                continue
            b = inst[(inst.method == m) & (inst.scenario == scn)].set_index("idx")["objective"]
            j = a.index.intersection(b.index)
            if len(j) < 5:
                continue
            d = (a[j] - b[j]).values
            p = stats.wilcoxon(a[j], b[j]).pvalue if np.any(d != 0) else 1.0
            rows.append(dict(scenario=scn, other=m, mean_diff=float(d.mean()),
                             pct_diff=float(100 * d.mean() / b[j].mean()), win_rate=float(np.mean(d < 0)),
                             p_value=float(p)))
    w = pd.DataFrame(rows)
    w.to_csv(os.path.join(TAB, "main_wilcoxon.csv"), index=False)
    summary["wilcoxon"] = rows

    # ---- figure: objective by scenario (relative to MWKR) ---------------------------------
    s = tables["objective"]
    base = s[s.method == "MWKR"].set_index("scenario")["mean"]
    meths = [m for m in ordered(s.method.unique()) if m not in ("Random", "LPT", "EDD", "FIFO")]
    fig, ax = plt.subplots(figsize=(10, 4))
    wbar = 0.8 / len(meths)
    for i, m in enumerate(meths):
        x = s[s.method == m].set_index("scenario").reindex(SCEN)
        ax.bar(np.arange(len(SCEN)) + i * wbar, 100 * (x["mean"] / base.reindex(SCEN) - 1), wbar,
               yerr=100 * x["std"] / base.reindex(SCEN), color=COLORS.get(m, "#999"), label=m, capsize=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(SCEN)) + 0.4 - wbar / 2)
    ax.set_xticklabels(SCEN)
    ax.set_ylabel("Objective vs MWKR (%)  (lower is better)")
    ax.set_title("10x10 test set: C_max + 0.1·TWT relative to the MWKR rule (mean ± std over 5 seeds)")
    ax.legend(ncol=5, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.savefig(os.path.join(FIG, "main_objective.png"), bbox_inches="tight")
    plt.close(fig)

    # makespan & TWT side by side for disrupted scenarios
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, metric, lab in [(axs[0], "makespan", "Makespan"), (axs[1], "twt", "Total weighted tardiness")]:
        s = tables[metric]
        for i, m in enumerate(meths):
            x = s[s.method == m].set_index("scenario").reindex(SCEN)
            ax.bar(np.arange(len(SCEN)) + i * wbar, x["mean"], wbar, yerr=x["std"], color=COLORS.get(m, "#999"),
                   label=m, capsize=2)
        ax.set_xticks(np.arange(len(SCEN)) + 0.4 - wbar / 2)
        ax.set_xticklabels(SCEN)
        ax.set_title(lab)
    axs[0].legend(ncol=2, fontsize=7, frameon=False)
    fig.savefig(os.path.join(FIG, "main_makespan_twt.png"))
    plt.close(fig)


# ======================================================================================
def analyse_size():
    p = os.path.join(RAW, "size.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    sizes = list(dict.fromkeys(df["size"]))
    mw = df[df.method == "MWKR"][["scenario", "size", "idx", "objective"]]
    df = df.merge(mw, on=["scenario", "size", "idx"], suffixes=("", "_mwkr"))
    df["rel"] = 100 * (df.objective / df.objective_mwkr - 1)
    s = seed_level(df, ["scenario", "size"], "rel")
    s.to_csv(os.path.join(TAB, "size_rel_mwkr_long.csv"), index=False)
    summary["size"] = {f"{r.method}|{r.scenario}|{r['size']}": [float(r["mean"]), float(r["std"])]
                       for _, r in s.iterrows()}
    for scn in ["static", "combined"]:
        t = pivot_table(s[s.scenario == scn], "size", 1)
        t[["Method"] + [c for c in sizes if c in t.columns]].to_csv(os.path.join(TAB, f"size_{scn}.csv"), index=False)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, scn in zip(axs, ["static", "combined"]):
        for m in [x for x in ordered(s.method.unique()) if x in LEARNED + ["CR", "MOR", "SPT"]]:
            x = s[(s.method == m) & (s.scenario == scn)].set_index("size").reindex(sizes)
            ax.errorbar(range(len(sizes)), x["mean"], yerr=x["std"], marker="o", capsize=3, label=m,
                        color=COLORS.get(m, "#999"))
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_xticks(range(len(sizes)))
        ax.set_xticklabels(sizes)
        ax.set_title(f"Unseen sizes - {scn}")
        ax.set_xlabel("instance size (jobs x machines)")
    axs[0].set_ylabel("Objective vs MWKR (%)")
    axs[1].legend(fontsize=7, frameon=False)
    fig.savefig(os.path.join(FIG, "size_generalisation.png"))
    plt.close(fig)


def analyse_robust():
    p = os.path.join(RAW, "robust.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    s = seed_level(df, ["scenario", "level"], "objective")
    s.to_csv(os.path.join(TAB, "robust_long.csv"), index=False)
    summary["robust"] = {f"{r.method}|{r.scenario}|{r.level}": [float(r["mean"]), float(r["std"])]
                         for _, r in s.iterrows()}
    labels = {"breakdown_rate": "breakdowns per machine (expected)", "proc_noise_cv": "processing-time CV",
              "n_new_jobs": "number of urgent job arrivals"}
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (param, lab) in zip(axs, labels.items()):
        for m in [x for x in ordered(s.method.unique()) if x in LEARNED + ["MWKR", "CR"]]:
            x = s[(s.method == m) & (s.scenario == param)].sort_values("level")
            ax.plot(x.level, x["mean"], marker="o", ms=3, label=m, color=COLORS.get(m, "#999"))
            ax.fill_between(x.level, x["mean"] - x["std"], x["mean"] + x["std"], alpha=0.15,
                            color=COLORS.get(m, "#999"))
        ax.set_xlabel(lab)
    axs[0].set_ylabel("C_max + 0.1·TWT (10x10)")
    axs[0].legend(fontsize=7, frameon=False)
    fig.savefig(os.path.join(FIG, "robustness.png"))
    plt.close(fig)


def analyse_benchmark():
    p = os.path.join(RAW, "benchmark.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    df["gap"] = 100 * (df.makespan - df.best_known) / df.best_known
    s = seed_level(df, ["family"], "gap")
    fams = ["ft", "la", "abz", "orb", "swv", "yn", "ta"]
    s["family"] = pd.Categorical(s["family"], [f for f in fams if f in set(s.family)])
    t = pivot_table(s.sort_values("family"), "family", 1)
    allg = seed_level(df, [], "gap")
    t["All"] = [fmt(*allg[allg.method == m][["mean", "std"]].values[0], 1) for m in t.Method]
    t.to_csv(os.path.join(TAB, "benchmark_gap.csv"), index=False)
    ta = df[df.family == "ta"]
    st = seed_level(ta, ["size"], "gap")
    sizes = sorted(set(ta["size"]), key=lambda z: (int(z.split("x")[0]), int(z.split("x")[1])))
    t2 = pivot_table(st, "size", 1)
    t2[["Method"] + [c for c in sizes if c in t2.columns]].to_csv(os.path.join(TAB, "benchmark_taillard_gap.csv"),
                                                                  index=False)
    summary["benchmark_all"] = {r.method: [float(r["mean"]), float(r["std"])] for _, r in allg.iterrows()}
    summary["benchmark_n"] = int(df.instance.nunique())
    summary["benchmark_taillard"] = {f"{r.method}|{r['size']}": [float(r["mean"]), float(r["std"])]
                                     for _, r in st.iterrows()}
    fig, ax = plt.subplots(figsize=(9, 3.6))
    meths = [m for m in ordered(s.method.unique()) if m not in ("Random", "EDD", "FIFO", "LPT")]
    wbar = 0.8 / len(meths)
    for i, m in enumerate(meths):
        x = st[st.method == m].set_index("size").reindex(sizes)
        ax.bar(np.arange(len(sizes)) + i * wbar, x["mean"], wbar, yerr=x["std"], color=COLORS.get(m, "#999"),
               label=m, capsize=2)
    ax.set_xticks(np.arange(len(sizes)) + 0.4 - wbar / 2)
    ax.set_xticklabels(sizes)
    ax.set_ylabel("Gap to best-known (%)")
    ax.set_title("Taillard benchmarks (static, never seen in training)")
    ax.legend(ncol=3, fontsize=7, frameon=False)
    fig.savefig(os.path.join(FIG, "benchmark_taillard.png"))
    plt.close(fig)


def analyse_curves():
    rows = []
    for f in glob.glob(os.path.join(ROOT, "checkpoints", "*", "seed*", "curve.csv")):
        if not os.path.exists(os.path.join(os.path.dirname(f), "train_info.json")):
            continue  # only finished runs
        method = os.path.basename(os.path.dirname(os.path.dirname(f)))
        c = pd.read_csv(f)
        c["method"], c["seed"] = method, os.path.basename(os.path.dirname(f))
        rows.append(c)
    if not rows:
        return
    df = pd.concat(rows)
    names = {"gnn_ppo": PROPOSED, "mlp_ppo": "MLP-PPO (no GNN)", "abl_disjunctive": "Ablation: disjunctive graph",
             "abl_static": "Ablation: static training"}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for k, name in names.items():
        d = df[df.method == k]
        if d.empty:
            continue
        g = d.groupby("decisions")["val_return"].agg(["mean", "std"]).reset_index()
        ax.plot(g.decisions / 1000, g["mean"], label=name, color=COLORS[name])
        ax.fill_between(g.decisions / 1000, g["mean"] - g["std"], g["mean"] + g["std"], alpha=0.2, color=COLORS[name])
    # BC curve (per epoch) and rule reference
    bc = []
    for f in glob.glob(os.path.join(ROOT, "checkpoints", "gnn_bc", "seed*", "curve.json")):
        bc.append(max(x["val_return"] for x in json.load(open(f))))
    if bc:
        ax.axhline(np.mean(bc), color=COLORS["GNN-BC (no RL)"], ls=":", label="GNN-BC (no RL), best val")
    ax.set_xlabel("training decisions (thousands)")
    ax.set_ylabel("validation return (higher is better)")
    ax.set_title("Learning curves (mean ± std over 5 seeds)")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(os.path.join(FIG, "learning_curves.png"))
    plt.close(fig)
    info = []
    for f in glob.glob(os.path.join(ROOT, "checkpoints", "*", "seed*", "train_info.json")):
        d = json.load(open(f))
        d["method"] = os.path.basename(os.path.dirname(os.path.dirname(f)))
        info.append(d)
    ti = pd.DataFrame(info).groupby("method").agg(train_wall_s=("train_wall_s", "mean"),
                                                  train_wall_std=("train_wall_s", "std"),
                                                  runs=("train_wall_s", "count")).reset_index()
    if "params" in pd.DataFrame(info):
        ti = ti.merge(pd.DataFrame(info).groupby("method")["params"].first().reset_index(), on="method", how="left")
    ti.to_csv(os.path.join(TAB, "training_cost.csv"), index=False)
    summary["training_cost"] = ti.to_dict(orient="records")


def analyse_runtime():
    p = os.path.join(RAW, "runtime.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        t = df.pivot_table(index=["method", "device"], columns="size", values="ms_per_decision").reset_index()
        t.to_csv(os.path.join(TAB, "runtime_ms_per_decision.csv"), index=False)
        t2 = df.pivot_table(index=["method", "device"], columns="size", values="s_per_instance").reset_index()
        t2.to_csv(os.path.join(TAB, "runtime_s_per_instance.csv"), index=False)
        summary["runtime"] = df.to_dict(orient="records")


def feasibility_all():
    n, ok = 0, 0.0
    for s in ["main", "size", "robust", "benchmark"]:
        p = os.path.join(RAW, f"{s}.csv")
        if os.path.exists(p):
            f = pd.read_csv(p, usecols=["feasible"])["feasible"]
            n += len(f)
            ok += f.sum()
    summary["n_schedules_checked"] = int(n)
    summary["feasible_rate_all"] = float(ok / n) if n else None


if __name__ == "__main__":
    feasibility_all()
    analyse_main()
    analyse_size()
    analyse_robust()
    analyse_benchmark()
    analyse_curves()
    analyse_runtime()
    with open(os.path.join(ROOT, "results", "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print("tables ->", TAB)
    print("figures ->", FIG)
