"""Test suites. Seeds here (100000-499999) never overlap training (>=10,000,000),
the BC expert data (>=20,000,000) or validation (900000+)."""
from .instances import SCENARIOS, ScenarioConfig, random_scenario, load_benchmarks, benchmark_scenario


def main_suite(n_inst=100, n=10, m=10):
    """10x10, five scenario types. The SAME seed gives the same base jobs in every
    scenario, so 'static' is the paired undisrupted twin of each disrupted instance."""
    out = []
    for scn in ["static", "breakdown", "noise", "arrival", "combined"]:
        for i in range(n_inst):
            sc = random_scenario(n, m, SCENARIOS[scn], 100_000 + i, name=f"main_{scn}_{i}")
            out.append((dict(suite="main", scenario=scn, size=f"{n}x{m}", idx=i), sc))
    return out


def size_suite(n_inst=30, sizes=((15, 10), (20, 15), (30, 20), (50, 20))):
    """Generalisation to larger, unseen sizes (training used n<=15, m<=10)."""
    out = []
    for (n, m) in sizes:
        for scn in ["static", "combined"]:
            for i in range(n_inst):
                sc = random_scenario(n, m, SCENARIOS[scn], 200_000 + 1000 * n + m * 10 + i,
                                     name=f"size_{n}x{m}_{scn}_{i}")
                out.append((dict(suite="size", scenario=scn, size=f"{n}x{m}", idx=i), sc))
    return out


def robust_suite(n_inst=50):
    """Robustness sweeps on 10x10: breakdown rate, duration noise, number of urgent jobs."""
    out = []
    sweeps = {
        "breakdown_rate": [0.0, 0.5, 1.0, 2.0, 3.0, 4.0],
        "proc_noise_cv": [0.0, 0.1, 0.2, 0.3, 0.5, 0.7],
        "n_new_jobs": [0, 2, 4, 6, 8],
    }
    for param, levels in sweeps.items():
        for lv in levels:
            cfg = ScenarioConfig(**{param: lv})
            for i in range(n_inst):
                sc = random_scenario(10, 10, cfg, 300_000 + i, name=f"rob_{param}_{lv}_{i}")
                out.append((dict(suite="robust", scenario=param, level=lv, size="10x10", idx=i), sc))
    return out


def benchmark_suite(prefixes=("ft", "la", "abz", "orb", "swv", "yn", "ta"), max_ops=1000):
    """Public static benchmarks (OR-Library + Taillard), up to max_ops operations."""
    out = []
    for name, (n, m, mach, proc, bk) in sorted(load_benchmarks().items()):
        if not bk or n * m > max_ops or not name.startswith(prefixes):
            continue
        fam = "ta" if name.startswith("ta") else "".join(c for c in name if c.isalpha())
        sc = benchmark_scenario(name, n, m, mach, proc, seed=0)
        out.append((dict(suite="benchmark", scenario="static", size=f"{n}x{m}", idx=name, family=fam,
                         best_known=bk), sc))
    return out


SUITES = {"main": main_suite, "size": size_suite, "robust": robust_suite, "benchmark": benchmark_suite}
