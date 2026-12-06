"""Job-shop instances: random generation, disruption scenarios and benchmark parsing.

A *static instance* is a classic JSSP: ``n`` jobs, ``m`` machines, every job visits
every machine exactly once in a job-specific order.

A *scenario* adds the exogenous randomness used by the dynamic simulator.  All of
it is pre-sampled from a seed so that experiments are reproducible and so that the
same scenario can be replayed for every method (paired comparison):

* machine breakdowns (start time, repair duration) - unknown to the agent in advance
* actual processing times (nominal time x multiplicative noise) - the agent only sees
  the nominal time until the operation finishes
* urgent jobs that arrive during the episode (weight 2, tight due date)
* due dates for every job (used for tardiness)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


# --------------------------------------------------------------------------------------
# Scenario configuration
# --------------------------------------------------------------------------------------
@dataclass
class ScenarioConfig:
    """Parameters of the exogenous dynamics. All rates are relative to instance scale."""

    breakdown_rate: float = 0.0  # expected breakdowns per machine over the nominal horizon
    repair_min: float = 1.0  # repair duration, in units of the mean processing time
    repair_max: float = 4.0
    proc_noise_cv: float = 0.0  # coefficient of variation of actual/nominal processing time
    n_new_jobs: int = 0  # urgent jobs arriving during the episode
    arrival_window: float = 0.6  # arrivals uniform in [0, window * nominal horizon]
    urgent_weight: float = 2.0
    due_factor_min: float = 0.7  # original jobs: due = f * LB_machine_load, f ~ U[min, max]
    due_factor_max: float = 1.3
    urgent_due_min: float = 1.5  # urgent jobs: due = arrival + f * job_work
    urgent_due_max: float = 2.5

    def to_dict(self):
        return asdict(self)


# Named scenarios used throughout the experiments ------------------------------------
SCENARIOS = {
    "static": ScenarioConfig(),
    "breakdown": ScenarioConfig(breakdown_rate=1.0),
    "noise": ScenarioConfig(proc_noise_cv=0.3),
    "arrival": ScenarioConfig(n_new_jobs=3),
    "combined": ScenarioConfig(breakdown_rate=1.0, proc_noise_cv=0.2, n_new_jobs=3),
}


@dataclass
class Scenario:
    """A fully specified (pre-sampled) problem the simulator can replay."""

    name: str
    n_machines: int
    machines: list  # list per job of machine ids (len = n_ops of job)
    proc: list  # nominal processing times per job/op (ints)
    actual: list  # realised processing times per job/op (ints)
    release: np.ndarray  # job release (arrival) times
    due: np.ndarray  # job due dates
    weight: np.ndarray  # job weights (1 = regular, >1 = urgent)
    breakdowns: list  # per machine: list of (start, duration)
    n_initial_jobs: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def n_jobs(self):
        return len(self.machines)

    @property
    def n_ops(self):
        return int(sum(len(r) for r in self.machines))

    def nominal_copy(self, name_suffix="_nominal"):
        """Same jobs, but with every disruption switched off (for paired comparisons).

        Urgent jobs are removed, actual == nominal, no breakdowns."""
        k = self.n_initial_jobs
        return Scenario(
            name=self.name + name_suffix,
            n_machines=self.n_machines,
            machines=[list(r) for r in self.machines[:k]],
            proc=[list(r) for r in self.proc[:k]],
            actual=[list(r) for r in self.proc[:k]],
            release=self.release[:k].copy(),
            due=self.due[:k].copy(),
            weight=self.weight[:k].copy(),
            breakdowns=[[] for _ in range(self.n_machines)],
            n_initial_jobs=k,
            meta=dict(self.meta),
        )


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------
def taillard_like(n_jobs: int, n_machines: int, rng: np.random.Generator, low=1, high=99):
    """Random JSSP in the style of Taillard (1993): U[low, high] times, random routes."""
    proc = rng.integers(low, high + 1, size=(n_jobs, n_machines))
    machines = np.stack([rng.permutation(n_machines) for _ in range(n_jobs)])
    return machines.tolist(), proc.tolist()


def machine_load_lb(machines, proc, n_machines):
    load = np.zeros(n_machines)
    for mrow, prow in zip(machines, proc):
        for mm, pp in zip(mrow, prow):
            load[mm] += pp
    job_lb = max(sum(p) for p in proc)
    return float(max(load.max(), job_lb))


def build_scenario(machines, proc, n_machines, cfg: ScenarioConfig, rng: np.random.Generator,
                   name="instance", meta=None) -> Scenario:
    """Attach due dates and pre-sample disruptions for a static instance."""
    machines = [list(map(int, r)) for r in machines]
    proc = [list(map(int, r)) for r in proc]
    n0 = len(machines)
    all_p = np.concatenate([np.asarray(p, dtype=float) for p in proc])
    mean_p = float(all_p.mean())
    horizon = machine_load_lb(machines, proc, n_machines)  # nominal horizon estimate (LB)

    release = [0.0] * n0
    lb = horizon
    due = [float(np.round(rng.uniform(cfg.due_factor_min, cfg.due_factor_max) * lb)) for _ in range(n0)]
    weight = [1.0] * n0

    # urgent job arrivals ------------------------------------------------------------
    for _ in range(cfg.n_new_jobs):
        lo, hi = int(all_p.min()), int(all_p.max())
        p = rng.integers(lo, hi + 1, size=n_machines).tolist()
        mrow = rng.permutation(n_machines).tolist()
        arr = float(np.round(rng.uniform(0.05, cfg.arrival_window) * horizon))
        machines.append(mrow)
        proc.append(p)
        release.append(arr)
        due.append(float(np.round(arr + rng.uniform(cfg.urgent_due_min, cfg.urgent_due_max) * sum(p))))
        weight.append(cfg.urgent_weight)

    # actual processing times ----------------------------------------------------------
    actual = []
    for prow in proc:
        if cfg.proc_noise_cv > 0:
            # log-normal multiplicative noise with mean 1 and the requested CV
            s2 = np.log(1 + cfg.proc_noise_cv ** 2)
            mult = rng.lognormal(mean=-s2 / 2, sigma=np.sqrt(s2), size=len(prow))
            actual.append([max(1, int(round(p * k))) for p, k in zip(prow, mult)])
        else:
            actual.append(list(prow))

    # machine breakdowns: Poisson process per machine over ~1.5x the horizon -----------
    breakdowns = [[] for _ in range(n_machines)]
    if cfg.breakdown_rate > 0:
        span = 1.5 * horizon
        rate = cfg.breakdown_rate / horizon  # events per time unit
        for k in range(n_machines):
            t = 0.0
            while True:
                t += rng.exponential(1.0 / rate)
                if t >= span:
                    break
                dur = max(1, int(round(rng.uniform(cfg.repair_min, cfg.repair_max) * mean_p)))
                start = int(round(t))
                breakdowns[k].append((start, dur))
                t = start + dur  # no overlapping breakdowns on the same machine

    return Scenario(
        name=name,
        n_machines=n_machines,
        machines=machines,
        proc=proc,
        actual=actual,
        release=np.asarray(release, dtype=float),
        due=np.asarray(due, dtype=float),
        weight=np.asarray(weight, dtype=float),
        breakdowns=breakdowns,
        n_initial_jobs=n0,
        meta=dict(meta or {}, mean_p=mean_p, horizon=horizon, scenario_cfg=cfg.to_dict()),
    )


def random_scenario(n_jobs, n_machines, cfg: ScenarioConfig, seed: int, name=None) -> Scenario:
    rng = np.random.default_rng(seed)
    machines, proc = taillard_like(n_jobs, n_machines, rng)
    return build_scenario(machines, proc, n_machines, cfg, rng,
                          name=name or f"rand{n_jobs}x{n_machines}_s{seed}", meta={"seed": seed})


def randomized_training_cfg(rng: np.random.Generator) -> ScenarioConfig:
    """Domain randomisation over disruption intensity (the 'self-adaptive' training regime).

    Each training episode draws its own disruption level, so a single policy must cope
    with everything from a static shop to a heavily disrupted one."""
    return ScenarioConfig(
        breakdown_rate=float(rng.choice([0.0, 0.0, 0.5, 1.0, 2.0])),
        proc_noise_cv=float(rng.choice([0.0, 0.1, 0.2, 0.3])),
        n_new_jobs=int(rng.choice([0, 0, 1, 2, 3, 4])),
    )


# --------------------------------------------------------------------------------------
# Benchmark parsing
# --------------------------------------------------------------------------------------
def parse_standard(text: str):
    """Parse the standard JSSP text format: 'n m' then n rows of (machine time) pairs."""
    rows = [ln.split() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    n, m = int(rows[0][0]), int(rows[0][1])
    machines, proc = [], []
    for r in rows[1:1 + n]:
        vals = list(map(int, r))
        machines.append(vals[0::2])
        proc.append(vals[1::2])
    assert len(machines) == n and all(len(x) == m for x in machines), "malformed instance"
    return n, m, machines, proc


def parse_orlib_jobshop1(text: str):
    """Parse OR-Library's jobshop1.txt into {name: (n, m, machines, proc)}."""
    out = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("instance "):
            name = ln.split()[1]
            # skip separator/description lines until the 'n m' line
            j = i + 1
            while j < len(lines):
                parts = lines[j].split()
                if len(parts) == 2 and all(p.isdigit() for p in parts):
                    break
                j += 1
            n, m = map(int, lines[j].split())
            body = "\n".join([f"{n} {m}"] + lines[j + 1:j + 1 + n])
            out[name] = parse_standard(body)
            i = j + 1 + n
        else:
            i += 1
    return out


def load_benchmarks(names=None):
    """Return {name: (n, m, machines, proc, best_known)} from data/benchmarks.json."""
    path = os.path.join(DATA_DIR, "benchmarks.json")
    if not os.path.exists(path):
        raise FileNotFoundError("Benchmarks missing - run: python scripts/prepare_data.py")
    with open(path) as f:
        db = json.load(f)
    out = {}
    for name, d in db.items():
        if names is None or name in names:
            out[name] = (d["n"], d["m"], d["machines"], d["proc"], d.get("best_known"))
    return out


def benchmark_scenario(name, n, m, machines, proc, seed=0, cfg: ScenarioConfig | None = None):
    rng = np.random.default_rng(seed)
    return build_scenario(machines, proc, m, cfg or ScenarioConfig(), rng, name=name,
                          meta={"benchmark": name})
