"""OR-Tools CP-SAT model for the (clairvoyant) job-shop problem.

Used for (i) a strong offline reference on static instances and (ii) expert labels for
the behaviour-cloning (GNN, non-RL) baseline.  The model knows all job release times
and uses *nominal* processing times; it ignores breakdowns and noise because it is an
offline plan (it is a reference/expert, not an online policy).
"""
import numpy as np
from ortools.sat.python import cp_model


def solve_cpsat(sc, time_limit=2.0, workers=4, tardiness_weight=0.0, seed=0):
    """Minimise C_max + tardiness_weight * sum(w_j T_j). Returns dict or None."""
    model = cp_model.CpModel()
    horizon = int(sum(sum(p) for p in sc.proc) + max(sc.release) + 1)
    starts, ends, intervals = [], [], [[] for _ in range(sc.n_machines)]
    job_end = []
    for j, (mrow, prow) in enumerate(zip(sc.machines, sc.proc)):
        prev = None
        for k, (mm, p) in enumerate(zip(mrow, prow)):
            s = model.NewIntVar(int(sc.release[j]), horizon, f"s{j}_{k}")
            e = model.NewIntVar(0, horizon, f"e{j}_{k}")
            iv = model.NewIntervalVar(s, int(p), e, f"i{j}_{k}")
            intervals[mm].append(iv)
            if prev is not None:
                model.Add(s >= prev)
            prev = e
            starts.append(s)
            ends.append(e)
        job_end.append(prev)
    for ivs in intervals:
        model.AddNoOverlap(ivs)
    cmax = model.NewIntVar(0, horizon, "cmax")
    model.AddMaxEquality(cmax, job_end)
    obj = cmax * 100
    if tardiness_weight > 0:
        tard = []
        for j, e in enumerate(job_end):
            tj = model.NewIntVar(0, horizon, f"t{j}")
            model.Add(tj >= e - int(sc.due[j]))
            tard.append(int(round(sc.weight[j] * tardiness_weight * 100)) * tj)
        obj = obj + sum(tard)
    model.Minimize(obj)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    solver.parameters.random_seed = seed
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    st = np.array([solver.Value(s) for s in starts], dtype=float)
    return dict(start=st, makespan=float(solver.Value(cmax)), optimal=status == cp_model.OPTIMAL,
                wall=solver.WallTime())


def expert_action(sim, plan_start):
    """Expert label: the candidate op with the earliest start time in the CP-SAT plan."""
    c = sim.candidates()
    return c[np.lexsort((c, plan_start[c]))[0]]
