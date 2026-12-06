"""Independent feasibility checker for schedules produced by the simulator.

It does not reuse simulator logic: it only looks at the scenario data and at the
final start/end times, and checks every hard constraint of the dynamic JSSP.
"""
import numpy as np


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def validate_schedule(sc, start, end, down, tol=1e-6):
    """Return (is_feasible, list_of_violation_strings)."""
    errs = []
    off = 0
    by_machine = [[] for _ in range(sc.n_machines)]
    for j, (mrow, arow) in enumerate(zip(sc.machines, sc.actual)):
        prev_end = sc.release[j]
        for k, (mm, a) in enumerate(zip(mrow, arow)):
            o = off + k
            s, e = start[o], end[o]
            if s < 0 or e < 0:
                errs.append(f"op {j}.{k} not scheduled")
                continue
            if s + tol < prev_end:
                errs.append(f"precedence/release violated at op {j}.{k}: start {s} < {prev_end}")
            # processing must equal actual time + downtime overlapping the run
            dt = sum(overlap(s, e, d0, d1) for d0, d1 in down[mm])
            if abs((e - s) - (a + dt)) > 1e-4:
                errs.append(f"duration mismatch op {j}.{k}: {e - s} vs {a}+{dt}")
            for d0, d1 in down[mm]:
                if d0 - tol <= s < d1 - tol:
                    errs.append(f"op {j}.{k} starts on broken machine {mm} at {s}")
            by_machine[mm].append((s, e, f"{j}.{k}"))
            prev_end = e
        off += len(mrow)
    for mm, ivs in enumerate(by_machine):
        ivs.sort()
        for (s1, e1, n1), (s2, e2, n2) in zip(ivs, ivs[1:]):
            if s2 + tol < e1:
                errs.append(f"machine {mm} overlap {n1} [{s1},{e1}) and {n2} [{s2},{e2})")
    return len(errs) == 0, errs
