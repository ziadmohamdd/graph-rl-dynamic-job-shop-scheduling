"""Classical priority dispatching rules (Panwalkar & Iskander 1977; Haupt 1989).

Each rule maps the current simulator state to one of the candidate operations of the
focus machine.  Rules see exactly the same information as the learned policies
(nominal processing times, not the realised ones).
"""
import numpy as np


def _cand_info(sim):
    c = sim.candidates()
    j = sim.op_job[c]
    return c, j


def fifo(sim, rng=None):
    """First In First Out: job that has waited longest in the queue (ties: lower id)."""
    c, j = _cand_info(sim)
    return c[np.lexsort((j, sim.job_ready_time[j]))[0]]


def spt(sim, rng=None):
    """Shortest Processing Time of the operation."""
    c, j = _cand_info(sim)
    return c[np.lexsort((j, sim.op_p[c]))[0]]


def lpt(sim, rng=None):
    c, j = _cand_info(sim)
    return c[np.lexsort((j, -sim.op_p[c]))[0]]


def mwkr(sim, rng=None):
    """Most Work Remaining (job's remaining nominal work incl. this op)."""
    c, j = _cand_info(sim)
    rem = sim.job_rem[j]
    return c[np.lexsort((j, -rem))[0]]


def mor(sim, rng=None):
    """Most Operations Remaining."""
    c, j = _cand_info(sim)
    rem = sim.job_nops[j] - sim.op_idx[c]
    return c[np.lexsort((j, -rem))[0]]


def edd(sim, rng=None):
    """Earliest Due Date."""
    c, j = _cand_info(sim)
    return c[np.lexsort((j, sim.due[j]))[0]]


def critical_ratio(sim, rng=None):
    """Critical Ratio = (due - now) / remaining work; smallest ratio first.

    Weighted jobs (urgent) have their ratio divided by their weight."""
    c, j = _cand_info(sim)
    rem = np.maximum(sim.job_rem[j], 1e-6)
    cr = (sim.due[j] - sim.t) / rem
    cr = np.where(cr >= 0, cr / sim.w[j], cr * sim.w[j])
    return c[np.lexsort((j, cr))[0]]


def random_rule(sim, rng=None):
    c, _ = _cand_info(sim)
    rng = rng or np.random.default_rng()
    return c[rng.integers(len(c))]


RULES = {
    "FIFO": fifo,
    "SPT": spt,
    "LPT": lpt,
    "MWKR": mwkr,
    "MOR": mor,
    "EDD": edd,
    "CR": critical_ratio,
    "Random": random_rule,
}
