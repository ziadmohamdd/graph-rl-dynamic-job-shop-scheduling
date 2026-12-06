"""Unit tests: simulator feasibility, reward identity, masking, validator sensitivity."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jssp.env import JobShopSim  # noqa: E402
from jssp.instances import SCENARIOS, random_scenario  # noqa: E402
from jssp.rules import RULES  # noqa: E402
from jssp.validate import validate_schedule  # noqa: E402


@pytest.mark.parametrize("scn", list(SCENARIOS))
@pytest.mark.parametrize("rule", ["FIFO", "MWKR", "CR", "Random"])
def test_feasible_and_reward_identity(scn, rule):
    for seed in range(5):
        sc = random_scenario(8, 6, SCENARIOS[scn], seed)
        sim = JobShopSim(0.1)
        sim.reset(sc)
        total = sim.initial_reward()
        rng = np.random.default_rng(seed)
        while not sim.done:
            r, _ = sim.step(RULES[rule](sim, rng))
            total += r
        ok, errs = validate_schedule(sc, **sim.schedule())
        assert ok, errs[:3]
        m = sim.metrics()
        expected = -(m["makespan"] - sim.lb0) / sim.S - 0.1 * m["twt"] / sim.S
        assert abs(total - expected) < 1e-6  # shaped return == -(C_max - LB0)/S - lam*TWT/S


def test_masked_action_rejected():
    sc = random_scenario(6, 4, SCENARIOS["static"], 1)
    sim = JobShopSim()
    sim.reset(sc)
    bad = [o for o in range(sim.N) if o not in set(sim.candidates())][0]
    with pytest.raises(AssertionError):
        sim.step(bad)


def test_validator_detects_overlap():
    sc = random_scenario(6, 4, SCENARIOS["static"], 2)
    sim = JobShopSim()
    sim.reset(sc)
    while not sim.done:
        sim.step(RULES["SPT"](sim))
    s = sim.schedule()
    s["start"][1] = s["start"][0]  # break precedence of job 0
    ok, _ = validate_schedule(sc, **s)
    assert not ok


def test_observation_shapes():
    sc = random_scenario(10, 5, SCENARIOS["combined"], 3)
    sim = JobShopSim(graph_mode="disjunctive")
    sim.reset(sc)
    o = sim.observe()
    assert o["op_x"].shape[1] == 13 and o["mach_x"].shape == (5, 9)
    assert len(o["cand"]) >= 2 and o["op_x"][o["cand"], 0].all()  # candidates are ready ops
    assert o["prec"].max() < len(o["op_x"]) and o["disj"].shape[0] == 2


def test_breakdown_at_time_zero():
    """Regression test: a breakdown starting at t=0 must block dispatching on that machine."""
    sc = random_scenario(6, 4, SCENARIOS["static"], 5)
    sc.breakdowns[0] = [(0, 30)]
    sim = JobShopSim()
    sim.reset(sc)
    while not sim.done:
        sim.step(RULES["SPT"](sim))
    ok, errs = validate_schedule(sc, **sim.schedule())
    assert ok, errs[:3]
