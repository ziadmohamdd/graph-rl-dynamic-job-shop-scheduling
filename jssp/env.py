"""Event-driven dynamic job-shop simulator and its Gymnasium wrapper.

Decision process (non-delay dispatching)
---------------------------------------
Time advances from event to event (operation completion, breakdown start, repair end,
job arrival).  Whenever a machine is idle, not broken, and has jobs waiting in its
queue, a dispatching decision is required:

* queue of length 1 -> the operation is started automatically (forced move);
* queue of length >= 2 -> the agent chooses which waiting operation starts *now*.

The agent's action is therefore an operation id; every operation that is not in the
queue of the *focus machine* is masked out, so infeasible actions (precedence or
machine-capacity violations, starting on a broken machine) can never be taken.

Reward (potential-based shaping, Ng et al. 1999)
-----------------------------------------------
Base reward  -dt  (sum = -makespan) shaped with potential  Phi = -(LB - t)  gives
    r_t = -(LB_{t+1} - LB_t) / S  -  lambda * sum_j w_j T_j / S
where LB is an estimated makespan lower bound (max of job- and machine-based bounds
using nominal durations) and T_j is the tardiness of jobs completing in this step.
Because the machine idle time equals m*C_max - sum(p) - downtime, penalising makespan
also penalises idle time exactly.  The tardiness term is added when a job completes.
"""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover - the simulator itself does not need gymnasium
    gym = None

from .instances import Scenario

# op status codes
NOT_ARRIVED, WAITING, READY, RUNNING, DONE = 0, 1, 2, 3, 4

OP_FEATS = 13
MACH_FEATS = 9
GLOBAL_FEATS = 6


class JobShopSim:
    """Discrete-event simulator. Pure numpy/python, no learning code."""

    def __init__(self, tardiness_weight: float = 0.1, graph_mode: str = "hetero"):
        self.lam = tardiness_weight
        self.graph_mode = graph_mode  # 'hetero' (op+machine nodes) or 'disjunctive'

    # ------------------------------------------------------------------ setup
    def reset(self, sc: Scenario):
        self.sc = sc
        m = self.m = sc.n_machines
        nj = self.nj = sc.n_jobs
        self.job_nops = np.array([len(r) for r in sc.machines])
        self.job_off = np.concatenate([[0], np.cumsum(self.job_nops)[:-1]]).astype(int)
        N = self.N = int(self.job_nops.sum())
        self.op_job = np.repeat(np.arange(nj), self.job_nops)
        self.op_idx = np.concatenate([np.arange(k) for k in self.job_nops])
        self.op_mach = np.array([x for r in sc.machines for x in r], dtype=int)
        self.op_p = np.array([x for r in sc.proc for x in r], dtype=float)
        self.op_act = np.array([x for r in sc.actual for x in r], dtype=float)
        self.mean_p = float(self.op_p.mean())
        self.S = 2.0 * self.mean_p  # reward / feature time scale

        self.release = sc.release.astype(float)
        self.due = sc.due.astype(float)
        self.w = sc.weight.astype(float)

        self.t = 0.0
        self.op_status = np.full(N, NOT_ARRIVED, dtype=np.int8)
        self.op_start = np.full(N, -1.0)
        self.op_end = np.full(N, -1.0)  # actual end (known to simulator only)
        self.op_down = np.zeros(N)  # downtime suffered while running
        self.job_next = np.zeros(nj, dtype=int)  # index of next unstarted op
        self.job_arrived = np.zeros(nj, dtype=bool)
        self.job_running = np.full(nj, -1, dtype=int)
        self.job_ready_time = self.release.copy()
        self.job_done_time = np.full(nj, -1.0)
        self.job_rem = np.array([sum(r) for r in sc.proc], dtype=float)  # unstarted nominal work
        self.mach_rem = np.zeros(m)  # unstarted nominal work of arrived jobs
        self.mach_running = np.full(m, -1, dtype=int)
        self.mach_broken_until = np.zeros(m)
        self.mach_bd_ptr = np.zeros(m, dtype=int)
        self.mach_busy = np.zeros(m)  # accumulated processing time
        self.mach_down = np.zeros(m)  # accumulated downtime
        self.mach_nbd = np.zeros(m)
        self.down_intervals = [[] for _ in range(m)]
        self.pending_recovery = [[] for _ in range(m)]  # (repair_end, q0)
        self.recoveries = []
        self.n_done_jobs = 0
        self.tard_acc = 0.0
        self.decisions = 0
        self.forced = 0
        self.focus = -1
        self.queues = [[] for _ in range(m)]  # job ids waiting per machine

        for j in range(nj):
            if self.release[j] <= 0:
                self._arrive(j)
        # events scheduled at t = 0 (e.g. a breakdown) must be processed before the first dispatch
        self._process_events()
        self.lb0 = self._lb()
        self._lb_cache = self.lb0
        self._advance()
        self._lb_cache = self._lb()
        return self.done

    # ------------------------------------------------------------------ helpers
    def _arrive(self, j):
        self.job_arrived[j] = True
        o = self.job_off[j]
        self.op_status[o: o + self.job_nops[j]] = WAITING
        self.op_status[o] = READY
        self.job_ready_time[j] = self.t
        for k in range(self.job_nops[j]):
            self.mach_rem[self.op_mach[o + k]] += self.op_p[o + k]
        self.queues[self.op_mach[o]].append(j)

    def _est_end(self, o):
        return max(self.t, self.op_start[o] + self.op_p[o] + self.op_down[o])

    def _lb(self):
        t = self.t
        best = 0.0
        for j in range(self.nj):
            if not self.job_arrived[j]:
                continue
            if self.job_done_time[j] >= 0:
                best = max(best, self.job_done_time[j])
                continue
            r = self.job_running[j]
            avail = self._est_end(r) if r >= 0 else max(t, self.release[j])
            best = max(best, avail + self.job_rem[j])
        for k in range(self.m):
            r = self.mach_running[k]
            if r < 0 and self.mach_rem[k] <= 0:
                continue  # an idle machine with no work left cannot delay completion
            avail = max(t, self.mach_broken_until[k])
            if r >= 0:
                avail = max(avail, self._est_end(r))
            best = max(best, avail + self.mach_rem[k])
        return best

    def _machine_free(self, k):
        return self.mach_running[k] < 0 and self.mach_broken_until[k] <= self.t

    def _start(self, o):
        j, k = self.op_job[o], self.op_mach[o]
        assert self.op_status[o] == READY and self._machine_free(k)
        self.queues[k].remove(j)
        self.op_status[o] = RUNNING
        self.op_start[o] = self.t
        self.op_end[o] = self.t + self.op_act[o]
        self.mach_running[k] = o
        self.job_running[j] = o
        self.job_rem[j] -= self.op_p[o]
        self.mach_rem[k] -= self.op_p[o]
        self._check_recovery(k)

    def _complete(self, o):
        j, k = self.op_job[o], self.op_mach[o]
        self.op_status[o] = DONE
        self.mach_running[k] = -1
        self.job_running[j] = -1
        self.mach_busy[k] += self.op_act[o]
        self.job_next[j] += 1
        tard = 0.0
        if self.job_next[j] >= self.job_nops[j]:
            self.job_done_time[j] = self.t
            self.n_done_jobs += 1
            tard = self.w[j] * max(0.0, self.t - self.due[j])
        else:
            o2 = o + 1
            self.op_status[o2] = READY
            self.job_ready_time[j] = self.t
            k2 = self.op_mach[o2]
            self.queues[k2].append(j)
        return tard

    def _check_recovery(self, k):
        if not self.pending_recovery[k]:
            return
        keep = []
        q = len(self.queues[k])
        for (rend, q0) in self.pending_recovery[k]:
            if self.t >= rend and q <= q0:
                self.recoveries.append(self.t - rend)
            else:
                keep.append((rend, q0))
        self.pending_recovery[k] = keep

    def _next_event_time(self):
        tn = np.inf
        for k in range(self.m):
            r = self.mach_running[k]
            if r >= 0:
                tn = min(tn, self.op_end[r])
            if self.mach_broken_until[k] > self.t:
                tn = min(tn, self.mach_broken_until[k])
            bds = self.sc.breakdowns[k]
            p = self.mach_bd_ptr[k]
            if p < len(bds):
                tn = min(tn, max(bds[p][0], self.t))
        for j in range(self.nj):
            if not self.job_arrived[j]:
                tn = min(tn, self.release[j])
        return tn

    def _process_events(self):
        """Process every event occurring at the current time self.t."""
        tard = 0.0
        t = self.t
        for k in range(self.m):
            r = self.mach_running[k]
            if r >= 0 and self.op_end[r] <= t + 1e-9:
                tard += self._complete(r)
        for k in range(self.m):
            bds = self.sc.breakdowns[k]
            p = self.mach_bd_ptr[k]
            # breakdowns that would start while the machine is already down are postponed
            while p < len(bds) and bds[p][0] <= t + 1e-9 and self.mach_broken_until[k] <= t + 1e-9:
                dur = float(bds[p][1])
                self.mach_broken_until[k] = t + dur
                self.down_intervals[k].append((t, t + dur))
                self.mach_down[k] += dur
                self.mach_nbd[k] += 1
                r = self.mach_running[k]
                if r >= 0:  # preempt-resume: running op is delayed by the repair time
                    self.op_end[r] += dur
                    self.op_down[r] += dur
                self.pending_recovery[k].append((t + dur, len(self.queues[k])))
                p += 1
            self.mach_bd_ptr[k] = p
        for j in range(self.nj):
            if not self.job_arrived[j] and self.release[j] <= t + 1e-9:
                self._arrive(j)
        for k in range(self.m):
            self._check_recovery(k)
        return tard

    def _advance(self):
        """Run forced moves / advance time until the agent must decide or all is done."""
        while True:
            if self.n_done_jobs == self.nj:
                self.focus = -1
                return
            focus = -1
            for k in range(self.m):
                if self._machine_free(k) and self.queues[k]:
                    if len(self.queues[k]) == 1:
                        j = self.queues[k][0]
                        self._start(self.job_off[j] + self.job_next[j])
                        self.forced += 1
                    elif focus < 0:
                        focus = k
            if focus >= 0:
                self.focus = focus
                return
            tn = self._next_event_time()
            if not np.isfinite(tn):
                raise RuntimeError("deadlock: no events but jobs unfinished")
            self.t = max(self.t, tn)
            self.tard_acc += self._process_events()

    # ------------------------------------------------------------------ public API
    @property
    def done(self):
        return self.n_done_jobs == self.nj

    def candidates(self):
        """Operation ids the agent may start now (queue of the focus machine)."""
        if self.focus < 0:
            return np.zeros(0, dtype=int)
        return np.array([self.job_off[j] + self.job_next[j] for j in self.queues[self.focus]], dtype=int)

    def step(self, op: int):
        assert self.focus >= 0, "episode finished"
        assert self.op_mach[op] == self.focus and self.op_job[op] in self.queues[self.focus], "masked action"
        lb_before = self._lb_cache
        self.tard_acc = 0.0
        self.decisions += 1
        self._start(op)
        self._advance()
        lb_after = self._lb()
        self._lb_cache = lb_after
        reward = -(lb_after - lb_before) / self.S - self.lam * self.tard_acc / self.S
        return reward, self.done

    def initial_reward(self):
        """Reward accrued by forced moves before the first decision (policy-independent)."""
        return -(self._lb_cache - self.lb0) / self.S

    # ------------------------------------------------------------------ observation
    def observe(self):
        """Graph observation of the current state as numpy arrays (see README)."""
        t, S, m = self.t, self.S, self.m
        u = self.mean_p
        active = np.where((self.op_status != NOT_ARRIVED) & (self.op_status != DONE))[0]
        n_act = len(active)
        pos = np.full(self.N, -1, dtype=int)
        pos[active] = np.arange(n_act)
        st = self.op_status[active]
        j = self.op_job[active]
        k = self.op_mach[active]
        horizon = max(self.lb0, 1.0)

        # remaining work of the job from this op (inclusive) and estimated start time
        x = np.zeros((n_act, OP_FEATS), dtype=np.float32)
        x[:, 0] = st == READY
        x[:, 1] = st == RUNNING
        x[:, 2] = st == WAITING
        x[:, 3] = self.op_p[active] / u
        run_rem = np.zeros(n_act)
        est_start = np.zeros(n_act)
        job_rem_incl = np.zeros(n_act)
        # per job pass (ops of a job are contiguous in 'active')
        cur_job, acc_rem, clock = -1, 0.0, 0.0
        for i in range(n_act - 1, -1, -1):  # backwards for remaining work
            jj = j[i]
            if jj != cur_job:
                cur_job, acc_rem = jj, 0.0
            acc_rem += self.op_p[active[i]]
            job_rem_incl[i] = acc_rem
        cur_job = -1
        for i in range(n_act):  # forwards for earliest start estimate (ignores machines)
            o = active[i]
            jj = j[i]
            if jj != cur_job:
                cur_job = jj
                if st[i] == RUNNING:
                    clock = self.op_start[o]
                else:
                    clock = max(t, self.release[jj])
            if st[i] == RUNNING:
                e = self._est_end(o)
                run_rem[i] = e - t
                est_start[i] = self.op_start[o]
                clock = e
            else:
                k_avail = max(t, self.mach_broken_until[k[i]])
                r = self.mach_running[k[i]]
                if r >= 0:
                    k_avail = max(k_avail, self._est_end(r))
                est_start[i] = max(clock, k_avail) if st[i] == READY else clock
                clock = est_start[i] + self.op_p[o]
        x[:, 4] = run_rem / u
        x[:, 5] = job_rem_incl / (u * m)
        x[:, 6] = (self.job_nops[j] - self.op_idx[active]) / m
        x[:, 7] = self.op_idx[active] / m
        x[:, 8] = self.w[j] > 1
        slack = (self.due[j] - t - job_rem_incl) / (u * m)
        x[:, 9] = np.clip(slack, -3, 3)
        wait = np.where(st == READY, t - self.job_ready_time[j], 0.0)
        x[:, 10] = np.clip(wait / (10 * u), 0, 5)
        x[:, 11] = np.array([self._machine_free(kk) for kk in k], dtype=np.float32) if n_act else 0
        x[:, 12] = np.clip((est_start - t) / (u * m), 0, 10)

        # machine features
        mx = np.zeros((m, MACH_FEATS), dtype=np.float32)
        for kk in range(m):
            broken = self.mach_broken_until[kk] > t
            busy = self.mach_running[kk] >= 0
            mx[kk, 0] = (not broken) and (not busy)
            mx[kk, 1] = busy
            mx[kk, 2] = broken
            avail = max(t, self.mach_broken_until[kk])
            if busy:
                avail = max(avail, self._est_end(self.mach_running[kk]))
            mx[kk, 3] = (avail - t) / u
            mx[kk, 4] = self.mach_rem[kk] / (u * max(self.nj, 1))
            mx[kk, 5] = len(self.queues[kk]) / max(self.nj, 1)
            mx[kk, 6] = max(0.0, self.mach_broken_until[kk] - t) / u
            mx[kk, 7] = self.mach_down[kk] / max(t, u)
            mx[kk, 8] = self.mach_busy[kk] / max(t, u)
        mx[:, 7] = np.clip(mx[:, 7], 0, 1)
        mx[:, 8] = np.clip(mx[:, 8], 0, 1)

        g = np.array([
            1.0 - n_act / max(self.N, 1),
            len(self.queues[self.focus]) / max(self.nj, 1) if self.focus >= 0 else 0.0,
            float(np.mean(self.mach_broken_until > t)),
            float(np.sum(self.job_arrived & (self.w > 1) & (self.job_done_time < 0))) / max(self.nj, 1),
            t / horizon,
            float(np.sum(self.job_arrived)) / max(self.nj, 1),
        ], dtype=np.float32)

        # edges --------------------------------------------------------------------
        same_job = j[1:] == j[:-1] if n_act > 1 else np.zeros(0, dtype=bool)
        src = np.where(same_job)[0]
        prec = np.stack([src, src + 1]) if len(src) else np.zeros((2, 0), dtype=int)
        op_mach = np.stack([np.arange(n_act), k]) if n_act else np.zeros((2, 0), dtype=int)

        cands = self.candidates()
        obs = dict(op_x=x, mach_x=mx, g=g, prec=prec.astype(np.int64), op_mach=op_mach.astype(np.int64),
                   cand=pos[cands].astype(np.int64), cand_ops=cands.astype(np.int64),
                   focus=np.int64(self.focus))
        if self.graph_mode == "disjunctive":
            obs["disj"] = self._disjunctive_edges(active, st, k)
        return obs

    def _disjunctive_edges(self, active, st, k):
        """Edges between unfinished ops that compete for the same machine (L2D-style)."""
        srcs, dsts = [], []
        for kk in range(self.m):
            idx = np.where(k == kk)[0]
            if len(idx) < 2:
                continue
            a, b = np.meshgrid(idx, idx)
            msk = a != b
            srcs.append(a[msk])
            dsts.append(b[msk])
        if not srcs:
            return np.zeros((2, 0), dtype=np.int64)
        return np.stack([np.concatenate(srcs), np.concatenate(dsts)]).astype(np.int64)

    # ------------------------------------------------------------------ results
    def metrics(self):
        assert self.done
        cmax = float(self.job_done_time.max())
        total_p = float(self.op_act.sum())
        twt = float(np.sum(self.w * np.maximum(0.0, self.job_done_time - self.due)))
        tard_jobs = float(np.mean(self.job_done_time > self.due))
        # censor unfinished recoveries at the end of the episode
        rec = list(self.recoveries)
        for k in range(self.m):
            for (rend, _) in self.pending_recovery[k]:
                rec.append(max(0.0, cmax - rend))
        return dict(
            makespan=cmax,
            twt=twt,
            tardy_frac=tard_jobs,
            utilization=total_p / (self.m * cmax),
            idle_time=self.m * cmax - total_p - float(self.mach_down.sum()),
            mean_flow=float(np.mean(self.job_done_time - self.release)),
            recovery_time=float(np.mean(rec)) if rec else np.nan,
            n_breakdowns=int(self.mach_nbd.sum()),
            decisions=self.decisions,
            forced=self.forced,
        )

    def schedule(self):
        return dict(start=self.op_start.copy(), end=self.op_end.copy(), down=[list(d) for d in self.down_intervals])


# ======================================================================================
# Gymnasium wrapper
# ======================================================================================
if gym is not None:

    class DynamicJobShopEnv(gym.Env):
        """Gymnasium interface around :class:`JobShopSim`.

        * ``reset(seed, options={'scenario': Scenario})`` - or pass a ``scenario_fn(rng)``
          to the constructor to sample a fresh scenario every episode.
        * observation: dict with heterogeneous-graph arrays (op_x, mach_x, g, prec,
          op_mach, cand, ...). Graph size changes during an episode, so the space is
          declared as a :class:`gymnasium.spaces.Graph` over operation nodes.
        * action: global operation id; ``info['action_mask']`` marks the valid ones.
        """

        metadata = {"render_modes": []}

        def __init__(self, scenario_fn=None, tardiness_weight=0.1, graph_mode="hetero", max_ops=4096):
            super().__init__()
            self.sim = JobShopSim(tardiness_weight, graph_mode)
            self.scenario_fn = scenario_fn
            self.action_space = spaces.Discrete(max_ops)
            self.observation_space = spaces.Graph(
                node_space=spaces.Box(-np.inf, np.inf, (OP_FEATS,), np.float32), edge_space=None)

        def _info(self):
            mask = np.zeros(self.sim.N, dtype=bool)
            mask[self.sim.candidates()] = True
            return {"action_mask": mask}

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            sc = (options or {}).get("scenario")
            if sc is None:
                sc = self.scenario_fn(self.np_random)
            self.sim.reset(sc)
            self._pre_reward = self.sim.initial_reward()
            obs = self.sim.observe() if not self.sim.done else None
            return obs, self._info()

        def step(self, action):
            r, done = self.sim.step(int(action))
            r += self._pre_reward
            self._pre_reward = 0.0
            obs = None if done else self.sim.observe()
            info = self._info()
            if done:
                info["metrics"] = self.sim.metrics()
            return obs, r, done, False, info
