"""Unit and scenario tests for the event-driven simulator."""

from __future__ import annotations

import unittest

from mcrt.config import EPS, SimConfig
from mcrt.generator import compute_hyperperiod
from mcrt.models import (
    CoreAssignment,
    Criticality,
    EventType,
    ExecutionPolicy,
    ExecutionScenario,
    JobStatus,
    ModeScope,
    PartitionResult,
    RecoveryPolicy,
    SchedulePlan,
    SystemMode,
    Task,
    TaskSet,
)
from mcrt.partitioner import partition_worst_fit
from mcrt.planner import build_schedule_plan
from mcrt.simulator import default_policy_factory, simulate
from mcrt.validation import assert_trace_invariants


def _plan_for(taskset: TaskSet, policy: ExecutionPolicy = ExecutionPolicy.DROP) -> SchedulePlan:
    partition = partition_worst_fit(taskset, policy=policy)
    return build_schedule_plan(taskset, partition, policy=policy)


def _manual_plan(taskset: TaskSet, groups: dict[int, tuple[Task, ...]]) -> SchedulePlan:
    assignments = tuple(
        CoreAssignment(
            core_id=cid,
            tasks=groups[cid],
            u_lo=sum(t.effective_utilization(SystemMode.LO) for t in groups[cid]),
            u_mid=sum(t.effective_utilization(SystemMode.MID) for t in groups[cid]),
            u_hi=sum(t.effective_utilization(SystemMode.HI) for t in groups[cid]),
        )
        for cid in range(taskset.num_cores)
    )
    partition = PartitionResult(
        feasible=True,
        assignments=assignments,
        unassigned=(),
        policy=ExecutionPolicy.DROP,
        metric="manual",
    )
    return build_schedule_plan(taskset, partition, policy=ExecutionPolicy.DROP)


class TestSimulator(unittest.TestCase):
    def test_preemptive_lo_edf(self) -> None:
        t_a = Task("A", Criticality.LC, 30.0, 30.0, 10.0, 10.0, 10.0)
        t_c = Task("C", Criticality.LC, 10.0, 10.0, 4.0, 4.0, 4.0)
        ts = TaskSet((t_a, t_c), num_cores=1)
        plan = _plan_for(ts)
        scenario = ExecutionScenario(
            exec_times={},
            default_fallback={"A": 10.0, "C": 4.0},
        )
        cfg = SimConfig(h_max=30.0)
        trace = simulate(ts, plan, scenario, default_policy_factory(cfg), cfg)
        assert_trace_invariants(ts, trace, cfg.policy, cfg.recovery_policy, cfg.eps)

        preempts = [e for e in trace.events if e.event_type == EventType.PREEMPT]
        self.assertTrue(any(e.job_id == "A#0" and abs(e.time - 10.0) <= EPS for e in preempts))
        self.assertTrue(all(not j.deadline_missed for j in trace.jobs))
        self.assertTrue(all(j.status == JobStatus.COMPLETED for j in trace.jobs))
        self.assertEqual(trace.mode_timeline, [(0.0, SystemMode.LO)])

    def test_lo_to_mid_mc_overrun_drops_lc(self) -> None:
        lc = Task("L1", Criticality.LC, 10.0, 10.0, 2.0, 2.0, 2.0)
        mc = Task("M1", Criticality.MC, 20.0, 20.0, 3.0, 7.0, 7.0)
        hc = Task("H1", Criticality.HC, 40.0, 40.0, 2.0, 4.0, 8.0)
        ts = TaskSet((lc, mc, hc), num_cores=1)
        plan = _plan_for(ts)
        scenario = ExecutionScenario(
            exec_times={("M1", 0): 6.0},
            default_fallback={"L1": 2.0, "M1": 3.0, "H1": 2.0},
        )
        cfg = SimConfig(h_max=40.0)
        trace = simulate(ts, plan, scenario, default_policy_factory(cfg), cfg)
        assert_trace_invariants(ts, trace, cfg.policy, cfg.recovery_policy, cfg.eps)

        # At t=0: L1#0 [0,2] completes, M1#0 [2,5] overruns LO->MID at t=5.0
        self.assertEqual(trace.mode_timeline, [(0.0, SystemMode.LO), (5.0, SystemMode.MID)])
        by_id = {j.job_id: j for j in trace.jobs}
        self.assertEqual(by_id["L1#0"].status, JobStatus.COMPLETED)
        self.assertEqual(by_id["L1#1"].status, JobStatus.DROPPED)
        self.assertEqual(by_id["L1#1"].mode_at_release, SystemMode.MID)
        self.assertEqual(by_id["M1#0"].status, JobStatus.COMPLETED)
        self.assertAlmostEqual(by_id["M1#0"].executed_time, 6.0)
        self.assertEqual(by_id["M1#0"].overrun_to, SystemMode.MID)
        self.assertEqual(by_id["H1#0"].status, JobStatus.COMPLETED)

    def test_direct_lo_to_hi_skip(self) -> None:
        lc = Task("L1", Criticality.LC, 20.0, 20.0, 2.0, 2.0, 2.0)
        mc = Task("M1", Criticality.MC, 20.0, 20.0, 2.0, 4.0, 4.0)
        hc = Task("H1", Criticality.HC, 10.0, 10.0, 2.0, 4.0, 7.0)
        ts = TaskSet((lc, mc, hc), num_cores=1)
        plan = _plan_for(ts)
        scenario = ExecutionScenario(
            exec_times={("H1", 0): 6.5},
            default_fallback={"L1": 2.0, "M1": 2.0, "H1": 2.0},
        )
        cfg = SimConfig(h_max=20.0)
        trace = simulate(ts, plan, scenario, default_policy_factory(cfg), cfg)
        assert_trace_invariants(ts, trace, cfg.policy, cfg.recovery_policy, cfg.eps)

        self.assertEqual(trace.mode_timeline, [(0.0, SystemMode.LO), (2.0, SystemMode.HI)])
        by_id = {j.job_id: j for j in trace.jobs}
        self.assertEqual(by_id["L1#0"].status, JobStatus.DROPPED)
        self.assertEqual(by_id["L1#0"].dropped_at, 2.0)
        self.assertEqual(by_id["M1#0"].status, JobStatus.DROPPED)
        self.assertEqual(by_id["M1#0"].dropped_at, 2.0)
        self.assertEqual(by_id["H1#0"].status, JobStatus.COMPLETED)
        self.assertAlmostEqual(by_id["H1#0"].executed_time, 6.5)

    def test_staged_lo_to_mid_to_hi(self) -> None:
        lc = Task("L1", Criticality.LC, 20.0, 20.0, 2.0, 2.0, 2.0)
        mc = Task("M1", Criticality.MC, 10.0, 10.0, 2.0, 4.0, 4.0)
        hc = Task("H1", Criticality.HC, 20.0, 20.0, 2.0, 4.0, 8.0)
        ts = TaskSet((lc, mc, hc), num_cores=1)
        plan = _plan_for(ts)
        # t=0: M1#0 (dl 10) runs [0,2], overruns LO->MID -> drops L1#0, M1#0 finishes at 3.5.
        # t=3.5: H1#0 (dl 20) runs [3.5, 7.5] (active_budget=c_mid=4.0), overruns MID->HI at t=7.5!
        # Drops M1#0? No, M1#0 already completed at 3.5. M1#1 arrives at 10 in HI -> dropped.
        # Also have M2 arriving at 5 to verify in-flight MC drop on MID->HI!
        mc2 = Task("M2", Criticality.MC, 20.0, 20.0, 1.0, 2.0, 2.0)
        ts = TaskSet((lc, mc, mc2, hc), num_cores=1)
        plan = _plan_for(ts)
        scenario = ExecutionScenario(
            exec_times={("M1", 0): 3.5, ("H1", 0): 7.0},
            default_fallback={"L1": 2.0, "M1": 2.0, "M2": 1.0, "H1": 2.0},
        )
        cfg = SimConfig(h_max=20.0)
        trace = simulate(ts, plan, scenario, default_policy_factory(cfg), cfg)
        assert_trace_invariants(ts, trace, cfg.policy, cfg.recovery_policy, cfg.eps)

        self.assertEqual(
            trace.mode_timeline,
            [(0.0, SystemMode.LO), (2.0, SystemMode.MID), (7.5, SystemMode.HI)],
        )
        by_id = {j.job_id: j for j in trace.jobs}
        self.assertEqual(by_id["L1#0"].status, JobStatus.DROPPED)
        self.assertEqual(by_id["L1#0"].dropped_at, 2.0)
        self.assertEqual(by_id["M2#0"].status, JobStatus.DROPPED)
        self.assertEqual(by_id["M2#0"].dropped_at, 7.5)
        self.assertEqual(by_id["H1#0"].status, JobStatus.COMPLETED)
        self.assertAlmostEqual(by_id["H1#0"].executed_time, 7.0)

    def test_carryover_hc_deadline_miss_under_naive_drop(self) -> None:
        # Both U_lo <= 1 and U_hi_eff <= 1, yet naive DROP without virtual deadlines
        # lets LC consume early slack so an HC job misses its deadline after overrun.
        # U_lo = 3/6 + 1/12 = 7/12 <= 1.0; U_hi_eff = 11/12 <= 1.0
        lc = Task("L1", Criticality.LC, 6.0, 6.0, 3.0, 3.0, 3.0)
        hc = Task("H1", Criticality.HC, 12.0, 12.0, 1.0, 1.0, 11.0)
        ts = TaskSet((lc, hc), num_cores=1)
        plan = _plan_for(ts)
        self.assertTrue(plan.partition.feasible)
        # At t=0: L1#0 (dl 6) runs [0,3] and finishes!
        # At t=3: H1#0 (dl 12) starts, needs 10.5 (>1.0 -> overrun at t=4 to HI), finishes at 13.5 > 12 -> MISS!
        scenario = ExecutionScenario(
            exec_times={("H1", 0): 10.5},
            default_fallback={"L1": 3.0, "H1": 1.0},
        )
        cfg = SimConfig(h_max=12.0, abort_on_miss=True)
        trace = simulate(ts, plan, scenario, default_policy_factory(cfg), cfg)
        assert_trace_invariants(ts, trace, cfg.policy, cfg.recovery_policy, cfg.eps)

        by_id = {j.job_id: j for j in trace.jobs}
        self.assertEqual(by_id["H1#0"].status, JobStatus.MISSED)
        self.assertTrue(by_id["H1#0"].deadline_missed)
        self.assertEqual(by_id["H1#0"].mode_at_deadline, SystemMode.HI)
        self.assertAlmostEqual(by_id["H1#0"].executed_time, 9.0)

    def test_complete_at_exact_deadline_is_not_miss(self) -> None:
        t1 = Task("T1", Criticality.LC, 10.0, 10.0, 10.0, 10.0, 10.0)
        ts = TaskSet((t1,), num_cores=1)
        plan = _plan_for(ts)
        scenario = ExecutionScenario(exec_times={("T1", 0): 10.0})
        cfg = SimConfig(h_max=10.0)
        trace = simulate(ts, plan, scenario, default_policy_factory(cfg), cfg)
        assert_trace_invariants(ts, trace, cfg.policy, cfg.recovery_policy, cfg.eps)

        self.assertEqual(len(trace.jobs), 1)
        self.assertEqual(trace.jobs[0].status, JobStatus.COMPLETED)
        self.assertFalse(trace.jobs[0].deadline_missed)
        self.assertEqual(trace.jobs[0].completed_at, 10.0)

    def test_overrun_simultaneous_with_release_drops_new_arrival(self) -> None:
        # t=0: L1#0 [0,1], M1#0 [1,5] -> overrun at t=5.0, simultaneously L1#1 releases at t=5.0.
        mc = Task("M1", Criticality.MC, 10.0, 10.0, 4.0, 8.0, 8.0)
        lc = Task("L1", Criticality.LC, 5.0, 5.0, 1.0, 1.0, 1.0)
        ts = TaskSet((mc, lc), num_cores=1)
        plan = _plan_for(ts)
        scenario = ExecutionScenario(
            exec_times={("M1", 0): 7.0},
            default_fallback={"M1": 4.0, "L1": 1.0},
        )
        cfg = SimConfig(h_max=10.0)
        trace = simulate(ts, plan, scenario, default_policy_factory(cfg), cfg)
        assert_trace_invariants(ts, trace, cfg.policy, cfg.recovery_policy, cfg.eps)

        by_id = {j.job_id: j for j in trace.jobs}
        self.assertEqual(by_id["L1#0"].status, JobStatus.COMPLETED)
        self.assertEqual(by_id["L1#1"].status, JobStatus.DROPPED)
        self.assertEqual(by_id["L1#1"].dropped_at, 5.0)
        self.assertEqual(by_id["L1#1"].mode_at_release, SystemMode.MID)
        self.assertEqual(by_id["L1#1"].executed_time, 0.0)

    def test_simultaneous_lc_complete_and_hc_overrun_global(self) -> None:
        lc = Task("L1", Criticality.LC, 10.0, 10.0, 4.0, 4.0, 4.0)
        hc = Task("H1", Criticality.HC, 10.0, 10.0, 4.0, 6.0, 9.0)
        ts = TaskSet((lc, hc), num_cores=2)
        plan = _manual_plan(ts, {0: (lc,), 1: (hc,)})
        scenario = ExecutionScenario(
            exec_times={("L1", 0): 4.0, ("H1", 0): 7.0},
        )
        cfg = SimConfig(mode_scope=ModeScope.GLOBAL, h_max=10.0)
        trace = simulate(ts, plan, scenario, default_policy_factory(cfg), cfg)
        assert_trace_invariants(ts, trace, cfg.policy, cfg.recovery_policy, cfg.eps)

        by_id = {j.job_id: j for j in trace.jobs}
        self.assertEqual(by_id["L1#0"].status, JobStatus.COMPLETED)
        self.assertEqual(by_id["L1#0"].completed_at, 4.0)
        self.assertEqual(by_id["H1#0"].status, JobStatus.COMPLETED)
        self.assertEqual(trace.mode_timeline, [(0.0, SystemMode.LO), (4.0, SystemMode.HI)])

    def test_global_vs_per_core_mode_scope(self) -> None:
        lc = Task("L1", Criticality.LC, 10.0, 10.0, 3.0, 3.0, 3.0)
        hc = Task("H1", Criticality.HC, 20.0, 20.0, 2.0, 4.0, 8.0)
        ts = TaskSet((lc, hc), num_cores=2)
        plan = _manual_plan(ts, {0: (lc,), 1: (hc,)})
        scenario = ExecutionScenario(
            exec_times={("L1", 0): 3.0, ("L1", 1): 3.0, ("H1", 0): 6.0},
        )

        # GLOBAL: core 1 overrun at t=2 drops core 0's L1#0 mid-execution and L1#1 at release
        cfg_g = SimConfig(mode_scope=ModeScope.GLOBAL, h_max=20.0)
        trace_g = simulate(ts, plan, scenario, default_policy_factory(cfg_g), cfg_g)
        assert_trace_invariants(ts, trace_g, cfg_g.policy, cfg_g.recovery_policy, cfg_g.eps)
        g_jobs = {j.job_id: j for j in trace_g.jobs}
        self.assertEqual(g_jobs["L1#0"].status, JobStatus.DROPPED)
        self.assertAlmostEqual(g_jobs["L1#0"].executed_time, 2.0)
        self.assertEqual(g_jobs["L1#1"].status, JobStatus.DROPPED)

        # PER_CORE: core 0 stays in LO and finishes both L1#0 and L1#1
        cfg_p = SimConfig(mode_scope=ModeScope.PER_CORE, h_max=20.0)
        trace_p = simulate(ts, plan, scenario, default_policy_factory(cfg_p), cfg_p)
        p_jobs = {j.job_id: j for j in trace_p.jobs}
        self.assertEqual(p_jobs["L1#0"].status, JobStatus.COMPLETED)
        self.assertEqual(p_jobs["L1#1"].status, JobStatus.COMPLETED)
        self.assertEqual(p_jobs["H1#0"].status, JobStatus.COMPLETED)
        mode_changes = [e for e in trace_p.events if e.event_type == EventType.MODE_CHANGE]
        self.assertEqual(len(mode_changes), 1)
        self.assertEqual(mode_changes[0].core_id, 1)
        self.assertEqual(mode_changes[0].mode, SystemMode.HI)

    def test_anomaly_guard_logs_once_and_does_not_escalate(self) -> None:
        lc = Task("L1", Criticality.LC, 10.0, 10.0, 2.0, 2.0, 2.0)
        ts = TaskSet((lc,), num_cores=1)
        plan = _plan_for(ts)
        scenario = ExecutionScenario(exec_times={("L1", 0): 4.5})
        cfg = SimConfig(h_max=10.0)
        trace = simulate(ts, plan, scenario, default_policy_factory(cfg), cfg)
        assert_trace_invariants(ts, trace, cfg.policy, cfg.recovery_policy, cfg.eps)

        self.assertEqual(trace.mode_timeline, [(0.0, SystemMode.LO)])
        overruns = [e for e in trace.events if e.event_type == EventType.OVERRUN]
        self.assertEqual(len(overruns), 1)
        self.assertTrue(overruns[0].details.get("anomaly"))
        self.assertAlmostEqual(overruns[0].time, 2.0)
        self.assertEqual(trace.jobs[0].status, JobStatus.COMPLETED)
        self.assertAlmostEqual(trace.jobs[0].executed_time, 4.5)

    def test_abort_on_miss_false_allows_late_completion(self) -> None:
        lc = Task("L1", Criticality.LC, 6.0, 6.0, 3.0, 3.0, 3.0)
        hc = Task("H1", Criticality.HC, 12.0, 12.0, 1.0, 1.0, 11.0)
        hc2 = Task("H2", Criticality.HC, 24.0, 24.0, 0.5, 0.5, 0.5)
        ts = TaskSet((lc, hc, hc2), num_cores=1)
        plan = _plan_for(ts)
        # H1#0 starts at 3, needs 10.5 -> finishes at 13.5 > deadline 12.0
        scenario = ExecutionScenario(
            exec_times={("H1", 0): 10.5},
            default_fallback={"L1": 3.0, "H1": 1.0, "H2": 0.5},
        )
        cfg = SimConfig(h_max=24.0, abort_on_miss=False)
        trace = simulate(ts, plan, scenario, default_policy_factory(cfg), cfg)
        assert_trace_invariants(ts, trace, cfg.policy, cfg.recovery_policy, cfg.eps)

        by_id = {j.job_id: j for j in trace.jobs}
        h0 = by_id["H1#0"]
        self.assertTrue(h0.deadline_missed)
        self.assertEqual(h0.mode_at_deadline, SystemMode.HI)
        self.assertEqual(h0.status, JobStatus.COMPLETED)
        self.assertAlmostEqual(h0.completed_at, 13.5)
        miss_events = [e for e in trace.events if e.event_type == EventType.DEADLINE_MISS]
        self.assertEqual(len(miss_events), 1)
        self.assertFalse(miss_events[0].details["aborted"])

    def test_float_precision_cases(self) -> None:
        # 0.1 + 0.2 == 0.30000000000000004 and 1/3 * 3 across hyperperiod 3.0
        t1 = Task("A", Criticality.LC, 1.0, 1.0, 0.1, 0.1, 0.1)
        t2 = Task("B", Criticality.LC, 1.0, 1.0, 0.2, 0.2, 0.2)
        t3 = Task("C", Criticality.HC, 3.0, 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        ts = TaskSet((t1, t2, t3), num_cores=1)
        plan = _plan_for(ts)
        scenario = ExecutionScenario(
            exec_times={("A", 0): 0.1, ("B", 0): 0.2, ("C", 0): 1.0 / 3.0},
            default_fallback={"A": 0.1, "B": 0.2, "C": 1.0 / 3.0},
        )
        cfg = SimConfig(h_max=3.0)
        trace = simulate(ts, plan, scenario, default_policy_factory(cfg), cfg)
        assert_trace_invariants(ts, trace, cfg.policy, cfg.recovery_policy, cfg.eps)
        self.assertTrue(all(j.status == JobStatus.COMPLETED for j in trace.jobs))
        self.assertEqual(len(trace.jobs), 7)

    def test_liu_and_layland_edf_optimality_full_hyperperiod(self) -> None:
        # Periods {10, 20, 40, 50, 100} -> exact LCM = 200, total U_lo = 1.0
        tasks = (
            Task("T1", Criticality.LC, 10.0, 10.0, 2.0, 2.0, 2.0),   # 0.20
            Task("T2", Criticality.LC, 20.0, 20.0, 4.0, 4.0, 4.0),   # 0.20
            Task("T3", Criticality.LC, 40.0, 40.0, 6.0, 6.0, 6.0),   # 0.15
            Task("T4", Criticality.LC, 50.0, 50.0, 10.0, 10.0, 10.0), # 0.20
            Task("T5", Criticality.LC, 100.0, 100.0, 25.0, 25.0, 25.0), # 0.25
        )
        ts = TaskSet(tasks, num_cores=1)
        hp = compute_hyperperiod(ts)
        self.assertEqual(hp, 200)
        plan = _plan_for(ts)
        self.assertTrue(plan.partition.feasible)
        scenario = ExecutionScenario(
            exec_times={},
            default_fallback={t.task_id: t.c_lo for t in tasks},
        )
        cfg = SimConfig(h_max=200.0)
        trace = simulate(ts, plan, scenario, default_policy_factory(cfg), cfg)
        assert_trace_invariants(ts, trace, cfg.policy, cfg.recovery_policy, cfg.eps)

        self.assertFalse(trace.horizon_truncated)
        self.assertTrue(all(not j.deadline_missed for j in trace.jobs))
        self.assertTrue(all(j.status == JobStatus.COMPLETED for j in trace.jobs))
        self.assertAlmostEqual(trace.core_busy_time[0], 200.0, delta=EPS)
        self.assertAlmostEqual(trace.core_idle_time[0], 0.0, delta=EPS)

    def test_infeasible_plan_and_unsupported_configs_raise(self) -> None:
        t1 = Task("T1", Criticality.HC, 10.0, 10.0, 6.0, 6.0, 6.0)
        t2 = Task("T2", Criticality.HC, 10.0, 10.0, 6.0, 6.0, 6.0)
        ts = TaskSet((t1, t2), num_cores=1)
        bad_plan = _plan_for(ts)
        self.assertFalse(bad_plan.partition.feasible)
        scenario = ExecutionScenario(exec_times={}, default_fallback={"T1": 6.0, "T2": 6.0})
        cfg = SimConfig()
        with self.assertRaises(ValueError):
            simulate(ts, bad_plan, scenario, default_policy_factory(cfg), cfg)

        with self.assertRaises(NotImplementedError):
            default_policy_factory(SimConfig(policy=ExecutionPolicy.DEGRADE))
        with self.assertRaises(NotImplementedError):
            default_policy_factory(SimConfig(recovery_policy=RecoveryPolicy.ON_IDLE))


if __name__ == "__main__":
    unittest.main()
