"""Unit tests for metrics computation."""

from __future__ import annotations

import unittest

from mcrt.config import EPS, SimConfig
from mcrt.metrics import compute_metrics
from mcrt.models import (
    Criticality,
    ExecutionPolicy,
    ExecutionScenario,
    SystemMode,
    Task,
    TaskSet,
)
from mcrt.partitioner import partition_worst_fit
from mcrt.planner import build_schedule_plan
from mcrt.simulator import default_policy_factory, simulate
from mcrt.validation import assert_trace_invariants


def _sim(taskset: TaskSet, scenario: ExecutionScenario, cfg: SimConfig):
    part = partition_worst_fit(taskset, policy=ExecutionPolicy.DROP)
    plan = build_schedule_plan(taskset, part, policy=ExecutionPolicy.DROP)
    trace = simulate(taskset, plan, scenario, default_policy_factory(cfg), cfg)
    assert_trace_invariants(taskset, trace, cfg.policy, cfg.recovery_policy, cfg.eps)
    return trace


class TestMetrics(unittest.TestCase):
    def test_exact_qos_one_with_no_overrun(self) -> None:
        tasks = (
            Task("L1", Criticality.LC, 10.0, 10.0, 2.0, 2.0, 2.0),
            Task("M1", Criticality.MC, 20.0, 20.0, 4.0, 6.0, 6.0),
            Task("H1", Criticality.HC, 20.0, 20.0, 4.0, 6.0, 8.0),
        )
        ts = TaskSet(tasks, num_cores=1)
        scen = ExecutionScenario({}, default_fallback={"L1": 2.0, "M1": 4.0, "H1": 4.0})
        cfg = SimConfig(h_max=20.0)
        trace = _sim(ts, scen, cfg)
        report = compute_metrics(ts, trace, feasible=True)

        self.assertTrue(report.feasible)
        self.assertEqual(report.mode_transitions, 0)
        self.assertAlmostEqual(report.time_in_mode[SystemMode.LO], 20.0, delta=EPS)
        self.assertAlmostEqual(report.time_in_mode[SystemMode.MID], 0.0, delta=EPS)
        self.assertAlmostEqual(report.time_in_mode[SystemMode.HI], 0.0, delta=EPS)
        self.assertAlmostEqual(report.overall_completion_ratio, 1.0)
        self.assertAlmostEqual(report.overall_work_ratio, 1.0)
        for crit in Criticality:
            cm = report.per_criticality[crit]
            self.assertAlmostEqual(cm.completion_ratio, 1.0)
            self.assertAlmostEqual(cm.work_ratio, 1.0)
            self.assertEqual(cm.completed + cm.dropped + cm.missed + cm.active_at_horizon, cm.spawned)
        self.assertAlmostEqual(report.core_utilization[0], 12.0 / 20.0, delta=EPS)

    def test_exact_qos_zero_when_hi_overrun_at_t0(self) -> None:
        # HC has c_lo=0.5 so overrun happens near t=0 (before LC or MC get any slice)
        # Note: tie-break at deadline=20 puts HC ahead of MC and LC.
        hc = Task("H1", Criticality.HC, 20.0, 20.0, 0.5, 2.0, 5.0)
        mc = Task("M1", Criticality.MC, 20.0, 20.0, 2.0, 3.0, 3.0)
        lc = Task("L1", Criticality.LC, 20.0, 20.0, 2.0, 2.0, 2.0)
        ts = TaskSet((hc, mc, lc), num_cores=1)
        scen = ExecutionScenario(
            exec_times={("H1", 0): 4.0},
            default_fallback={"H1": 0.5, "M1": 2.0, "L1": 2.0},
        )
        cfg = SimConfig(h_max=20.0)
        trace = _sim(ts, scen, cfg)
        report = compute_metrics(ts, trace)

        self.assertEqual(report.mode_transitions, 1)
        self.assertAlmostEqual(report.time_in_mode[SystemMode.LO], 0.5, delta=EPS)
        self.assertAlmostEqual(report.time_in_mode[SystemMode.HI], 19.5, delta=EPS)
        self.assertAlmostEqual(report.per_criticality[Criticality.LC].completion_ratio, 0.0)
        self.assertAlmostEqual(report.per_criticality[Criticality.LC].work_ratio, 0.0)
        self.assertAlmostEqual(report.per_criticality[Criticality.MC].completion_ratio, 0.0)
        self.assertAlmostEqual(report.per_criticality[Criticality.MC].work_ratio, 0.0)
        self.assertAlmostEqual(report.per_criticality[Criticality.HC].completion_ratio, 1.0)
        self.assertAlmostEqual(report.per_criticality[Criticality.HC].work_ratio, 1.0)

    def test_miss_attribution_deadline_vs_release(self) -> None:
        lc = Task("L1", Criticality.LC, 6.0, 6.0, 3.0, 3.0, 3.0)
        hc = Task("H1", Criticality.HC, 12.0, 12.0, 1.0, 1.0, 11.0)
        hc2 = Task("H2", Criticality.HC, 24.0, 24.0, 0.5, 0.5, 0.5)
        ts = TaskSet((lc, hc, hc2), num_cores=1)
        scen = ExecutionScenario(
            exec_times={("H1", 0): 10.5},
            default_fallback={"L1": 3.0, "H1": 1.0, "H2": 0.5},
        )
        cfg = SimConfig(h_max=24.0, abort_on_miss=False)
        trace = _sim(ts, scen, cfg)

        by_dl = compute_metrics(ts, trace, miss_attribution="deadline")
        self.assertEqual(by_dl.missed_by_mode[SystemMode.HI], 1)
        self.assertEqual(by_dl.missed_by_mode[SystemMode.LO], 0)
        self.assertEqual(by_dl.missed_by_release_mode[SystemMode.LO], 1)

        by_rel = compute_metrics(ts, trace, miss_attribution="release")
        self.assertEqual(by_rel.missed_by_mode[SystemMode.LO], 1)
        self.assertEqual(by_rel.missed_by_mode[SystemMode.HI], 0)

        # Late completion counts as completed in status accounting and missed in missed_by_mode
        hc_m = by_dl.per_criticality[Criticality.HC]
        self.assertEqual(hc_m.completed, 3)
        self.assertEqual(hc_m.missed, 0)
        self.assertEqual(hc_m.completed + hc_m.dropped + hc_m.missed + hc_m.active_at_horizon, hc_m.spawned)

    def test_invalid_miss_attribution_raises(self) -> None:
        lc = Task("L1", Criticality.LC, 10.0, 10.0, 1.0, 1.0, 1.0)
        ts = TaskSet((lc,), num_cores=1)
        scen = ExecutionScenario({}, default_fallback={"L1": 1.0})
        trace = _sim(ts, scen, SimConfig(h_max=10.0))
        with self.assertRaises(ValueError):
            compute_metrics(ts, trace, miss_attribution="invalid")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
