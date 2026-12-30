"""Smoke tests for matplotlib plotting helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mcrt.config import SimConfig
from mcrt.models import (
    Criticality,
    ExecutionPolicy,
    ExecutionScenario,
    Task,
    TaskSet,
)
from mcrt.partitioner import partition_worst_fit
from mcrt.planner import build_schedule_plan
from mcrt.plotting import (
    plot_baseline_sweep,
    plot_core_utilization,
    plot_gantt,
)
from mcrt.simulator import default_policy_factory, simulate


class TestPlotting(unittest.TestCase):
    def test_smoke_plots_create_non_empty_pngs(self) -> None:
        tasks = (
            Task("H1", Criticality.HC, 20.0, 20.0, 3.0, 5.0, 8.0),
            Task("M1", Criticality.MC, 20.0, 20.0, 3.0, 5.0, 5.0),
            Task("L1", Criticality.LC, 10.0, 10.0, 2.0, 2.0, 2.0),
        )
        ts = TaskSet(tasks, num_cores=2)
        part = partition_worst_fit(ts, policy=ExecutionPolicy.DROP)
        plan = build_schedule_plan(ts, part, policy=ExecutionPolicy.DROP)
        scen = ExecutionScenario(
            exec_times={("M1", 0): 4.5, ("H1", 0): 6.5},
            default_fallback={"H1": 3.0, "M1": 3.0, "L1": 2.0},
        )
        cfg = SimConfig(h_max=20.0)
        trace = simulate(ts, plan, scen, default_policy_factory(cfg), cfg)

        sweep_rows = [
            {
                "target_u_lo": 0.4,
                "feasibility_rate": 1.0,
                "hc_missed_by_mode": {"LO": 0.0, "MID": 0.0, "HI": 0.0},
                "mc_missed_by_mode": {"LO": 0.0, "MID": 0.0, "HI": 0.0},
                "mc_completion_ratio": 0.8,
                "mc_work_ratio": 0.82,
                "lc_completion_ratio": 0.5,
                "lc_work_ratio": 0.55,
            },
            {
                "target_u_lo": 1.2,
                "feasibility_rate": 0.5,
                "hc_missed_by_mode": {"LO": 0.0, "MID": 0.0, "HI": 0.2},
                "mc_missed_by_mode": {"LO": 0.0, "MID": 0.1, "HI": 0.0},
                "mc_completion_ratio": 0.6,
                "mc_work_ratio": 0.62,
                "lc_completion_ratio": 0.3,
                "lc_work_ratio": 0.35,
            },
            {
                "target_u_lo": 2.0,
                "feasibility_rate": 0.0,
                "hc_missed_by_mode": {"LO": None, "MID": None, "HI": None},
                "mc_missed_by_mode": {"LO": None, "MID": None, "HI": None},
                "mc_completion_ratio": None,
                "mc_work_ratio": None,
                "lc_completion_ratio": None,
                "lc_work_ratio": None,
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            gantt_path = plot_gantt(trace, core_id=0, out_path=tmp_path / "gantt.png")
            util_path = plot_core_utilization(plan, out_path=tmp_path / "util.png")
            sweep_path = plot_baseline_sweep(sweep_rows, out_path=tmp_path / "sweep.png")

            for p in (gantt_path, util_path, sweep_path):
                self.assertTrue(p.exists())
                self.assertGreater(p.stat().st_size, 1000)

    def test_empty_sweep_and_unknown_core_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                plot_baseline_sweep([], Path(tmp) / "empty.png")

            ts = TaskSet((Task("T1", Criticality.LC, 10.0, 10.0, 1.0, 1.0, 1.0),), num_cores=1)
            part = partition_worst_fit(ts)
            plan = build_schedule_plan(ts, part)
            trace = simulate(
                ts,
                plan,
                ExecutionScenario({}, default_fallback={"T1": 1.0}),
                default_policy_factory(SimConfig(h_max=10.0)),
                SimConfig(h_max=10.0),
            )
            with self.assertRaises(ValueError):
                plot_gantt(trace, core_id=3, out_path=Path(tmp) / "bad.png")


if __name__ == "__main__":
    unittest.main()
