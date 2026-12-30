"""End-to-end integration tests across offline generation and online simulation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mcrt.config import EPS, GenConfig, ScenarioConfig, SimConfig
from mcrt.models import Criticality, ExecutionPolicy, SystemMode
from mcrt.runner import main, run_phase1_demo, run_single
from mcrt.validation import assert_trace_invariants


class TestIntegration(unittest.TestCase):
    def test_random_seeds_satisfy_trace_invariants(self) -> None:
        gen_cfg = GenConfig(
            n_tasks=12,
            target_u_lo=1.4,
            hcp=0.25,
            mcp=0.35,
            num_cores=4,
            h_max=500.0,
        )
        sc_cfg = ScenarioConfig(mode="random", overrun_prob_mid=0.1, overrun_prob_hi=0.1)
        sim_cfg = SimConfig(policy=ExecutionPolicy.DROP, h_max=500.0)

        feasible_seen = 0
        for seed in range(15):
            res = run_single(gen_cfg, sc_cfg, sim_cfg, seed=seed, validate=True)
            if res.trace is not None and res.metrics is not None:
                feasible_seen += 1
                assert_trace_invariants(
                    res.taskset,
                    res.trace,
                    policy=sim_cfg.policy,
                    recovery=sim_cfg.recovery_policy,
                    eps=sim_cfg.eps,
                )
                self.assertAlmostEqual(
                    sum(res.metrics.time_in_mode.values()),
                    res.trace.horizon,
                    delta=EPS,
                )
        self.assertGreater(feasible_seen, 0)

    def test_golden_seed_2026_deterministic(self) -> None:
        gen_cfg = GenConfig(
            n_tasks=16,
            target_u_lo=1.6,
            hcp=0.25,
            mcp=0.35,
            num_cores=4,
            h_max=600.0,
        )
        sc_cfg = ScenarioConfig(
            mode="controlled",
            mc_window_start=0.2,
            mc_window_end=0.5,
            hi_window_start=0.5,
            hi_window_end=0.8,
        )
        sim_cfg = SimConfig(h_max=600.0)

        run1 = run_single(gen_cfg, sc_cfg, sim_cfg, seed=2026, validate=True)
        run2 = run_single(gen_cfg, sc_cfg, sim_cfg, seed=2026, validate=True)

        self.assertEqual(run1.plan.partition.feasible, run2.plan.partition.feasible)
        self.assertEqual(run1.taskset.tasks, run2.taskset.tasks)
        self.assertEqual(
            run1.plan.partition.task_to_core(),
            run2.plan.partition.task_to_core(),
        )
        if run1.metrics is not None and run2.metrics is not None:
            self.assertEqual(run1.metrics, run2.metrics)
            self.assertEqual(run1.trace.events, run2.trace.events)
            self.assertEqual(run1.trace.mode_timeline, run2.trace.mode_timeline)

    def test_phase1_demo_smoke_in_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            summary = run_phase1_demo(out_dir=tmp_path)
            for name in (
                "gantt_single_core.png",
                "core_utilization_4core.png",
                "baseline_sweep_4core.png",
                "phase1_summary.json",
            ):
                p = tmp_path / name
                self.assertTrue(p.exists(), f"missing {name}")
                self.assertGreater(p.stat().st_size, 500)

            parsed = json.loads((tmp_path / "phase1_summary.json").read_text(encoding="utf-8"))
            timeline_modes = [entry["mode"] for entry in parsed["single_core_demo"]["mode_timeline"]]
            self.assertEqual(timeline_modes, [SystemMode.LO.name, SystemMode.MID.name, SystemMode.HI.name])
            self.assertEqual(
                summary["single_core_demo"]["metrics"]["per_criticality"][Criticality.HC.name]["missed"],
                0,
            )

    def test_cli_single_run_smoke(self) -> None:
        rc = main(
            [
                "--seed",
                "2026",
                "--cores",
                "4",
                "--n-tasks",
                "12",
                "--u-lo",
                "1.2",
                "--h-max",
                "200",
                "--scenario",
                "controlled",
            ]
        )
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
