"""Unit tests for mcrt.generator."""

from __future__ import annotations

import math
import unittest

from mcrt.config import ALLOWED_PERIODS, EPS, GenConfig, ScenarioConfig
from mcrt.generator import (
    compute_hyperperiod,
    derive_rng,
    generate_scenario,
    generate_task_set,
    u_unifast_discard,
)
from mcrt.models import Criticality, ExecutionScenario, SystemMode, Task, TaskSet
from mcrt.validation import validate_task_set


class GeneratorTests(unittest.TestCase):
    def test_derive_rng_is_deterministic_and_key_sensitive(self) -> None:
        r1 = derive_rng(42, "sweep", 0.5, 3)
        r2 = derive_rng(42, "sweep", 0.5, 3)
        r3 = derive_rng(42, "sweep", 0.5, 4)
        s1 = [r1.random() for _ in range(5)]
        s2 = [r2.random() for _ in range(5)]
        s3 = [r3.random() for _ in range(5)]
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)

    def test_u_unifast_discard_bounds_sum_and_errors(self) -> None:
        rng = derive_rng(123, "unifast")
        for target_u in (0.5, 1.5, 2.8, 4.0):
            n = 5
            utils = u_unifast_discard(n, target_u, rng)
            self.assertEqual(len(utils), n)
            self.assertAlmostEqual(sum(utils), target_u, places=9)
            for u in utils:
                self.assertGreater(u, 0.0)
                self.assertLessEqual(u, 1.0 + EPS)

        # Exact boundary target_u == n
        self.assertEqual(u_unifast_discard(3, 3.0, rng), [1.0, 1.0, 1.0])

        with self.assertRaises(ValueError):
            u_unifast_discard(0, 0.5, rng)
        with self.assertRaises(ValueError):
            u_unifast_discard(3, 0.0, rng)
        with self.assertRaises(ValueError):
            u_unifast_discard(2, 2.5, rng)

        # Impossible to satisfy within 1 attempt? Use very tight max_attempts near boundary
        with self.assertRaises(RuntimeError):
            u_unifast_discard(2, 1.999999, derive_rng(1), max_attempts=1)

    def test_compute_hyperperiod(self) -> None:
        tasks = (
            Task("T0", Criticality.LC, 10.0, 10.0, 1.0, 1.0, 1.0),
            Task("T1", Criticality.MC, 15.0, 15.0, 2.0, 3.0, 3.0),
            Task("T2", Criticality.HC, 20.0, 20.0, 2.0, 4.0, 6.0),
        )
        self.assertEqual(compute_hyperperiod(TaskSet(tasks, 2)), 60)

        with self.assertRaises(ValueError):
            compute_hyperperiod(TaskSet((), 1))

        non_int = Task("T0", Criticality.LC, 7.5, 7.5, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            compute_hyperperiod(TaskSet((non_int,), 1))

    def test_generate_task_set_invariants_and_reproducibility(self) -> None:
        cfg = GenConfig(n_tasks=10, target_u_lo=2.4, hcp=0.3, mcp=0.3, num_cores=4)
        ts1 = generate_task_set(cfg, derive_rng(99, "ts"))
        ts2 = generate_task_set(cfg, derive_rng(99, "ts"))
        self.assertEqual(ts1, ts2)
        self.assertEqual(validate_task_set(ts1), [])
        self.assertAlmostEqual(
            sum(t.utilization(SystemMode.LO) for t in ts1.tasks),
            2.4,
            places=9,
        )
        for task in ts1.tasks:
            self.assertIn(int(task.period), ALLOWED_PERIODS)
            self.assertLessEqual(task.c_lo, task.c_mid + EPS)
            self.assertLessEqual(task.c_mid, task.c_hi + EPS)
            self.assertLessEqual(task.c_hi, task.deadline + EPS)

        counts = {c: sum(1 for t in ts1.tasks if t.criticality == c) for c in Criticality}
        self.assertEqual(counts, {Criticality.LC: 4, Criticality.MC: 3, Criticality.HC: 3})
        self.assertEqual(ts1.metadata["horizon"], min(float(ts1.metadata["hyperperiod"]), cfg.h_max))

    def test_generate_task_set_rounding_overshoot_and_random_crit(self) -> None:
        # Banker's rounding gives round(1.5)=2 for both HC and MC -> adjusted to sum to 3
        cfg_edge = GenConfig(n_tasks=3, target_u_lo=1.0, hcp=0.5, mcp=0.5, num_cores=2)
        ts_edge = generate_task_set(cfg_edge, derive_rng(7))
        self.assertEqual(validate_task_set(ts_edge), [])
        self.assertEqual(len(ts_edge.tasks), 3)
        self.assertEqual(sum(1 for t in ts_edge.tasks if t.criticality == Criticality.LC), 0)

        cfg_rand = GenConfig(
            n_tasks=200,
            target_u_lo=2.0,
            hcp=0.25,
            mcp=0.35,
            num_cores=4,
            random_criticality=True,
        )
        ts_rand = generate_task_set(cfg_rand, derive_rng(11))
        self.assertEqual(validate_task_set(ts_rand), [])
        hc_frac = sum(1 for t in ts_rand.tasks if t.criticality == Criticality.HC) / 200
        mc_frac = sum(1 for t in ts_rand.tasks if t.criticality == Criticality.MC) / 200
        self.assertTrue(0.1 < hc_frac < 0.4)
        self.assertTrue(0.2 < mc_frac < 0.5)

    def test_generate_task_set_c_lo_equals_period_boundary(self) -> None:
        for hcp, mcp in ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)):
            cfg = GenConfig(n_tasks=1, target_u_lo=1.0, hcp=hcp, mcp=mcp, num_cores=1)
            ts = generate_task_set(cfg, derive_rng(5, hcp, mcp))
            self.assertEqual(validate_task_set(ts), [])
            t = ts.tasks[0]
            self.assertAlmostEqual(t.c_lo, t.period, places=9)
            self.assertAlmostEqual(t.c_mid, t.c_lo, places=9)
            self.assertAlmostEqual(t.c_hi, t.c_mid, places=9)

    def test_generate_task_set_allows_high_u_hi_sum(self) -> None:
        cfg = GenConfig(
            n_tasks=6,
            target_u_lo=1.9,
            hcp=1.0,
            mcp=0.0,
            num_cores=2,
            mc_scale_range=(1.8, 2.0),
            hi_scale_range=(1.8, 2.0),
        )
        ts = generate_task_set(cfg, derive_rng(2026))
        self.assertEqual(validate_task_set(ts), [])
        u_hi_sum = sum(t.utilization(SystemMode.HI) for t in ts.tasks)
        self.assertGreater(u_hi_sum, ts.num_cores)

    def test_generate_task_set_invalid_config(self) -> None:
        with self.assertRaises(ValueError):
            generate_task_set(GenConfig(4, 1.0, 0.6, 0.5, 2), derive_rng(1))
        with self.assertRaises(ValueError):
            generate_task_set(
                GenConfig(4, 1.0, 0.2, 0.2, 2, mc_scale_range=(0.8, 1.5)),
                derive_rng(1),
            )
        with self.assertRaises(ValueError):
            generate_task_set(
                GenConfig(4, 1.0, 0.2, 0.2, 2, allowed_periods=()),
                derive_rng(1),
            )

    def test_generate_scenario_no_overrun_and_fallback(self) -> None:
        cfg = GenConfig(n_tasks=4, target_u_lo=1.0, hcp=0.25, mcp=0.25, num_cores=2)
        ts = generate_task_set(cfg, derive_rng(3))
        horizon = 100.0
        scen = generate_scenario(ts, horizon, ScenarioConfig(mode="no_overrun"), derive_rng(4))
        for task in ts.tasks:
            expected_count = math.ceil(horizon / task.period)
            for k in range(expected_count):
                self.assertEqual(scen.actual_exec_time(task.task_id, k), task.c_lo)
            # Out-of-map fallback returns c_lo when strict=False
            self.assertEqual(scen.actual_exec_time(task.task_id, expected_count + 5), task.c_lo)

        strict_scen = ExecutionScenario(
            exec_times=scen.exec_times,
            mode="no_overrun",
            default_fallback=scen.default_fallback,
            strict=True,
        )
        with self.assertRaises(KeyError):
            strict_scen.actual_exec_time(ts.tasks[0].task_id, 9999)

    def test_generate_scenario_random_overruns(self) -> None:
        t_lc = Task("L0", Criticality.LC, 10.0, 10.0, 2.0, 2.0, 2.0)
        t_mc = Task("M0", Criticality.MC, 10.0, 10.0, 2.0, 5.0, 5.0)
        t_hc = Task("H0", Criticality.HC, 10.0, 10.0, 2.0, 4.0, 8.0)
        ts = TaskSet((t_lc, t_mc, t_hc), num_cores=2)

        scen_hi = generate_scenario(
            ts,
            50.0,
            ScenarioConfig(mode="random", overrun_prob_mid=0.0, overrun_prob_hi=1.0),
            derive_rng(10),
        )
        for k in range(5):
            lc_t = scen_hi.actual_exec_time("L0", k)
            self.assertGreaterEqual(lc_t, 1.0 - EPS)
            self.assertLessEqual(lc_t, 2.0 + EPS)
            mc_t = scen_hi.actual_exec_time("M0", k)
            self.assertLessEqual(mc_t, 2.0 + EPS)
            hc_t = scen_hi.actual_exec_time("H0", k)
            self.assertGreater(hc_t, 4.0)
            self.assertLessEqual(hc_t, 8.0 + EPS)

        scen_mid = generate_scenario(
            ts,
            50.0,
            ScenarioConfig(mode="random", overrun_prob_mid=1.0, overrun_prob_hi=0.0),
            derive_rng(12),
        )
        for k in range(5):
            mc_t = scen_mid.actual_exec_time("M0", k)
            self.assertGreater(mc_t, 2.0)
            self.assertLessEqual(mc_t, 5.0 + EPS)
            hc_t = scen_mid.actual_exec_time("H0", k)
            self.assertGreater(hc_t, 2.0)
            self.assertLessEqual(hc_t, 4.0 + EPS)

        with self.assertRaises(ValueError):
            generate_scenario(
                ts,
                20.0,
                ScenarioConfig(mode="random", overrun_prob_mid=0.7, overrun_prob_hi=0.5),
                derive_rng(1),
            )

    def test_generate_scenario_controlled_and_fallback(self) -> None:
        t_lc = Task("L0", Criticality.LC, 10.0, 10.0, 2.0, 2.0, 2.0)
        t_mc = Task("M0", Criticality.MC, 10.0, 10.0, 2.0, 5.0, 5.0)
        t_hc = Task("H0", Criticality.HC, 10.0, 10.0, 2.0, 4.0, 8.0)
        ts = TaskSet((t_lc, t_mc, t_hc), num_cores=2)
        horizon = 100.0
        scen = generate_scenario(
            ts,
            horizon,
            ScenarioConfig(
                mode="controlled",
                mc_window_start=0.2,
                mc_window_end=0.5,
                hi_window_start=0.5,
                hi_window_end=0.8,
            ),
            derive_rng(21),
        )
        self.assertTrue(scen.metadata["mc_injected"])
        self.assertTrue(scen.metadata["hi_injected"])
        mc_key = scen.metadata["mc_job"]
        hi_key = scen.metadata["hi_job"]
        self.assertTrue(20.0 <= scen.metadata["mc_release_time"] <= 50.0)
        self.assertTrue(50.0 <= scen.metadata["hi_release_time"] <= 80.0)
        self.assertGreater(scen.actual_exec_time(*mc_key), t_mc.c_lo)
        self.assertLessEqual(scen.actual_exec_time(*mc_key), t_mc.c_mid)
        self.assertGreater(scen.actual_exec_time(*hi_key), t_hc.c_mid)
        self.assertLessEqual(scen.actual_exec_time(*hi_key), t_hc.c_hi)

        # Every non-injected job equals c_lo
        task_map = ts.task_map()
        for key, val in scen.exec_times.items():
            if key not in (mc_key, hi_key):
                self.assertEqual(val, task_map[key[0]].c_lo)

        # Fallback when no eligible MC/HC jobs exist
        lc_only = TaskSet((t_lc,), num_cores=1)
        scen_fb = generate_scenario(
            lc_only, 50.0, ScenarioConfig(mode="controlled"), derive_rng(22)
        )
        self.assertFalse(scen_fb.metadata["mc_injected"])
        self.assertFalse(scen_fb.metadata["hi_injected"])

        with self.assertRaises(ValueError):
            generate_scenario(
                ts,
                50.0,
                ScenarioConfig(mode="controlled", mc_window_start=0.7, mc_window_end=0.3),
                derive_rng(1),
            )


if __name__ == "__main__":
    unittest.main()
