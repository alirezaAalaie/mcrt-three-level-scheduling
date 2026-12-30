"""Unit tests for mcrt.partitioner."""

from __future__ import annotations

import unittest

from mcrt.config import GenConfig, WorstFitMetric
from mcrt.generator import derive_rng, generate_task_set
from mcrt.models import Criticality, ExecutionPolicy, Task, TaskSet
from mcrt.partitioner import partition_worst_fit
from mcrt.validation import assert_partition_invariants


class PartitionerTests(unittest.TestCase):
    def test_hand_solved_metrics_differ(self) -> None:
        # Step 1 (HC): H0 (u_lo=0.2, u_mid=0.4, u_hi=0.8) -> core 0 (tie-break)
        # Step 2 (HC): H1 (u_lo=0.5, u_mid=0.5, u_hi=0.5) -> core 1 (all metrics lower on core 1? Wait:
        #   Core 0: (0.2, 0.4, 0.8), Core 1: (0.0, 0.0, 0.0) -> H1 always goes to core 1.
        # Step 3 (LC): L0 (u_lo=0.1, u_mid=0.0, u_hi=0.0)
        #   Core 0: (0.2, 0.4, 0.8)  [bottleneck=0.8, lo=0.2]
        #   Core 1: (0.5, 0.5, 0.5)  [bottleneck=0.5, lo=0.5]
        # Under BOTTLENECK: core 1 (0.5 < 0.8)
        # Under LO_ONLY: core 0 (0.2 < 0.5)
        # Under CRITICALITY_MATCH (LC checks LO): core 0 (0.2 < 0.5)
        h0 = Task("H0", Criticality.HC, 10.0, 10.0, 2.0, 4.0, 8.0)
        h1 = Task("H1", Criticality.HC, 10.0, 10.0, 5.0, 5.0, 5.0)
        l0 = Task("L0", Criticality.LC, 10.0, 10.0, 1.0, 1.0, 1.0)
        ts = TaskSet((l0, h1, h0), num_cores=2)

        p_bn = partition_worst_fit(ts, ExecutionPolicy.DROP, WorstFitMetric.BOTTLENECK)
        assert_partition_invariants(ts, p_bn)
        self.assertEqual(p_bn.task_to_core(), {"H0": 0, "H1": 1, "L0": 1})

        p_lo = partition_worst_fit(ts, ExecutionPolicy.DROP, WorstFitMetric.LO_ONLY)
        assert_partition_invariants(ts, p_lo)
        self.assertEqual(p_lo.task_to_core(), {"H0": 0, "H1": 1, "L0": 0})

        p_cm = partition_worst_fit(ts, ExecutionPolicy.DROP, WorstFitMetric.CRITICALITY_MATCH)
        assert_partition_invariants(ts, p_cm)
        self.assertEqual(p_cm.task_to_core(), {"H0": 0, "H1": 1, "L0": 0})

        # Now distinguish CRITICALITY_MATCH from LO_ONLY using an MC task:
        # Core 0: H0 (0.2, 0.7, 0.7), Core 1: H1 (0.4, 0.4, 0.4)
        # Next task M0 (0.1, 0.2, 0.0):
        #   LO_ONLY picks core 0 (0.2 < 0.4)
        #   CRITICALITY_MATCH (MC checks MID) picks core 1 (0.4 < 0.7)
        h0b = Task("H0", Criticality.HC, 10.0, 10.0, 2.0, 7.0, 7.0)
        h1b = Task("H1", Criticality.HC, 10.0, 10.0, 4.0, 4.0, 4.0)
        m0 = Task("M0", Criticality.MC, 10.0, 10.0, 1.0, 2.0, 2.0)
        ts2 = TaskSet((m0, h1b, h0b), num_cores=2)

        p2_lo = partition_worst_fit(ts2, ExecutionPolicy.DROP, WorstFitMetric.LO_ONLY)
        p2_cm = partition_worst_fit(ts2, ExecutionPolicy.DROP, WorstFitMetric.CRITICALITY_MATCH)
        assert_partition_invariants(ts2, p2_lo)
        assert_partition_invariants(ts2, p2_cm)
        self.assertEqual(p2_lo.task_to_core()["M0"], 0)
        self.assertEqual(p2_cm.task_to_core()["M0"], 1)

    def test_hc_mc_lc_order_wfd_and_tie_breaks(self) -> None:
        # Even though LC has larger u_lo, HC is placed first onto core 0,
        # MC second onto core 1, LC third onto the core with smaller bottleneck.
        hc = Task("H0", Criticality.HC, 20.0, 20.0, 2.0, 2.0, 2.0)
        mc = Task("M0", Criticality.MC, 20.0, 20.0, 4.0, 4.0, 4.0)
        lc = Task("L0", Criticality.LC, 20.0, 20.0, 8.0, 8.0, 8.0)
        ts = TaskSet((lc, mc, hc), num_cores=2)

        part = partition_worst_fit(ts)
        assert_partition_invariants(ts, part)
        # HC -> core 0 (0.1), MC -> core 1 (0.2), LC -> core 0 (0.1 < 0.2)
        self.assertEqual(part.task_to_core(), {"H0": 0, "M0": 1, "L0": 0})
        self.assertEqual([t.task_id for t in part.assignments[0].tasks], ["H0", "L0"])

        # Deadline tie-break when criticality and bottleneck match: shorter deadline first
        h_long = Task("H_a", Criticality.HC, 20.0, 20.0, 4.0, 4.0, 10.0)
        h_short = Task("H_b", Criticality.HC, 10.0, 10.0, 2.0, 2.0, 5.0)
        ts_tie = TaskSet((h_long, h_short), num_cores=2)
        part_tie = partition_worst_fit(ts_tie)
        assert_partition_invariants(ts_tie, part_tie)
        self.assertEqual(part_tie.task_to_core(), {"H_b": 0, "H_a": 1})

        # Task ID tie-break when criticality, bottleneck, and deadline all match
        h_z = Task("Z", Criticality.HC, 10.0, 10.0, 2.0, 2.0, 5.0)
        h_a = Task("A", Criticality.HC, 10.0, 10.0, 2.0, 2.0, 5.0)
        part_id = partition_worst_fit(TaskSet((h_z, h_a), num_cores=2))
        self.assertEqual(part_id.task_to_core(), {"A": 0, "Z": 1})

    def test_drop_effective_utilization_allows_sharing(self) -> None:
        # HC uses 1.0 in HI; LC uses 0.4 in LO and 0.0 in MID/HI; MC uses 0.3 in MID and 0.0 in HI
        hc = Task("H0", Criticality.HC, 10.0, 10.0, 3.0, 5.0, 10.0)
        mc = Task("M0", Criticality.MC, 10.0, 10.0, 2.0, 3.0, 3.0)
        lc = Task("L0", Criticality.LC, 10.0, 10.0, 4.0, 4.0, 4.0)
        ts = TaskSet((hc, mc, lc), num_cores=1)

        part = partition_worst_fit(ts, ExecutionPolicy.DROP)
        self.assertTrue(part.feasible)
        assert_partition_invariants(ts, part)
        self.assertAlmostEqual(part.assignments[0].u_lo, 0.9)
        self.assertAlmostEqual(part.assignments[0].u_mid, 0.8)
        self.assertAlmostEqual(part.assignments[0].u_hi, 1.0)

    def test_mid_mode_overflow_rejected_even_when_lo_and_hi_fit(self) -> None:
        hc = Task("H0", Criticality.HC, 10.0, 10.0, 3.0, 6.0, 6.0)
        mc = Task("M0", Criticality.MC, 10.0, 10.0, 3.0, 6.0, 6.0)
        ts = TaskSet((hc, mc), num_cores=1)
        part = partition_worst_fit(ts, ExecutionPolicy.DROP)
        self.assertFalse(part.feasible)
        self.assertEqual(part.unassigned, (mc,))
        self.assertIsNotNone(part.reason)
        assert_partition_invariants(ts, part)

    def test_single_task_u_hi_gt_1_rejected(self) -> None:
        hc = Task("H_bad", Criticality.HC, 10.0, 10.0, 4.0, 8.0, 12.0)
        ts = TaskSet((hc,), num_cores=2)
        part = partition_worst_fit(ts, ExecutionPolicy.DROP)
        self.assertFalse(part.feasible)
        self.assertEqual(part.unassigned, (hc,))
        assert_partition_invariants(ts, part)

    def test_trivial_m_ge_n_bound_is_feasible(self) -> None:
        cfg = GenConfig(n_tasks=5, target_u_lo=1.5, hcp=0.4, mcp=0.4, num_cores=5)
        ts = generate_task_set(cfg, derive_rng(77))
        part = partition_worst_fit(ts, ExecutionPolicy.DROP)
        self.assertTrue(part.feasible)
        self.assertEqual(part.unassigned, ())
        assert_partition_invariants(ts, part)

    def test_invalid_num_cores_raises(self) -> None:
        ts = TaskSet((), num_cores=0)
        with self.assertRaises(ValueError):
            partition_worst_fit(ts)


if __name__ == "__main__":
    unittest.main()
