"""Unit tests for mcrt.planner."""

from __future__ import annotations

import unittest

from mcrt.models import Criticality, ExecutionPolicy, SystemMode, Task, TaskSet
from mcrt.partitioner import partition_worst_fit
from mcrt.planner import build_schedule_plan


class PlannerTests(unittest.TestCase):
    def test_drop_passthrough_plan(self) -> None:
        ts = TaskSet(
            (
                Task("H0", Criticality.HC, 10.0, 10.0, 2.0, 4.0, 6.0),
                Task("L0", Criticality.LC, 10.0, 10.0, 3.0, 3.0, 3.0),
            ),
            num_cores=1,
        )
        part = partition_worst_fit(ts, ExecutionPolicy.DROP)
        plan = build_schedule_plan(ts, part, ExecutionPolicy.DROP)
        self.assertEqual(plan.partition, part)
        self.assertEqual(plan.policy, ExecutionPolicy.DROP)
        self.assertIsNone(plan.tolerance_limit)
        self.assertEqual(plan.virtual_deadlines, {})
        self.assertEqual(plan.virtual_deadline("H0", SystemMode.LO, 10.0), 10.0)

    def test_degrade_raises_not_implemented(self) -> None:
        ts = TaskSet(
            (Task("H0", Criticality.HC, 10.0, 10.0, 2.0, 4.0, 6.0),),
            num_cores=1,
        )
        part = partition_worst_fit(ts, ExecutionPolicy.DROP)
        with self.assertRaises(NotImplementedError):
            build_schedule_plan(ts, part, ExecutionPolicy.DEGRADE)

    def test_infeasible_partition_preserved(self) -> None:
        ts = TaskSet(
            (
                Task("H0", Criticality.HC, 10.0, 10.0, 4.0, 7.0, 8.0),
                Task("H1", Criticality.HC, 10.0, 10.0, 4.0, 7.0, 8.0),
            ),
            num_cores=1,
        )
        part = partition_worst_fit(ts, ExecutionPolicy.DROP)
        self.assertFalse(part.feasible)
        plan = build_schedule_plan(ts, part, ExecutionPolicy.DROP)
        self.assertFalse(plan.partition.feasible)
        self.assertEqual(plan.partition.unassigned, part.unassigned)

    def test_policy_mismatch_raises(self) -> None:
        ts = TaskSet(
            (Task("H0", Criticality.HC, 10.0, 10.0, 2.0, 4.0, 6.0),),
            num_cores=1,
        )
        part = partition_worst_fit(ts, ExecutionPolicy.DEGRADE)
        with self.assertRaises(ValueError):
            build_schedule_plan(ts, part, ExecutionPolicy.DROP)


if __name__ == "__main__":
    unittest.main()
