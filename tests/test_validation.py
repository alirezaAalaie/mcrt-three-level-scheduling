"""Unit tests for mcrt.validation."""

from __future__ import annotations

import math
import unittest

from mcrt.config import WorstFitMetric
from mcrt.models import (
    CoreAssignment,
    Criticality,
    EventType,
    ExecutionPolicy,
    Job,
    JobStatus,
    PartitionResult,
    RecoveryPolicy,
    SimulationEvent,
    SimulationTrace,
    SystemMode,
    Task,
    TaskSet,
)
from mcrt.validation import (
    assert_partition_invariants,
    assert_trace_invariants,
    effective_utilization,
    effective_wcet,
    validate_partition,
    validate_task,
    validate_task_set,
    validate_trace,
)


def _sample_tasks() -> tuple[Task, Task, Task]:
    t_lc = Task("L0", Criticality.LC, 10.0, 10.0, 2.0, 2.0, 2.0, c_deg_mid=1.0, c_deg_hi=0.5)
    t_mc = Task("M0", Criticality.MC, 20.0, 20.0, 4.0, 6.0, 6.0, c_deg_hi=2.0)
    t_hc = Task("H0", Criticality.HC, 25.0, 25.0, 5.0, 8.0, 12.0)
    return t_lc, t_mc, t_hc


def _valid_trace() -> tuple[TaskSet, SimulationTrace]:
    t_lc = Task("L0", Criticality.LC, 10.0, 10.0, 3.0, 3.0, 3.0)
    t_mc = Task("M0", Criticality.MC, 20.0, 20.0, 4.0, 6.0, 6.0)
    t_hc = Task("H0", Criticality.HC, 15.0, 15.0, 2.0, 4.0, 6.0)
    ts = TaskSet(tasks=(t_lc, t_mc, t_hc), num_cores=2)

    j_l0 = Job(
        job_id="L0#0",
        task_id="L0",
        instance_index=0,
        criticality=Criticality.LC,
        release_time=0.0,
        abs_deadline=10.0,
        virtual_abs_deadline=10.0,
        actual_exec_time=3.0,
        executed_time=2.0,
        active_budget=3.0,
        mode_at_release=SystemMode.LO,
        mode_at_deadline=SystemMode.MID,
        status=JobStatus.DROPPED,
        dropped_at=5.0,
    )
    j_m0 = Job(
        job_id="M0#0",
        task_id="M0",
        instance_index=0,
        criticality=Criticality.MC,
        release_time=0.0,
        abs_deadline=20.0,
        virtual_abs_deadline=20.0,
        actual_exec_time=6.0,
        executed_time=5.0,
        active_budget=6.0,
        mode_at_release=SystemMode.LO,
        mode_at_deadline=None,
        status=JobStatus.DROPPED,
        dropped_at=10.0,
        overrun_to=SystemMode.MID,
    )
    j_h0 = Job(
        job_id="H0#0",
        task_id="H0",
        instance_index=0,
        criticality=Criticality.HC,
        release_time=0.0,
        abs_deadline=15.0,
        virtual_abs_deadline=15.0,
        actual_exec_time=6.0,
        executed_time=6.0,
        active_budget=6.0,
        mode_at_release=SystemMode.LO,
        mode_at_deadline=SystemMode.HI,
        status=JobStatus.COMPLETED,
        completed_at=11.0,
        overrun_to=SystemMode.HI,
    )
    j_h1 = Job(
        job_id="H0#1",
        task_id="H0",
        instance_index=1,
        criticality=Criticality.HC,
        release_time=15.0,
        abs_deadline=30.0,
        virtual_abs_deadline=30.0,
        actual_exec_time=4.0,
        executed_time=0.0,
        active_budget=6.0,
        mode_at_release=SystemMode.HI,
        status=JobStatus.PENDING,
    )

    events = [
        SimulationEvent(0.0, EventType.RELEASE, 0, "L0", "L0#0", SystemMode.LO),
        SimulationEvent(0.0, EventType.RELEASE, 0, "M0", "M0#0", SystemMode.LO),
        SimulationEvent(0.0, EventType.RELEASE, 1, "H0", "H0#0", SystemMode.LO),
        SimulationEvent(0.0, EventType.START, 0, "L0", "L0#0", SystemMode.LO),
        SimulationEvent(2.0, EventType.PREEMPT, 0, "L0", "L0#0", SystemMode.LO),
        SimulationEvent(2.0, EventType.START, 0, "M0", "M0#0", SystemMode.LO),
        SimulationEvent(5.0, EventType.MODE_CHANGE, None, None, None, SystemMode.MID),
        SimulationEvent(5.0, EventType.DROP, 0, "L0", "L0#0", SystemMode.MID),
        SimulationEvent(5.0, EventType.START, 1, "H0", "H0#0", SystemMode.MID),
        SimulationEvent(7.0, EventType.PREEMPT, 0, "M0", "M0#0", SystemMode.MID),
        SimulationEvent(10.0, EventType.MODE_CHANGE, None, None, None, SystemMode.HI),
        SimulationEvent(10.0, EventType.DROP, 0, "M0", "M0#0", SystemMode.HI),
        SimulationEvent(11.0, EventType.COMPLETE, 1, "H0", "H0#0", SystemMode.HI),
        SimulationEvent(15.0, EventType.RELEASE, 1, "H0", "H0#1", SystemMode.HI),
    ]
    trace = SimulationTrace(
        horizon=15.0,
        hyperperiod=60,
        horizon_truncated=True,
        core_assignments={0: ("L0", "M0"), 1: ("H0",)},
        jobs=[j_l0, j_m0, j_h0, j_h1],
        events=events,
        mode_timeline=[(0.0, SystemMode.LO), (5.0, SystemMode.MID), (10.0, SystemMode.HI)],
        core_busy_time={0: 7.0, 1: 6.0},
        core_idle_time={0: 8.0, 1: 9.0},
    )
    return ts, trace


class ValidationTests(unittest.TestCase):
    def test_effective_wcet_and_utilization_drop(self) -> None:
        t_lc, t_mc, t_hc = _sample_tasks()
        self.assertEqual(effective_wcet(t_lc, SystemMode.LO, ExecutionPolicy.DROP), 2.0)
        self.assertEqual(effective_wcet(t_lc, SystemMode.MID, ExecutionPolicy.DROP), 0.0)
        self.assertEqual(effective_wcet(t_lc, SystemMode.HI, ExecutionPolicy.DROP), 0.0)
        self.assertEqual(effective_wcet(t_mc, SystemMode.LO, ExecutionPolicy.DROP), 4.0)
        self.assertEqual(effective_wcet(t_mc, SystemMode.MID, ExecutionPolicy.DROP), 6.0)
        self.assertEqual(effective_wcet(t_mc, SystemMode.HI, ExecutionPolicy.DROP), 0.0)
        self.assertEqual(effective_wcet(t_hc, SystemMode.HI, ExecutionPolicy.DROP), 12.0)

        self.assertAlmostEqual(
            effective_utilization([t_lc, t_mc, t_hc], SystemMode.LO, ExecutionPolicy.DROP),
            0.2 + 0.2 + 0.2,
        )
        self.assertAlmostEqual(
            effective_utilization([t_lc, t_mc, t_hc], SystemMode.MID, ExecutionPolicy.DROP),
            0.0 + 0.3 + 0.32,
        )
        self.assertAlmostEqual(
            effective_utilization([t_lc, t_mc, t_hc], SystemMode.HI, ExecutionPolicy.DROP),
            0.48,
        )

    def test_effective_wcet_degrade(self) -> None:
        t_lc, t_mc, t_hc = _sample_tasks()
        self.assertEqual(effective_wcet(t_lc, SystemMode.MID, ExecutionPolicy.DEGRADE), 1.0)
        self.assertEqual(effective_wcet(t_lc, SystemMode.HI, ExecutionPolicy.DEGRADE), 0.5)
        self.assertEqual(effective_wcet(t_mc, SystemMode.HI, ExecutionPolicy.DEGRADE), 2.0)
        self.assertEqual(effective_wcet(t_hc, SystemMode.HI, ExecutionPolicy.DEGRADE), 12.0)

        t_lc_no_deg = Task("L1", Criticality.LC, 10.0, 10.0, 2.0, 2.0, 2.0)
        self.assertEqual(
            effective_wcet(t_lc_no_deg, SystemMode.MID, ExecutionPolicy.DEGRADE), 0.0
        )

    def test_validate_task_valid_and_invalid(self) -> None:
        for task in _sample_tasks():
            self.assertEqual(validate_task(task), [])

        bad_cases = [
            Task("", Criticality.LC, 10.0, 10.0, 2.0, 2.0, 2.0),
            Task("X", Criticality.LC, 10.0, 12.0, 2.0, 2.0, 2.0),
            Task("X", Criticality.LC, 0.0, 10.0, 2.0, 2.0, 2.0),
            Task("X", Criticality.LC, 10.0, 10.0, math.nan, 2.0, 2.0),
            Task("X", Criticality.LC, 10.0, 10.0, 0.0, 0.0, 0.0),
            Task("X", Criticality.LC, 10.0, 10.0, 2.0, 3.0, 3.0),
            Task("X", Criticality.MC, 10.0, 10.0, 2.0, 4.0, 6.0),
            Task("X", Criticality.HC, 10.0, 10.0, 5.0, 4.0, 6.0),
            Task("X", Criticality.HC, 10.0, 10.0, 2.0, 6.0, 11.0),
            Task("X", Criticality.LC, 10.0, 10.0, 2.0, 2.0, 2.0, c_deg_mid=1.0, c_deg_hi=1.5),
            Task("X", Criticality.MC, 10.0, 10.0, 2.0, 4.0, 4.0, c_deg_hi=5.0),
        ]
        for task in bad_cases:
            with self.subTest(task=task):
                self.assertTrue(validate_task(task))

    def test_validate_task_set(self) -> None:
        ts = TaskSet(tasks=_sample_tasks(), num_cores=2)
        self.assertEqual(validate_task_set(ts), [])

        bad_cores = TaskSet(tasks=_sample_tasks(), num_cores=0)
        self.assertTrue(validate_task_set(bad_cores))

        t1 = Task("T0", Criticality.LC, 10.0, 10.0, 2.0, 2.0, 2.0)
        t2 = Task("T0", Criticality.MC, 10.0, 10.0, 2.0, 3.0, 3.0)
        dup_ts = TaskSet(tasks=(t1, t2), num_cores=1)
        self.assertTrue(validate_task_set(dup_ts))

    def test_validate_partition_valid_and_invalid(self) -> None:
        t_lc, t_mc, t_hc = _sample_tasks()
        ts = TaskSet(tasks=(t_lc, t_mc, t_hc), num_cores=2)
        good = PartitionResult(
            feasible=True,
            assignments=(
                CoreAssignment(0, (t_hc,), 0.2, 0.32, 0.48),
                CoreAssignment(1, (t_mc, t_lc), 0.4, 0.3, 0.0),
            ),
            unassigned=(),
            policy=ExecutionPolicy.DROP,
            metric=WorstFitMetric.BOTTLENECK.value,
        )
        assert_partition_invariants(ts, good)

        # Policy mismatch
        wrong_policy = PartitionResult(
            True, good.assignments, (), ExecutionPolicy.DEGRADE, good.metric
        )
        self.assertTrue(validate_partition(ts, wrong_policy, policy=ExecutionPolicy.DROP))

        # Wrong stored utilization
        bad_u = PartitionResult(
            True,
            (
                CoreAssignment(0, (t_hc,), 0.9, 0.32, 0.48),
                good.assignments[1],
            ),
            (),
            ExecutionPolicy.DROP,
            good.metric,
        )
        with self.assertRaises(ValueError):
            assert_partition_invariants(ts, bad_u)

        # Inconsistent feasible flag
        bad_feas = PartitionResult(False, good.assignments, (), ExecutionPolicy.DROP, good.metric)
        self.assertTrue(validate_partition(ts, bad_feas))

        # Over-capacity core
        big_hc = Task("H1", Criticality.HC, 10.0, 10.0, 5.0, 8.0, 12.0)
        over_ts = TaskSet(tasks=(big_hc,), num_cores=1)
        over_part = PartitionResult(
            True,
            (CoreAssignment(0, (big_hc,), 0.5, 0.8, 1.2),),
            (),
            ExecutionPolicy.DROP,
            good.metric,
        )
        self.assertTrue(validate_partition(over_ts, over_part))

        # Missing task / duplicate task / missing core
        missing_part = PartitionResult(
            True,
            (CoreAssignment(0, (t_hc,), 0.2, 0.32, 0.48),),
            (),
            ExecutionPolicy.DROP,
            good.metric,
        )
        self.assertGreaterEqual(len(validate_partition(ts, missing_part)), 2)

    def test_validate_trace_valid(self) -> None:
        ts, trace = _valid_trace()
        assert_trace_invariants(ts, trace)

    def test_validate_trace_catches_overlap_and_wrong_core(self) -> None:
        ts, trace = _valid_trace()
        trace.events.insert(
            4,
            SimulationEvent(0.5, EventType.START, 0, "M0", "M0#0", SystemMode.LO),
        )
        self.assertTrue(any("overlapping" in e for e in validate_trace(ts, trace)))

        ts2, trace2 = _valid_trace()
        trace2.events[8] = SimulationEvent(5.0, EventType.START, 0, "H0", "H0#0", SystemMode.MID)
        self.assertTrue(any("assigned to core" in e for e in validate_trace(ts2, trace2)))

    def test_validate_trace_catches_mode_and_post_drop_violations(self) -> None:
        ts, trace = _valid_trace()
        # Mode regression rejected under NEVER, allowed under ON_IDLE
        trace.mode_timeline.append((12.0, SystemMode.LO))
        trace.jobs[2].mode_at_deadline = SystemMode.LO
        self.assertTrue(
            any("decreased" in e for e in validate_trace(ts, trace, recovery=RecoveryPolicy.NEVER))
        )
        self.assertEqual(validate_trace(ts, trace, recovery=RecoveryPolicy.ON_IDLE), [])

        # Post-drop execution of LC job in MID
        ts2, trace2 = _valid_trace()
        trace2.events = [
            SimulationEvent(0.0, EventType.RELEASE, 0, "L0", "L0#0", SystemMode.LO),
            SimulationEvent(0.0, EventType.RELEASE, 0, "M0", "M0#0", SystemMode.LO),
            SimulationEvent(0.0, EventType.RELEASE, 1, "H0", "H0#0", SystemMode.LO),
            SimulationEvent(0.0, EventType.START, 0, "L0", "L0#0", SystemMode.LO),
            SimulationEvent(5.0, EventType.MODE_CHANGE, None, None, None, SystemMode.MID),
            SimulationEvent(6.0, EventType.DROP, 0, "L0", "L0#0", SystemMode.MID),
            SimulationEvent(10.0, EventType.MODE_CHANGE, None, None, None, SystemMode.HI),
        ]
        trace2.jobs = [j for j in trace2.jobs if j.job_id in {"L0#0", "M0#0", "H0#0"}]
        trace2.jobs[0].executed_time = 6.0
        trace2.jobs[0].actual_exec_time = 6.0
        trace2.jobs[0].dropped_at = 6.0
        trace2.jobs[1].executed_time = 0.0
        trace2.jobs[1].dropped_at = 10.0
        trace2.jobs[2].executed_time = 0.0
        trace2.jobs[2].status = JobStatus.PENDING
        trace2.jobs[2].completed_at = None
        trace2.core_busy_time = {0: 6.0, 1: 0.0}
        trace2.core_idle_time = {0: 9.0, 1: 15.0}
        errors = validate_trace(ts2, trace2)
        self.assertTrue(any("LC job" in e and "MID" in e for e in errors))

    def test_validate_trace_catches_accounting_and_time_errors(self) -> None:
        ts, trace = _valid_trace()
        trace.core_idle_time[0] += 1.0
        with self.assertRaises(ValueError):
            assert_trace_invariants(ts, trace)

        ts2, trace2 = _valid_trace()
        trace2.jobs[0].executed_time = 9.0
        self.assertTrue(any("outside" in e for e in validate_trace(ts2, trace2)))

        ts3, trace3 = _valid_trace()
        trace3.jobs[1].executed_time = 5.0
        # Remove M0#0 execution while keeping executed_time=5.0
        trace3.events = [
            e for e in trace3.events if not (e.job_id == "M0#0" and e.event_type in (EventType.START, EventType.PREEMPT))
        ]
        trace3.core_busy_time[0] = 2.0
        trace3.core_idle_time[0] = 13.0
        self.assertTrue(any("event execution sum" in e for e in validate_trace(ts3, trace3)))

        ts4, trace4 = _valid_trace()
        trace4.events.append(SimulationEvent(14.0, EventType.HORIZON))
        trace4.events.append(SimulationEvent(13.0, EventType.HORIZON))
        self.assertTrue(any("precedes" in e for e in validate_trace(ts4, trace4)))

        ts5, trace5 = _valid_trace()
        trace5.events.append(SimulationEvent(6.0, EventType.START, 0, "L0", "L0#0", SystemMode.MID))
        trace5.events.append(SimulationEvent(7.0, EventType.DROP, 0, "L0", "L0#0", SystemMode.MID))
        self.assertTrue(any("dropped job" in e for e in validate_trace(ts5, trace5)))

    def test_validate_trace_mc_hi_execution_and_deadline_miss(self) -> None:
        t_mc = Task("M0", Criticality.MC, 10.0, 10.0, 2.0, 4.0, 4.0)
        ts = TaskSet((t_mc,), num_cores=1)
        job = Job(
            job_id="M0#0",
            task_id="M0",
            instance_index=0,
            criticality=Criticality.MC,
            release_time=0.0,
            abs_deadline=10.0,
            virtual_abs_deadline=10.0,
            actual_exec_time=4.0,
            executed_time=4.0,
            active_budget=4.0,
            mode_at_release=SystemMode.LO,
            mode_at_deadline=SystemMode.HI,
            status=JobStatus.COMPLETED,
            completed_at=4.0,
        )
        trace = SimulationTrace(
            horizon=10.0,
            hyperperiod=10,
            horizon_truncated=False,
            core_assignments={0: ("M0",)},
            jobs=[job],
            events=[
                SimulationEvent(0.0, EventType.RELEASE, 0, "M0", "M0#0", SystemMode.LO),
                SimulationEvent(0.0, EventType.START, 0, "M0", "M0#0", SystemMode.LO),
                SimulationEvent(2.0, EventType.MODE_CHANGE, None, None, None, SystemMode.HI),
                SimulationEvent(4.0, EventType.COMPLETE, 0, "M0", "M0#0", SystemMode.HI),
            ],
            mode_timeline=[(0.0, SystemMode.LO), (2.0, SystemMode.HI)],
            core_busy_time={0: 4.0},
            core_idle_time={0: 6.0},
        )
        self.assertTrue(
            any("MC job" in e and "HI" in e for e in validate_trace(ts, trace))
        )

        # Missed job missing mode_at_deadline and non-aborted DEADLINE_MISS
        t_hc = Task("H0", Criticality.HC, 10.0, 10.0, 4.0, 6.0, 8.0)
        ts_h = TaskSet((t_hc,), num_cores=1)
        j_miss = Job(
            job_id="H0#0",
            task_id="H0",
            instance_index=0,
            criticality=Criticality.HC,
            release_time=0.0,
            abs_deadline=10.0,
            virtual_abs_deadline=10.0,
            actual_exec_time=10.0,
            executed_time=10.0,
            active_budget=8.0,
            mode_at_release=SystemMode.LO,
            mode_at_deadline=SystemMode.LO,
            status=JobStatus.COMPLETED,
            deadline_missed=True,
            completed_at=12.0,
        )
        t_nonabort = SimulationTrace(
            horizon=12.0,
            hyperperiod=10,
            horizon_truncated=False,
            core_assignments={0: ("H0",)},
            jobs=[j_miss],
            events=[
                SimulationEvent(0.0, EventType.RELEASE, 0, "H0", "H0#0", SystemMode.LO),
                SimulationEvent(2.0, EventType.START, 0, "H0", "H0#0", SystemMode.LO),
                SimulationEvent(
                    10.0,
                    EventType.DEADLINE_MISS,
                    0,
                    "H0",
                    "H0#0",
                    SystemMode.LO,
                    details={"aborted": False},
                ),
                SimulationEvent(12.0, EventType.COMPLETE, 0, "H0", "H0#0", SystemMode.LO),
            ],
            mode_timeline=[(0.0, SystemMode.LO)],
            core_busy_time={0: 10.0},
            core_idle_time={0: 2.0},
        )
        assert_trace_invariants(ts_h, t_nonabort)

        j_miss.status = JobStatus.MISSED
        j_miss.mode_at_deadline = None
        self.assertTrue(
            any("missing mode_at_deadline" in e for e in validate_trace(ts_h, t_nonabort))
        )


if __name__ == "__main__":
    unittest.main()
