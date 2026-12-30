"""Unit tests for ``DroppingEDFScheduler``."""

from __future__ import annotations

import unittest

from mcrt.models import (
    Criticality,
    Job,
    JobStatus,
    RecoveryPolicy,
    SystemMode,
    Task,
)
from mcrt.scheduler import DroppingEDFScheduler, edf_priority_key, is_eligible_in_mode


def _make_job(task: Task, idx: int = 0, release: float = 0.0, actual: float = 1.0) -> Job:
    dl = release + task.deadline
    return Job(
        job_id=f"{task.task_id}#{idx}",
        task_id=task.task_id,
        instance_index=idx,
        criticality=task.criticality,
        release_time=release,
        abs_deadline=dl,
        virtual_abs_deadline=dl,
        actual_exec_time=actual,
    )


class TestDroppingEDFScheduler(unittest.TestCase):
    def setUp(self) -> None:
        self.lc = Task("L1", Criticality.LC, 10.0, 10.0, 2.0, 2.0, 2.0)
        self.mc = Task("M1", Criticality.MC, 20.0, 20.0, 3.0, 6.0, 6.0)
        self.hc = Task("H1", Criticality.HC, 30.0, 30.0, 4.0, 7.0, 12.0)
        self.tasks = {t.task_id: t for t in (self.lc, self.mc, self.hc)}
        self.sched = DroppingEDFScheduler()

    def test_invalid_eps_raises(self) -> None:
        with self.assertRaises(ValueError):
            DroppingEDFScheduler(eps=-1e-9)
        with self.assertRaises(ValueError):
            DroppingEDFScheduler(eps=float("nan"))

    def test_eligibility_matrix(self) -> None:
        self.assertTrue(is_eligible_in_mode(Criticality.LC, SystemMode.LO))
        self.assertFalse(is_eligible_in_mode(Criticality.LC, SystemMode.MID))
        self.assertFalse(is_eligible_in_mode(Criticality.LC, SystemMode.HI))
        self.assertTrue(is_eligible_in_mode(Criticality.MC, SystemMode.LO))
        self.assertTrue(is_eligible_in_mode(Criticality.MC, SystemMode.MID))
        self.assertFalse(is_eligible_in_mode(Criticality.MC, SystemMode.HI))
        self.assertTrue(is_eligible_in_mode(Criticality.HC, SystemMode.LO))
        self.assertTrue(is_eligible_in_mode(Criticality.HC, SystemMode.MID))
        self.assertTrue(is_eligible_in_mode(Criticality.HC, SystemMode.HI))

    def test_on_release_sets_budgets_and_drops_ineligible(self) -> None:
        # LO: all pending with c_lo
        for task in (self.lc, self.mc, self.hc):
            job = _make_job(task, release=5.0, actual=task.c_lo)
            self.sched.on_release(job, task, SystemMode.LO)
            self.assertEqual(job.mode_at_release, SystemMode.LO)
            self.assertEqual(job.status, JobStatus.PENDING)
            self.assertEqual(job.active_budget, task.c_lo)
            self.assertIsNone(job.dropped_at)

        # MID: LC dropped, MC/HC get c_mid
        lc_mid = _make_job(self.lc, release=10.0, actual=1.0)
        mc_mid = _make_job(self.mc, release=10.0, actual=4.0)
        hc_mid = _make_job(self.hc, release=10.0, actual=5.0)
        self.sched.on_release(lc_mid, self.lc, SystemMode.MID)
        self.sched.on_release(mc_mid, self.mc, SystemMode.MID)
        self.sched.on_release(hc_mid, self.hc, SystemMode.MID)
        self.assertEqual(lc_mid.status, JobStatus.DROPPED)
        self.assertEqual(lc_mid.dropped_at, 10.0)
        self.assertEqual(lc_mid.active_budget, 0.0)
        self.assertEqual(mc_mid.status, JobStatus.PENDING)
        self.assertEqual(mc_mid.active_budget, self.mc.c_mid)
        self.assertEqual(hc_mid.status, JobStatus.PENDING)
        self.assertEqual(hc_mid.active_budget, self.hc.c_mid)

        # HI: LC and MC dropped, HC gets c_hi
        lc_hi = _make_job(self.lc, release=15.0, actual=1.0)
        mc_hi = _make_job(self.mc, release=15.0, actual=4.0)
        hc_hi = _make_job(self.hc, release=15.0, actual=10.0)
        self.sched.on_release(lc_hi, self.lc, SystemMode.HI)
        self.sched.on_release(mc_hi, self.mc, SystemMode.HI)
        self.sched.on_release(hc_hi, self.hc, SystemMode.HI)
        self.assertEqual(lc_hi.status, JobStatus.DROPPED)
        self.assertEqual(mc_hi.status, JobStatus.DROPPED)
        self.assertEqual(hc_hi.status, JobStatus.PENDING)
        self.assertEqual(hc_hi.active_budget, self.hc.c_hi)

    def test_check_overrun_transitions_and_anomaly_guard(self) -> None:
        # MC in LO hitting c_lo with actual > c_lo -> MID
        mc_job = _make_job(self.mc, actual=4.5)
        self.sched.on_release(mc_job, self.mc, SystemMode.LO)
        mc_job.executed_time = 2.9
        self.assertIsNone(self.sched.check_overrun(mc_job, self.mc, SystemMode.LO, 2.9))
        mc_job.executed_time = 3.0
        self.assertEqual(
            self.sched.check_overrun(mc_job, self.mc, SystemMode.LO, 3.0),
            SystemMode.MID,
        )

        # MC exact budget match is NOT an overrun
        mc_exact = _make_job(self.mc, actual=3.0)
        self.sched.on_release(mc_exact, self.mc, SystemMode.LO)
        mc_exact.executed_time = 3.0
        self.assertIsNone(self.sched.check_overrun(mc_exact, self.mc, SystemMode.LO, 3.0))

        # HC in LO -> direct HI skip
        hc_job = _make_job(self.hc, actual=9.0)
        self.sched.on_release(hc_job, self.hc, SystemMode.LO)
        hc_job.executed_time = 4.0
        self.assertEqual(
            self.sched.check_overrun(hc_job, self.hc, SystemMode.LO, 4.0),
            SystemMode.HI,
        )

        # HC in MID -> HI
        hc_mid = _make_job(self.hc, actual=9.0)
        self.sched.on_release(hc_mid, self.hc, SystemMode.MID)
        hc_mid.executed_time = 7.0
        self.assertEqual(
            self.sched.check_overrun(hc_mid, self.hc, SystemMode.MID, 7.0),
            SystemMode.HI,
        )

        # Anomaly guard: LC > c_lo, MC > c_mid, HC > c_hi all return None
        lc_anom = _make_job(self.lc, actual=3.5)
        self.sched.on_release(lc_anom, self.lc, SystemMode.LO)
        lc_anom.executed_time = 2.0
        self.assertIsNone(self.sched.check_overrun(lc_anom, self.lc, SystemMode.LO, 2.0))

        mc_anom = _make_job(self.mc, actual=8.0)
        self.sched.on_release(mc_anom, self.mc, SystemMode.MID)
        mc_anom.executed_time = 6.0
        self.assertIsNone(self.sched.check_overrun(mc_anom, self.mc, SystemMode.MID, 6.0))

        hc_anom = _make_job(self.hc, actual=15.0)
        self.sched.on_release(hc_anom, self.hc, SystemMode.HI)
        hc_anom.executed_time = 12.0
        self.assertIsNone(self.sched.check_overrun(hc_anom, self.hc, SystemMode.HI, 12.0))

        # Terminal status never escalates
        hc_done = _make_job(self.hc, actual=10.0)
        self.sched.on_release(hc_done, self.hc, SystemMode.LO)
        hc_done.executed_time = 4.0
        hc_done.status = JobStatus.COMPLETED
        self.assertIsNone(self.sched.check_overrun(hc_done, self.hc, SystemMode.LO, 4.0))

    def test_on_mode_change_preserves_executed_time_and_skips_terminal(self) -> None:
        lc_job = _make_job(self.lc, actual=1.5)
        mc_job = _make_job(self.mc, actual=5.0)
        hc_job = _make_job(self.hc, actual=9.0)
        lc_done = _make_job(self.lc, idx=1, actual=1.0)
        for j, t in ((lc_job, self.lc), (mc_job, self.mc), (hc_job, self.hc), (lc_done, self.lc)):
            self.sched.on_release(j, t, SystemMode.LO)

        lc_job.executed_time = 0.5
        mc_job.executed_time = 1.5
        hc_job.executed_time = 2.0
        lc_done.status = JobStatus.COMPLETED

        actions_mid = self.sched.on_mode_change(
            SystemMode.MID, [lc_job, mc_job, hc_job, lc_done], self.tasks, now=7.0
        )
        self.assertEqual([j.job_id for j in actions_mid.dropped_jobs], ["L1#0"])
        self.assertEqual(lc_job.status, JobStatus.DROPPED)
        self.assertEqual(lc_job.dropped_at, 7.0)
        self.assertEqual(lc_done.status, JobStatus.COMPLETED)
        self.assertEqual({j.job_id for j in actions_mid.updated_jobs}, {"M1#0", "H1#0"})
        self.assertEqual(mc_job.active_budget, self.mc.c_mid)
        self.assertEqual(mc_job.executed_time, 1.5)
        self.assertEqual(hc_job.active_budget, self.hc.c_mid)
        self.assertEqual(hc_job.executed_time, 2.0)

        actions_hi = self.sched.on_mode_change(
            SystemMode.HI, [lc_job, mc_job, hc_job], self.tasks, now=12.0
        )
        self.assertEqual([j.job_id for j in actions_hi.dropped_jobs], ["M1#0"])
        self.assertEqual(mc_job.dropped_at, 12.0)
        self.assertEqual([j.job_id for j in actions_hi.updated_jobs], ["H1#0"])
        self.assertEqual(hc_job.active_budget, self.hc.c_hi)
        self.assertEqual(hc_job.executed_time, 2.0)

    def test_select_next_edf_tie_breaks(self) -> None:
        empty = self.sched.select_next([], SystemMode.LO, 0.0)
        self.assertIsNone(empty.job)
        self.assertIsNone(empty.next_wakeup)

        t_lc = Task("A", Criticality.LC, 10.0, 10.0, 1.0, 1.0, 1.0)
        t_hc_late = Task("B", Criticality.HC, 10.0, 10.0, 1.0, 1.0, 1.0)
        t_hc_a = Task("C", Criticality.HC, 10.0, 10.0, 1.0, 1.0, 1.0)
        t_hc_b = Task("D", Criticality.HC, 10.0, 10.0, 1.0, 1.0, 1.0)
        t_early = Task("E", Criticality.LC, 5.0, 5.0, 1.0, 1.0, 1.0)

        j_lc = _make_job(t_lc, idx=0, release=0.0)
        j_hc_late = _make_job(t_hc_late, idx=0, release=2.0)
        j_hc_late.abs_deadline = 10.0
        j_hc_a = _make_job(t_hc_a, idx=1, release=0.0)
        j_hc_a2 = _make_job(t_hc_a, idx=0, release=0.0)
        j_hc_b = _make_job(t_hc_b, idx=0, release=0.0)
        j_early = _make_job(t_early, idx=0, release=0.0)

        ordered = sorted(
            [j_lc, j_hc_late, j_hc_a, j_hc_b, j_hc_a2, j_early],
            key=edf_priority_key,
        )
        self.assertEqual(
            [j.job_id for j in ordered],
            ["E#0", "C#0", "C#1", "D#0", "B#0", "A#0"],
        )
        self.assertEqual(
            self.sched.select_next([j_lc, j_hc_b, j_hc_a2], SystemMode.LO, 0.0).job,
            j_hc_a2,
        )

    def test_should_recover(self) -> None:
        self.assertFalse(self.sched.should_recover(0, [], SystemMode.HI, 50.0))
        on_idle = DroppingEDFScheduler(recovery_policy=RecoveryPolicy.ON_IDLE)
        with self.assertRaises(NotImplementedError):
            on_idle.should_recover(0, [], SystemMode.HI, 50.0)


if __name__ == "__main__":
    unittest.main()
