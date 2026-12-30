"""Baseline dropping EDF scheduling policy for three-level MC systems."""

from __future__ import annotations

import math

from mcrt.config import EPS
from mcrt.models import (
    Criticality,
    DispatchDecision,
    ExecutionPolicy,
    Job,
    JobStatus,
    ModeChangeActions,
    RecoveryPolicy,
    SystemMode,
    Task,
)

_TERMINAL_STATUSES = frozenset(
    {JobStatus.COMPLETED, JobStatus.DROPPED, JobStatus.MISSED}
)


def is_eligible_in_mode(criticality: Criticality, mode: SystemMode) -> bool:
    """Return whether a task of ``criticality`` may execute in ``mode`` under DROP."""
    if mode == SystemMode.LO:
        return True
    if mode == SystemMode.MID:
        return criticality >= Criticality.MC
    if mode == SystemMode.HI:
        return criticality == Criticality.HC
    raise ValueError(f"Unsupported system mode: {mode!r}")


def edf_priority_key(job: Job) -> tuple[float, int, float, str, int]:
    """Return the deterministic ascending EDF priority key for ``job``."""
    return (
        job.abs_deadline,
        -int(job.criticality),
        job.release_time,
        job.task_id,
        job.instance_index,
    )


class DroppingEDFScheduler:
    """Preemptive uniprocessor EDF policy implementing ``ExecutionPolicy.DROP``.

    In ``LO``, all criticalities are eligible with budget ``c_lo``.
    In ``MID``, ``LC`` jobs are dropped and ``MC``/``HC`` use ``c_mid``.
    In ``HI``, ``LC`` and ``MC`` jobs are dropped and ``HC`` uses ``c_hi``.
    """

    def __init__(
        self,
        eps: float = EPS,
        recovery_policy: RecoveryPolicy = RecoveryPolicy.NEVER,
    ) -> None:
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError(f"eps must be finite and >= 0, got {eps!r}")
        self.eps = eps
        self.recovery_policy = RecoveryPolicy(recovery_policy)

    def on_release(self, job: Job, task: Task, mode: SystemMode) -> None:
        """Initialize budgets and eligibility for a newly released job."""
        job.mode_at_release = mode
        job.virtual_abs_deadline = job.abs_deadline
        if is_eligible_in_mode(task.criticality, mode):
            job.active_budget = task.effective_wcet(mode, ExecutionPolicy.DROP)
            job.status = JobStatus.PENDING
        else:
            job.active_budget = 0.0
            job.status = JobStatus.DROPPED
            job.dropped_at = job.release_time

    def check_overrun(
        self,
        job: Job,
        task: Task,
        mode: SystemMode,
        now: float,
    ) -> SystemMode | None:
        """Return the escalated target mode if ``job`` overruns its active budget.

        - ``MC`` in ``LO`` escalates to ``SystemMode.MID``.
        - ``HC`` in ``LO`` or ``MID`` escalates directly to ``SystemMode.HI``.
        - Anomalous overruns (``LC`` past ``c_lo``, ``MC`` past ``c_mid``, or
          any job past ``c_hi``) return ``None`` without escalating.
        """
        del now
        if job.status in _TERMINAL_STATUSES:
            return None
        if job.executed_time < job.active_budget - self.eps:
            return None
        if job.actual_exec_time <= job.active_budget + self.eps:
            return None

        if mode == SystemMode.LO:
            if task.criticality == Criticality.MC:
                return SystemMode.MID
            if task.criticality == Criticality.HC:
                return SystemMode.HI
            return None
        if mode == SystemMode.MID:
            if task.criticality == Criticality.HC:
                return SystemMode.HI
            return None
        return None

    def on_mode_change(
        self,
        new_mode: SystemMode,
        active_jobs: list[Job],
        tasks: dict[str, Task],
        now: float,
    ) -> ModeChangeActions:
        """Drop ineligible jobs and refresh active budgets while preserving progress."""
        dropped_jobs: list[Job] = []
        updated_jobs: list[Job] = []

        for job in active_jobs:
            if job.status in _TERMINAL_STATUSES:
                continue
            task = tasks[job.task_id]
            if not is_eligible_in_mode(task.criticality, new_mode):
                job.status = JobStatus.DROPPED
                job.dropped_at = now
                dropped_jobs.append(job)
            else:
                job.active_budget = task.effective_wcet(new_mode, ExecutionPolicy.DROP)
                updated_jobs.append(job)

        return ModeChangeActions(
            dropped_jobs=dropped_jobs,
            updated_jobs=updated_jobs,
        )

    def select_next(
        self,
        ready_jobs: list[Job],
        mode: SystemMode,
        now: float,
    ) -> DispatchDecision:
        """Select the highest-priority ready job under deterministic EDF."""
        del mode, now
        if not ready_jobs:
            return DispatchDecision(job=None, next_wakeup=None)
        best = min(ready_jobs, key=edf_priority_key)
        return DispatchDecision(job=best, next_wakeup=None)

    def should_recover(
        self,
        core_id: int,
        ready_jobs: list[Job],
        mode: SystemMode,
        now: float,
    ) -> bool:
        """Return whether downward mode recovery should occur."""
        del core_id, ready_jobs, mode, now
        if self.recovery_policy == RecoveryPolicy.NEVER:
            return False
        raise NotImplementedError(
            f"Recovery policy {self.recovery_policy!r} is not implemented in Phase 1"
        )
