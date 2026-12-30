"""Metrics computation for three-level MC simulation traces."""

from __future__ import annotations

from typing import Literal

from mcrt.config import EPS
from mcrt.models import (
    Criticality,
    CriticalityMetrics,
    JobStatus,
    MetricsReport,
    SimulationTrace,
    SystemMode,
    TaskSet,
)


def _collapse_mode_timeline(
    mode_timeline: list[tuple[float, SystemMode]],
) -> list[tuple[float, SystemMode]]:
    collapsed: list[tuple[float, SystemMode]] = []
    for t, mode in mode_timeline:
        if collapsed and abs(t - collapsed[-1][0]) == 0.0:
            collapsed[-1] = (t, mode)
        else:
            collapsed.append((t, mode))
    return collapsed


def compute_metrics(
    taskset: TaskSet,
    trace: SimulationTrace,
    feasible: bool = True,
    miss_attribution: Literal["deadline", "release"] = "deadline",
    eps: float = EPS,
) -> MetricsReport:
    """Compute summary QoS, deadline-miss, mode, and utilization metrics.

    ``CriticalityMetrics.missed`` counts jobs with ``status == JobStatus.MISSED``
    so that ``completed + dropped + missed + active_at_horizon == spawned`` holds
    identically. ``missed_by_mode`` and ``missed_by_release_mode`` count all jobs
    with ``deadline_missed == True`` (including late completions when
    ``abort_on_miss=False``).

    ``total_actual_work`` is the sum of ``job.actual_exec_time`` across spawned
    jobs, and ``completed_work`` is the sum of ``job.actual_exec_time`` across
    jobs with ``status == JobStatus.COMPLETED``. Ratios default to ``1.0`` when
    the denominator is zero.
    """
    del taskset
    if miss_attribution not in ("deadline", "release"):
        raise ValueError(
            f"miss_attribution must be 'deadline' or 'release', got {miss_attribution!r}"
        )

    spawned: dict[Criticality, int] = {c: 0 for c in Criticality}
    completed: dict[Criticality, int] = {c: 0 for c in Criticality}
    dropped: dict[Criticality, int] = {c: 0 for c in Criticality}
    missed: dict[Criticality, int] = {c: 0 for c in Criticality}
    active: dict[Criticality, int] = {c: 0 for c in Criticality}
    completed_work: dict[Criticality, float] = {c: 0.0 for c in Criticality}
    total_actual_work: dict[Criticality, float] = {c: 0.0 for c in Criticality}

    missed_by_mode: dict[SystemMode, int] = {m: 0 for m in SystemMode}
    missed_by_release_mode: dict[SystemMode, int] = {m: 0 for m in SystemMode}

    for job in trace.jobs:
        crit = job.criticality
        spawned[crit] += 1
        total_actual_work[crit] += job.actual_exec_time

        if job.status == JobStatus.COMPLETED:
            completed[crit] += 1
            completed_work[crit] += job.actual_exec_time
        elif job.status == JobStatus.DROPPED:
            dropped[crit] += 1
        elif job.status == JobStatus.MISSED:
            missed[crit] += 1
        else:
            active[crit] += 1

        if job.deadline_missed:
            missed_by_release_mode[job.mode_at_release] += 1
            if miss_attribution == "deadline":
                if job.mode_at_deadline is None:
                    raise ValueError(
                        f"Job {job.job_id!r} has deadline_missed=True without "
                        "mode_at_deadline"
                    )
                missed_by_mode[job.mode_at_deadline] += 1
            else:
                missed_by_mode[job.mode_at_release] += 1

    per_criticality: dict[Criticality, CriticalityMetrics] = {}
    for crit in Criticality:
        sp = spawned[crit]
        comp = completed[crit]
        cw = completed_work[crit]
        tw = total_actual_work[crit]
        comp_ratio = comp / sp if sp > 0 else 1.0
        work_ratio = cw / tw if tw > eps else 1.0
        per_criticality[crit] = CriticalityMetrics(
            criticality=crit,
            spawned=sp,
            completed=comp,
            dropped=dropped[crit],
            missed=missed[crit],
            active_at_horizon=active[crit],
            completion_ratio=comp_ratio,
            work_ratio=work_ratio,
            completed_work=cw,
            total_actual_work=tw,
        )

    total_spawned = sum(spawned.values())
    total_completed = sum(completed.values())
    total_cw = sum(completed_work.values())
    total_aw = sum(total_actual_work.values())
    overall_completion_ratio = (
        total_completed / total_spawned if total_spawned > 0 else 1.0
    )
    overall_work_ratio = total_cw / total_aw if total_aw > eps else 1.0

    # Mode transitions and time in each mode
    time_in_mode: dict[SystemMode, float] = {m: 0.0 for m in SystemMode}
    collapsed = _collapse_mode_timeline(trace.mode_timeline)
    mode_transitions = 0
    for idx in range(1, len(collapsed)):
        if collapsed[idx][1] != collapsed[idx - 1][1]:
            mode_transitions += 1

    for idx, (start_t, mode) in enumerate(collapsed):
        end_t = collapsed[idx + 1][0] if idx + 1 < len(collapsed) else trace.horizon
        clamped_start = max(0.0, min(trace.horizon, start_t))
        clamped_end = max(0.0, min(trace.horizon, end_t))
        if clamped_end > clamped_start:
            time_in_mode[mode] += clamped_end - clamped_start

    core_utilization: dict[int, float] = {
        cid: (busy / trace.horizon if trace.horizon > eps else 0.0)
        for cid, busy in sorted(trace.core_busy_time.items())
    }

    return MetricsReport(
        per_criticality=per_criticality,
        missed_by_mode=missed_by_mode,
        missed_by_release_mode=missed_by_release_mode,
        mode_transitions=mode_transitions,
        time_in_mode=time_in_mode,
        core_utilization=core_utilization,
        overall_completion_ratio=overall_completion_ratio,
        overall_work_ratio=overall_work_ratio,
        feasible=feasible,
        horizon=trace.horizon,
        horizon_truncated=trace.horizon_truncated,
    )
