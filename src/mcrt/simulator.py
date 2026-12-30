"""Event-driven partitioned multicore mixed-criticality simulator."""

from __future__ import annotations

import math
from collections.abc import Callable

from mcrt.config import SimConfig
from mcrt.generator import compute_hyperperiod
from mcrt.models import (
    EventType,
    ExecutionPolicy,
    ExecutionScenario,
    Job,
    JobStatus,
    ModeScope,
    RecoveryPolicy,
    SchedulePlan,
    SchedulingPolicy,
    SimulationEvent,
    SimulationTrace,
    SystemMode,
    Task,
    TaskSet,
)
from mcrt.scheduler import DroppingEDFScheduler
from mcrt.validation import assert_partition_invariants

_TERMINAL_STATUSES = frozenset(
    {JobStatus.COMPLETED, JobStatus.DROPPED, JobStatus.MISSED}
)


def default_policy_factory(cfg: SimConfig) -> Callable[[int], SchedulingPolicy]:
    """Return a per-core policy factory matching ``cfg``."""
    policy = ExecutionPolicy(cfg.policy)
    recovery = RecoveryPolicy(cfg.recovery_policy)
    if policy == ExecutionPolicy.DEGRADE:
        raise NotImplementedError(
            "ExecutionPolicy.DEGRADE is not implemented in Phase 1; "
            "use ExecutionPolicy.DROP."
        )
    if recovery != RecoveryPolicy.NEVER:
        raise NotImplementedError(
            f"Recovery policy {recovery!r} is not implemented in Phase 1."
        )

    def _make_policy(core_id: int) -> SchedulingPolicy:
        del core_id
        return DroppingEDFScheduler(eps=cfg.eps, recovery_policy=recovery)

    return _make_policy


def simulate(
    taskset: TaskSet,
    plan: SchedulePlan,
    scenario: ExecutionScenario,
    policy_factory: Callable[[int], SchedulingPolicy],
    cfg: SimConfig = SimConfig(),
) -> SimulationTrace:
    """Run an event-driven partitioned simulation over ``[0, horizon]``.

    Canonical event ordering at each timestamp ``t``:
    1. Advance running jobs across ``[prev_t, t]`` and update busy/idle totals.
    2. Complete jobs finishing at or before ``t + eps`` (before deadlines).
    3. Record deadline misses for incomplete jobs with ``abs_deadline <= t + eps``.
    4. Detect overruns and trigger mode transitions (``GLOBAL`` or ``PER_CORE``).
       Anomalous overruns where ``policy.check_overrun`` returns ``None`` are
       logged once as ``OVERRUN`` events with ``details["anomaly"] = True`` and
       allowed to execute to ``actual_exec_time`` (or deadline if aborted) so
       all trace execution invariants remain exact.
    5. Release jobs with ``release_time <= t + eps`` and ``release_time < horizon - eps``.
    6. Apply pending mode-change actions to active jobs on affected cores.
    7. Dispatch or preempt jobs on each core via ``policy.select_next``.

    Note: ``trace.mode_timeline`` tracks the global system mode (or
    ``max(core_mode.values())`` under ``ModeScope.PER_CORE``).
    """
    policy_kind = ExecutionPolicy(cfg.policy)
    scope = ModeScope(cfg.mode_scope)
    recovery = RecoveryPolicy(cfg.recovery_policy)
    eps = cfg.eps

    if policy_kind == ExecutionPolicy.DEGRADE:
        raise NotImplementedError(
            "ExecutionPolicy.DEGRADE is not implemented in Phase 1; "
            "use ExecutionPolicy.DROP."
        )
    if recovery != RecoveryPolicy.NEVER:
        raise NotImplementedError(
            f"Recovery policy {recovery!r} is not implemented in Phase 1."
        )
    if not math.isfinite(cfg.h_max) or cfg.h_max <= 0.0:
        raise ValueError(f"h_max must be finite and > 0, got {cfg.h_max!r}")
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError(f"eps must be finite and >= 0, got {eps!r}")
    if plan.policy != policy_kind:
        raise ValueError(
            f"plan.policy ({plan.policy}) does not match cfg.policy ({policy_kind})"
        )
    if not plan.partition.feasible:
        raise ValueError(
            "Cannot simulate infeasible partition: "
            f"{plan.partition.reason or 'unassigned tasks present'}"
        )

    assert_partition_invariants(taskset, plan.partition, policy=policy_kind, eps=eps)

    hyperperiod = compute_hyperperiod(taskset)
    horizon = min(float(hyperperiod), float(cfg.h_max))
    horizon_truncated = float(hyperperiod) > horizon + eps

    num_cores = taskset.num_cores
    core_ids = list(range(num_cores))
    task_map: dict[str, Task] = taskset.task_map()
    core_assignments: dict[int, tuple[str, ...]] = {
        assignment.core_id: tuple(t.task_id for t in assignment.tasks)
        for assignment in plan.partition.assignments
    }
    task_to_core: dict[str, int] = plan.partition.task_to_core()

    policies: dict[int, SchedulingPolicy] = {cid: policy_factory(cid) for cid in core_ids}
    core_mode: dict[int, SystemMode] = {cid: SystemMode.LO for cid in core_ids}
    running: dict[int, Job | None] = {cid: None for cid in core_ids}
    ready: dict[int, list[Job]] = {cid: [] for cid in core_ids}
    next_wakeup: dict[int, float | None] = {cid: None for cid in core_ids}
    core_busy_time: dict[int, float] = {cid: 0.0 for cid in core_ids}
    core_idle_time: dict[int, float] = {cid: 0.0 for cid in core_ids}

    next_release_idx: dict[str, int] = {t.task_id: 0 for t in taskset.tasks}
    anomaly_logged: set[tuple[str, float]] = set()
    jobs: list[Job] = []
    events: list[SimulationEvent] = []
    mode_timeline: list[tuple[float, SystemMode]] = [(0.0, SystemMode.LO)]

    # Deterministic task iteration order for reproducible event ordering
    ordered_tasks = sorted(taskset.tasks, key=lambda item: item.task_id)

    def _compute_next_time(now: float) -> float:
        next_t = horizon
        for task in ordered_tasks:
            rel_t = next_release_idx[task.task_id] * task.period
            if rel_t < horizon - eps and rel_t < next_t:
                next_t = rel_t

        for cid in core_ids:
            job = running[cid]
            if job is not None:
                rem_exec = max(0.0, job.actual_exec_time - job.executed_time)
                comp_t = now + rem_exec
                if comp_t < next_t:
                    next_t = comp_t

                if (
                    job.actual_exec_time > job.active_budget + eps
                    and (job.job_id, job.active_budget) not in anomaly_logged
                ):
                    rem_budget = max(0.0, job.active_budget - job.executed_time)
                    over_t = now + rem_budget
                    if over_t < next_t:
                        next_t = over_t

                if not job.deadline_missed and job.abs_deadline <= horizon + eps:
                    dl_t = min(horizon, job.abs_deadline)
                    if dl_t < next_t:
                        next_t = dl_t

            for rjob in ready[cid]:
                if not rjob.deadline_missed and rjob.abs_deadline <= horizon + eps:
                    dl_t = min(horizon, rjob.abs_deadline)
                    if dl_t < next_t:
                        next_t = dl_t

            wk = next_wakeup[cid]
            if wk is not None and wk <= horizon + eps:
                wk_t = max(now, wk)
                if wk_t < next_t:
                    next_t = wk_t

        if next_t > horizon - eps:
            return horizon
        if next_t < now:
            return now
        return next_t

    t = 0.0
    prev_t = 0.0

    while True:
        # 1. Advance running jobs across [prev_t, t]
        dt = t - prev_t
        if dt > 0.0:
            for cid in core_ids:
                job = running[cid]
                if job is not None:
                    job.executed_time += dt
                    if (
                        job.executed_time > job.actual_exec_time
                        and job.executed_time - job.actual_exec_time <= eps
                    ):
                        job.executed_time = job.actual_exec_time
                    core_busy_time[cid] += dt
                else:
                    core_idle_time[cid] += dt
        prev_t = t

        # 2. COMPLETE (before DEADLINE_MISS so finishing at deadline is on time)
        for cid in core_ids:
            job = running[cid]
            if job is not None and job.executed_time >= job.actual_exec_time - eps:
                job.executed_time = job.actual_exec_time
                job.status = JobStatus.COMPLETED
                job.completed_at = t
                events.append(
                    SimulationEvent(
                        time=t,
                        event_type=EventType.COMPLETE,
                        core_id=cid,
                        task_id=job.task_id,
                        job_id=job.job_id,
                        mode=core_mode[cid],
                    )
                )
                running[cid] = None

        # 3. DEADLINE_MISS
        for cid in core_ids:
            job = running[cid]
            if (
                job is not None
                and not job.deadline_missed
                and job.abs_deadline <= t + eps
            ):
                job.deadline_missed = True
                job.mode_at_deadline = core_mode[cid]
                aborted = bool(cfg.abort_on_miss)
                if aborted:
                    job.status = JobStatus.MISSED
                    running[cid] = None
                events.append(
                    SimulationEvent(
                        time=t,
                        event_type=EventType.DEADLINE_MISS,
                        core_id=cid,
                        task_id=job.task_id,
                        job_id=job.job_id,
                        mode=core_mode[cid],
                        details={"aborted": aborted},
                    )
                )

            remaining_ready: list[Job] = []
            for rjob in ready[cid]:
                if not rjob.deadline_missed and rjob.abs_deadline <= t + eps:
                    rjob.deadline_missed = True
                    rjob.mode_at_deadline = core_mode[cid]
                    aborted = bool(cfg.abort_on_miss)
                    if aborted:
                        rjob.status = JobStatus.MISSED
                    else:
                        remaining_ready.append(rjob)
                    events.append(
                        SimulationEvent(
                            time=t,
                            event_type=EventType.DEADLINE_MISS,
                            core_id=cid,
                            task_id=rjob.task_id,
                            job_id=rjob.job_id,
                            mode=core_mode[cid],
                            details={"aborted": aborted},
                        )
                    )
                else:
                    remaining_ready.append(rjob)
            ready[cid] = remaining_ready

        # 4. OVERRUN -> MODE_CHANGE
        triggered_by_core: dict[int, SystemMode] = {}
        for cid in core_ids:
            job = running[cid]
            if job is None:
                continue
            task = task_map[job.task_id]
            budget_key = (job.job_id, job.active_budget)
            if (
                job.executed_time < job.active_budget - eps
                or job.actual_exec_time <= job.active_budget + eps
                or budget_key in anomaly_logged
            ):
                continue

            req_mode = policies[cid].check_overrun(job, task, core_mode[cid], t)
            if req_mode is None:
                anomaly_logged.add(budget_key)
                events.append(
                    SimulationEvent(
                        time=t,
                        event_type=EventType.OVERRUN,
                        core_id=cid,
                        task_id=job.task_id,
                        job_id=job.job_id,
                        mode=core_mode[cid],
                        details={
                            "anomaly": True,
                            "budget": job.active_budget,
                            "executed_time": job.executed_time,
                            "actual_exec_time": job.actual_exec_time,
                            "escalated_to": None,
                        },
                    )
                )
            elif req_mode > core_mode[cid]:
                job.overrun_to = req_mode
                triggered_by_core[cid] = req_mode
                events.append(
                    SimulationEvent(
                        time=t,
                        event_type=EventType.OVERRUN,
                        core_id=cid,
                        task_id=job.task_id,
                        job_id=job.job_id,
                        mode=req_mode,
                        details={
                            "anomaly": False,
                            "from_mode": core_mode[cid].name,
                            "budget": job.active_budget,
                            "executed_time": job.executed_time,
                            "actual_exec_time": job.actual_exec_time,
                            "escalated_to": req_mode.name,
                        },
                    )
                )

        pending_mode_cores: dict[int, SystemMode] = {}
        if triggered_by_core:
            if scope == ModeScope.GLOBAL:
                old_global = mode_timeline[-1][1]
                new_global = max(old_global, max(triggered_by_core.values()))
                if new_global > old_global:
                    for cid in core_ids:
                        core_mode[cid] = new_global
                        pending_mode_cores[cid] = new_global
                    mode_timeline.append((t, new_global))
                    events.append(
                        SimulationEvent(
                            time=t,
                            event_type=EventType.MODE_CHANGE,
                            core_id=None,
                            mode=new_global,
                            details={
                                "scope": scope.value,
                                "from_mode": old_global.name,
                                "to_mode": new_global.name,
                                "trigger_cores": sorted(triggered_by_core),
                            },
                        )
                    )
            else:
                for cid in sorted(triggered_by_core):
                    old_m = core_mode[cid]
                    new_m = triggered_by_core[cid]
                    if new_m > old_m:
                        core_mode[cid] = new_m
                        pending_mode_cores[cid] = new_m
                        events.append(
                            SimulationEvent(
                                time=t,
                                event_type=EventType.MODE_CHANGE,
                                core_id=cid,
                                mode=new_m,
                                details={
                                    "scope": scope.value,
                                    "from_mode": old_m.name,
                                    "to_mode": new_m.name,
                                },
                            )
                        )
                new_max = max(core_mode.values())
                if new_max > mode_timeline[-1][1]:
                    mode_timeline.append((t, new_max))

        # 5. RELEASE (only strictly before horizon)
        at_horizon = t >= horizon - eps
        if not at_horizon:
            for task in ordered_tasks:
                idx = next_release_idx[task.task_id]
                rel_t = idx * task.period
                if rel_t <= t + eps and rel_t < horizon - eps:
                    next_release_idx[task.task_id] = idx + 1
                    cid = task_to_core[task.task_id]
                    actual = scenario.actual_exec_time(task.task_id, idx)
                    if not math.isfinite(actual) or actual < 0.0:
                        raise ValueError(
                            f"Invalid actual_exec_time {actual!r} for "
                            f"({task.task_id}, {idx})"
                        )
                    abs_dl = rel_t + task.deadline
                    job = Job(
                        job_id=f"{task.task_id}#{idx}",
                        task_id=task.task_id,
                        instance_index=idx,
                        criticality=task.criticality,
                        release_time=rel_t,
                        abs_deadline=abs_dl,
                        virtual_abs_deadline=plan.virtual_deadline(
                            task.task_id, core_mode[cid], abs_dl
                        ),
                        actual_exec_time=actual,
                    )
                    jobs.append(job)
                    events.append(
                        SimulationEvent(
                            time=t,
                            event_type=EventType.RELEASE,
                            core_id=cid,
                            task_id=task.task_id,
                            job_id=job.job_id,
                            mode=core_mode[cid],
                        )
                    )
                    policies[cid].on_release(job, task, core_mode[cid])
                    if job.status == JobStatus.DROPPED:
                        events.append(
                            SimulationEvent(
                                time=t,
                                event_type=EventType.DROP,
                                core_id=cid,
                                task_id=task.task_id,
                                job_id=job.job_id,
                                mode=core_mode[cid],
                                details={"reason": "ineligible_at_release"},
                            )
                        )
                    else:
                        ready[cid].append(job)

        # 6. Apply pending mode-change actions to active jobs on affected cores
        for cid, new_m in sorted(pending_mode_cores.items()):
            active_jobs: list[Job] = []
            if running[cid] is not None:
                active_jobs.append(running[cid])
            active_jobs.extend(ready[cid])
            if not active_jobs:
                continue

            actions = policies[cid].on_mode_change(new_m, active_jobs, task_map, t)
            dropped_ids = {j.job_id for j in actions.dropped_jobs}
            for djob in actions.dropped_jobs:
                events.append(
                    SimulationEvent(
                        time=t,
                        event_type=EventType.DROP,
                        core_id=cid,
                        task_id=djob.task_id,
                        job_id=djob.job_id,
                        mode=new_m,
                        details={"reason": "mode_change"},
                    )
                )
            if running[cid] is not None and running[cid].job_id in dropped_ids:
                running[cid] = None
            if dropped_ids:
                ready[cid] = [j for j in ready[cid] if j.job_id not in dropped_ids]

        if at_horizon:
            events.append(
                SimulationEvent(
                    time=horizon,
                    event_type=EventType.HORIZON,
                    core_id=None,
                    mode=max(core_mode.values()),
                    details={"truncated": horizon_truncated},
                )
            )
            break

        # 7. Dispatch / preempt on each core
        for cid in core_ids:
            if next_wakeup[cid] is not None and next_wakeup[cid] <= t + eps:
                next_wakeup[cid] = None

            candidates = list(ready[cid])
            if running[cid] is not None:
                candidates.append(running[cid])

            decision = policies[cid].select_next(candidates, core_mode[cid], t)
            next_wakeup[cid] = decision.next_wakeup
            chosen = decision.job

            if chosen is not None and chosen.status in _TERMINAL_STATUSES:
                raise RuntimeError(
                    f"Policy selected terminal job {chosen.job_id!r} "
                    f"with status {chosen.status}"
                )

            if chosen is running[cid]:
                if running[cid] is None and policies[cid].should_recover(
                    cid, ready[cid], core_mode[cid], t
                ):
                    raise NotImplementedError(
                        "Downward mode recovery is not implemented in Phase 1."
                    )
                continue

            if running[cid] is not None:
                prev_job = running[cid]
                prev_job.status = JobStatus.PREEMPTED
                events.append(
                    SimulationEvent(
                        time=t,
                        event_type=EventType.PREEMPT,
                        core_id=cid,
                        task_id=prev_job.task_id,
                        job_id=prev_job.job_id,
                        mode=core_mode[cid],
                    )
                )
                ready[cid].append(prev_job)
                running[cid] = None

            if chosen is not None:
                ready[cid] = [j for j in ready[cid] if j is not chosen]
                chosen.status = JobStatus.RUNNING
                running[cid] = chosen
                events.append(
                    SimulationEvent(
                        time=t,
                        event_type=EventType.START,
                        core_id=cid,
                        task_id=chosen.task_id,
                        job_id=chosen.job_id,
                        mode=core_mode[cid],
                    )
                )
            elif policies[cid].should_recover(cid, ready[cid], core_mode[cid], t):
                raise NotImplementedError(
                    "Downward mode recovery is not implemented in Phase 1."
                )

        t = _compute_next_time(t)

    return SimulationTrace(
        horizon=horizon,
        hyperperiod=hyperperiod,
        horizon_truncated=horizon_truncated,
        core_assignments=core_assignments,
        jobs=jobs,
        events=events,
        mode_timeline=mode_timeline,
        core_idle_time=core_idle_time,
        core_busy_time=core_busy_time,
    )
