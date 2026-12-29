"""Validation helpers and invariant checkers for tasks, partitions, and traces."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Iterable

from mcrt.config import EPS
from mcrt.models import (
    Criticality,
    EventType,
    ExecutionPolicy,
    JobStatus,
    PartitionResult,
    RecoveryPolicy,
    SimulationTrace,
    SystemMode,
    Task,
    TaskSet,
)


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def effective_wcet(
    task: Task,
    mode: SystemMode,
    policy: ExecutionPolicy = ExecutionPolicy.DROP,
) -> float:
    """Return the effective WCET demand of ``task`` in ``mode`` under ``policy``."""
    return task.effective_wcet(mode, policy)


def effective_utilization(
    tasks: Iterable[Task],
    mode: SystemMode,
    policy: ExecutionPolicy = ExecutionPolicy.DROP,
) -> float:
    """Return the total effective utilization of ``tasks`` in ``mode``."""
    return sum(task.effective_utilization(mode, policy) for task in tasks)


def validate_task(task: Task, eps: float = EPS) -> list[str]:
    """Validate a single task definition and return a list of error messages."""
    errors: list[str] = []
    label = f"task {task.task_id!r}"

    if not isinstance(task.task_id, str) or not task.task_id.strip():
        errors.append(f"{label}: task_id must be a non-empty string")
    if not isinstance(task.criticality, Criticality):
        errors.append(f"{label}: invalid criticality {task.criticality!r}")
        return errors

    for name in ("period", "deadline", "c_lo", "c_mid", "c_hi"):
        val = getattr(task, name)
        if not _is_finite_number(val):
            errors.append(f"{label}: {name} must be a finite number, got {val!r}")
    if errors:
        return errors

    if task.period <= 0.0:
        errors.append(f"{label}: period must be > 0, got {task.period}")
    if task.deadline <= 0.0:
        errors.append(f"{label}: deadline must be > 0, got {task.deadline}")
    if task.period > 0.0 and task.deadline > task.period + eps:
        errors.append(
            f"{label}: deadline ({task.deadline}) exceeds period ({task.period})"
        )

    if task.c_lo <= 0.0:
        errors.append(f"{label}: c_lo must be > 0, got {task.c_lo}")
    if task.c_mid < 0.0:
        errors.append(f"{label}: c_mid must be >= 0, got {task.c_mid}")
    if task.c_hi < 0.0:
        errors.append(f"{label}: c_hi must be >= 0, got {task.c_hi}")

    if task.c_lo > task.c_mid + eps:
        errors.append(f"{label}: c_lo ({task.c_lo}) exceeds c_mid ({task.c_mid})")
    if task.c_mid > task.c_hi + eps:
        errors.append(f"{label}: c_mid ({task.c_mid}) exceeds c_hi ({task.c_hi})")
    if task.deadline > 0.0 and task.c_hi > task.deadline + eps:
        errors.append(f"{label}: c_hi ({task.c_hi}) exceeds deadline ({task.deadline})")

    if task.criticality == Criticality.LC:
        if abs(task.c_mid - task.c_lo) > eps:
            errors.append(
                f"{label}: LC task must have c_mid == c_lo "
                f"({task.c_mid} != {task.c_lo})"
            )
        if abs(task.c_hi - task.c_lo) > eps:
            errors.append(
                f"{label}: LC task must have c_hi == c_lo "
                f"({task.c_hi} != {task.c_lo})"
            )
    elif task.criticality == Criticality.MC:
        if abs(task.c_hi - task.c_mid) > eps:
            errors.append(
                f"{label}: MC task must have c_hi == c_mid "
                f"({task.c_hi} != {task.c_mid})"
            )

    if task.c_deg_mid is not None:
        if not _is_finite_number(task.c_deg_mid) or task.c_deg_mid < 0.0:
            errors.append(
                f"{label}: c_deg_mid must be finite and >= 0, got {task.c_deg_mid!r}"
            )
        else:
            upper = task.c_lo if task.criticality == Criticality.LC else task.c_mid
            if task.c_deg_mid > upper + eps:
                errors.append(
                    f"{label}: c_deg_mid ({task.c_deg_mid}) exceeds {upper}"
                )

    if task.c_deg_hi is not None:
        if not _is_finite_number(task.c_deg_hi) or task.c_deg_hi < 0.0:
            errors.append(
                f"{label}: c_deg_hi must be finite and >= 0, got {task.c_deg_hi!r}"
            )
        else:
            if task.criticality == Criticality.LC:
                upper = task.c_lo
            elif task.criticality == Criticality.MC:
                upper = task.c_mid
            else:
                upper = task.c_hi
            if task.c_deg_hi > upper + eps:
                errors.append(
                    f"{label}: c_deg_hi ({task.c_deg_hi}) exceeds {upper}"
                )
            if (
                task.criticality == Criticality.LC
                and task.c_deg_mid is not None
                and _is_finite_number(task.c_deg_mid)
                and task.c_deg_hi > task.c_deg_mid + eps
            ):
                errors.append(
                    f"{label}: LC c_deg_hi ({task.c_deg_hi}) exceeds "
                    f"c_deg_mid ({task.c_deg_mid})"
                )

    return errors


def validate_task_set(taskset: TaskSet, eps: float = EPS) -> list[str]:
    """Validate a ``TaskSet`` and return a list of error messages."""
    errors: list[str] = []
    if not isinstance(taskset.num_cores, int) or isinstance(taskset.num_cores, bool) or taskset.num_cores < 1:
        errors.append(f"num_cores must be an integer >= 1, got {taskset.num_cores!r}")

    seen_ids: set[str] = set()
    for task in taskset.tasks:
        if task.task_id in seen_ids:
            errors.append(f"duplicate task_id: {task.task_id!r}")
        else:
            seen_ids.add(task.task_id)
        errors.extend(validate_task(task, eps=eps))
    return errors


def validate_partition(
    taskset: TaskSet,
    partition: PartitionResult,
    policy: ExecutionPolicy = ExecutionPolicy.DROP,
    eps: float = EPS,
) -> list[str]:
    """Validate a ``PartitionResult`` against ``taskset`` and ``policy``."""
    errors: list[str] = []
    if partition.policy != policy:
        errors.append(
            f"partition policy ({partition.policy}) does not match expected ({policy})"
        )

    expected_cores = set(range(taskset.num_cores))
    seen_cores: set[int] = set()
    task_map = taskset.task_map()
    seen_tasks: dict[str, str] = {}

    for assignment in partition.assignments:
        cid = assignment.core_id
        if cid in seen_cores:
            errors.append(f"duplicate core_id in assignments: {cid}")
        seen_cores.add(cid)
        if cid not in expected_cores:
            errors.append(f"unexpected core_id in assignments: {cid}")

        for task in assignment.tasks:
            if task.task_id not in task_map:
                errors.append(f"core {cid}: unknown task {task.task_id!r}")
            elif task != task_map[task.task_id]:
                errors.append(
                    f"core {cid}: task {task.task_id!r} differs from taskset definition"
                )
            if task.task_id in seen_tasks:
                errors.append(
                    f"task {task.task_id!r} appears multiple times "
                    f"({seen_tasks[task.task_id]} and core {cid})"
                )
            else:
                seen_tasks[task.task_id] = f"core {cid}"

        for mode in SystemMode:
            stored = assignment.utilization_for_mode(mode)
            recomputed = effective_utilization(assignment.tasks, mode, policy)
            if not _is_finite_number(stored):
                errors.append(
                    f"core {cid}: stored utilization for mode {mode.name} "
                    f"is not finite: {stored!r}"
                )
            elif abs(stored - recomputed) > eps:
                errors.append(
                    f"core {cid}: stored utilization for mode {mode.name} "
                    f"({stored:.12g}) != recomputed ({recomputed:.12g})"
                )
            if recomputed > 1.0 + eps:
                errors.append(
                    f"core {cid}: effective utilization in mode {mode.name} "
                    f"({recomputed:.12g}) exceeds capacity 1.0"
                )

    missing_cores = sorted(expected_cores - seen_cores)
    if missing_cores:
        errors.append(f"missing core assignments for core_id(s): {missing_cores}")

    for task in partition.unassigned:
        if task.task_id not in task_map:
            errors.append(f"unassigned: unknown task {task.task_id!r}")
        elif task != task_map[task.task_id]:
            errors.append(
                f"unassigned: task {task.task_id!r} differs from taskset definition"
            )
        if task.task_id in seen_tasks:
            errors.append(
                f"task {task.task_id!r} appears multiple times "
                f"({seen_tasks[task.task_id]} and unassigned)"
            )
        else:
            seen_tasks[task.task_id] = "unassigned"

    missing_tasks = sorted(set(task_map) - set(seen_tasks))
    if missing_tasks:
        errors.append(f"tasks missing from partition result: {missing_tasks}")

    expected_feasible = len(partition.unassigned) == 0
    if partition.feasible != expected_feasible:
        errors.append(
            f"partition.feasible ({partition.feasible}) inconsistent with "
            f"unassigned count ({len(partition.unassigned)})"
        )

    return errors


def assert_partition_invariants(
    taskset: TaskSet,
    partition: PartitionResult,
    policy: ExecutionPolicy = ExecutionPolicy.DROP,
    eps: float = EPS,
) -> None:
    """Raise ``ValueError`` if any partition invariant is violated."""
    errors = validate_partition(taskset, partition, policy=policy, eps=eps)
    if errors:
        raise ValueError("Partition invariant violation(s):\n- " + "\n- ".join(errors))


def _collapse_mode_timeline(
    mode_timeline: list[tuple[float, SystemMode]],
) -> tuple[list[float], list[SystemMode]]:
    """Collapse simultaneous transitions to the latest mode at each timestamp."""
    times: list[float] = []
    modes: list[SystemMode] = []
    for t, mode in mode_timeline:
        if times and abs(t - times[-1]) == 0.0:
            modes[-1] = mode
        else:
            times.append(t)
            modes.append(mode)
    return times, modes


def _modes_at_instant(
    mode_timeline: list[tuple[float, SystemMode]],
    t: float,
    eps: float,
) -> set[SystemMode]:
    """Return modes active immediately before, at, or after timestamp ``t``."""
    modes: set[SystemMode] = set()
    prev_mode: SystemMode | None = None
    for entry_t, entry_mode in mode_timeline:
        if entry_t < t - eps:
            prev_mode = entry_mode
        elif entry_t <= t + eps:
            if prev_mode is not None:
                modes.add(prev_mode)
            modes.add(entry_mode)
            prev_mode = entry_mode
        else:
            break
    if not modes and prev_mode is not None:
        modes.add(prev_mode)
    return modes


def _iter_mode_slices(
    start: float,
    end: float,
    times: list[float],
    modes: list[SystemMode],
    eps: float,
) -> Iterable[tuple[float, float, SystemMode]]:
    """Split ``[start, end]`` across mode transitions into constant-mode slices."""
    if not times or end - start <= eps:
        return
    cursor = start
    idx = bisect_right(times, start + eps) - 1
    if idx < 0:
        idx = 0
    while cursor < end - eps:
        next_transition = times[idx + 1] if idx + 1 < len(times) else end
        slice_end = min(end, next_transition)
        if slice_end - cursor > eps:
            yield cursor, slice_end, modes[idx]
        if next_transition >= end - eps:
            break
        cursor = slice_end
        idx += 1


def validate_trace(
    taskset: TaskSet,
    trace: SimulationTrace,
    policy: ExecutionPolicy = ExecutionPolicy.DROP,
    recovery: RecoveryPolicy = RecoveryPolicy.NEVER,
    eps: float = EPS,
) -> list[str]:
    """Validate invariants on a completed ``SimulationTrace``.

    Expected event conventions:
    - Timestamps are finite, non-decreasing, and in ``[0, trace.horizon]``.
    - ``START`` opens an execution interval for ``job_id`` on ``core_id``.
    - ``PREEMPT`` and ``COMPLETE`` close the active interval on ``core_id``
      and must match the currently running ``job_id``.
    - ``DROP`` closes the active interval only if ``job_id`` is currently
      running on ``core_id``.
    - ``DEADLINE_MISS`` closes the active interval if ``job_id`` is currently
      running on ``core_id`` unless ``details.get("aborted") is False``.
    - If ``RELEASE`` events are recorded, their count and job IDs are checked
      against ``trace.jobs``.
    """
    errors: list[str] = []

    if not _is_finite_number(trace.horizon) or trace.horizon < 0.0:
        errors.append(f"trace.horizon must be finite and >= 0, got {trace.horizon!r}")
        return errors

    task_map = taskset.task_map()
    expected_cores = set(range(taskset.num_cores))

    # 1. Core assignment checks
    assignment_cores = set(trace.core_assignments)
    if assignment_cores != expected_cores:
        errors.append(
            f"trace.core_assignments keys {sorted(assignment_cores)} != "
            f"expected {sorted(expected_cores)}"
        )

    task_to_core: dict[str, int] = {}
    for cid, task_ids in trace.core_assignments.items():
        for tid in task_ids:
            if tid not in task_map:
                errors.append(f"core_assignments[{cid}]: unknown task {tid!r}")
            if tid in task_to_core:
                errors.append(
                    f"task {tid!r} assigned to multiple cores in trace "
                    f"({task_to_core[tid]} and {cid})"
                )
            else:
                task_to_core[tid] = cid

    missing_assigned = sorted(set(task_map) - set(task_to_core))
    if missing_assigned:
        errors.append(f"tasks missing from trace.core_assignments: {missing_assigned}")

    # 2. Mode timeline checks
    if not trace.mode_timeline:
        errors.append("trace.mode_timeline must not be empty")
    else:
        first_t, first_mode = trace.mode_timeline[0]
        if not _is_finite_number(first_t) or abs(first_t) > eps:
            errors.append(
                f"trace.mode_timeline must start at time 0.0, got {first_t!r}"
            )
        if not isinstance(first_mode, SystemMode):
            errors.append(f"invalid initial mode in mode_timeline: {first_mode!r}")

        prev_t = first_t
        prev_m = first_mode
        for idx, (entry_t, entry_mode) in enumerate(trace.mode_timeline):
            if not _is_finite_number(entry_t):
                errors.append(f"mode_timeline[{idx}]: non-finite time {entry_t!r}")
                continue
            if entry_t < -eps or entry_t > trace.horizon + eps:
                errors.append(
                    f"mode_timeline[{idx}]: time {entry_t} outside [0, {trace.horizon}]"
                )
            if idx > 0 and entry_t < prev_t - eps:
                errors.append(
                    f"mode_timeline[{idx}]: time {entry_t} precedes {prev_t}"
                )
            if not isinstance(entry_mode, SystemMode):
                errors.append(
                    f"mode_timeline[{idx}]: invalid mode {entry_mode!r}"
                )
                continue
            if (
                idx > 0
                and recovery == RecoveryPolicy.NEVER
                and isinstance(prev_m, SystemMode)
                and entry_mode < prev_m
            ):
                errors.append(
                    f"mode_timeline[{idx}]: mode decreased from {prev_m.name} "
                    f"to {entry_mode.name} under RecoveryPolicy.NEVER"
                )
            prev_t = entry_t
            prev_m = entry_mode

    collapsed_times, collapsed_modes = (
        _collapse_mode_timeline(trace.mode_timeline)
        if trace.mode_timeline and all(_is_finite_number(t) and isinstance(m, SystemMode) for t, m in trace.mode_timeline)
        else ([], [])
    )

    # 3. Job checks and accounting
    jobs_by_id: dict[str, object] = {}
    counts = {"completed": 0, "dropped": 0, "missed": 0, "active": 0}
    for job in trace.jobs:
        if job.job_id in jobs_by_id:
            errors.append(f"duplicate job_id in trace.jobs: {job.job_id!r}")
            continue
        jobs_by_id[job.job_id] = job

        task = task_map.get(job.task_id)
        if task is None:
            errors.append(f"job {job.job_id!r}: unknown task_id {job.task_id!r}")
            continue

        if job.criticality != task.criticality:
            errors.append(
                f"job {job.job_id!r}: criticality {job.criticality!r} != "
                f"task criticality {task.criticality!r}"
            )
        if not _is_finite_number(job.release_time) or job.release_time < -eps or job.release_time > trace.horizon + eps:
            errors.append(
                f"job {job.job_id!r}: release_time {job.release_time} outside "
                f"[0, {trace.horizon}]"
            )
        if not _is_finite_number(job.abs_deadline):
            errors.append(f"job {job.job_id!r}: non-finite abs_deadline")
        elif _is_finite_number(job.release_time):
            expected_dl = job.release_time + task.deadline
            if abs(job.abs_deadline - expected_dl) > eps:
                errors.append(
                    f"job {job.job_id!r}: abs_deadline ({job.abs_deadline}) != "
                    f"release_time + deadline ({expected_dl})"
                )

        if not _is_finite_number(job.actual_exec_time) or job.actual_exec_time < -eps:
            errors.append(
                f"job {job.job_id!r}: invalid actual_exec_time {job.actual_exec_time!r}"
            )
        if not _is_finite_number(job.executed_time):
            errors.append(f"job {job.job_id!r}: non-finite executed_time")
        elif job.executed_time < -eps or job.executed_time > job.actual_exec_time + eps:
            errors.append(
                f"job {job.job_id!r}: executed_time ({job.executed_time}) outside "
                f"[0, {job.actual_exec_time}]"
            )

        if not isinstance(job.mode_at_release, SystemMode):
            errors.append(
                f"job {job.job_id!r}: invalid mode_at_release {job.mode_at_release!r}"
            )
        if job.mode_at_deadline is not None:
            if not isinstance(job.mode_at_deadline, SystemMode):
                errors.append(
                    f"job {job.job_id!r}: invalid mode_at_deadline {job.mode_at_deadline!r}"
                )
            elif collapsed_times and job.abs_deadline <= trace.horizon + eps:
                valid_modes = _modes_at_instant(
                    trace.mode_timeline, job.abs_deadline, eps
                )
                if valid_modes and job.mode_at_deadline not in valid_modes:
                    errors.append(
                        f"job {job.job_id!r}: mode_at_deadline "
                        f"({job.mode_at_deadline.name}) inconsistent with mode_timeline "
                        f"at t={job.abs_deadline}"
                    )

        if job.status == JobStatus.COMPLETED:
            counts["completed"] += 1
            if job.completed_at is None or not _is_finite_number(job.completed_at):
                errors.append(
                    f"job {job.job_id!r}: COMPLETED job missing valid completed_at"
                )
            else:
                if job.completed_at < job.release_time - eps or job.completed_at > trace.horizon + eps:
                    errors.append(
                        f"job {job.job_id!r}: completed_at ({job.completed_at}) outside "
                        f"[{job.release_time}, {trace.horizon}]"
                    )
                if not job.deadline_missed and job.completed_at > job.abs_deadline + eps:
                    errors.append(
                        f"job {job.job_id!r}: completed_at ({job.completed_at}) exceeds "
                        f"abs_deadline ({job.abs_deadline}) without deadline_missed=True"
                    )
            if abs(job.executed_time - job.actual_exec_time) > eps:
                errors.append(
                    f"job {job.job_id!r}: COMPLETED executed_time ({job.executed_time}) "
                    f"!= actual_exec_time ({job.actual_exec_time})"
                )
        elif job.status == JobStatus.DROPPED:
            counts["dropped"] += 1
            if job.dropped_at is None or not _is_finite_number(job.dropped_at):
                errors.append(
                    f"job {job.job_id!r}: DROPPED job missing valid dropped_at"
                )
            elif job.dropped_at < job.release_time - eps or job.dropped_at > trace.horizon + eps:
                errors.append(
                    f"job {job.job_id!r}: dropped_at ({job.dropped_at}) outside "
                    f"[{job.release_time}, {trace.horizon}]"
                )
        elif job.status == JobStatus.MISSED:
            counts["missed"] += 1
            if not job.deadline_missed:
                errors.append(
                    f"job {job.job_id!r}: MISSED status requires deadline_missed=True"
                )
            if job.abs_deadline > trace.horizon + eps:
                errors.append(
                    f"job {job.job_id!r}: MISSED job has abs_deadline "
                    f"({job.abs_deadline}) > horizon ({trace.horizon})"
                )
            if job.mode_at_deadline is None:
                errors.append(
                    f"job {job.job_id!r}: MISSED job missing mode_at_deadline"
                )
        elif job.status in (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.PREEMPTED):
            counts["active"] += 1
        else:
            errors.append(f"job {job.job_id!r}: unknown status {job.status!r}")

        if job.deadline_missed and job.abs_deadline > trace.horizon + eps:
            errors.append(
                f"job {job.job_id!r}: deadline_missed=True but abs_deadline "
                f"({job.abs_deadline}) > horizon ({trace.horizon})"
            )

    total_accounted = sum(counts.values())
    if total_accounted != len(trace.jobs):
        errors.append(
            f"job accounting mismatch: accounted={total_accounted} != "
            f"spawned={len(trace.jobs)}"
        )

    # 4. Event stream & execution interval checks
    running_on_core: dict[int, tuple[str, str, float]] = {}
    intervals: list[tuple[int, str, str, float, float]] = []
    dropped_times: dict[str, float] = {}
    release_ids: list[str] = []
    prev_event_time: float | None = None

    for idx, event in enumerate(trace.events):
        if not _is_finite_number(event.time):
            errors.append(f"event[{idx}]: non-finite timestamp {event.time!r}")
            continue
        if event.time < -eps or event.time > trace.horizon + eps:
            errors.append(
                f"event[{idx}]: timestamp {event.time} outside [0, {trace.horizon}]"
            )
        if prev_event_time is not None and event.time < prev_event_time - eps:
            errors.append(
                f"event[{idx}]: timestamp {event.time} precedes previous {prev_event_time}"
            )
        prev_event_time = event.time

        if event.event_type == EventType.RELEASE:
            if event.job_id is None:
                errors.append(f"event[{idx}]: RELEASE event missing job_id")
            else:
                release_ids.append(event.job_id)
            continue

        if event.event_type == EventType.START:
            cid = event.core_id
            tid = event.task_id
            jid = event.job_id
            if cid is None or cid not in expected_cores:
                errors.append(f"event[{idx}]: START has invalid core_id {cid!r}")
                continue
            if tid is None or jid is None:
                errors.append(f"event[{idx}]: START missing task_id or job_id")
                continue
            if tid not in task_map:
                errors.append(f"event[{idx}]: START references unknown task {tid!r}")
            elif task_to_core.get(tid) != cid:
                errors.append(
                    f"event[{idx}]: task {tid!r} started on core {cid}, "
                    f"assigned to core {task_to_core.get(tid)}"
                )
            if jid in dropped_times:
                errors.append(
                    f"event[{idx}]: dropped job {jid!r} started at t={event.time} "
                    f"after drop at t={dropped_times[jid]}"
                )
            if cid in running_on_core:
                active_jid, _, active_start = running_on_core[cid]
                errors.append(
                    f"event[{idx}]: overlapping START for job {jid!r} on core {cid} "
                    f"at t={event.time} while {active_jid!r} running since {active_start}"
                )
                continue
            running_on_core[cid] = (jid, tid, event.time)
            continue

        if event.event_type in (EventType.PREEMPT, EventType.COMPLETE):
            cid = event.core_id
            jid = event.job_id
            if cid is None or cid not in expected_cores:
                errors.append(
                    f"event[{idx}]: {event.event_type.name} has invalid core_id {cid!r}"
                )
                continue
            if cid not in running_on_core:
                errors.append(
                    f"event[{idx}]: {event.event_type.name} for job {jid!r} on idle "
                    f"core {cid} at t={event.time}"
                )
                continue
            active_jid, active_tid, active_start = running_on_core[cid]
            if jid != active_jid:
                errors.append(
                    f"event[{idx}]: {event.event_type.name} for job {jid!r} on core "
                    f"{cid} does not match running job {active_jid!r}"
                )
                continue
            intervals.append((cid, active_tid, active_jid, active_start, event.time))
            del running_on_core[cid]
            continue

        if event.event_type == EventType.DROP:
            jid = event.job_id
            if jid is not None:
                dropped_times.setdefault(jid, event.time)
            cid = event.core_id
            if cid is not None and cid in running_on_core:
                active_jid, active_tid, active_start = running_on_core[cid]
                if jid == active_jid:
                    intervals.append((cid, active_tid, active_jid, active_start, event.time))
                    del running_on_core[cid]
            continue

        if event.event_type == EventType.DEADLINE_MISS:
            if event.details.get("aborted", True):
                cid = event.core_id
                jid = event.job_id
                if cid is not None and cid in running_on_core:
                    active_jid, active_tid, active_start = running_on_core[cid]
                    if jid == active_jid:
                        intervals.append(
                            (cid, active_tid, active_jid, active_start, event.time)
                        )
                        del running_on_core[cid]
            continue

    # Close intervals still active at horizon
    for cid, (active_jid, active_tid, active_start) in running_on_core.items():
        intervals.append((cid, active_tid, active_jid, active_start, trace.horizon))

    if release_ids:
        if len(release_ids) != len(trace.jobs):
            errors.append(
                f"RELEASE event count ({len(release_ids)}) != job count ({len(trace.jobs)})"
            )
        elif set(release_ids) != set(jobs_by_id):
            errors.append("RELEASE event job_ids do not match trace.jobs")

    # 5. Interval, busy/idle, and post-drop execution checks
    busy_from_events = {cid: 0.0 for cid in expected_cores}
    exec_by_job: dict[str, float] = {}

    for cid, tid, jid, start, end in intervals:
        if end < start - eps:
            errors.append(
                f"negative execution interval on core {cid} for job {jid!r}: "
                f"[{start}, {end}]"
            )
            continue
        duration = max(0.0, end - start)
        busy_from_events[cid] += duration
        exec_by_job[jid] = exec_by_job.get(jid, 0.0) + duration

        if jid in dropped_times and end > dropped_times[jid] + eps:
            errors.append(
                f"job {jid!r} executed during [{start}, {end}] past drop time "
                f"{dropped_times[jid]}"
            )

        if policy == ExecutionPolicy.DROP and collapsed_times and tid in task_map:
            crit = task_map[tid].criticality
            for s_start, s_end, active_mode in _iter_mode_slices(
                start, end, collapsed_times, collapsed_modes, eps
            ):
                if crit == Criticality.LC and active_mode >= SystemMode.MID:
                    errors.append(
                        f"LC job {jid!r} executed during [{s_start}, {s_end}] in "
                        f"mode {active_mode.name} under ExecutionPolicy.DROP"
                    )
                elif crit == Criticality.MC and active_mode >= SystemMode.HI:
                    errors.append(
                        f"MC job {jid!r} executed during [{s_start}, {s_end}] in "
                        f"mode {active_mode.name} under ExecutionPolicy.DROP"
                    )

    if set(trace.core_busy_time) != expected_cores:
        errors.append(
            f"trace.core_busy_time keys {sorted(trace.core_busy_time)} != "
            f"expected {sorted(expected_cores)}"
        )
    if set(trace.core_idle_time) != expected_cores:
        errors.append(
            f"trace.core_idle_time keys {sorted(trace.core_idle_time)} != "
            f"expected {sorted(expected_cores)}"
        )

    for cid in sorted(expected_cores):
        busy = trace.core_busy_time.get(cid)
        idle = trace.core_idle_time.get(cid)
        if busy is None or idle is None:
            continue
        if not _is_finite_number(busy) or busy < -eps:
            errors.append(f"core {cid}: invalid core_busy_time {busy!r}")
        if not _is_finite_number(idle) or idle < -eps:
            errors.append(f"core {cid}: invalid core_idle_time {idle!r}")
        if _is_finite_number(busy) and _is_finite_number(idle):
            if abs((busy + idle) - trace.horizon) > eps:
                errors.append(
                    f"core {cid}: busy ({busy}) + idle ({idle}) != horizon "
                    f"({trace.horizon})"
                )
            if abs(busy - busy_from_events[cid]) > eps:
                errors.append(
                    f"core {cid}: core_busy_time ({busy}) != event interval sum "
                    f"({busy_from_events[cid]})"
                )

    for job in trace.jobs:
        if _is_finite_number(job.executed_time):
            event_exec = exec_by_job.get(job.job_id, 0.0)
            if abs(event_exec - job.executed_time) > eps:
                errors.append(
                    f"job {job.job_id!r}: event execution sum "
                    f"({event_exec}) != executed_time ({job.executed_time})"
                )

    return errors


def assert_trace_invariants(
    taskset: TaskSet,
    trace: SimulationTrace,
    policy: ExecutionPolicy = ExecutionPolicy.DROP,
    recovery: RecoveryPolicy = RecoveryPolicy.NEVER,
    eps: float = EPS,
) -> None:
    """Raise ``ValueError`` if any simulation trace invariant is violated."""
    errors = validate_trace(
        taskset, trace, policy=policy, recovery=recovery, eps=eps
    )
    if errors:
        raise ValueError("Trace invariant violation(s):\n- " + "\n- ".join(errors))
