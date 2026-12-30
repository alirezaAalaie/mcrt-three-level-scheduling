"""Priority-ordered Worst-Fit partitioned multiprocessor allocator."""

from __future__ import annotations

from mcrt.config import EPS, WorstFitMetric
from mcrt.models import (
    CoreAssignment,
    Criticality,
    ExecutionPolicy,
    PartitionResult,
    SystemMode,
    Task,
    TaskSet,
)
from mcrt.validation import effective_utilization


def _core_score(
    core_loads: dict[SystemMode, float],
    task: Task,
    metric: WorstFitMetric,
) -> float:
    if metric == WorstFitMetric.BOTTLENECK:
        return max(core_loads[m] for m in SystemMode)
    if metric == WorstFitMetric.CRITICALITY_MATCH:
        if task.criticality == Criticality.HC:
            return core_loads[SystemMode.HI]
        if task.criticality == Criticality.MC:
            return core_loads[SystemMode.MID]
        return core_loads[SystemMode.LO]
    if metric == WorstFitMetric.LO_ONLY:
        return core_loads[SystemMode.LO]
    raise ValueError(f"Unsupported Worst-Fit metric: {metric!r}")


def partition_worst_fit(
    taskset: TaskSet,
    policy: ExecutionPolicy = ExecutionPolicy.DROP,
    metric: WorstFitMetric = WorstFitMetric.BOTTLENECK,
) -> PartitionResult:
    """Assign tasks to cores via priority-ordered Worst-Fit Decreasing.

    Tasks are ordered strictly by ``HC -> MC -> LC``, then by descending
    bottleneck effective utilization across ``{LO, MID, HI}``, with tie-break
    ``(-1.0 / task.deadline, task.task_id)``.

    A core is eligible only if adding the task keeps its effective utilization
    ``<= 1.0 + EPS`` in all three operating modes simultaneously. Ties among
    eligible cores are broken by lowest ``core_id``.
    """
    policy = ExecutionPolicy(policy)
    metric = WorstFitMetric(metric)
    if taskset.num_cores < 1:
        raise ValueError(f"num_cores must be >= 1, got {taskset.num_cores}")

    for task in taskset.tasks:
        if task.period <= 0.0 or task.deadline <= 0.0:
            raise ValueError(
                f"Task {task.task_id!r} must have positive period and deadline"
            )

    def sort_key(task: Task) -> tuple[int, float, float, str]:
        bottleneck = max(task.effective_utilization(m, policy) for m in SystemMode)
        return (-int(task.criticality), -bottleneck, -1.0 / task.deadline, task.task_id)

    ordered_tasks = sorted(taskset.tasks, key=sort_key)

    core_tasks: list[list[Task]] = [[] for _ in range(taskset.num_cores)]
    core_loads: list[dict[SystemMode, float]] = [
        {m: 0.0 for m in SystemMode} for _ in range(taskset.num_cores)
    ]
    unassigned: list[Task] = []

    for task in ordered_tasks:
        task_u = {m: task.effective_utilization(m, policy) for m in SystemMode}
        eligible = [
            cid
            for cid in range(taskset.num_cores)
            if all(core_loads[cid][m] + task_u[m] <= 1.0 + EPS for m in SystemMode)
        ]
        if not eligible:
            unassigned.append(task)
            continue

        chosen = min(eligible, key=lambda cid: (_core_score(core_loads[cid], task, metric), cid))
        core_tasks[chosen].append(task)
        for m in SystemMode:
            core_loads[chosen][m] += task_u[m]

    assignments = tuple(
        CoreAssignment(
            core_id=cid,
            tasks=tuple(core_tasks[cid]),
            u_lo=effective_utilization(core_tasks[cid], SystemMode.LO, policy),
            u_mid=effective_utilization(core_tasks[cid], SystemMode.MID, policy),
            u_hi=effective_utilization(core_tasks[cid], SystemMode.HI, policy),
        )
        for cid in range(taskset.num_cores)
    )
    feasible = len(unassigned) == 0
    reason = (
        None
        if feasible
        else f"{len(unassigned)} task(s) could not be assigned without exceeding core capacity"
    )
    return PartitionResult(
        feasible=feasible,
        assignments=assignments,
        unassigned=tuple(unassigned),
        policy=policy,
        metric=metric.value,
        reason=reason,
    )
