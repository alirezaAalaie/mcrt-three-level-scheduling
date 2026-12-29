"""Schedule plan construction (Phase 1 DROP passthrough)."""

from __future__ import annotations

from mcrt.models import ExecutionPolicy, PartitionResult, SchedulePlan, TaskSet


def build_schedule_plan(
    taskset: TaskSet,
    partition: PartitionResult,
    policy: ExecutionPolicy = ExecutionPolicy.DROP,
) -> SchedulePlan:
    """Build a ``SchedulePlan`` from a taskset and partition result.

    Phase 1 supports only ``ExecutionPolicy.DROP`` as a passthrough plan with
    ``tolerance_limit=None`` and empty ``virtual_deadlines``. Infeasible
    partitions are preserved unchanged so callers can inspect or report them.
    """
    del taskset
    policy = ExecutionPolicy(policy)
    if policy == ExecutionPolicy.DEGRADE:
        raise NotImplementedError(
            "ExecutionPolicy.DEGRADE (Tolerance Limit and Virtual Deadlines) "
            "is not implemented in Phase 1; use ExecutionPolicy.DROP."
        )
    if partition.policy != policy:
        raise ValueError(
            f"Partition policy ({partition.policy}) does not match "
            f"requested plan policy ({policy})"
        )
    return SchedulePlan(
        partition=partition,
        policy=policy,
        tolerance_limit=None,
        virtual_deadlines={},
    )
