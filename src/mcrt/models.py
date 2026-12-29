"""Shared data models, enums, and protocols for three-level MC scheduling."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Any, Protocol


class Criticality(IntEnum):
    """Task criticality level ordered from lowest (LC) to highest (HC)."""

    LC = 0
    MC = 1
    HC = 2


class SystemMode(IntEnum):
    """Operating mode ordered from lowest (LO) to highest (HI)."""

    LO = 0
    MID = 1
    HI = 2


class ExecutionPolicy(StrEnum):
    """Policy governing lower-criticality tasks after a mode escalation."""

    DROP = "drop"
    DEGRADE = "degrade"


class ModeScope(StrEnum):
    """Scope of mode transitions in a multiprocessor system."""

    GLOBAL = "global"
    PER_CORE = "per_core"


class RecoveryPolicy(StrEnum):
    """Policy controlling downward mode recovery."""

    NEVER = "never"
    ON_IDLE = "on_idle"


class JobStatus(StrEnum):
    """Lifecycle state of a released job."""

    PENDING = "pending"
    RUNNING = "running"
    PREEMPTED = "preempted"
    COMPLETED = "completed"
    DROPPED = "dropped"
    MISSED = "missed"


class EventType(StrEnum):
    """Discrete-event types recorded in a SimulationTrace."""

    RELEASE = "release"
    START = "start"
    PREEMPT = "preempt"
    COMPLETE = "complete"
    OVERRUN = "overrun"
    MODE_CHANGE = "mode_change"
    DROP = "drop"
    DEGRADE = "degrade"
    DEADLINE_MISS = "deadline_miss"
    RECOVER = "recover"
    HORIZON = "horizon"


@dataclass(frozen=True)
class Task:
    """Periodic three-level mixed-criticality task definition.

    Degraded WCET budgets (``c_deg_mid``, ``c_deg_hi``) are kept separate from
    the nominal budgets (``c_lo``, ``c_mid``, ``c_hi``) for Phase 2 support.
    """

    task_id: str
    criticality: Criticality
    period: float
    deadline: float
    c_lo: float
    c_mid: float
    c_hi: float
    c_deg_mid: float | None = None
    c_deg_hi: float | None = None

    def wcet(self, mode: SystemMode) -> float:
        """Return the nominal WCET estimate for ``mode``."""
        if mode == SystemMode.LO:
            return self.c_lo
        if mode == SystemMode.MID:
            return self.c_mid
        if mode == SystemMode.HI:
            return self.c_hi
        raise ValueError(f"Unsupported system mode: {mode!r}")

    def utilization(self, mode: SystemMode) -> float:
        """Return the nominal utilization ``wcet(mode) / period``."""
        return self.wcet(mode) / self.period

    def effective_wcet(
        self,
        mode: SystemMode,
        policy: ExecutionPolicy = ExecutionPolicy.DROP,
    ) -> float:
        """Return the active WCET demand in ``mode`` under ``policy``."""
        if mode == SystemMode.LO:
            return self.c_lo
        if mode == SystemMode.MID:
            if self.criticality == Criticality.LC:
                if policy == ExecutionPolicy.DROP:
                    return 0.0
                if policy == ExecutionPolicy.DEGRADE:
                    return self.c_deg_mid if self.c_deg_mid is not None else 0.0
                raise ValueError(f"Unsupported execution policy: {policy!r}")
            return self.c_mid
        if mode == SystemMode.HI:
            if self.criticality == Criticality.LC:
                if policy == ExecutionPolicy.DROP:
                    return 0.0
                if policy == ExecutionPolicy.DEGRADE:
                    return self.c_deg_hi if self.c_deg_hi is not None else 0.0
                raise ValueError(f"Unsupported execution policy: {policy!r}")
            if self.criticality == Criticality.MC:
                if policy == ExecutionPolicy.DROP:
                    return 0.0
                if policy == ExecutionPolicy.DEGRADE:
                    return self.c_deg_hi if self.c_deg_hi is not None else 0.0
                raise ValueError(f"Unsupported execution policy: {policy!r}")
            return self.c_hi
        raise ValueError(f"Unsupported system mode: {mode!r}")

    def effective_utilization(
        self,
        mode: SystemMode,
        policy: ExecutionPolicy = ExecutionPolicy.DROP,
    ) -> float:
        """Return the effective utilization in ``mode`` under ``policy``."""
        return self.effective_wcet(mode, policy) / self.period


@dataclass(frozen=True)
class TaskSet:
    """Collection of tasks targeting a homogeneous multiprocessor platform."""

    tasks: tuple[Task, ...]
    num_cores: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tasks", tuple(self.tasks))

    def __len__(self) -> int:
        return len(self.tasks)

    def task_map(self) -> dict[str, Task]:
        """Return a mapping from ``task_id`` to ``Task``."""
        return {task.task_id: task for task in self.tasks}


@dataclass(frozen=True)
class CoreAssignment:
    """Tasks assigned to a single core along with effective mode utilizations."""

    core_id: int
    tasks: tuple[Task, ...]
    u_lo: float
    u_mid: float
    u_hi: float

    @property
    def bottleneck_u(self) -> float:
        """Return the maximum effective utilization across all operating modes."""
        return max(self.u_lo, self.u_mid, self.u_hi)

    def utilization_for_mode(self, mode: SystemMode) -> float:
        """Return the stored effective utilization for ``mode``."""
        if mode == SystemMode.LO:
            return self.u_lo
        if mode == SystemMode.MID:
            return self.u_mid
        if mode == SystemMode.HI:
            return self.u_hi
        raise ValueError(f"Unsupported system mode: {mode!r}")


@dataclass(frozen=True)
class PartitionResult:
    """Outcome of offline task-to-core partitioning."""

    feasible: bool
    assignments: tuple[CoreAssignment, ...]
    unassigned: tuple[Task, ...]
    policy: ExecutionPolicy
    metric: str
    reason: str | None = None

    def task_to_core(self) -> dict[str, int]:
        """Return a mapping from assigned ``task_id`` to ``core_id``."""
        mapping: dict[str, int] = {}
        for assignment in self.assignments:
            for task in assignment.tasks:
                mapping[task.task_id] = assignment.core_id
        return mapping


@dataclass(frozen=True)
class SchedulePlan:
    """Offline scheduling parameters consumed by the runtime simulator."""

    partition: PartitionResult
    policy: ExecutionPolicy
    tolerance_limit: int | None = None
    virtual_deadlines: dict[str, dict[SystemMode, float]] = field(default_factory=dict)

    def virtual_deadline(
        self,
        task_id: str,
        mode: SystemMode,
        default: float,
    ) -> float:
        """Return the virtual relative deadline for ``task_id`` in ``mode``."""
        return self.virtual_deadlines.get(task_id, {}).get(mode, default)


@dataclass(frozen=True)
class ExecutionScenario:
    """Deterministic per-job actual execution times for a simulation run."""

    exec_times: dict[tuple[str, int], float]
    mode: str = "no_overrun"
    default_fallback: dict[str, float] = field(default_factory=dict)
    strict: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def actual_exec_time(self, task_id: str, instance_index: int) -> float:
        """Return the actual execution time for ``(task_id, instance_index)``.

        In strict mode, missing keys always raise ``KeyError``. Otherwise,
        ``default_fallback[task_id]`` is returned if available.
        """
        key = (task_id, instance_index)
        if key in self.exec_times:
            return self.exec_times[key]
        if self.strict or task_id not in self.default_fallback:
            raise KeyError(f"Missing execution time for job instance {key}")
        return self.default_fallback[task_id]


@dataclass(frozen=True)
class SimulationEvent:
    """Single discrete event recorded during simulation.

    Standard event semantics expected by ``validate_trace``:
    - ``START`` opens an execution interval for ``job_id`` on ``core_id``.
    - ``PREEMPT`` / ``COMPLETE`` close the currently running interval on
      ``core_id`` if ``job_id`` matches that running job.
    - ``DROP`` / ``DEADLINE_MISS`` close the running interval on ``core_id``
      only when ``job_id`` is currently running on that core.
    - ``RELEASE`` marks job spawning (used for job-count cross-checks when
      present).
    """

    time: float
    event_type: EventType
    core_id: int | None = None
    task_id: str | None = None
    job_id: str | None = None
    mode: SystemMode | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class Job:
    """Mutable runtime state for a single released job instance."""

    job_id: str
    task_id: str
    instance_index: int
    criticality: Criticality
    release_time: float
    abs_deadline: float
    virtual_abs_deadline: float
    actual_exec_time: float
    executed_time: float = 0.0
    active_budget: float = 0.0
    mode_at_release: SystemMode = SystemMode.LO
    mode_at_deadline: SystemMode | None = None
    status: JobStatus = JobStatus.PENDING
    deadline_missed: bool = False
    completed_at: float | None = None
    dropped_at: float | None = None
    overrun_to: SystemMode | None = None


@dataclass(frozen=True)
class DispatchDecision:
    """Result of policy job selection on a core at a decision instant."""

    job: Job | None
    next_wakeup: float | None = None


@dataclass(frozen=True)
class ModeChangeActions:
    """Jobs dropped or updated when transitioning to a new operating mode."""

    dropped_jobs: list[Job] = field(default_factory=list)
    updated_jobs: list[Job] = field(default_factory=list)


@dataclass(frozen=True)
class CriticalityMetrics:
    """Aggregated QoS and completion statistics for one criticality level."""

    criticality: Criticality
    spawned: int
    completed: int
    dropped: int
    missed: int
    active_at_horizon: int
    completion_ratio: float
    work_ratio: float
    completed_work: float
    total_actual_work: float


@dataclass(frozen=True)
class MetricsReport:
    """Summary metrics derived from a completed simulation run."""

    per_criticality: dict[Criticality, CriticalityMetrics]
    missed_by_mode: dict[SystemMode, int]
    missed_by_release_mode: dict[SystemMode, int]
    mode_transitions: int
    time_in_mode: dict[SystemMode, float]
    core_utilization: dict[int, float]
    overall_completion_ratio: float
    overall_work_ratio: float
    feasible: bool
    horizon: float
    horizon_truncated: bool


@dataclass
class SimulationTrace:
    """Full observable record of a single simulation run."""

    horizon: float
    hyperperiod: int
    horizon_truncated: bool
    core_assignments: dict[int, tuple[str, ...]]
    jobs: list[Job]
    events: list[SimulationEvent]
    mode_timeline: list[tuple[float, SystemMode]]
    core_idle_time: dict[int, float]
    core_busy_time: dict[int, float]


class SchedulingPolicy(Protocol):
    """Runtime policy interface consumed by the discrete-event simulator."""

    def on_release(self, job: Job, task: Task, mode: SystemMode) -> None:
        """Initialize budgets and virtual deadlines for a newly released job."""
        ...

    def check_overrun(
        self,
        job: Job,
        task: Task,
        mode: SystemMode,
        now: float,
    ) -> SystemMode | None:
        """Return the escalated mode if ``job`` has exceeded its active budget."""
        ...

    def on_mode_change(
        self,
        new_mode: SystemMode,
        active_jobs: list[Job],
        tasks: dict[str, Task],
        now: float,
    ) -> ModeChangeActions:
        """Apply policy actions to active jobs on transition to ``new_mode``."""
        ...

    def select_next(
        self,
        ready_jobs: list[Job],
        mode: SystemMode,
        now: float,
    ) -> DispatchDecision:
        """Select the next job to run on a core and optional next wakeup time."""
        ...

    def should_recover(
        self,
        core_id: int,
        ready_jobs: list[Job],
        mode: SystemMode,
        now: float,
    ) -> bool:
        """Return whether the system/core is eligible to recover downward."""
        ...
