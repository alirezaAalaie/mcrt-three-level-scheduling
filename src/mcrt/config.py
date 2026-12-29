"""Configuration constants, enums, and dataclasses for ``mcrt``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from mcrt.models import ExecutionPolicy, ModeScope, RecoveryPolicy

EPS: float = 1e-9
ALLOWED_PERIODS: tuple[int, ...] = tuple(5 * k for k in range(1, 21))


class WorstFitMetric(StrEnum):
    """Core load metric used to rank eligible cores during Worst-Fit packing."""

    BOTTLENECK = "bottleneck"
    CRITICALITY_MATCH = "criticality_match"
    LO_ONLY = "lo_only"


@dataclass(frozen=True)
class GenConfig:
    """Parameters for synthetic three-level MC taskset generation.

    WCET scaling uses capped ratio sampling: for each step ``prev -> next``
    with target interval ``(low, high)`` and ``cap = deadline / prev_wcet``,
    if ``cap <= 1.0 + EPS`` the ratio is fixed to ``1.0``; otherwise it is
    sampled uniformly from ``[min(low, cap), min(high, cap)]``.
    """

    n_tasks: int
    target_u_lo: float
    hcp: float
    mcp: float
    num_cores: int
    allowed_periods: tuple[int, ...] = ALLOWED_PERIODS
    random_criticality: bool = False
    mc_scale_range: tuple[float, float] = (1.2, 2.0)
    hi_scale_range: tuple[float, float] = (1.5, 3.0)
    max_attempts: int = 10_000
    h_max: float = 2000.0


@dataclass(frozen=True)
class ScenarioConfig:
    """Parameters for generating per-job actual execution time scenarios.

    - ``"no_overrun"``: every job runs for exactly ``c_lo``.
    - ``"random"``: ``LC`` jobs run in ``[min_exec_frac * c_lo, c_lo]``;
      ``MC`` jobs overrun into ``(c_lo, c_mid]`` with probability
      ``overrun_prob_mid``; ``HC`` jobs overrun into ``(c_mid, c_hi]`` with
      probability ``overrun_prob_hi`` or into ``(c_lo, c_mid]`` with
      probability ``overrun_prob_mid``.
    - ``"controlled"``: all jobs default to ``c_lo`` except one eligible ``MC``
      job released in ``[mc_window_start * H, mc_window_end * H]`` and one
      eligible ``HC`` job released in ``[hi_window_start * H, hi_window_end * H]``.
    """

    mode: Literal["no_overrun", "random", "controlled"] = "no_overrun"
    overrun_prob_mid: float = 0.15
    overrun_prob_hi: float = 0.15
    min_exec_frac: float = 0.5
    mc_window_start: float = 0.2
    mc_window_end: float = 0.5
    hi_window_start: float = 0.5
    hi_window_end: float = 0.8
    strict: bool = False


@dataclass(frozen=True)
class SimConfig:
    """Top-level configuration controlling partitioning and simulation behavior."""

    policy: ExecutionPolicy = ExecutionPolicy.DROP
    mode_scope: ModeScope = ModeScope.GLOBAL
    recovery_policy: RecoveryPolicy = RecoveryPolicy.NEVER
    worst_fit_metric: WorstFitMetric = WorstFitMetric.BOTTLENECK
    h_max: float = 2000.0
    abort_on_miss: bool = True
    miss_attribution: Literal["deadline", "release"] = "deadline"
    eps: float = EPS
