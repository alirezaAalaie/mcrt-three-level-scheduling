"""Synthetic workload and execution-scenario generators."""

from __future__ import annotations

import hashlib
import math
import random

from mcrt.config import EPS, GenConfig, ScenarioConfig
from mcrt.models import Criticality, ExecutionScenario, Task, TaskSet

_VALID_SCENARIO_MODES = frozenset({"no_overrun", "random", "controlled"})


def derive_rng(base_seed: int, *keys: object) -> random.Random:
    """Return a deterministic ``random.Random`` derived via SHA-256.

    Using SHA-256 avoids dependence on Python's per-process hash randomization.
    """
    payload = "|".join([repr(base_seed), *(repr(k) for k in keys)]).encode("utf-8")
    seed_int = int.from_bytes(hashlib.sha256(payload).digest(), "big")
    return random.Random(seed_int)


def u_unifast_discard(
    n: int,
    target_u: float,
    rng: random.Random,
    max_attempts: int = 10_000,
) -> list[float]:
    """Generate ``n`` task utilizations summing to ``target_u`` in ``(0, 1]``.

    Implements UUniFast-Discard (Davis & Burns, 2009). Raises ``ValueError``
    if parameters are infeasible (for example, ``n < ceil(target_u)``) and
    ``RuntimeError`` if no valid vector is sampled within ``max_attempts``.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not math.isfinite(target_u) or target_u <= 0.0:
        raise ValueError(f"target_u must be finite and > 0, got {target_u}")
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
    if n < math.ceil(target_u - EPS):
        raise ValueError(
            f"Cannot distribute target_u={target_u} across n={n} tasks "
            f"(each task must have u_i <= 1.0)"
        )
    if target_u > n + EPS:
        raise ValueError(
            f"target_u={target_u} exceeds maximum feasible sum n={n}"
        )
    if abs(target_u - n) <= EPS:
        return [target_u / n] * n

    for _ in range(max_attempts):
        sum_u = target_u
        utils: list[float] = []
        valid = True
        for i in range(1, n):
            next_sum_u = sum_u * (rng.random() ** (1.0 / (n - i)))
            u_i = sum_u - next_sum_u
            if u_i <= 0.0 or u_i > 1.0:
                valid = False
                break
            utils.append(u_i)
            sum_u = next_sum_u
        if valid and 0.0 < sum_u <= 1.0:
            utils.append(sum_u)
            return utils

    raise RuntimeError(
        f"UUniFast-Discard failed after {max_attempts} attempts for "
        f"n={n}, target_u={target_u}"
    )


def compute_hyperperiod(taskset: TaskSet) -> int:
    """Return the integer hyperperiod (LCM of task periods) for ``taskset``."""
    if not taskset.tasks:
        raise ValueError("Cannot compute hyperperiod of an empty task set")
    int_periods: list[int] = []
    for task in taskset.tasks:
        if not math.isfinite(task.period) or task.period <= 0.0:
            raise ValueError(
                f"Task {task.task_id!r} has invalid period {task.period}"
            )
        rounded = round(task.period)
        if abs(task.period - rounded) > EPS:
            raise ValueError(
                f"Task {task.task_id!r} has non-integer period {task.period}"
            )
        int_periods.append(int(rounded))
    return math.lcm(*int_periods)


def _assign_criticalities(
    n: int,
    hcp: float,
    mcp: float,
    random_criticality: bool,
    rng: random.Random,
) -> list[Criticality]:
    if random_criticality:
        crits: list[Criticality] = []
        for _ in range(n):
            draw = rng.random()
            if draw < hcp:
                crits.append(Criticality.HC)
            elif draw < hcp + mcp:
                crits.append(Criticality.MC)
            else:
                crits.append(Criticality.LC)
        return crits

    n_hc = round(n * hcp)
    n_mc = round(n * mcp)
    while n_hc + n_mc > n:
        hc_overshoot = n_hc - n * hcp
        mc_overshoot = n_mc - n * mcp
        if mc_overshoot >= hc_overshoot and n_mc > 0:
            n_mc -= 1
        else:
            n_hc -= 1
    n_lc = n - n_hc - n_mc
    crits = (
        [Criticality.HC] * n_hc
        + [Criticality.MC] * n_mc
        + [Criticality.LC] * n_lc
    )
    rng.shuffle(crits)
    return crits


def _draw_capped_ratio(
    rng: random.Random,
    low: float,
    high: float,
    cap: float,
) -> float:
    """Draw a multiplicative WCET scale factor capped at ``cap >= 1.0``.

    When ``cap <= 1.0 + EPS`` (for example, when ``c_lo == deadline``),
    returns ``1.0`` so monotonicity and deadline bounds remain exact.
    """
    if cap <= 1.0 + EPS:
        return 1.0
    eff_low = min(low, cap)
    eff_high = min(high, cap)
    return rng.uniform(eff_low, eff_high)


def _validate_gen_config(cfg: GenConfig) -> None:
    if cfg.n_tasks < 1:
        raise ValueError(f"n_tasks must be >= 1, got {cfg.n_tasks}")
    if cfg.num_cores < 1:
        raise ValueError(f"num_cores must be >= 1, got {cfg.num_cores}")
    if not math.isfinite(cfg.target_u_lo) or cfg.target_u_lo <= 0.0:
        raise ValueError(f"target_u_lo must be finite and > 0, got {cfg.target_u_lo}")
    if not (0.0 <= cfg.hcp <= 1.0):
        raise ValueError(f"hcp must be in [0, 1], got {cfg.hcp}")
    if not (0.0 <= cfg.mcp <= 1.0):
        raise ValueError(f"mcp must be in [0, 1], got {cfg.mcp}")
    if cfg.hcp + cfg.mcp > 1.0 + EPS:
        raise ValueError(f"hcp + mcp must be <= 1.0, got {cfg.hcp + cfg.mcp}")
    if not cfg.allowed_periods or any(p <= 0 for p in cfg.allowed_periods):
        raise ValueError("allowed_periods must be a non-empty sequence of positive ints")
    mc_lo, mc_hi = cfg.mc_scale_range
    if mc_lo < 1.0 or mc_hi < mc_lo:
        raise ValueError(
            f"mc_scale_range must satisfy 1.0 <= low <= high, got {cfg.mc_scale_range}"
        )
    hi_lo, hi_hi = cfg.hi_scale_range
    if hi_lo < 1.0 or hi_hi < hi_lo:
        raise ValueError(
            f"hi_scale_range must satisfy 1.0 <= low <= high, got {cfg.hi_scale_range}"
        )
    if cfg.max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {cfg.max_attempts}")
    if not math.isfinite(cfg.h_max) or cfg.h_max <= 0.0:
        raise ValueError(f"h_max must be finite and > 0, got {cfg.h_max}")


def generate_task_set(cfg: GenConfig, rng: random.Random) -> TaskSet:
    """Generate a synthetic three-level mixed-criticality ``TaskSet``.

    WCET scaling policy:
    - ``c_lo = u_i * T_i`` with implicit deadline ``D_i = T_i``.
    - For ``LC`` tasks: ``c_mid = c_hi = c_lo``.
    - For ``MC`` tasks: ``c_mid = r_m * c_lo`` using capped ratio sampling from
      ``cfg.mc_scale_range`` bounded by ``D_i / c_lo``; ``c_hi = c_mid``.
    - For ``HC`` tasks: ``c_mid`` is scaled as above and ``c_hi = r_h * c_mid``
      using capped ratio sampling from ``cfg.hi_scale_range`` bounded by
      ``D_i / c_mid``. When ``cap <= 1.0 + EPS`` (such as ``c_lo == T_i``), the
      ratio is fixed to ``1.0`` so ``c_lo <= c_mid <= c_hi <= D_i`` always holds.

    At high ``target_u_lo``, total ``sum(U_hi)`` may exceed ``num_cores``; this
    is expected in sweeps and handled by the partitioner returning
    ``feasible=False``.
    """
    _validate_gen_config(cfg)
    utils = u_unifast_discard(
        cfg.n_tasks, cfg.target_u_lo, rng, max_attempts=cfg.max_attempts
    )
    crits = _assign_criticalities(
        cfg.n_tasks, cfg.hcp, cfg.mcp, cfg.random_criticality, rng
    )

    tasks: list[Task] = []
    for idx, (u_i, crit) in enumerate(zip(utils, crits)):
        period = float(rng.choice(cfg.allowed_periods))
        deadline = period
        c_lo = min(u_i * period, deadline)

        if crit == Criticality.LC:
            c_mid = c_lo
            c_hi = c_lo
        elif crit == Criticality.MC:
            r_m = _draw_capped_ratio(
                rng, cfg.mc_scale_range[0], cfg.mc_scale_range[1], deadline / c_lo
            )
            c_mid = min(max(c_lo, c_lo * r_m), deadline)
            c_hi = c_mid
        else:
            r_m = _draw_capped_ratio(
                rng, cfg.mc_scale_range[0], cfg.mc_scale_range[1], deadline / c_lo
            )
            c_mid = min(max(c_lo, c_lo * r_m), deadline)
            r_h = _draw_capped_ratio(
                rng, cfg.hi_scale_range[0], cfg.hi_scale_range[1], deadline / c_mid
            )
            c_hi = min(max(c_mid, c_mid * r_h), deadline)

        tasks.append(
            Task(
                task_id=f"T{idx}",
                criticality=crit,
                period=period,
                deadline=deadline,
                c_lo=c_lo,
                c_mid=c_mid,
                c_hi=c_hi,
            )
        )

    temp_set = TaskSet(tasks=tuple(tasks), num_cores=cfg.num_cores)
    hyperperiod = compute_hyperperiod(temp_set)
    metadata = {
        "target_u_lo": cfg.target_u_lo,
        "hcp": cfg.hcp,
        "mcp": cfg.mcp,
        "random_criticality": cfg.random_criticality,
        "mc_scale_range": cfg.mc_scale_range,
        "hi_scale_range": cfg.hi_scale_range,
        "h_max": cfg.h_max,
        "hyperperiod": hyperperiod,
        "horizon": min(float(hyperperiod), cfg.h_max),
        "wcet_scaling_policy": "capped_ratio",
    }
    return TaskSet(tasks=temp_set.tasks, num_cores=cfg.num_cores, metadata=metadata)


def _draw_overrun_time(low: float, high: float, rng: random.Random) -> float:
    """Draw a value strictly inside ``(low, high]``."""
    gap = high - low
    delta = (0.1 + 0.9 * rng.random()) * gap
    if delta <= EPS:
        delta = gap
    return min(high, low + delta)


def _enumerate_releases(
    taskset: TaskSet,
    horizon: float,
) -> list[tuple[Task, int, float]]:
    releases: list[tuple[Task, int, float]] = []
    for task in taskset.tasks:
        k = 0
        while True:
            rel = k * task.period
            if rel >= horizon - EPS:
                break
            releases.append((task, k, rel))
            k += 1
    return releases


def generate_scenario(
    taskset: TaskSet,
    horizon: float,
    cfg: ScenarioConfig,
    rng: random.Random,
) -> ExecutionScenario:
    """Generate deterministic per-job actual execution times up to ``horizon``.

    Supports ``"no_overrun"``, ``"random"``, and ``"controlled"`` modes.
    In ``"controlled"`` mode, metadata records ``mc_injected`` / ``mc_job`` and
    ``hi_injected`` / ``hi_job`` indicating whether eligible jobs existed
    inside each configured release window.
    """
    if not math.isfinite(horizon) or horizon < 0.0:
        raise ValueError(f"horizon must be finite and >= 0, got {horizon}")
    if cfg.mode not in _VALID_SCENARIO_MODES:
        raise ValueError(
            f"Unsupported scenario mode {cfg.mode!r}; expected one of "
            f"{sorted(_VALID_SCENARIO_MODES)}"
        )

    releases = _enumerate_releases(taskset, horizon)
    default_fallback = {task.task_id: task.c_lo for task in taskset.tasks}
    exec_times: dict[tuple[str, int], float] = {}
    metadata: dict[str, object] = {"horizon": horizon}

    if cfg.mode == "no_overrun":
        for task, k, _ in releases:
            exec_times[(task.task_id, k)] = task.c_lo
        return ExecutionScenario(
            exec_times=exec_times,
            mode=cfg.mode,
            default_fallback=default_fallback,
            strict=cfg.strict,
            metadata=metadata,
        )

    if cfg.mode == "random":
        if not (0.0 <= cfg.overrun_prob_mid <= 1.0):
            raise ValueError(
                f"overrun_prob_mid must be in [0, 1], got {cfg.overrun_prob_mid}"
            )
        if not (0.0 <= cfg.overrun_prob_hi <= 1.0):
            raise ValueError(
                f"overrun_prob_hi must be in [0, 1], got {cfg.overrun_prob_hi}"
            )
        if cfg.overrun_prob_mid + cfg.overrun_prob_hi > 1.0 + EPS:
            raise ValueError(
                "overrun_prob_mid + overrun_prob_hi must be <= 1.0, got "
                f"{cfg.overrun_prob_mid + cfg.overrun_prob_hi}"
            )
        if not (0.0 < cfg.min_exec_frac <= 1.0):
            raise ValueError(
                f"min_exec_frac must be in (0, 1], got {cfg.min_exec_frac}"
            )

        for task, k, _ in releases:
            key = (task.task_id, k)
            normal_low = cfg.min_exec_frac * task.c_lo
            if task.criticality == Criticality.LC:
                exec_times[key] = rng.uniform(normal_low, task.c_lo)
            elif task.criticality == Criticality.MC:
                if (
                    rng.random() < cfg.overrun_prob_mid
                    and task.c_mid > task.c_lo + EPS
                ):
                    exec_times[key] = _draw_overrun_time(task.c_lo, task.c_mid, rng)
                else:
                    exec_times[key] = rng.uniform(normal_low, task.c_lo)
            else:
                draw = rng.random()
                if (
                    draw < cfg.overrun_prob_hi
                    and task.c_hi > task.c_mid + EPS
                ):
                    exec_times[key] = _draw_overrun_time(task.c_mid, task.c_hi, rng)
                elif (
                    draw < cfg.overrun_prob_hi + cfg.overrun_prob_mid
                    and task.c_mid > task.c_lo + EPS
                ):
                    exec_times[key] = _draw_overrun_time(task.c_lo, task.c_mid, rng)
                else:
                    exec_times[key] = rng.uniform(normal_low, task.c_lo)

        return ExecutionScenario(
            exec_times=exec_times,
            mode=cfg.mode,
            default_fallback=default_fallback,
            strict=cfg.strict,
            metadata=metadata,
        )

    # Controlled mode
    if not (0.0 <= cfg.mc_window_start <= cfg.mc_window_end <= 1.0):
        raise ValueError(
            "Invalid MC window: "
            f"[{cfg.mc_window_start}, {cfg.mc_window_end}]"
        )
    if not (0.0 <= cfg.hi_window_start <= cfg.hi_window_end <= 1.0):
        raise ValueError(
            "Invalid HI window: "
            f"[{cfg.hi_window_start}, {cfg.hi_window_end}]"
        )

    for task, k, _ in releases:
        exec_times[(task.task_id, k)] = task.c_lo

    mc_lo_t = cfg.mc_window_start * horizon
    mc_hi_t = cfg.mc_window_end * horizon
    mc_candidates = [
        (task, k, rel)
        for task, k, rel in releases
        if task.criticality == Criticality.MC
        and mc_lo_t - EPS <= rel <= mc_hi_t + EPS
        and task.c_mid > task.c_lo + EPS
    ]
    if mc_candidates:
        task, k, rel = rng.choice(mc_candidates)
        val = _draw_overrun_time(task.c_lo, task.c_mid, rng)
        exec_times[(task.task_id, k)] = val
        metadata["mc_injected"] = True
        metadata["mc_job"] = (task.task_id, k)
        metadata["mc_release_time"] = rel
        metadata["mc_exec_time"] = val
    else:
        metadata["mc_injected"] = False
        metadata["mc_job"] = None

    hi_lo_t = cfg.hi_window_start * horizon
    hi_hi_t = cfg.hi_window_end * horizon
    hi_candidates = [
        (task, k, rel)
        for task, k, rel in releases
        if task.criticality == Criticality.HC
        and hi_lo_t - EPS <= rel <= hi_hi_t + EPS
        and task.c_hi > task.c_mid + EPS
    ]
    if hi_candidates:
        task, k, rel = rng.choice(hi_candidates)
        val = _draw_overrun_time(task.c_mid, task.c_hi, rng)
        exec_times[(task.task_id, k)] = val
        metadata["hi_injected"] = True
        metadata["hi_job"] = (task.task_id, k)
        metadata["hi_release_time"] = rel
        metadata["hi_exec_time"] = val
    else:
        metadata["hi_injected"] = False
        metadata["hi_job"] = None

    return ExecutionScenario(
        exec_times=exec_times,
        mode=cfg.mode,
        default_fallback=default_fallback,
        strict=cfg.strict,
        metadata=metadata,
    )
