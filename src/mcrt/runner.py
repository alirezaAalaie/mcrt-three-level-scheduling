"""Experiment runner and CLI entry point for Phase 1 baseline simulations."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcrt.config import GenConfig, ScenarioConfig, SimConfig, WorstFitMetric
from mcrt.generator import (
    compute_hyperperiod,
    derive_rng,
    generate_scenario,
    generate_task_set,
)
from mcrt.metrics import compute_metrics
from mcrt.models import (
    Criticality,
    ExecutionPolicy,
    ExecutionScenario,
    MetricsReport,
    ModeScope,
    SchedulePlan,
    SimulationTrace,
    SystemMode,
    Task,
    TaskSet,
)
from mcrt.partitioner import partition_worst_fit
from mcrt.planner import build_schedule_plan
from mcrt.plotting import (
    plot_baseline_sweep,
    plot_core_utilization,
    plot_gantt,
)
from mcrt.simulator import default_policy_factory, simulate
from mcrt.validation import assert_trace_invariants


@dataclass(frozen=True)
class RunResult:
    """Artifacts returned by a single offline-to-online experiment run."""

    taskset: TaskSet
    plan: SchedulePlan
    scenario: ExecutionScenario | None
    trace: SimulationTrace | None
    metrics: MetricsReport | None


def _metrics_to_dict(metrics: MetricsReport) -> dict[str, Any]:
    return {
        "feasible": metrics.feasible,
        "horizon": metrics.horizon,
        "horizon_truncated": metrics.horizon_truncated,
        "mode_transitions": metrics.mode_transitions,
        "time_in_mode": {m.name: metrics.time_in_mode[m] for m in SystemMode},
        "missed_by_mode": {m.name: metrics.missed_by_mode[m] for m in SystemMode},
        "missed_by_release_mode": {
            m.name: metrics.missed_by_release_mode[m] for m in SystemMode
        },
        "core_utilization": {
            str(cid): util for cid, util in sorted(metrics.core_utilization.items())
        },
        "overall_completion_ratio": metrics.overall_completion_ratio,
        "overall_work_ratio": metrics.overall_work_ratio,
        "per_criticality": {
            crit.name: {
                "spawned": cm.spawned,
                "completed": cm.completed,
                "dropped": cm.dropped,
                "missed": cm.missed,
                "active_at_horizon": cm.active_at_horizon,
                "completion_ratio": cm.completion_ratio,
                "work_ratio": cm.work_ratio,
                "completed_work": cm.completed_work,
                "total_actual_work": cm.total_actual_work,
            }
            for crit, cm in metrics.per_criticality.items()
        },
    }


def run_single(
    gen_cfg: GenConfig,
    scenario_cfg: ScenarioConfig = ScenarioConfig(),
    sim_cfg: SimConfig = SimConfig(),
    seed: int = 0,
    validate: bool = True,
) -> RunResult:
    """Generate, partition, plan, simulate, and evaluate a single taskset."""
    ts_rng = derive_rng(seed, "taskset")
    taskset = generate_task_set(gen_cfg, ts_rng)
    partition = partition_worst_fit(
        taskset,
        policy=sim_cfg.policy,
        metric=sim_cfg.worst_fit_metric,
    )
    plan = build_schedule_plan(taskset, partition, policy=sim_cfg.policy)

    if not partition.feasible:
        return RunResult(
            taskset=taskset,
            plan=plan,
            scenario=None,
            trace=None,
            metrics=None,
        )

    horizon = min(float(compute_hyperperiod(taskset)), float(sim_cfg.h_max))
    sc_rng = derive_rng(seed, "scenario")
    scenario = generate_scenario(taskset, horizon, scenario_cfg, sc_rng)
    trace = simulate(
        taskset,
        plan,
        scenario,
        default_policy_factory(sim_cfg),
        sim_cfg,
    )
    if validate and sim_cfg.mode_scope == ModeScope.GLOBAL:
        assert_trace_invariants(
            taskset,
            trace,
            policy=sim_cfg.policy,
            recovery=sim_cfg.recovery_policy,
            eps=sim_cfg.eps,
        )
    metrics = compute_metrics(
        taskset,
        trace,
        feasible=True,
        miss_attribution=sim_cfg.miss_attribution,
        eps=sim_cfg.eps,
    )
    return RunResult(
        taskset=taskset,
        plan=plan,
        scenario=scenario,
        trace=trace,
        metrics=metrics,
    )


def run_sweep(
    u_lo_values: Sequence[float],
    num_cores: int = 4,
    n_tasks: int = 16,
    hcp: float = 0.25,
    mcp: float = 0.35,
    seeds: int = 20,
    base_seed: int = 1000,
    h_max: float = 1000.0,
    scenario_cfg: ScenarioConfig | None = None,
    sim_cfg: SimConfig | None = None,
    validate: bool = True,
) -> list[dict[str, Any]]:
    """Run a parameter sweep across ``u_lo_values`` and aggregate summary rows."""
    if seeds < 1:
        raise ValueError(f"seeds must be >= 1, got {seeds}")

    eff_scenario = scenario_cfg or ScenarioConfig(
        mode="controlled",
        mc_window_start=0.2,
        mc_window_end=0.45,
        hi_window_start=0.55,
        hi_window_end=0.8,
    )
    eff_sim = sim_cfg or SimConfig(h_max=h_max)

    rows: list[dict[str, Any]] = []
    for u_idx, target_u_lo in enumerate(u_lo_values):
        gen_cfg = GenConfig(
            n_tasks=n_tasks,
            target_u_lo=float(target_u_lo),
            hcp=hcp,
            mcp=mcp,
            num_cores=num_cores,
            h_max=eff_sim.h_max,
        )
        feasible_metrics: list[MetricsReport] = []
        hc_miss_totals: dict[SystemMode, int] = {m: 0 for m in SystemMode}
        mc_miss_totals: dict[SystemMode, int] = {m: 0 for m in SystemMode}

        for s_idx in range(seeds):
            run_seed = base_seed + u_idx * 10_000 + s_idx
            result = run_single(
                gen_cfg,
                scenario_cfg=eff_scenario,
                sim_cfg=eff_sim,
                seed=run_seed,
                validate=validate,
            )
            if result.metrics is None or result.trace is None:
                continue
            feasible_metrics.append(result.metrics)
            for job in result.trace.jobs:
                if not job.deadline_missed:
                    continue
                attr_mode = (
                    job.mode_at_deadline
                    if eff_sim.miss_attribution == "deadline" and job.mode_at_deadline is not None
                    else job.mode_at_release
                )
                if job.criticality == Criticality.HC:
                    hc_miss_totals[attr_mode] += 1
                elif job.criticality == Criticality.MC:
                    mc_miss_totals[attr_mode] += 1

        n_feas = len(feasible_metrics)
        if n_feas == 0:
            rows.append(
                {
                    "target_u_lo": float(target_u_lo),
                    "total_runs": seeds,
                    "feasible_count": 0,
                    "feasibility_rate": 0.0,
                    "hc_missed_by_mode": {m.name: None for m in SystemMode},
                    "mc_missed_by_mode": {m.name: None for m in SystemMode},
                    "mc_completion_ratio": None,
                    "mc_work_ratio": None,
                    "lc_completion_ratio": None,
                    "lc_work_ratio": None,
                    "mean_mode_transitions": None,
                    "mean_core_utilization": None,
                }
            )
        else:
            rows.append(
                {
                    "target_u_lo": float(target_u_lo),
                    "total_runs": seeds,
                    "feasible_count": n_feas,
                    "feasibility_rate": n_feas / seeds,
                    "hc_missed_by_mode": {
                        m.name: hc_miss_totals[m] / n_feas for m in SystemMode
                    },
                    "mc_missed_by_mode": {
                        m.name: mc_miss_totals[m] / n_feas for m in SystemMode
                    },
                    "mc_completion_ratio": sum(
                        mr.per_criticality[Criticality.MC].completion_ratio
                        for mr in feasible_metrics
                    )
                    / n_feas,
                    "mc_work_ratio": sum(
                        mr.per_criticality[Criticality.MC].work_ratio
                        for mr in feasible_metrics
                    )
                    / n_feas,
                    "lc_completion_ratio": sum(
                        mr.per_criticality[Criticality.LC].completion_ratio
                        for mr in feasible_metrics
                    )
                    / n_feas,
                    "lc_work_ratio": sum(
                        mr.per_criticality[Criticality.LC].work_ratio
                        for mr in feasible_metrics
                    )
                    / n_feas,
                    "mean_mode_transitions": sum(
                        mr.mode_transitions for mr in feasible_metrics
                    )
                    / n_feas,
                    "mean_core_utilization": sum(
                        sum(mr.core_utilization.values()) / len(mr.core_utilization)
                        for mr in feasible_metrics
                    )
                    / n_feas,
                }
            )
    return rows


def build_demo_single_core_taskset() -> tuple[TaskSet, ExecutionScenario]:
    """Return a deterministic 1-core, 6-task scenario exercising LO -> MID -> HI."""
    tasks = (
        Task("H1", Criticality.HC, 50.0, 50.0, 4.0, 7.0, 15.0),
        Task("H2", Criticality.HC, 100.0, 100.0, 8.0, 14.0, 30.0),
        Task("M1", Criticality.MC, 25.0, 25.0, 3.0, 6.0, 6.0),
        Task("M2", Criticality.MC, 50.0, 50.0, 5.0, 10.0, 10.0),
        Task("L1", Criticality.LC, 20.0, 20.0, 4.0, 4.0, 4.0),
        Task("L2", Criticality.LC, 25.0, 25.0, 5.0, 5.0, 5.0),
    )
    taskset = TaskSet(tasks=tasks, num_cores=1, metadata={"demo": "single_core"})
    scenario = ExecutionScenario(
        exec_times={
            ("M1", 1): 5.5,
            ("H1", 1): 12.5,
        },
        mode="controlled",
        default_fallback={t.task_id: t.c_lo for t in tasks},
        metadata={"description": "MC overrun at t~28 (LO->MID), HC overrun at t~60 (MID->HI)"},
    )
    return taskset, scenario


def run_phase1_demo(out_dir: Path = Path("outputs")) -> dict[str, Any]:
    """Generate all Phase 1 smoke plots and summary JSON inside ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Single-core Gantt showing LO -> MID -> HI transitions
    sc_ts, sc_scenario = build_demo_single_core_taskset()
    sc_cfg = SimConfig(h_max=100.0)
    sc_partition = partition_worst_fit(sc_ts, policy=sc_cfg.policy, metric=sc_cfg.worst_fit_metric)
    sc_plan = build_schedule_plan(sc_ts, sc_partition, policy=sc_cfg.policy)
    sc_trace = simulate(sc_ts, sc_plan, sc_scenario, default_policy_factory(sc_cfg), sc_cfg)
    assert_trace_invariants(sc_ts, sc_trace, sc_cfg.policy, sc_cfg.recovery_policy, sc_cfg.eps)
    sc_metrics = compute_metrics(sc_ts, sc_trace, feasible=True)
    gantt_path = plot_gantt(
        sc_trace,
        core_id=0,
        out_path=out / "gantt_single_core.png",
        title="Single-Core Baseline DROP EDF (H=100, LO → MID → HI)",
    )

    # 2. 4-core Worst-Fit utilization bar chart
    util_seed = 2026
    util_cfg = GenConfig(
        n_tasks=16,
        target_u_lo=1.8,
        hcp=0.25,
        mcp=0.35,
        num_cores=4,
        h_max=1000.0,
    )
    util_result: RunResult | None = None
    for offset in range(50):
        candidate = run_single(
            util_cfg,
            scenario_cfg=ScenarioConfig(mode="no_overrun"),
            sim_cfg=SimConfig(h_max=1000.0),
            seed=util_seed + offset,
        )
        if candidate.plan.partition.feasible:
            util_result = candidate
            util_seed = util_seed + offset
            break
    if util_result is None:
        raise RuntimeError("Could not find a feasible 4-core demo taskset")
    util_path = plot_core_utilization(
        util_result.plan,
        out_path=out / "core_utilization_4core.png",
        title=f"4-Core Worst-Fit Effective Utilization (seed={util_seed}, target U_lo=1.8)",
    )

    # 3. 4-core baseline sweep
    u_lo_grid = [0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2]
    sweep_rows = run_sweep(
        u_lo_values=u_lo_grid,
        num_cores=4,
        n_tasks=16,
        hcp=0.25,
        mcp=0.35,
        seeds=20,
        base_seed=1000,
        h_max=1000.0,
    )
    sweep_path = plot_baseline_sweep(
        sweep_rows,
        out_path=out / "baseline_sweep_4core.png",
        title="Phase 1 Baseline DROP EDF Sweep (4 Cores, 16 Tasks, 20 Seeds/Point, H_max=1000)",
    )

    summary: dict[str, Any] = {
        "outputs": {
            "gantt_single_core": str(gantt_path),
            "core_utilization_4core": str(util_path),
            "baseline_sweep_4core": str(sweep_path),
        },
        "single_core_demo": {
            "mode_timeline": [
                {"time": t, "mode": m.name} for t, m in sc_trace.mode_timeline
            ],
            "metrics": _metrics_to_dict(sc_metrics),
        },
        "four_core_utilization_demo": {
            "seed": util_seed,
            "target_u_lo": util_cfg.target_u_lo,
            "feasible": util_result.plan.partition.feasible,
            "cores": [
                {
                    "core_id": a.core_id,
                    "num_tasks": len(a.tasks),
                    "u_lo": a.u_lo,
                    "u_mid": a.u_mid,
                    "u_hi": a.u_hi,
                }
                for a in util_result.plan.partition.assignments
            ],
        },
        "sweep_4core": sweep_rows,
    }
    summary_path = out / "phase1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["outputs"]["phase1_summary"] = str(summary_path)
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 1 baseline DROP mixed-criticality simulations."
    )
    parser.add_argument("--demo", action="store_true", help="Generate Phase 1 demo plots and summary JSON.")
    parser.add_argument("--sweep", action="store_true", help="Run a target U_lo sweep and save JSON + plot.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Output directory for plots and JSON.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for single run or sweep base seed.")
    parser.add_argument("--cores", type=int, default=4, help="Number of cores.")
    parser.add_argument("--n-tasks", type=int, default=16, help="Number of tasks per taskset.")
    parser.add_argument("--u-lo", type=float, default=1.6, help="Target LO-mode total utilization (single run).")
    parser.add_argument("--hcp", type=float, default=0.25, help="Fraction of HC tasks.")
    parser.add_argument("--mcp", type=float, default=0.35, help="Fraction of MC tasks.")
    parser.add_argument("--h-max", type=float, default=1000.0, help="Maximum simulation horizon.")
    parser.add_argument("--seeds", type=int, default=20, help="Number of seeds per sweep point.")
    parser.add_argument(
        "--scenario",
        choices=("no_overrun", "random", "controlled"),
        default="controlled",
        help="Execution scenario mode.",
    )
    parser.add_argument(
        "--metric",
        choices=tuple(m.value for m in WorstFitMetric),
        default=WorstFitMetric.BOTTLENECK.value,
        help="Worst-Fit partitioning metric.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python3 -m mcrt.runner``."""
    args = _parse_args(argv)
    if args.demo:
        summary = run_phase1_demo(args.out_dir)
        print(json.dumps(summary["outputs"], indent=2))
        return 0

    if args.sweep:
        out = args.out_dir
        out.mkdir(parents=True, exist_ok=True)
        step = max(0.2, args.cores / 10.0)
        u_grid = [round(step * k, 2) for k in range(1, 9)]
        rows = run_sweep(
            u_lo_values=u_grid,
            num_cores=args.cores,
            n_tasks=args.n_tasks,
            hcp=args.hcp,
            mcp=args.mcp,
            seeds=args.seeds,
            base_seed=args.seed,
            h_max=args.h_max,
            scenario_cfg=ScenarioConfig(mode=args.scenario),
            sim_cfg=SimConfig(
                policy=ExecutionPolicy.DROP,
                worst_fit_metric=WorstFitMetric(args.metric),
                h_max=args.h_max,
            ),
        )
        json_path = out / "sweep_summary.json"
        plot_path = out / "baseline_sweep.png"
        json_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        plot_baseline_sweep(rows, plot_path)
        print(json.dumps({"summary": str(json_path), "plot": str(plot_path)}, indent=2))
        return 0

    gen_cfg = GenConfig(
        n_tasks=args.n_tasks,
        target_u_lo=args.u_lo,
        hcp=args.hcp,
        mcp=args.mcp,
        num_cores=args.cores,
        h_max=args.h_max,
    )
    res = run_single(
        gen_cfg,
        scenario_cfg=ScenarioConfig(mode=args.scenario),
        sim_cfg=SimConfig(
            policy=ExecutionPolicy.DROP,
            worst_fit_metric=WorstFitMetric(args.metric),
            h_max=args.h_max,
        ),
        seed=args.seed,
    )
    payload: dict[str, Any] = {
        "seed": args.seed,
        "feasible": res.plan.partition.feasible,
        "reason": res.plan.partition.reason,
        "metrics": _metrics_to_dict(res.metrics) if res.metrics is not None else None,
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
