"""Matplotlib smoke-plot generators for ``mcrt`` (non-interactive Agg backend)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from mcrt.models import (
    Criticality,
    EventType,
    SchedulePlan,
    SimulationTrace,
    SystemMode,
)

_CRIT_COLORS: dict[Criticality, str] = {
    Criticality.HC: "#c0392b",
    Criticality.MC: "#e67e22",
    Criticality.LC: "#2980b9",
}
_MODE_COLORS: dict[SystemMode, str] = {
    SystemMode.LO: "#2ecc71",
    SystemMode.MID: "#f39c12",
    SystemMode.HI: "#8e44ad",
}


def _extract_core_intervals(
    trace: SimulationTrace,
    core_id: int,
) -> list[tuple[str, str, float, float]]:
    """Reconstruct ``(task_id, job_id, start, end)`` bars for ``core_id``."""
    intervals: list[tuple[str, str, float, float]] = []
    running: tuple[str, str, float] | None = None

    for event in trace.events:
        if event.event_type == EventType.START and event.core_id == core_id:
            if event.task_id is not None and event.job_id is not None:
                running = (event.task_id, event.job_id, event.time)
        elif event.event_type in (EventType.PREEMPT, EventType.COMPLETE):
            if event.core_id == core_id and running is not None and event.job_id == running[1]:
                intervals.append((running[0], running[1], running[2], event.time))
                running = None
        elif event.event_type == EventType.DROP:
            if event.core_id == core_id and running is not None and event.job_id == running[1]:
                intervals.append((running[0], running[1], running[2], event.time))
                running = None
        elif event.event_type == EventType.DEADLINE_MISS:
            if (
                event.details.get("aborted", True)
                and event.core_id == core_id
                and running is not None
                and event.job_id == running[1]
            ):
                intervals.append((running[0], running[1], running[2], event.time))
                running = None
        elif event.event_type == EventType.HORIZON and running is not None:
            intervals.append((running[0], running[1], running[2], event.time))
            running = None

    if running is not None:
        intervals.append((running[0], running[1], running[2], trace.horizon))
    return intervals


def plot_gantt(
    trace: SimulationTrace,
    core_id: int,
    out_path: str | Path,
    title: str | None = None,
) -> Path:
    """Plot a per-task Gantt timeline for ``core_id`` from ``trace.events``."""
    if core_id not in trace.core_assignments:
        raise ValueError(f"Unknown core_id {core_id}; available: {sorted(trace.core_assignments)}")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    task_ids = list(trace.core_assignments[core_id])
    jobs_by_id = {j.job_id: j for j in trace.jobs}
    task_crit: dict[str, Criticality] = {}
    for job in trace.jobs:
        if job.task_id in task_ids:
            task_crit[job.task_id] = job.criticality

    # Order rows top-to-bottom: HC, MC, LC, then task_id
    ordered_tasks = sorted(
        task_ids,
        key=lambda tid: (-int(task_crit.get(tid, Criticality.LC)), tid),
    )
    y_positions = {tid: len(ordered_tasks) - 1 - idx for idx, tid in enumerate(ordered_tasks)}

    intervals = _extract_core_intervals(trace, core_id)
    fig_height = max(3.6, 0.72 * len(ordered_tasks) + 1.6)
    fig, ax = plt.subplots(figsize=(12, fig_height))

    for tid, jid, start, end in intervals:
        if tid not in y_positions or end <= start:
            continue
        job = jobs_by_id.get(jid)
        crit = job.criticality if job is not None else Criticality.LC
        color = _CRIT_COLORS[crit]
        y = y_positions[tid]
        width = end - start
        ax.barh(
            y,
            width,
            left=start,
            height=0.58,
            color=color,
            edgecolor="#1f2933",
            linewidth=0.6,
            alpha=0.9,
        )
        if width >= trace.horizon * 0.035:
            ax.text(
                start + width * 0.5,
                y,
                jid.split("#")[-1],
                ha="center",
                va="center",
                fontsize=6.5,
                color="white",
                weight="bold",
            )

    # Deadline ticks and drop / miss markers for jobs belonging to this core
    for job in trace.jobs:
        if job.task_id not in y_positions:
            continue
        y = y_positions[job.task_id]
        if job.abs_deadline <= trace.horizon:
            ax.plot(
                [job.abs_deadline, job.abs_deadline],
                [y - 0.34, y + 0.34],
                color="#555555",
                linewidth=0.8,
                alpha=0.5,
                zorder=3,
            )
        if job.dropped_at is not None and job.dropped_at <= trace.horizon:
            ax.scatter(
                [job.dropped_at],
                [y],
                marker="x",
                s=42,
                color="#111111",
                linewidths=1.4,
                zorder=5,
            )
        if job.deadline_missed and job.abs_deadline <= trace.horizon:
            ax.scatter(
                [job.abs_deadline],
                [y + 0.34],
                marker="v",
                s=44,
                color="#d63031",
                edgecolor="#111111",
                linewidths=0.5,
                zorder=6,
            )

    # Mode transition vertical dashed lines
    for event in trace.events:
        if event.event_type == EventType.MODE_CHANGE and (
            event.core_id is None or event.core_id == core_id
        ):
            mode = event.mode if event.mode is not None else SystemMode.LO
            line_color = _MODE_COLORS.get(mode, "#333333")
            ax.axvline(
                event.time,
                color=line_color,
                linestyle="--",
                linewidth=1.6,
                alpha=0.95,
                zorder=4,
            )
            ax.text(
                event.time,
                len(ordered_tasks) - 0.32,
                f"→ {mode.name} (t={event.time:.1f})",
                color=line_color,
                fontsize=8,
                fontweight="bold",
                ha="left",
                va="bottom",
                rotation=0,
            )

    ax.set_yticks([y_positions[tid] for tid in ordered_tasks])
    ax.set_yticklabels(
        [
            f"{tid} ({task_crit[tid].name})" if tid in task_crit else tid
            for tid in ordered_tasks
        ]
    )
    ax.set_xlim(0.0, max(trace.horizon, 1e-6))
    ax.set_ylim(-0.6, len(ordered_tasks) - 0.05)
    ax.set_xlabel("Time")
    ax.set_ylabel("Task")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.set_title(title or f"Core {core_id} Execution Timeline (DROP EDF)")

    legend_handles = [
        Patch(facecolor=_CRIT_COLORS[Criticality.HC], edgecolor="#1f2933", label="HC"),
        Patch(facecolor=_CRIT_COLORS[Criticality.MC], edgecolor="#1f2933", label="MC"),
        Patch(facecolor=_CRIT_COLORS[Criticality.LC], edgecolor="#1f2933", label="LC"),
        Line2D([0], [0], color=_MODE_COLORS[SystemMode.MID], linestyle="--", lw=1.5, label="Mode → MID"),
        Line2D([0], [0], color=_MODE_COLORS[SystemMode.HI], linestyle="--", lw=1.5, label="Mode → HI"),
        Line2D([0], [0], marker="x", color="#111111", lw=0, markersize=6, label="Dropped"),
        Line2D([0], [0], marker="v", color="#d63031", markeredgecolor="#111111", lw=0, markersize=6, label="Deadline miss"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=7, frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_core_utilization(
    plan: SchedulePlan,
    out_path: str | Path,
    title: str | None = None,
) -> Path:
    """Plot grouped effective utilizations (``U_lo``, ``U_mid``, ``U_hi``) per core."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    assignments = sorted(plan.partition.assignments, key=lambda a: a.core_id)
    core_labels = [f"Core {a.core_id}" for a in assignments]
    u_lo = [a.u_lo for a in assignments]
    u_mid = [a.u_mid for a in assignments]
    u_hi = [a.u_hi for a in assignments]

    x_positions = list(range(len(assignments)))
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(7.0, 1.5 * len(assignments) + 2.0), 4.6))
    bars_lo = ax.bar([x - width for x in x_positions], u_lo, width, label="U_lo", color="#2980b9")
    bars_mid = ax.bar(x_positions, u_mid, width, label="U_mid (eff)", color="#e67e22")
    bars_hi = ax.bar([x + width for x in x_positions], u_hi, width, label="U_hi (eff)", color="#c0392b")

    ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1.3, label="Core capacity (1.0)")

    if len(assignments) <= 8:
        for bars in (bars_lo, bars_mid, bars_hi):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.018,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

    max_u = max([1.0, *u_lo, *u_mid, *u_hi])
    ax.set_xticks(x_positions)
    ax.set_xticklabels(core_labels)
    ax.set_ylabel("Effective Utilization")
    ax.set_ylim(0.0, max_u + 0.16)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax.set_title(
        title
        or f"Per-Core Effective Utilization ({plan.policy.value.upper()}, metric={plan.partition.metric})"
    )

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_baseline_sweep(
    sweep_results: Sequence[dict[str, Any]],
    out_path: str | Path,
    title: str | None = None,
) -> Path:
    """Plot a 3-panel baseline sweep against ``target_u_lo``."""
    if not sweep_results:
        raise ValueError("sweep_results must not be empty")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = sorted(sweep_results, key=lambda r: float(r["target_u_lo"]))
    u_vals = [float(r["target_u_lo"]) for r in rows]
    feas_rates = [float(r["feasibility_rate"]) for r in rows]

    def _opt_series(getter) -> list[float]:
        out_vals: list[float] = []
        for row in rows:
            val = getter(row)
            out_vals.append(float("nan") if val is None else float(val))
        return out_vals

    hc_lo = _opt_series(lambda r: r.get("hc_missed_by_mode", {}).get("LO"))
    hc_mid = _opt_series(lambda r: r.get("hc_missed_by_mode", {}).get("MID"))
    hc_hi = _opt_series(lambda r: r.get("hc_missed_by_mode", {}).get("HI"))
    mc_lo = _opt_series(lambda r: r.get("mc_missed_by_mode", {}).get("LO"))
    mc_mid = _opt_series(lambda r: r.get("mc_missed_by_mode", {}).get("MID"))
    mc_hi = _opt_series(lambda r: r.get("mc_missed_by_mode", {}).get("HI"))

    mc_comp = _opt_series(lambda r: r.get("mc_completion_ratio"))
    mc_work = _opt_series(lambda r: r.get("mc_work_ratio"))
    lc_comp = _opt_series(lambda r: r.get("lc_completion_ratio"))
    lc_work = _opt_series(lambda r: r.get("lc_work_ratio"))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel 1: Feasibility rate
    ax0 = axes[0]
    ax0.plot(u_vals, feas_rates, marker="o", linewidth=2.0, color="#1f618d")
    ax0.set_title("Partition Feasibility Rate")
    ax0.set_xlabel("Target U_lo")
    ax0.set_ylabel("Feasibility Rate")
    ax0.set_ylim(-0.04, 1.06)
    ax0.grid(True, linestyle=":", alpha=0.5)

    # Panel 2: Mean HC & MC deadline misses by mode (across feasible runs)
    ax1 = axes[1]
    ax1.plot(u_vals, hc_hi, marker="o", lw=1.8, color="#922b21", label="HC missed (HI)")
    ax1.plot(u_vals, hc_mid, marker="s", lw=1.5, linestyle="--", color="#e74c3c", label="HC missed (MID)")
    ax1.plot(u_vals, hc_lo, marker="^", lw=1.3, linestyle=":", color="#f1948a", label="HC missed (LO)")
    ax1.plot(u_vals, mc_hi, marker="o", lw=1.8, color="#b9770e", label="MC missed (HI)")
    ax1.plot(u_vals, mc_mid, marker="s", lw=1.5, linestyle="--", color="#f39c12", label="MC missed (MID)")
    ax1.plot(u_vals, mc_lo, marker="^", lw=1.3, linestyle=":", color="#f8c471", label="MC missed (LO)")
    ax1.set_title("Mean Deadline Misses by Mode")
    ax1.set_xlabel("Target U_lo")
    ax1.set_ylabel("Misses / Feasible Run")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="best", fontsize=7.5, frameon=True)

    # Panel 3: MC & LC QoS ratios
    ax2 = axes[2]
    ax2.plot(u_vals, mc_comp, marker="o", lw=1.9, color="#e67e22", label="MC completion ratio")
    ax2.plot(u_vals, mc_work, marker="s", lw=1.6, linestyle="--", color="#ca6f1e", label="MC work ratio")
    ax2.plot(u_vals, lc_comp, marker="o", lw=1.9, color="#2980b9", label="LC completion ratio")
    ax2.plot(u_vals, lc_work, marker="s", lw=1.6, linestyle="--", color="#1b4f72", label="LC work ratio")
    ax2.set_title("MC & LC Service Quality (QoS)")
    ax2.set_xlabel("Target U_lo")
    ax2.set_ylabel("Ratio")
    ax2.set_ylim(-0.04, 1.06)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="best", fontsize=8, frameon=True)

    if title:
        fig.suptitle(title, y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
