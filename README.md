# Three-Level Mixed-Criticality Systems Scheduling (`mcrt`)

Offline workload generation, partitioned multiprocessor allocation, and simulation framework for three-level mixed-criticality real-time scheduling (`LC`, `MC`, `HC` tasks across `LO`, `MID`, `HI` operating modes).

Core modules use only the Python standard library (`>=3.11`) and tests use `unittest`.

## Scope

- **Phase 1 (baseline, `ExecutionPolicy.DROP`)**:
  - Offline taskset generation with UUniFast-Discard and controlled/random/no-overrun execution scenarios.
  - Priority-based Worst-Fit partitioning checking simultaneous effective-utilization capacity across all three modes.
  - Passthrough schedule planning (`SchedulePlan` with `tolerance_limit=None`, empty `virtual_deadlines`).
  - Discrete-event partitioned EDF simulation and invariant verification (Part B).
- **Phase 2 (planned, `ExecutionPolicy.DEGRADE`)**:
  - Tolerance Limit (TL) and Virtual Deadlines (VD) planner support.
  - Service degradation for `LC` tasks in `MID`/`HI` and `MC` tasks in `HI` using `c_deg_mid` and `c_deg_hi`.

## Locked-In Design Decisions

- **Criticality levels**: `Criticality.LC = 0`, `Criticality.MC = 1`, `Criticality.HC = 2` (`IntEnum`).
- **Operating modes**: `SystemMode.LO = 0`, `SystemMode.MID = 1`, `SystemMode.HI = 2` (`IntEnum`).
- **Execution policies**: `ExecutionPolicy.DROP` (Phase 1 default) and `ExecutionPolicy.DEGRADE` (Phase 2).
- **Mode scope**: `ModeScope.GLOBAL` by default (system-wide mode transitions); `ModeScope.PER_CORE` retained as an enum option.
- **Recovery policy**: `RecoveryPolicy.NEVER` by default; `RecoveryPolicy.ON_IDLE` retained as an enum option.
- **Worst-Fit partitioning**:
  - Task ordering: strict `HC -> MC -> LC`, secondary sort by descending bottleneck effective utilization (WFD), tie-break `(-1.0 / task.deadline, task.task_id)`.
  - Core selection metric: `WorstFitMetric.BOTTLENECK` by default (minimizes `max(U_lo, U_mid, U_hi)` using effective utilizations, tie-break lowest `core_id`). Also supports `CRITICALITY_MATCH` and `LO_ONLY`.
  - Capacity invariant: `U_c_eff(m) <= 1.0 + EPS` for all `m in {LO, MID, HI}` simultaneously. Cores are never silently overloaded; infeasible tasks are returned in `PartitionResult.unassigned` with `feasible=False`.
- **Workload generation defaults**:
  - `ALLOWED_PERIODS = (5, 10, 15, ..., 100)` (`tuple(5 * k for k in range(1, 21))`).
  - UUniFast-Discard (Davis & Burns 2009) requiring `n >= ceil(target_u)` and bounded by `max_attempts = 10_000`.
  - `HCP` / `MCP`: deterministic exact rounded counts by default (`random_criticality=False`) with rounding adjustment so `n_hc + n_mc + n_lc == n`; optional Bernoulli/categorical random assignment when `random_criticality=True`.
  - WCET scaling from `c_lo = u_i * T_i`: `mc_scale_range = (1.2, 2.0)` for `MC`/`HC` (`c_mid = r_m * c_lo`), `hi_scale_range = (1.5, 3.0)` for `HC` (`c_hi = r_h * c_mid`). Ratios are capped to `[min(low, cap), min(high, cap)]` where `cap = deadline / prev_wcet`, returning `1.0` when `cap <= 1.0 + EPS` (e.g., when `c_lo == period`). This preserves `c_lo <= c_mid <= c_hi <= deadline` without stalling when `u_i` approaches `1.0`.
  - At high `target_u_lo`, total `sum(U_hi)` may exceed `num_cores`; this is expected in parameter sweeps and yields `feasible=False` from the partitioner.
  - Default horizon cap `h_max = 2000.0` (`20 * T_max`). Note that the full LCM of `{5, 10, ..., 100}` is `1,163,962,800`.
- **Miss and QoS accounting**: `abort_on_miss = True` and `miss_attribution = "deadline"` by default (`Job` records both `mode_at_release` and `mode_at_deadline`). `MetricsReport` tracks per-criticality completion/work ratios and per-mode deadline misses.

## Module Map

### Shared Contract (Day-0, `main`)
- `src/mcrt/models.py`: enums, dataclasses (`Task`, `TaskSet`, `CoreAssignment`, `PartitionResult`, `SchedulePlan`, `ExecutionScenario`, `Job`, `SimulationEvent`, `DispatchDecision`, `ModeChangeActions`, `SimulationTrace`, `CriticalityMetrics`, `MetricsReport`), and `SchedulingPolicy` protocol.
- `src/mcrt/config.py`: `EPS`, `ALLOWED_PERIODS`, `WorstFitMetric`, `GenConfig`, `ScenarioConfig`, `SimConfig`.

### Part A — Offline Pipeline (`feat/part-a-offline`)
- `src/mcrt/validation.py`: effective WCET/utilization helpers and task, taskset, partition, and simulation-trace validators.
- `src/mcrt/generator.py`: SHA-256 RNG derivation, UUniFast-Discard, hyperperiod computation, taskset and execution-scenario generators.
- `src/mcrt/partitioner.py`: priority-ordered Worst-Fit partitioned allocation.
- `src/mcrt/planner.py`: Phase 1 schedule-plan builder (`DROP` passthrough; `DEGRADE` raises `NotImplementedError`).

### Part B — Simulation & Evaluation (`feat/part-b-online`)
- `src/mcrt/scheduler.py`: `DroppingEDFScheduler` implementing the `SchedulingPolicy` protocol for `ExecutionPolicy.DROP`.
- `src/mcrt/simulator.py`: event-driven multicore partitioned simulator (`simulate`, `default_policy_factory`) supporting `ModeScope.GLOBAL` and `ModeScope.PER_CORE`.
- `src/mcrt/metrics.py`: `compute_metrics` producing `MetricsReport` and per-criticality `CriticalityMetrics`.
- `src/mcrt/plotting.py`: Agg-backend `matplotlib` helpers (`plot_gantt`, `plot_core_utilization`, `plot_baseline_sweep`).
- `src/mcrt/runner.py`: programmatic API (`run_single`, `run_sweep`, `run_phase1_demo`) and CLI entry point.

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Running Simulations & Phase 1 Demo

```bash
# Generate smoke plots and summary JSON in outputs/
PYTHONPATH=src python3 -m mcrt.runner --demo --out-dir outputs

# Single run
PYTHONPATH=src python3 -m mcrt.runner --seed 2026 --cores 4 --n-tasks 16 --u-lo 1.6 --h-max 1000 --scenario controlled

# Parameter sweep
PYTHONPATH=src python3 -m mcrt.runner --sweep --cores 4 --n-tasks 16 --seeds 20 --h-max 1000 --out-dir outputs
```
