"""Experiment 2: AI agent every time (A) vs one-time AI-generated software executed repeatedly (B).

Cost model (all inputs MEASURED, cumulative values are EXTRAPOLATED linearly and labelled as such):
    agent_cumulative(n)    = n * mean per-run cost of real agent trials
    software_cumulative(n) = one-time generation cost (incl. failed attempts + validation) + n * measured per-call cost
Break-even = smallest tested n where software_cumulative(n) < agent_cumulative(n) (strictly lower). The analytic
crossover n* = generation_cost / (agent_per_run - software_per_run) is reported separately. If there is no break-even
in the tested range this is reported as such; nothing is invented.
"""
from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd

from experiments.codegen import CodegenSystem, DEFAULT_ALLOWED, GeneratedExecSystem
from experiments.runner import Runner
from systems import build_system

METRICS = {"exec_time_s": "Execution time (s)", "energy_wh": "Energy estimate (Wh)", "llm_calls": "LLM/model calls",
           "total_tokens": "Tokens"}
BASIS = "extrapolated from measured per-run means (linear model)"


def cumulative_cost(n: int, per_run: float, one_time: float = 0.0) -> float:
    return one_time + n * per_run


def compute_break_even(generation_cost: float | None, agent_per_run: float | None, software_per_run: float | None,
                       repetitions: list[int]) -> dict[str, Any]:
    """Pure function. status in: break_even_in_range | no_break_even_in_range | never | unavailable."""
    if generation_cost is None or agent_per_run is None or software_per_run is None:
        return {"status": "unavailable", "tested": None, "analytic": None, "note": "a required measurement is unavailable"}
    saving = agent_per_run - software_per_run
    analytic = (generation_cost / saving) if saving > 0 else None
    for n in sorted(repetitions):
        if cumulative_cost(n, software_per_run, generation_cost) < cumulative_cost(n, agent_per_run):
            return {"status": "break_even_in_range", "tested": n, "analytic": analytic, "note": ""}
    if saving <= 0:
        return {"status": "never", "tested": None, "analytic": None,
                "note": "software per-run cost is not lower than agent per-run cost; cumulative software cost never wins"}
    return {"status": "no_break_even_in_range", "tested": None, "analytic": analytic,
            "note": f"no break-even within tested range (max {max(repetitions)}); analytic crossover ~{math.ceil(analytic)} "
                    f"repetitions is an extrapolation beyond the tested range" if analytic is not None else ""}


def build_curve(task_id: str, costs: dict[str, dict[str, float | None]], reps: list[int],
                agent_success_rate: float, software_success: float) -> list[dict[str, Any]]:
    rows = []
    for metric, c in costs.items():
        if None in (c["generation"], c["agent"], c["software"]):
            continue
        for n in reps:
            rows.append({"task_id": task_id, "repetitions": n, "metric": metric,
                         "agent_cumulative": cumulative_cost(n, c["agent"]),
                         "software_cumulative": cumulative_cost(n, c["software"], c["generation"]), "basis": BASIS})
    for n in reps:   # successful completions (higher is better)
        rows.append({"task_id": task_id, "repetitions": n, "metric": "successful_completions",
                     "agent_cumulative": n * agent_success_rate, "software_cumulative": n * software_success, "basis": BASIS})
    return rows


def _mean(df: pd.DataFrame, col: str, divisor: float = 1.0) -> float | None:
    s = df[col].dropna()
    return float(s.mean() / divisor) if len(s) else None


def run_break_even(runner: Runner, task_ids: list[str] | None = None, agent_trials: int | None = None) -> str:
    cfg = runner.exp_cfg["break_even"]
    agent_trials = agent_trials or cfg.get("agent_trials", 3)
    reps = cfg["repetition_counts"]
    allowed = cfg.get("allowed_modules", DEFAULT_ALLOWED)
    tasks = [t for t in runner.load_tasks(task_ids or cfg.get("task_ids")) if t.validation_examples]
    if not tasks:
        from experiments.runner import RunnerError
        raise RunnerError("No selected task has validation_examples; Experiment 2 needs them.")
    provider = runner.get_provider()
    agent = build_system(cfg.get("agent_system", "C_multi_agent"), runner.settings, runner.exp_cfg, provider=provider)
    codegen = CodegenSystem(provider, allowed, cfg.get("generation_max_attempts", 3))
    runner.check_models([agent, codegen])
    eid = runner.start_experiment("break_even", {"break_even": cfg, "task_ids": [t.id for t in tasks],
                                                 "agent_trials": agent_trials}, True)
    try:
        runner.warmup(provider)
        all_curve, all_summary = [], []
        for task in tasks:
            runner.log.info("=== break-even task %s ===", task.id)
            for k in range(1, agent_trials + 1):
                runner.run_trial(eid, agent, task, k, label="E2_agent")
            gen_row = runner.run_trial(eid, codegen, task, 1, label="E2_generation")
            exec_rows: list[dict[str, Any]] = []
            if codegen.code and gen_row["error"] is None:
                batch = cfg.get("exec_batch_size", 200)
                exec_sys = GeneratedExecSystem(codegen.code, allowed, batch)
                for b in range(1, cfg.get("exec_batches", 3) + 1):
                    exec_rows.append(runner.run_trial(eid, exec_sys, task, b, label="E2_generated_exec"))
            df = runner.repo.trials_df(experiment_id=eid)
            df = df[df["task_id"] == task.id]
            a, g, x = (df[df["system"] == s] for s in ("E2_agent", "E2_generation", "E2_generated_exec"))
            if x.empty:
                all_summary.append({"task_id": task.id, "metric": "all", "break_even_tested": None, "break_even_analytic": None,
                                    "status": "generation_failed", "generation_cost": None, "agent_per_run": None,
                                    "software_per_run": None, "note": str(gen_row["error"])})
                continue
            batch = json.loads(x["extra_json"].iloc[0])["notes"]["batch_size"]
            costs: dict[str, dict[str, float | None]] = {}
            for metric in METRICS:
                costs[metric] = {"agent": _mean(a, metric),
                                 "generation": float(g[metric].iloc[0]) if pd.notna(g[metric].iloc[0]) else None,
                                 "software": _mean(x, metric, batch)}
            for metric, c in costs.items():
                r = compute_break_even(c["generation"], c["agent"], c["software"], reps)
                all_summary.append({"task_id": task.id, "metric": metric, "break_even_tested": r["tested"],
                                    "break_even_analytic": r["analytic"], "status": r["status"],
                                    "generation_cost": c["generation"], "agent_per_run": c["agent"],
                                    "software_per_run": c["software"], "note": r["note"]})
            all_curve += build_curve(task.id, costs, reps, float(a["task_success"].mean()), float(x["task_success"].mean()))
        runner.repo.insert_curve(eid, all_curve)
        runner.repo.insert_break_even_summary(eid, all_summary)
        runner.finish(eid, "completed")
    except KeyboardInterrupt:
        runner.finish(eid, "interrupted"); raise
    except Exception as exc:
        runner.finish(eid, "failed", f"{type(exc).__name__}: {exc}"); raise
    return eid
