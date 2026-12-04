"""Experiment 4: identical requests repeated, agent without cache vs agent with cache."""
from __future__ import annotations

import json
import random

import pandas as pd

from experiments.runner import Runner
from systems.optimised_agent import OptimisationConfig, OptimisedAgent


def build_cache_pair(runner: Runner) -> dict[str, OptimisedAgent]:
    """Both agents are identical except for the cache (all other optimisations off), so the delta isolates caching."""
    ma = runner.exp_cfg["comparison"].get("multi_agent", {})
    prov = runner.get_provider()
    base = dict(deterministic_routing=False, plan_reuse=False, skip_llm_review=False,
                max_retries=ma.get("max_retries", 2), model_routing=False)
    models = [(prov.name, prov.model)]
    return {
        "cache_off": OptimisedAgent(lambda _t: prov, OptimisationConfig(cache=False, **base), ma.get("llm_review", True), "cache_off", models),
        "cache_on": OptimisedAgent(lambda _t: prov, OptimisationConfig(cache=True, **base), ma.get("llm_review", True), "cache_on", models),
    }


def run_caching(runner: Runner, repeats: int | None = None, task_ids: list[str] | None = None) -> str:
    cfg = runner.exp_cfg["caching"]
    repeats = repeats or cfg.get("repeats", 5)
    tasks = runner.load_tasks(task_ids or cfg.get("task_ids"))
    systems = build_cache_pair(runner)
    runner.check_models(list(systems.values()))
    eid = runner.start_experiment("caching", {"caching": cfg, "repeats": repeats, "task_ids": [t.id for t in tasks],
                                              "systems": {n: s.describe() for n, s in systems.items()}}, True)
    first: dict[tuple[str, str], str | None] = {}
    try:
        runner.warmup(runner.get_provider())
        for rep in range(1, repeats + 1):
            conds = list(systems)
            random.Random(runner.seed + rep).shuffle(conds)
            for cond in conds:
                for t in tasks:
                    def post(row, cond=cond, t=t):
                        ref = first.setdefault((cond, t.id), row["output_json"])
                        extra = json.loads(row["extra_json"])
                        extra["output_identical_to_first_repeat"] = (row["output_json"] == ref)
                        row["extra_json"] = json.dumps(extra)
                    runner.run_trial(eid, systems[cond], t, rep, postprocess=post)
        runner.finish(eid, "completed")
    except KeyboardInterrupt:
        runner.finish(eid, "interrupted"); raise
    except Exception as exc:
        runner.finish(eid, "failed", f"{type(exc).__name__}: {exc}"); raise
    return eid


def caching_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per condition: hit rate, totals, success; plus savings of cache_on versus cache_off (measured, not modelled)."""
    rows = []
    for cond, g in df.groupby("system"):
        lookups = g["cache_lookups"].fillna(0).sum()
        rows.append({"system": cond, "runs": len(g), "cache_hit_rate": (g["cache_hit"].fillna(0).sum() / lookups) if lookups else None,
                     "llm_calls": g["llm_calls"].sum(), "total_tokens": g["total_tokens"].sum(),
                     "total_time_s": g["exec_time_s"].sum(), "cpu_time_s": g["cpu_time_s"].sum(),
                     "energy_wh": g["energy_wh"].sum(min_count=1), "energy_types": ",".join(sorted(set(g["energy_type"].dropna()))) or "unavailable",
                     "success_rate": g["task_success"].mean()})
    out = pd.DataFrame(rows).set_index("system")
    if {"cache_on", "cache_off"} <= set(out.index):
        for col, name in [("llm_calls", "llm_calls_saved"), ("total_tokens", "tokens_saved"), ("total_time_s", "time_saved_s"),
                          ("energy_wh", "energy_saved_wh")]:
            out.loc["cache_on", name] = out.loc["cache_off", col] - out.loc["cache_on", col]
    return out.reset_index()
