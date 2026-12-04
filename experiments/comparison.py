"""Experiment 1: compare systems A-D on the same benchmark tasks with repeated trials."""
from __future__ import annotations

import random

from common import cfg_get
from experiments.runner import Runner
from systems import SYSTEM_NAMES, build_system
from systems.optimised_agent import OptimisationConfig


def run_comparison(runner: Runner, trials: int | None = None, systems: list[str] | None = None,
                   task_ids: list[str] | None = None, limit: int | None = None, ablation: bool | None = None) -> str:
    cfg = runner.exp_cfg["comparison"]
    trials = trials or cfg.get("trials", 3)
    names = list(systems or cfg.get("systems", SYSTEM_NAMES))
    ablation = cfg.get("ablation", False) if ablation is None else ablation
    if ablation and "D_optimised" in names:
        base = OptimisationConfig.from_dict(cfg.get("optimised", {}))
        names += [f"D_optimised-no_{o}" for o in OptimisationConfig.OPTIMISATIONS if getattr(base, o)]
    tasks = runner.load_tasks(task_ids, limit)
    provider = runner.get_provider()
    built = {n: build_system(n, runner.settings, runner.exp_cfg, provider=runner._provider_override or provider) for n in names}
    uses_llm = any(s.uses_llm for s in built.values())
    if uses_llm:
        runner.check_models(list(built.values()))
    eid = runner.start_experiment("comparison", {"comparison": cfg, "systems": {n: s.describe() for n, s in built.items()},
                                                 "trials": trials, "task_ids": [t.id for t in tasks]}, uses_llm)
    try:
        if uses_llm:
            runner.warmup(provider)
        for trial in range(1, trials + 1):
            if cfg.get("optimised", {}).get("clear_cache_between_trials", True):
                for s in built.values():
                    s.reset_session()
            order = [(n, t) for n in names for t in tasks]
            if cfg.get("randomize_order", True):
                random.Random(runner.seed + trial).shuffle(order)
            runner.log.info("--- comparison trial %d/%d (%d runs) ---", trial, trials, len(order))
            for n, t in order:
                runner.run_trial(eid, built[n], t, trial)
        runner.finish(eid, "completed")
    except KeyboardInterrupt:
        runner.finish(eid, "interrupted")
        raise
    except Exception as exc:
        runner.finish(eid, "failed", f"{type(exc).__name__}: {exc}")
        raise
    return eid
