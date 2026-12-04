"""Experiment 3: System B (single LLM) across configured models, one model at a time (8 GB RAM safe)."""
from __future__ import annotations

import random

from common import cfg_get
from experiments.runner import Runner
from providers import build_provider
from systems.single_llm import SingleLLMSystem


def run_model_comparison(runner: Runner, trials: int | None = None, limit: int | None = None,
                         task_ids: list[str] | None = None) -> str:
    cfg = runner.exp_cfg["model_comparison"]
    trials = trials or cfg.get("trials", 2)
    tasks = runner.load_tasks(task_ids, limit)
    usable, skipped = [], []
    for entry in cfg["models"]:
        p = runner.get_provider(entry["provider"], entry["model"]) if runner._provider_override is None else runner._provider_override
        ok, msg = p.is_available()
        (usable if ok else skipped).append((entry, p, msg))
        runner.log.info("model %s/%s: %s", entry["provider"], entry["model"], msg)
    if not usable:
        from experiments.runner import RunnerError
        raise RunnerError("; ".join(m for _, _, m in skipped) or "no models configured")
    notes = "Skipped (unavailable): " + "; ".join(f"{e['provider']}/{e['model']}: {m}" for e, _, m in skipped) if skipped else None
    eid = runner.start_experiment("model_comparison", {"model_comparison": cfg, "trials": trials,
                                  "task_ids": [t.id for t in tasks], "skipped": [e for e, _, _ in skipped]}, True, notes)
    try:
        for entry, prov, _ in usable:           # models strictly sequential
            runner.warmup(prov)
            system = SingleLLMSystem(prov)
            for trial in range(1, trials + 1):
                order = list(tasks)
                random.Random(runner.seed + trial).shuffle(order)
                for t in order:
                    runner.run_trial(eid, system, t, trial)
            if hasattr(prov, "unload") and len(usable) > 1:
                prov.unload()
        runner.finish(eid, "completed", notes)
    except KeyboardInterrupt:
        runner.finish(eid, "interrupted"); raise
    except Exception as exc:
        runner.finish(eid, "failed", f"{type(exc).__name__}: {exc}"); raise
    return eid
