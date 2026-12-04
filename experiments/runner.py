"""Experiment runner core + command line interface.

Usage (from the project root, venv active):
    python -m experiments.runner check
    python -m experiments.runner comparison --trials 1 --limit-tasks 3 --systems A_traditional,B_single_llm
    python -m experiments.runner break-even --tasks T08 --agent-trials 2
    python -m experiments.runner caching --repeats 3 --tasks T01,T05
    python -m experiments.runner model-comparison --trials 1 --limit-tasks 3
    python -m experiments.runner export
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable

from benchmark.evaluator import evaluate_task_output
from benchmark.loader import Task, file_sha256, load_tasks
from common import (cfg_get, load_env, load_experiment_config, load_settings, new_experiment_id, resolve_path,
                    setup_logging, utc_now_iso)
from database.db import TRIAL_COLUMNS
from database.repository import Repository
from measurement.energy_monitor import EnergyMonitor
from measurement.hardware_info import collect_hardware_info, collect_software_info
from measurement.resource_monitor import ResourceMonitor
from measurement.session import MeasurementSession
from measurement.token_tracker import TokenTracker
from providers import build_provider
from providers.base import ModelProvider
from systems.base import BaseSystem, SystemResult
from systems.prompts import prompt_fingerprint


class RunnerError(RuntimeError):
    pass


class Runner:
    def __init__(self, settings: dict[str, Any], exp_cfg: dict[str, Any], repo: Repository,
                 provider: ModelProvider | None = None, energy: EnergyMonitor | None = None,
                 logger: logging.Logger | None = None) -> None:
        self.settings, self.exp_cfg, self.repo = settings, exp_cfg, repo
        self.log = logger or logging.getLogger("agentenergy")
        self.energy = energy or EnergyMonitor(settings)
        self._provider_override = provider
        self._providers: dict[tuple[str, str | None], ModelProvider] = {}
        self.tasks_path = resolve_path(settings, "tasks_file")
        self.seed = int(cfg_get(settings, "project.seed", 42))
        self._csv_paths: dict[str, Path] = {}

    # ------------------------------------------------------------ providers / tasks
    def get_provider(self, name: str | None = None, model: str | None = None) -> ModelProvider:
        if self._provider_override is not None:
            return self._provider_override
        name = name or cfg_get(self.settings, "llm.default_provider", "ollama")
        key = (name, model)
        if key not in self._providers:
            self._providers[key] = build_provider(name, model, self.settings)
        return self._providers[key]

    def load_tasks(self, task_ids: list[str] | None = None, limit: int | None = None) -> list[Task]:
        task_ids = task_ids or cfg_get(self.exp_cfg, "benchmark.task_ids")
        limit = limit or cfg_get(self.exp_cfg, "benchmark.tasks_limit")
        return load_tasks(self.tasks_path, task_ids, limit)

    def check_models(self, systems: list[BaseSystem]) -> None:
        """Abort (before any data is recorded) when a required model is unavailable."""
        needed = {m for s in systems for m in s.required_models()}
        for prov, model in sorted(needed):
            ok, msg = self.get_provider(prov, model).is_available()
            self.log.info("model check %s/%s: %s", prov, model, msg)
            if not ok:
                raise RunnerError(msg)

    # ------------------------------------------------------------ experiment lifecycle
    def start_experiment(self, kind: str, config: dict[str, Any], uses_llm: bool, notes: str | None = None) -> str:
        eid = new_experiment_id(kind)
        prov = self.get_provider() if uses_llm else None
        host = cfg_get(self.settings, "llm.ollama.host", "http://localhost:11434")
        self.repo.create_experiment(
            eid, kind, model=prov.model if prov else None, model_version=prov.model_version() if prov else None,
            provider=prov.name if prov else None, prompt_version=prompt_fingerprint(),
            dataset_hash=file_sha256(self.tasks_path), seed=self.seed, config_json={"experiment": config, "settings": self.settings},
            hardware_json=collect_hardware_info(host), software_json=collect_software_info(),
            energy_backends_json=self.energy.describe(), baseline_json=self.idle_baseline(), notes=notes)
        raw = resolve_path(self.settings, "raw_dir")
        raw.mkdir(parents=True, exist_ok=True)
        path = raw / f"{eid}_trials.csv"
        with open(path, "x", newline="", encoding="utf-8") as fh:  # 'x' = never overwrite
            csv.writer(fh).writerow(TRIAL_COLUMNS)
        self._csv_paths[eid] = path
        self.log.info("Started experiment %s (raw CSV: %s)", eid, path)
        return eid

    def idle_baseline(self) -> dict[str, Any] | None:
        secs = float(cfg_get(self.settings, "measurement.idle_baseline_s", 0) or 0)
        if secs <= 0:
            return None
        self.log.info("Measuring idle baseline for %.0f s (please leave the laptop idle)...", secs)
        mon = ResourceMonitor(cfg_get(self.settings, "measurement.sample_interval_s", 0.25))
        mon.start()
        time.sleep(secs)
        st = mon.stop()
        return {"duration_s": secs, "cpu_percent_system_mean": st.cpu_percent_system_mean,
                "ram_system_used_mb": st.ram_system_used_peak_mb, "note": "Idle system load before the experiment"}

    def warmup(self, provider: ModelProvider) -> dict[str, Any]:
        """One untimed-in-results warm-up call so model loading is not charged to the first trial. Logged, not hidden."""
        if not cfg_get(self.settings, "llm.ollama.warmup", True):
            return {"warmup": False}
        res = provider.generate("Reply with the JSON object {\"ok\": true}", json_mode=True, max_tokens=20)
        info = {"warmup": True, "model": provider.model, "wall_s": res.wall_s, "load_duration_s": res.load_duration_s,
                "error": res.error}
        self.log.info("Warm-up call: %s", info)
        return info

    def finish(self, eid: str, status: str, notes: str | None = None) -> None:
        self.repo.finish_experiment(eid, status, notes)
        self.log.info("Experiment %s finished: %s", eid, status)

    # ------------------------------------------------------------ single trial
    def run_trial(self, eid: str, system: BaseSystem, task: Task, trial: int, label: str | None = None,
                  postprocess: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        tracker = TokenTracker()
        result = SystemResult()
        with MeasurementSession(self.settings, self.energy) as m:
            try:
                result = system.run(task, tracker)
            except Exception as exc:  # backstop: never lose a trial
                result = SystemResult(error=f"unhandled_error: {type(exc).__name__}: {exc}")
        ev = evaluate_task_output(task, result.output)   # evaluation cost is deliberately outside the window
        tok = tracker.summary()
        models = sorted({m_.split(":", 1)[1] for m_ in tracker.models})
        provs = sorted({m_.split(":", 1)[0] for m_ in tracker.models})
        version = None
        if models and (self._provider_override or provs == ["ollama"]):
            try:
                version = self.get_provider(provs[0], models[0]).model_version()
            except Exception:
                version = None
        row: dict[str, Any] = {
            "experiment_id": eid, "timestamp_utc": utc_now_iso(), "task_id": task.id, "system": label or system.name,
            "model": ",".join(models) or None, "model_version": version, "provider": ",".join(provs) or None,
            "trial": trial, "task_success": int(ev.success), "quality_score": ev.quality, "valid_json": int(ev.valid_json),
            "prompt_tokens": tok["prompt_tokens"], "completion_tokens": tok["completion_tokens"],
            "total_tokens": tok["total_tokens"], "token_source": tok["token_source"], "llm_calls": tok["llm_calls"],
            "agent_steps": result.agent_steps, "retries": result.retries, "failed_attempts": result.failed_attempts,
            "cache_hit": None if result.cache_hit is None else int(result.cache_hit), "cache_lookups": result.cache_lookups,
            "llm_total_duration_s": tok["llm_total_duration_s"], "llm_load_duration_s": tok["llm_load_duration_s"],
            "llm_prompt_eval_s": tok["llm_prompt_eval_s"], "llm_eval_s": tok["llm_eval_s"],
            "prompt_version": prompt_fingerprint(), "error": result.error,
            "output_json": json.dumps(result.output, ensure_ascii=False) if result.output is not None else None,
            "extra_json": json.dumps({"eval_details": ev.details, "schema_errors": ev.errors, "notes": result.notes,
                                      "failed_llm_calls": tok["llm_failed_calls"]}, default=str),
        }
        row.update(m.result)
        if postprocess:
            postprocess(row)
        self.repo.insert_trial(row)
        with open(self._csv_paths[eid], "a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=TRIAL_COLUMNS, extrasaction="ignore").writerow(row)
        e = row["energy_wh"]
        self.log.info("%s | %s | trial %s | success=%s | %.2fs | calls=%s | energy=%s", row["system"], task.id, trial,
                      row["task_success"], row["exec_time_s"], row["llm_calls"],
                      f"{e:.5f}Wh({row['energy_type']})" if e is not None else "unavailable")
        return row


# ====================================================================== CLI
def export_all(repo: Repository, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    files = {"trials": repo.trials_df(), "experiments": repo.experiments_df(), "break_even_curve": repo.curve_df(),
             "break_even_summary": repo.break_even_summary_df()}
    paths = []
    for name, df in files.items():
        p = out_dir / f"export_{name}_{stamp}.csv"
        df.to_csv(p, index=False)
        paths.append(p)
    return paths


def _split(v: str | None) -> list[str] | None:
    return [x.strip() for x in v.split(",") if x.strip()] if v else None


def build_runner(provider: ModelProvider | None = None) -> tuple[Runner, dict, dict]:
    load_env()
    settings, exp_cfg = load_settings(), load_experiment_config()
    log = setup_logging(settings)
    repo = Repository(resolve_path(settings, "database"))
    return Runner(settings, exp_cfg, repo, provider=provider, logger=log), settings, exp_cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="experiments.runner", description="AgentEnergy Lab experiment runner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="check Ollama, model, energy backends, benchmark")
    c = sub.add_parser("comparison", help="Experiment 1: compare systems A-D")
    c.add_argument("--trials", type=int); c.add_argument("--limit-tasks", type=int)
    c.add_argument("--tasks"); c.add_argument("--systems"); c.add_argument("--ablation", action="store_true")
    b = sub.add_parser("break-even", help="Experiment 2: generated software vs agent every time")
    b.add_argument("--tasks"); b.add_argument("--agent-trials", type=int)
    k = sub.add_parser("caching", help="Experiment 4: repeated request caching")
    k.add_argument("--repeats", type=int); k.add_argument("--tasks")
    m = sub.add_parser("model-comparison", help="Experiment 3: compare configured models (System B)")
    m.add_argument("--trials", type=int); m.add_argument("--limit-tasks", type=int); m.add_argument("--tasks")
    e = sub.add_parser("export", help="export all raw data to results/processed")
    e.add_argument("--out")
    args = ap.parse_args(argv)

    runner, settings, exp_cfg = build_runner()
    try:
        if args.cmd == "check":
            from experiments.checks import run_checks
            return run_checks(runner)
        if args.cmd == "export":
            out = Path(args.out) if args.out else resolve_path(settings, "processed_dir")
            for p in export_all(runner.repo, out):
                print("wrote", p)
            return 0
        if args.cmd == "comparison":
            from experiments.comparison import run_comparison
            eid = run_comparison(runner, trials=args.trials, systems=_split(args.systems), task_ids=_split(args.tasks),
                                 limit=args.limit_tasks, ablation=args.ablation)
        elif args.cmd == "break-even":
            from experiments.break_even import run_break_even
            eid = run_break_even(runner, task_ids=_split(args.tasks), agent_trials=args.agent_trials)
        elif args.cmd == "caching":
            from experiments.caching import run_caching
            eid = run_caching(runner, repeats=args.repeats, task_ids=_split(args.tasks))
        else:
            from experiments.model_comparison import run_model_comparison
            eid = run_model_comparison(runner, trials=args.trials, limit=args.limit_tasks, task_ids=_split(args.tasks))
        print(f"\nExperiment {eid} complete. Raw CSV: results/raw/{eid}_trials.csv ; database: {runner.repo.path}")
        return 0
    except RunnerError as exc:
        print(f"\nERROR: {exc}\nNo experiment was recorded. Run `python -m experiments.runner check` for diagnostics.")
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted. Trials completed so far are saved and the experiment is marked 'interrupted'.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
