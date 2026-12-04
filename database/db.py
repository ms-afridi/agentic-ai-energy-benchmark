"""SQLite schema and connection helper. Results are append-only (no UPDATE/DELETE of trial data)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY, kind TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT,
    status TEXT NOT NULL, model TEXT, model_version TEXT, provider TEXT, prompt_version TEXT,
    dataset_hash TEXT, seed INTEGER, config_json TEXT, hardware_json TEXT, software_json TEXT,
    energy_backends_json TEXT, baseline_json TEXT, notes TEXT
);
CREATE TABLE IF NOT EXISTS trials (
    id INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id),
    timestamp_utc TEXT NOT NULL, task_id TEXT, system TEXT NOT NULL, model TEXT, model_version TEXT, provider TEXT,
    trial INTEGER, task_success INTEGER, quality_score REAL, valid_json INTEGER,
    exec_time_s REAL, prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER, token_source TEXT,
    llm_calls INTEGER, agent_steps INTEGER, retries INTEGER, failed_attempts INTEGER,
    cache_hit INTEGER, cache_lookups INTEGER,
    cpu_time_s REAL, cpu_time_ollama_s REAL, cpu_util_pct_by_cpu_time REAL, cpu_percent_system_mean REAL,
    ram_python_peak_mb REAL, ram_ollama_peak_mb REAL, ram_system_peak_mb REAL, resource_samples INTEGER,
    energy_wh REAL, energy_type TEXT, energy_method TEXT, energy_details_json TEXT,
    llm_total_duration_s REAL, llm_load_duration_s REAL, llm_prompt_eval_s REAL, llm_eval_s REAL,
    prompt_version TEXT, error TEXT, output_json TEXT, extra_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_trials_exp ON trials(experiment_id);
CREATE TABLE IF NOT EXISTS break_even_curve (
    id INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id TEXT NOT NULL, task_id TEXT NOT NULL, repetitions INTEGER NOT NULL,
    metric TEXT NOT NULL, agent_cumulative REAL, software_cumulative REAL, basis TEXT
);
CREATE TABLE IF NOT EXISTS break_even_summary (
    id INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id TEXT NOT NULL, task_id TEXT NOT NULL, metric TEXT NOT NULL,
    break_even_tested INTEGER, break_even_analytic REAL, status TEXT, generation_cost REAL, agent_per_run REAL,
    software_per_run REAL, note TEXT
);
"""

TRIAL_COLUMNS = ["experiment_id", "timestamp_utc", "task_id", "system", "model", "model_version", "provider", "trial",
                 "task_success", "quality_score", "valid_json", "exec_time_s", "prompt_tokens", "completion_tokens",
                 "total_tokens", "token_source", "llm_calls", "agent_steps", "retries", "failed_attempts",
                 "cache_hit", "cache_lookups", "cpu_time_s", "cpu_time_ollama_s", "cpu_util_pct_by_cpu_time",
                 "cpu_percent_system_mean", "ram_python_peak_mb", "ram_ollama_peak_mb", "ram_system_peak_mb",
                 "resource_samples", "energy_wh", "energy_type", "energy_method", "energy_details_json",
                 "llm_total_duration_s", "llm_load_duration_s", "llm_prompt_eval_s", "llm_eval_s", "prompt_version",
                 "error", "output_json", "extra_json"]


def connect(path: str | Path) -> sqlite3.Connection:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
