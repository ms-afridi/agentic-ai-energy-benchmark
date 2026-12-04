import sqlite3

import pytest

from database.repository import Repository


def _row(eid, **kw):
    base = {"experiment_id": eid, "timestamp_utc": "2026-01-01T00:00:00+00:00", "task_id": "T01", "system": "A_traditional",
            "trial": 1, "task_success": 1, "quality_score": 1.0, "exec_time_s": 0.1, "energy_wh": None, "energy_type": "unavailable"}
    base.update(kw)
    return base


def test_roundtrip_and_failed_trials_kept(tmp_path):
    repo = Repository(tmp_path / "x.db")
    repo.create_experiment("e1", "comparison", model="m", config_json={"a": 1})
    repo.insert_trial(_row("e1"))
    repo.insert_trial(_row("e1", task_success=0, error="boom"))
    df = repo.trials_df("e1")
    assert len(df) == 2 and df["error"].notna().sum() == 1 and df["energy_wh"].isna().all()
    assert repo.trials_df(kind="comparison").shape[0] == 2
    repo.finish_experiment("e1", "completed")
    assert repo.experiments_df().iloc[0]["status"] == "completed"
    assert repo.count_trials() == 2


def test_foreign_key_enforced_and_no_duplicate_experiment(tmp_path):
    repo = Repository(tmp_path / "x.db")
    with pytest.raises(sqlite3.IntegrityError):
        repo.insert_trial(_row("missing"))
    repo.create_experiment("e1", "caching")
    with pytest.raises(sqlite3.IntegrityError):
        repo.create_experiment("e1", "caching")


def test_break_even_tables(tmp_path):
    repo = Repository(tmp_path / "x.db")
    repo.create_experiment("e1", "break_even")
    repo.insert_curve("e1", [{"task_id": "T1", "repetitions": 5, "metric": "llm_calls", "agent_cumulative": 15.0, "software_cumulative": 3.0, "basis": "b"}])
    repo.insert_break_even_summary("e1", [{"task_id": "T1", "metric": "llm_calls", "break_even_tested": 5, "break_even_analytic": 1.0,
                                           "status": "break_even_in_range", "generation_cost": 3, "agent_per_run": 3, "software_per_run": 0}])
    assert len(repo.curve_df("e1")) == 1 and repo.break_even_summary_df("e1").iloc[0]["break_even_tested"] == 5
