"""End-to-end tests with a scripted fake LLM (verifies plumbing, storage, analysis; NOT real LLM behaviour)."""
import json

import pytest

import common
from analysis.statistics import compare_to_baseline, summarise, system_summary, wilson_interval
from database.repository import Repository
from experiments.break_even import run_break_even
from experiments.caching import caching_summary, run_caching
from experiments.comparison import run_comparison
from experiments.model_comparison import run_model_comparison
from experiments.runner import Runner, RunnerError, export_all
from tests.fakes import FakeProvider


@pytest.fixture
def runner(tasks, settings, exp_cfg, tmp_path):
    exp_cfg["break_even"].update(exec_batch_size=20, exec_batches=2, agent_trials=2, task_ids=["T08"])
    repo = Repository(tmp_path / "t.db")
    return Runner(settings, exp_cfg, repo, provider=FakeProvider(tasks))


def test_comparison_all_systems_and_csv(runner, tmp_path):
    eid = run_comparison(runner, trials=2, ablation=True)
    df = runner.repo.trials_df(eid)
    assert set(df["system"]) >= {"A_traditional", "B_single_llm", "C_multi_agent", "D_optimised", "D_optimised-no_cache"}
    assert len(df[df["system"] == "A_traditional"]) == 13 * 2
    a = df[df["system"] == "A_traditional"]
    assert (a["llm_calls"] == 0).all() and a[a["task_id"] == "T13"]["task_success"].eq(0).all()   # unsupported task = recorded failure
    c = df[df["system"] == "C_multi_agent"]
    assert (c["llm_calls"] >= 3).all() and c["token_source"].eq("runtime_reported").all()
    assert runner.repo.experiments_df().iloc[0]["status"] == "completed"
    csv_file = tmp_path / "raw" / f"{eid}_trials.csv"
    assert csv_file.exists() and len(csv_file.read_text().splitlines()) == len(df) + 1
    assert df["energy_type"].isin(["estimated", "unavailable", "measured"]).all()
    sm = system_summary(df)
    assert {"success_rate", "exec_time_s_mean", "energy_types"} <= set(sm.columns)
    assert compare_to_baseline(sm, "llm_calls", "C_multi_agent")["ratio_vs_baseline"].notna().any()


def test_provider_unavailable_aborts_without_recording(tasks, settings, exp_cfg, tmp_path):
    class Down(FakeProvider):
        def is_available(self):
            return False, "Ollama down"
    r = Runner(settings, exp_cfg, Repository(tmp_path / "d.db"), provider=Down(tasks))
    with pytest.raises(RunnerError):
        run_comparison(r, trials=1, systems=["B_single_llm"], limit=1)
    assert r.repo.experiments_df().empty and r.repo.count_trials() == 0


def test_traditional_only_needs_no_llm(tasks, settings, exp_cfg, tmp_path):
    class Down(FakeProvider):
        def is_available(self):
            return False, "down"
    r = Runner(settings, exp_cfg, Repository(tmp_path / "d.db"), provider=Down(tasks))
    eid = run_comparison(r, trials=1, systems=["A_traditional"])
    assert r.repo.trials_df(eid).shape[0] == 13


def test_break_even_experiment(runner):
    eid = run_break_even(runner)
    df = runner.repo.trials_df(eid)
    assert {"E2_agent", "E2_generation", "E2_generated_exec"} <= set(df["system"])
    summ = runner.repo.break_even_summary_df(eid)
    llm = summ[summ["metric"] == "llm_calls"].iloc[0]
    assert llm["agent_per_run"] == 3 and llm["software_per_run"] == 0 and llm["generation_cost"] == 1
    assert llm["status"] == "break_even_in_range" and llm["break_even_tested"] == 1
    curve = runner.repo.curve_df(eid)
    assert set(curve["repetitions"]) == {1, 5, 10, 25, 50, 100, 500, 1000}
    assert "successful_completions" in set(curve["metric"])


def test_break_even_generation_failure_reported(tasks, settings, exp_cfg, tmp_path):
    from tests.fakes import BAD_CODE
    exp_cfg["break_even"].update(task_ids=["T08"], agent_trials=1, generation_max_attempts=2)
    r = Runner(settings, exp_cfg, Repository(tmp_path / "g.db"), provider=FakeProvider(tasks, codegen_responses=[BAD_CODE]))
    eid = run_break_even(r)
    s = r.repo.break_even_summary_df(eid)
    assert s.iloc[0]["status"] == "generation_failed" and r.repo.curve_df(eid).empty


def test_caching_experiment(runner):
    eid = run_caching(runner, repeats=3, task_ids=["T05", "T06"])
    df = runner.repo.trials_df(eid)
    s = caching_summary(df).set_index("system")
    assert s.loc["cache_on", "cache_hit_rate"] == pytest.approx(4 / 6)       # first repeat misses, then 2 repeats hit
    assert s.loc["cache_on", "llm_calls_saved"] == s.loc["cache_off", "llm_calls"] - s.loc["cache_on", "llm_calls"] > 0
    assert df["task_success"].eq(1).all()                                      # cached outputs also evaluated
    extras = [json.loads(x) for x in df[df["system"] == "cache_on"]["extra_json"]]
    assert all(e["output_identical_to_first_repeat"] for e in extras)


def test_model_comparison_and_export(runner, tmp_path):
    eid = run_model_comparison(runner, trials=1, limit=3)
    df = runner.repo.trials_df(eid)
    assert df["model"].eq("fake-model").all() and df["model_version"].eq("fake-v1").all()
    paths = export_all(runner.repo, tmp_path / "out")
    assert len(paths) == 4 and all(p.exists() for p in paths)


def test_stats_helpers():
    s = summarise([1, 2, 3, 4])
    assert s["mean"] == 2.5 and s["median"] == 2.5 and s["n"] == 4 and s["ci95_low"] < 2.5 < s["ci95_high"]
    assert summarise([5])["std"] is None and summarise([None])["n"] == 0
    lo, hi = wilson_interval(5, 10)
    assert lo < 0.5 < hi


def test_dashboard_empty_and_populated(runner, tmp_path, monkeypatch, settings):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(common, "load_settings", lambda *a, **k: settings)
    at = AppTest.from_file(str(common.ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    for page in ["System Comparison", "Break-Even Analysis", "Agent Efficiency", "Experiment History", "Methodology"]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page
        if page != "Methodology":
            assert any("No " in i.value for i in at.info), page         # honest empty state, no fake data
    run_comparison(runner, trials=1, systems=["A_traditional", "B_single_llm", "C_multi_agent", "D_optimised"], limit=4)
    run_break_even(runner)
    run_caching(runner, repeats=2, task_ids=["T05"])
    run_model_comparison(runner, trials=1, limit=2)
    at = AppTest.from_file(str(common.ROOT / "app.py"), default_timeout=60).run()
    for page in ["Overview", "System Comparison", "Break-Even Analysis", "Agent Efficiency", "Experiment History", "Methodology"]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
