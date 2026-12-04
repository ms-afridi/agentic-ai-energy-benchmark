import json

import pytest

from benchmark.evaluator import evaluate_output, evaluate_task_output
from benchmark.loader import BenchmarkError, load_tasks
from common import ROOT
from measurement.token_tracker import TokenTracker
from systems.traditional import SOLVERS, TraditionalSystem


def test_dataset_shape(tasks):
    assert len(tasks) >= 10
    assert len({t.id for t in tasks}) == len(tasks)
    assert any(not t.deterministic_solvable for t in tasks)
    assert all(t.difficulty in {"easy", "medium", "hard"} for t in tasks)


def test_traditional_solves_every_deterministic_task_and_validation_example(tasks):
    for t in tasks:
        res = TraditionalSystem().run(t, TokenTracker())
        if not t.deterministic_solvable:
            assert res.error and res.error.startswith("unsupported_task")
            continue
        assert evaluate_task_output(t, res.output).success, t.id
        for ex in t.validation_examples:
            out = SOLVERS[t.solver](ex["input"])
            assert evaluate_output(out, t.evaluation, t.output_schema, ex["expected"]).success, (t.id, out)


def test_expected_conforms_to_schema(tasks):
    from benchmark.evaluator import validate_against_schema
    for t in tasks:
        if t.expected and t.evaluation["method"] == "field_match":
            assert validate_against_schema(t.expected, t.output_schema) == [], t.id


def test_loader_rejects_bad_files(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"tasks": [{"id": "X"}]}))
    with pytest.raises(BenchmarkError):
        load_tasks(p)
    with pytest.raises(BenchmarkError):
        load_tasks(ROOT / "benchmark" / "tasks.json", task_ids=["NOPE"])


def test_filters(tasks):
    assert [t.id for t in load_tasks(ROOT / "benchmark" / "tasks.json", task_ids=["T02", "T01"])] == ["T01", "T02"]
    assert len(load_tasks(ROOT / "benchmark" / "tasks.json", limit=3)) == 3
