import pytest

from experiments.codegen import (CodegenSystem, DEFAULT_ALLOWED, GeneratedExecSystem, extract_code, load_function,
                                 run_in_subprocess, screen_code, validate_code)
from measurement.token_tracker import TokenTracker
from tests.fakes import BAD_CODE, GOOD_T08, FakeProvider


def by_id(tasks, tid):
    return next(t for t in tasks if t.id == tid)


def test_screen_rejects_dangerous_code():
    assert screen_code("import os\ndef solve(d): return {}", DEFAULT_ALLOWED)
    assert screen_code("def solve(d):\n    return open('f')", DEFAULT_ALLOWED)
    assert screen_code("def solve(d):\n    return d.__class__", DEFAULT_ALLOWED)
    assert screen_code("x = 1", DEFAULT_ALLOWED)                     # no solve()
    assert screen_code("import re\ndef solve(d): return {}", DEFAULT_ALLOWED) == []


def test_load_function_blocks_imports_at_runtime():
    with pytest.raises(Exception):
        load_function("def solve(d):\n    import os\n    return {}", DEFAULT_ALLOWED)


def test_extract_code():
    assert "def solve" in extract_code(GOOD_T08)
    assert extract_code("no code here") is None


def test_validation_uses_validation_examples(tasks):
    t = by_id(tasks, "T08")
    assert validate_code(t, extract_code(GOOD_T08), DEFAULT_ALLOWED) == []
    assert validate_code(t, extract_code(BAD_CODE), DEFAULT_ALLOWED)


def test_subprocess_timeout():
    out = run_in_subprocess("def solve(d):\n    while True: pass", [{}], DEFAULT_ALLOWED, timeout_s=1.5)
    assert out[0]["error"] == "timeout"


def test_codegen_retries_then_succeeds(tasks):
    p = FakeProvider(tasks, codegen_responses=[BAD_CODE, GOOD_T08])
    sys_ = CodegenSystem(p, DEFAULT_ALLOWED, max_attempts=3)
    tr = TokenTracker()
    res = sys_.run(by_id(tasks, "T08"), tr)
    assert res.notes["attempts"] == 2 and res.failed_attempts == 1 and sys_.code and res.output["order_id"] == 4821
    assert tr.calls == 2


def test_codegen_bounded_failure(tasks):
    p = FakeProvider(tasks, codegen_responses=[BAD_CODE])
    res = CodegenSystem(p, DEFAULT_ALLOWED, max_attempts=2).run(by_id(tasks, "T08"), TokenTracker())
    assert res.error.startswith("generation_failed") and res.notes["attempts"] == 2


def test_generated_exec_runs_batch(tasks):
    ex = GeneratedExecSystem(extract_code(GOOD_T08), DEFAULT_ALLOWED, 50)
    res = ex.run(by_id(tasks, "T08"), TokenTracker())
    assert res.notes["batch_size"] == 50 and res.output["quantity"] == 3
