from experiments.break_even import build_curve, compute_break_even, cumulative_cost

REPS = [1, 5, 10, 25, 50, 100, 500, 1000]


def test_cumulative():
    assert cumulative_cost(10, 2, 5) == 25


def test_break_even_found_in_range():
    r = compute_break_even(generation_cost=100, agent_per_run=10, software_per_run=0, repetitions=REPS)
    assert r["status"] == "break_even_in_range" and r["tested"] == 25 and r["analytic"] == 10   # n=10 ties, n=25 wins


def test_strictly_lower_required():
    r = compute_break_even(3, 3, 0, REPS)      # tie at n=1, wins at n=5
    assert r["tested"] == 5


def test_no_break_even_in_range_reports_extrapolation():
    r = compute_break_even(1e6, 1, 0, REPS)
    assert r["status"] == "no_break_even_in_range" and r["tested"] is None and r["analytic"] == 1e6
    assert "extrapolation" in r["note"]


def test_never_when_software_not_cheaper():
    r = compute_break_even(5, 1, 2, REPS)
    assert r["status"] == "never" and r["analytic"] is None


def test_unavailable_when_missing_measurement():
    assert compute_break_even(None, 1, 0, REPS)["status"] == "unavailable"
    assert compute_break_even(1, None, 0, REPS)["tested"] is None


def test_free_generation_breaks_even_immediately():
    assert compute_break_even(0, 1, 0.1, REPS)["tested"] == 1


def test_curve_skips_unavailable_metric_and_has_success_rows():
    costs = {"energy_wh": {"generation": None, "agent": 1.0, "software": 0.0}, "llm_calls": {"generation": 3, "agent": 3, "software": 0}}
    rows = build_curve("T1", costs, [1, 10], 0.5, 1.0)
    metrics = {r["metric"] for r in rows}
    assert metrics == {"llm_calls", "successful_completions"}
    sc = [r for r in rows if r["metric"] == "successful_completions" and r["repetitions"] == 10][0]
    assert sc["agent_cumulative"] == 5.0 and sc["software_cumulative"] == 10.0
