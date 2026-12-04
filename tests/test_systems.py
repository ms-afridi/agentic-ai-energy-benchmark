from benchmark.evaluator import evaluate_task_output
from measurement.token_tracker import TokenTracker
from systems.multi_agent import MultiAgentSystem
from systems.optimised_agent import OptimisationConfig, OptimisedAgent
from systems.single_llm import SingleLLMSystem
from tests.fakes import FakeProvider


def by_id(tasks, tid):
    return next(t for t in tasks if t.id == tid)


def test_single_llm_one_call_and_tokens_reported(tasks):
    p = FakeProvider(tasks)
    tr = TokenTracker()
    res = SingleLLMSystem(p).run(by_id(tasks, "T05"), tr)
    assert evaluate_task_output(by_id(tasks, "T05"), res.output).success
    s = tr.summary()
    assert s["llm_calls"] == 1 and s["token_source"] == "runtime_reported" and s["total_tokens"] > 0


def test_single_llm_failure_is_recorded_not_raised(tasks):
    res = SingleLLMSystem(FakeProvider(tasks, fail_all=True)).run(by_id(tasks, "T05"), TokenTracker())
    assert res.output is None and res.error.startswith("llm_error")


def test_tokens_estimated_label_when_runtime_silent(tasks):
    p = FakeProvider(tasks)
    orig = p.generate

    def silent(*a, **k):
        r = orig(*a, **k)
        r.prompt_tokens = r.completion_tokens = None
        r.token_source = "unavailable"
        return r
    p.generate = silent
    tr = TokenTracker()
    SingleLLMSystem(p).run(by_id(tasks, "T05"), tr)
    assert tr.summary()["token_source"] == "estimated"


def test_multi_agent_happy_path_three_llm_calls(tasks):
    p = FakeProvider(tasks)
    tr = TokenTracker()
    res = MultiAgentSystem.simple(p, max_retries=2).run(by_id(tasks, "T01"), tr)
    assert p.roles == ["PLANNER", "EXECUTOR", "REVIEWER"]
    assert res.retries == 0 and res.agent_steps == 3 and tr.calls == 3
    assert evaluate_task_output(by_id(tasks, "T01"), res.output).success


def test_multi_agent_retries_after_bad_json_and_rejection(tasks):
    p = FakeProvider(tasks, bad_executor_calls=1, reviewer_rejects=1)
    res = MultiAgentSystem.simple(p, max_retries=2).run(by_id(tasks, "T01"), TokenTracker())
    assert res.retries == 2 and res.failed_attempts == 2
    assert evaluate_task_output(by_id(tasks, "T01"), res.output).success


def test_multi_agent_retry_bound_never_infinite(tasks):
    p = FakeProvider(tasks, reviewer_rejects=999)
    tr = TokenTracker()
    res = MultiAgentSystem.simple(p, max_retries=2).run(by_id(tasks, "T01"), tr)
    assert res.retries == 2 and p.roles.count("EXECUTOR") == 3
    assert res.output is not None      # last candidate is kept (and evaluated honestly)


def test_multi_agent_provider_outage_bounded(tasks):
    p = FakeProvider(tasks, fail_all=True)
    res = MultiAgentSystem.simple(p, max_retries=1).run(by_id(tasks, "T01"), TokenTracker())
    assert res.output is None and res.error and p.roles.count("EXECUTOR") == 2


def test_optimised_deterministic_routing_zero_llm_calls(tasks):
    p = FakeProvider(tasks)
    d = OptimisedAgent(lambda _t: p, OptimisationConfig(cache=False))
    tr = TokenTracker()
    res = d.run(by_id(tasks, "T01"), tr)
    assert tr.calls == 0 and res.notes["path"] == "deterministic_routing"
    # non-deterministic task still uses the agent
    res2 = d.run(by_id(tasks, "T13"), TokenTracker())
    assert res2.notes["path"] == "agent" and p.roles


def test_optimised_cache_hits_and_toggle(tasks):
    p = FakeProvider(tasks)
    cfg = OptimisationConfig(deterministic_routing=False, cache=True, plan_reuse=False, skip_llm_review=False)
    d = OptimisedAgent(lambda _t: p, cfg)
    t = by_id(tasks, "T05")
    r1, tr1 = d.run(t, tr := TokenTracker()), tr
    tr2 = TokenTracker()
    r2 = d.run(t, tr2)
    assert r1.cache_hit is False and r2.cache_hit is True and tr2.calls == 0 and r1.output == r2.output
    assert d.cache.hits == 1 and d.cache.lookups == 2
    off = OptimisedAgent(lambda _t: p, OptimisationConfig(deterministic_routing=False, cache=False, plan_reuse=False, skip_llm_review=False))
    assert off.run(t, TokenTracker()).cache_hit is None


def test_plan_reuse_saves_planner_calls(tasks):
    p = FakeProvider(tasks)
    cfg = OptimisationConfig(deterministic_routing=False, cache=False, plan_reuse=True, skip_llm_review=True)
    d = OptimisedAgent(lambda _t: p, cfg)
    d.run(by_id(tasks, "T05"), TokenTracker())
    d.run(by_id(tasks, "T06"), TokenTracker())       # same category (classification)
    assert p.roles.count("PLANNER") == 1 and "REVIEWER" not in p.roles


def test_ablation_helper():
    base = OptimisationConfig()
    assert base.without("cache").cache is False and base.cache is True


def test_model_routing_uses_configured_model(tasks, settings, exp_cfg):
    from systems import build_system
    exp_cfg["comparison"]["optimised"]["model_routing"] = True
    p = FakeProvider(tasks)
    s = build_system("D_optimised", settings, exp_cfg, provider=p)
    assert s.opt.model_routing and ("fake", "fake-model") in s.required_models()
