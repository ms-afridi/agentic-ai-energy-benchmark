"""System D: optimised multi-agent workflow. Every optimisation is individually switchable.

deterministic_routing  tasks that deterministic software can solve bypass the LLM entirely (System A solver)
cache                  exact-request response cache (key = model + prompt version + instruction + canonical input)
plan_reuse             planner runs once per task category, plan reused afterwards
skip_llm_review        reviewer uses only the free deterministic schema check (no LLM review call)
max_retries            lower retry bound than System C
model_routing          choose a model by task difficulty (only useful when more than one model is installed)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Callable

from benchmark.evaluator import validate_against_schema
from benchmark.loader import Task
from measurement.token_tracker import TokenTracker
from providers.base import ModelProvider
from systems.base import BaseSystem, SystemResult
from systems.multi_agent import MultiAgentSystem
from systems.prompts import PROMPT_VERSION
from systems.traditional import TraditionalSystem


@dataclass
class OptimisationConfig:
    deterministic_routing: bool = True
    cache: bool = True
    plan_reuse: bool = True
    skip_llm_review: bool = True
    max_retries: int = 1
    model_routing: bool = False

    OPTIMISATIONS = ("deterministic_routing", "cache", "plan_reuse", "skip_llm_review", "model_routing")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "OptimisationConfig":
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in fields and k != "OPTIMISATIONS"})

    def without(self, opt: str) -> "OptimisationConfig":
        d = asdict(self)
        d[opt] = False
        return OptimisationConfig(**d)


class ResponseCache:
    def __init__(self) -> None:
        self.store: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.lookups = 0

    def get(self, key: str) -> dict[str, Any] | None:
        self.lookups += 1
        v = self.store.get(key)
        if v is not None:
            self.hits += 1
        return v

    def put(self, key: str, value: dict[str, Any]) -> None:
        self.store[key] = value

    def clear(self) -> None:
        self.store.clear()
        self.hits = self.lookups = 0


class OptimisedAgent(BaseSystem):
    uses_llm = True

    def __init__(self, provider_for: Callable[[Task], ModelProvider], opt: OptimisationConfig,
                 llm_review_base: bool = True, name: str = "D_optimised",
                 models: list[tuple[str, str]] | None = None) -> None:
        self.name = name
        self.opt = opt
        self.cache = ResponseCache()
        self.plans: dict[str, str] = {}
        self._models = models or []
        self._provider_for = provider_for
        self._traditional = TraditionalSystem()
        self._agent = MultiAgentSystem(provider_for, max_retries=opt.max_retries,
                                       llm_review=(llm_review_base and not opt.skip_llm_review),
                                       plan_store=self.plans if opt.plan_reuse else None, name=name, models=models)

    def required_models(self) -> list[tuple[str, str]]:
        return list(self._models)

    def reset_session(self) -> None:
        self.cache.clear()
        self.plans.clear()

    def _key(self, task: Task) -> str:
        model = self._provider_for(task).model
        blob = json.dumps([model, PROMPT_VERSION, task.instruction, task.input], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def run(self, task: Task, tracker: TokenTracker) -> SystemResult:
        key = self._key(task) if self.opt.cache else ""
        lookups = 0
        if self.opt.cache:
            lookups = 1
            cached = self.cache.get(key)
            if cached is not None:
                return SystemResult(output=json.loads(json.dumps(cached)), cache_hit=True, cache_lookups=1,
                                    notes={"path": "cache"})
        if self.opt.deterministic_routing and task.deterministic_solvable and task.solver:
            res = self._traditional.run(task, tracker)
            res.notes["path"] = "deterministic_routing"
        else:
            res = self._agent.run(task, tracker)
            res.notes["path"] = "agent"
        if self.opt.cache:
            res.cache_hit, res.cache_lookups = False, lookups
            if res.output is not None and not validate_against_schema(res.output, task.output_schema):
                self.cache.put(key, res.output)
        return res

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, **asdict(self.opt)}
