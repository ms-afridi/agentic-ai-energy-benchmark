"""System B: one LLM call per task, no planning, no review, no retry."""
from __future__ import annotations

from benchmark.evaluator import parse_json_object
from benchmark.loader import Task
from measurement.token_tracker import TokenTracker, TrackedModel
from providers.base import ModelProvider
from systems.base import BaseSystem, SystemResult
from systems.prompts import SINGLE_SYSTEM, task_block


class SingleLLMSystem(BaseSystem):
    name = "B_single_llm"
    uses_llm = True

    def __init__(self, provider: ModelProvider) -> None:
        self.provider = provider

    def required_models(self) -> list[tuple[str, str]]:
        return [(self.provider.name, self.provider.model)]

    def run(self, task: Task, tracker: TokenTracker) -> SystemResult:
        res = TrackedModel(self.provider, tracker).generate(task_block(task), system=SINGLE_SYSTEM, json_mode=True)
        if res.error:
            return SystemResult(error=f"llm_error: {res.error}", agent_steps=1)
        obj, err = parse_json_object(res.text)
        return SystemResult(output=obj, raw_text=res.text, error=err, agent_steps=1)

    def describe(self) -> dict:
        return {"name": self.name, "model": self.provider.model, "provider": self.provider.name}
