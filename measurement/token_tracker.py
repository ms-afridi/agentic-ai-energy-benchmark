"""Per-trial LLM call accounting. Never invents token counts: estimates are labelled 'estimated'."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from providers.base import GenerationResult, ModelProvider


def estimate_tokens(text: str) -> int:
    """Rough heuristic (~4 characters per token). Only used when the runtime reports nothing."""
    return math.ceil(len(text) / 4) if text else 0


@dataclass
class TokenTracker:
    calls: int = 0
    failed_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    n_reported: int = 0
    n_estimated: int = 0
    llm_total_s: float = 0.0
    llm_load_s: float = 0.0
    llm_prompt_eval_s: float = 0.0
    llm_generation_s: float = 0.0
    models: set[str] = field(default_factory=set)

    def record(self, res: GenerationResult, prompt_text: str) -> None:
        self.calls += 1
        self.models.add(f"{res.provider}:{res.model}")
        if res.error:
            self.failed_calls += 1
        if res.completion_tokens is not None:
            self.n_reported += 1
            self.prompt_tokens += res.prompt_tokens if res.prompt_tokens is not None else estimate_tokens(prompt_text)
            self.completion_tokens += res.completion_tokens
            if res.prompt_tokens is None:
                self.n_estimated += 1
        elif not res.error:
            self.n_estimated += 1
            self.prompt_tokens += estimate_tokens(prompt_text)
            self.completion_tokens += estimate_tokens(res.text)
        self.llm_total_s += res.total_duration_s if res.total_duration_s is not None else res.wall_s
        self.llm_load_s += res.load_duration_s or 0.0
        self.llm_prompt_eval_s += res.prompt_eval_s or 0.0
        self.llm_generation_s += res.generation_s or 0.0

    @property
    def token_source(self) -> str:
        if self.calls == 0:
            return "not_applicable"
        if self.n_estimated == 0 and self.n_reported > 0:
            return "runtime_reported"
        if self.n_reported == 0:
            return "estimated" if self.n_estimated else "unavailable"
        return "mixed"

    def summary(self) -> dict:
        return {"llm_calls": self.calls, "llm_failed_calls": self.failed_calls,
                "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens, "token_source": self.token_source,
                "llm_total_duration_s": self.llm_total_s, "llm_load_duration_s": self.llm_load_s,
                "llm_prompt_eval_s": self.llm_prompt_eval_s, "llm_eval_s": self.llm_generation_s}


class TrackedModel:
    """Wraps a provider so every call is counted automatically."""

    def __init__(self, provider: ModelProvider, tracker: TokenTracker) -> None:
        self.provider = provider
        self.tracker = tracker

    def generate(self, prompt: str, system: str | None = None, json_mode: bool = False,
                 max_tokens: int | None = None) -> GenerationResult:
        res = self.provider.generate(prompt, system=system, json_mode=json_mode, max_tokens=max_tokens)
        self.tracker.record(res, (system or "") + prompt)
        return res
