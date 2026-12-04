"""Common interface for the four experimental systems."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from benchmark.loader import Task
from measurement.token_tracker import TokenTracker


@dataclass
class SystemResult:
    output: dict[str, Any] | None = None
    raw_text: str = ""
    error: str | None = None
    agent_steps: int = 0
    retries: int = 0
    failed_attempts: int = 0
    cache_hit: bool | None = None       # None = cache not used by this system
    cache_lookups: int = 0
    notes: dict[str, Any] = field(default_factory=dict)


class BaseSystem(ABC):
    name = "base"
    uses_llm = False

    @abstractmethod
    def run(self, task: Task, tracker: TokenTracker) -> SystemResult: ...

    def reset_session(self) -> None:
        """Clear per-session state (caches, plan stores)."""

    def required_models(self) -> list[tuple[str, str]]:
        return []

    def describe(self) -> dict[str, Any]:
        return {"name": self.name}
