"""Provider-independent model adapter interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GenerationResult:
    """Result of one model call. Token counts are None when the runtime did not report them."""
    text: str = ""
    provider: str = ""
    model: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    token_source: str = "unavailable"      # runtime_reported | estimated | unavailable
    wall_s: float = 0.0                    # client-side wall clock of the call
    total_duration_s: float | None = None  # provider/runtime reported
    load_duration_s: float | None = None
    prompt_eval_s: float | None = None
    generation_s: float | None = None
    error: str | None = None
    provider_meta: dict[str, Any] = field(default_factory=dict)


class ModelProvider(ABC):
    name: str = "base"
    model: str = ""

    @abstractmethod
    def generate(self, prompt: str, system: str | None = None, json_mode: bool = False,
                 max_tokens: int | None = None) -> GenerationResult:
        """Never raises for provider failures: returns a result with ``error`` set."""

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """(available, human readable message)."""

    def model_version(self) -> str | None:
        return None

    # Energy attribution statement for this provider (see methodology)
    energy_note: str = "Client-side laptop measurements only."
