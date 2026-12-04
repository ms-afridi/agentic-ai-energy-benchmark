"""Provider factory."""
from __future__ import annotations

from typing import Any

from common import cfg_get
from providers.base import GenerationResult, ModelProvider


def build_provider(provider: str, model: str | None, settings: dict[str, Any]) -> ModelProvider:
    seed = int(cfg_get(settings, "project.seed", 42))
    if provider == "ollama":
        from providers.ollama_provider import OllamaProvider

        c = cfg_get(settings, "llm.ollama", {})
        return OllamaProvider(model=model or c["model"], host=c.get("host", "http://localhost:11434"),
                              timeout_s=c.get("timeout_s", 300), keep_alive=c.get("keep_alive", "10m"),
                              num_ctx=c.get("num_ctx", 4096), max_output_tokens=c.get("max_output_tokens", 400),
                              temperature=c.get("temperature", 0.0), seed=seed)
    if provider == "groq":
        from providers.groq_provider import GroqProvider

        c = cfg_get(settings, "llm.groq", {})
        return GroqProvider(model=model or c["model"], base_url=c.get("base_url", "https://api.groq.com/openai/v1"),
                            timeout_s=c.get("timeout_s", 60), max_output_tokens=c.get("max_output_tokens", 400),
                            temperature=c.get("temperature", 0.0), enabled=bool(c.get("enabled", False)))
    raise ValueError(f"Unknown provider '{provider}'")


__all__ = ["build_provider", "GenerationResult", "ModelProvider"]
