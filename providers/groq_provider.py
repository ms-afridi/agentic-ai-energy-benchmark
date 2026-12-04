"""OPTIONAL Groq provider (OpenAI-compatible HTTP API). Disabled by default.

Measurement semantics: client-side laptop measurements cover only the HTTP client; token counts and timings
are provider-reported; provider-side (GPU) energy is NOT available and must not be inferred as exact.
The API key is read from the environment (.env) and is never logged.
"""
from __future__ import annotations

import time

from common import get_env_secret
from providers.base import GenerationResult, ModelProvider


class GroqProvider(ModelProvider):
    name = "groq"
    energy_note = ("Groq: laptop energy covers the HTTP client only; provider GPU energy per request is "
                   "unavailable (not reported by the API). Token/timing values are provider-reported.")

    def __init__(self, model: str, base_url: str = "https://api.groq.com/openai/v1", timeout_s: float = 60,
                 max_output_tokens: int = 400, temperature: float = 0.0, enabled: bool = False) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.enabled = enabled

    def is_available(self) -> tuple[bool, str]:
        if not self.enabled:
            return False, "Groq provider is disabled (set llm.groq.enabled: true in config/settings.yaml)."
        if not get_env_secret("GROQ_API_KEY"):
            return False, "GROQ_API_KEY not set in .env."
        return True, "Groq provider configured (connectivity not checked)."

    def generate(self, prompt: str, system: str | None = None, json_mode: bool = False,
                 max_tokens: int | None = None) -> GenerationResult:
        import httpx

        res = GenerationResult(provider=self.name, model=self.model)
        ok, msg = self.is_available()
        if not ok:
            res.error = msg
            return res
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body: dict = {"model": self.model, "messages": messages, "temperature": self.temperature,
                      "max_tokens": max_tokens or self.max_output_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        try:
            r = httpx.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout_s,
                           headers={"Authorization": f"Bearer {get_env_secret('GROQ_API_KEY')}"})
            res.wall_s = time.perf_counter() - t0
            if r.status_code != 200:
                res.error = f"HTTP {r.status_code}: {r.text[:200]}"
                return res
            data = r.json()
        except Exception as exc:
            res.wall_s = time.perf_counter() - t0
            res.error = f"{type(exc).__name__}: {str(exc)[:200]}"  # message cannot contain the key
            return res
        usage = data.get("usage", {}) or {}
        res.text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
        res.prompt_tokens = usage.get("prompt_tokens")
        res.completion_tokens = usage.get("completion_tokens")
        res.token_source = "runtime_reported" if res.completion_tokens is not None else "unavailable"
        res.total_duration_s = usage.get("total_time")
        res.prompt_eval_s = usage.get("prompt_time")
        res.generation_s = usage.get("completion_time")
        res.provider_meta = {"queue_time": usage.get("queue_time")}
        return res
