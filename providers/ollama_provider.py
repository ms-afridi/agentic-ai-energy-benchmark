"""Ollama provider (local inference). Uses the official ``ollama`` Python client."""
from __future__ import annotations

import time
from typing import Any

from providers.base import GenerationResult, ModelProvider

NS = 1e9


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a pydantic-style response object or a dict (client versions differ)."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _secs(ns: Any) -> float | None:
    return float(ns) / NS if isinstance(ns, (int, float)) else None


class OllamaProvider(ModelProvider):
    name = "ollama"
    energy_note = ("Energy is measured on this laptop only (Ollama runs locally); "
                   "the Ollama process CPU/RAM are attributed to the call.")

    def __init__(self, model: str, host: str = "http://localhost:11434", timeout_s: float = 300,
                 keep_alive: str = "10m", num_ctx: int = 4096, max_output_tokens: int = 400,
                 temperature: float = 0.0, seed: int = 42) -> None:
        import ollama  # local import keeps tests lightweight

        self.model = model
        self.host = host
        self.keep_alive = keep_alive
        self.options = {"temperature": temperature, "seed": seed, "num_ctx": num_ctx,
                        "num_predict": max_output_tokens}
        self._client = ollama.Client(host=host, timeout=timeout_s)

    def _list_models(self) -> list[Any]:
        resp = self._client.list()
        return list(_get(resp, "models", []) or [])

    def is_available(self) -> tuple[bool, str]:
        try:
            models = self._list_models()
        except Exception as exc:
            return False, f"Ollama server not reachable at {self.host}: {type(exc).__name__}: {exc}"
        names = [str(_get(m, "model") or _get(m, "name") or "") for m in models]
        if any(n == self.model or n == f"{self.model}:latest" for n in names):
            return True, f"Model '{self.model}' is available."
        return False, f"Model '{self.model}' not found in Ollama (installed: {names}). Run: ollama pull {self.model}"

    def model_version(self) -> str | None:
        try:
            for m in self._list_models():
                if str(_get(m, "model") or _get(m, "name")) in (self.model, f"{self.model}:latest"):
                    digest = _get(m, "digest")
                    return f"digest:{str(digest)[:12]}" if digest else None
        except Exception:
            return None
        return None

    def unload(self) -> None:
        """Ask Ollama to free the model from RAM (used between models on 8 GB machines)."""
        try:
            self._client.generate(model=self.model, prompt="", keep_alive=0)
        except Exception:
            pass

    def generate(self, prompt: str, system: str | None = None, json_mode: bool = False,
                 max_tokens: int | None = None) -> GenerationResult:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        options = dict(self.options)
        if max_tokens:
            options["num_predict"] = max_tokens
        res = GenerationResult(provider=self.name, model=self.model)
        t0 = time.perf_counter()
        try:
            resp = self._client.chat(model=self.model, messages=messages, options=options,
                                     format="json" if json_mode else None, keep_alive=self.keep_alive)
        except Exception as exc:  # connection refused, timeout, model missing, ...
            res.wall_s = time.perf_counter() - t0
            res.error = f"{type(exc).__name__}: {exc}"
            return res
        res.wall_s = time.perf_counter() - t0
        res.text = str(_get(_get(resp, "message"), "content", "") or "")
        res.prompt_tokens = _get(resp, "prompt_eval_count")
        res.completion_tokens = _get(resp, "eval_count")
        res.token_source = "runtime_reported" if res.completion_tokens is not None else "unavailable"
        res.total_duration_s = _secs(_get(resp, "total_duration"))
        res.load_duration_s = _secs(_get(resp, "load_duration"))
        res.prompt_eval_s = _secs(_get(resp, "prompt_eval_duration"))
        res.generation_s = _secs(_get(resp, "eval_duration"))
        res.provider_meta = {"done_reason": _get(resp, "done_reason")}
        return res
