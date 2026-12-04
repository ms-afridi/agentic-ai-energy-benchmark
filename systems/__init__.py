"""System factory: builds A/B/C/D (and D ablation variants 'D_optimised-no_<opt>') from configuration."""
from __future__ import annotations

from typing import Any, Callable

from benchmark.loader import Task
from common import cfg_get
from providers import build_provider
from providers.base import ModelProvider
from systems.base import BaseSystem
from systems.multi_agent import MultiAgentSystem
from systems.optimised_agent import OptimisationConfig, OptimisedAgent
from systems.single_llm import SingleLLMSystem
from systems.traditional import TraditionalSystem

SYSTEM_NAMES = ["A_traditional", "B_single_llm", "C_multi_agent", "D_optimised"]


def build_system(name: str, settings: dict[str, Any], exp_cfg: dict[str, Any],
                 provider: ModelProvider | None = None) -> BaseSystem:
    """``provider`` overrides the default provider (used by tests and by model comparison)."""
    base = name.split("-no_")[0]
    if base == "A_traditional":
        return TraditionalSystem()
    prov = provider or build_provider(cfg_get(settings, "llm.default_provider", "ollama"), None, settings)
    ccfg = exp_cfg.get("comparison", {})
    if base == "B_single_llm":
        return SingleLLMSystem(prov)
    if base == "C_multi_agent":
        ma = ccfg.get("multi_agent", {})
        return MultiAgentSystem.simple(prov, max_retries=ma.get("max_retries", 2), llm_review=ma.get("llm_review", True))
    if base == "D_optimised":
        opt = OptimisationConfig.from_dict(ccfg.get("optimised", {}))
        if "-no_" in name:
            opt = opt.without(name.split("-no_")[1])
        resolver: Callable[[Task], ModelProvider] = lambda _t: prov
        models = [(prov.name, prov.model)]
        if opt.model_routing:
            routing = ccfg.get("routing", {})
            cache: dict[str, ModelProvider] = {}

            def resolver(t: Task) -> ModelProvider:  # type: ignore[misc]
                m = routing.get(t.difficulty, prov.model)
                if m not in cache:
                    cache[m] = prov if m == prov.model else build_provider(prov.name, m, settings)
                return cache[m]

            models = sorted({(prov.name, m) for m in routing.values()} | {(prov.name, prov.model)})
        return OptimisedAgent(resolver, opt, llm_review_base=ccfg.get("multi_agent", {}).get("llm_review", True),
                              name=name, models=models)
    raise ValueError(f"Unknown system {name}")
