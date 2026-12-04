"""System C: LangGraph planner -> executor -> reviewer workflow with bounded retries.

Graph:  planner -> executor -> reviewer --(approved or retries exhausted)--> END
                       ^------(rejected, retries left)----------|

Counting conventions
  agent_steps      node executions that actually ran (a skipped/reused plan counts 0)
  llm_calls        counted by TokenTracker (a deterministic-only review is a step with 0 LLM calls)
  retries          executor re-runs after the first attempt
  failed_attempts  attempts rejected by the reviewer (schema failure or LLM rejection)
The reviewer never sees the expected answer (no ground-truth leakage).
"""
from __future__ import annotations

import json
from typing import Any, Callable, TypedDict

from langgraph.graph import END, StateGraph

from benchmark.evaluator import parse_json_object, validate_against_schema
from benchmark.loader import Task
from measurement.token_tracker import TokenTracker, TrackedModel
from providers.base import ModelProvider
from systems.base import BaseSystem, SystemResult
from systems.prompts import (EXECUTOR_SYSTEM, PLANNER_SYSTEM, REVIEWER_SYSTEM, executor_prompt, planner_prompt,
                             reviewer_prompt)

DEFAULT_PLAN = "1. Read the input. 2. Apply the instruction. 3. Output the JSON object matching the schema."


class AgentState(TypedDict, total=False):
    plan: str
    candidate: dict | None
    raw: str
    feedback: str
    approved: bool
    attempts: int
    steps: int
    failed: int
    error: str | None
    review_parse_failed: int


class MultiAgentSystem(BaseSystem):
    uses_llm = True

    def __init__(self, provider_for: Callable[[Task], ModelProvider], max_retries: int = 2, llm_review: bool = True,
                 plan_store: dict[str, str] | None = None, name: str = "C_multi_agent",
                 models: list[tuple[str, str]] | None = None) -> None:
        """plan_store: if given, plans are cached per task category (plan reuse optimisation)."""
        self.name = name
        self._models = models or []
        self.provider_for = provider_for
        self.max_retries = max_retries
        self.llm_review = llm_review
        self.plan_store = plan_store
        self._graph = self._build()

    # ---- nodes (use self._ctx set per run)
    def _planner(self, state: AgentState) -> AgentState:
        task, model = self._ctx
        if self.plan_store is not None and task.category in self.plan_store:
            return {"plan": self.plan_store[task.category]}          # reused: no step, no LLM call
        res = model.generate(planner_prompt(task), system=PLANNER_SYSTEM, json_mode=True)
        obj, _ = parse_json_object(res.text) if not res.error else (None, "err")
        steps = obj.get("steps") if obj else None
        plan = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps)) if isinstance(steps, list) and steps else DEFAULT_PLAN
        if self.plan_store is not None:
            self.plan_store[task.category] = plan
        return {"plan": plan, "steps": state.get("steps", 0) + 1}

    def _executor(self, state: AgentState) -> AgentState:
        task, model = self._ctx
        res = model.generate(executor_prompt(task, state["plan"], state.get("feedback", "")),
                             system=EXECUTOR_SYSTEM, json_mode=True)
        if res.error:
            cand, err = None, f"llm_error: {res.error}"
        else:
            cand, err = parse_json_object(res.text)
        return {"candidate": cand, "raw": res.text, "error": err, "attempts": state.get("attempts", 0) + 1,
                "steps": state.get("steps", 0) + 1}

    def _reviewer(self, state: AgentState) -> AgentState:
        task, model = self._ctx
        upd: AgentState = {"steps": state.get("steps", 0) + 1}
        cand = state.get("candidate")
        if cand is None:
            upd.update(approved=False, failed=state.get("failed", 0) + 1,
                       feedback="Your output was not a valid JSON object. Reply with one valid JSON object only.")
            return upd
        errs = validate_against_schema(cand, task.output_schema)
        if errs:
            upd.update(approved=False, failed=state.get("failed", 0) + 1,
                       feedback="Schema errors: " + "; ".join(errs[:4]))
            return upd
        if not self.llm_review:
            upd["approved"] = True
            return upd
        res = model.generate(reviewer_prompt(task, cand), system=REVIEWER_SYSTEM, json_mode=True)
        verdict, _ = parse_json_object(res.text) if not res.error else (None, "err")
        if verdict is None or "approved" not in verdict:
            upd.update(approved=True, review_parse_failed=state.get("review_parse_failed", 0) + 1)  # accept if unparsable
        elif verdict["approved"] is True:
            upd["approved"] = True
        else:
            upd.update(approved=False, failed=state.get("failed", 0) + 1, feedback=str(verdict.get("feedback", ""))[:300])
        return upd

    def _route(self, state: AgentState) -> str:
        if state.get("approved") or state.get("attempts", 1) - 1 >= self.max_retries:
            return END
        return "executor"

    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("planner", self._planner)
        g.add_node("executor", self._executor)
        g.add_node("reviewer", self._reviewer)
        g.set_entry_point("planner")
        g.add_edge("planner", "executor")
        g.add_edge("executor", "reviewer")
        g.add_conditional_edges("reviewer", self._route, {"executor": "executor", END: END})
        return g.compile()

    def reset_session(self) -> None:
        if self.plan_store is not None:
            self.plan_store.clear()

    def run(self, task: Task, tracker: TokenTracker) -> SystemResult:
        provider = self.provider_for(task)
        self._ctx = (task, TrackedModel(provider, tracker))
        try:
            state = self._graph.invoke({"steps": 0, "failed": 0, "attempts": 0},
                                       config={"recursion_limit": 6 + 3 * (self.max_retries + 1)})
        except Exception as exc:  # includes GraphRecursionError: bounded by design
            return SystemResult(error=f"agent_error: {type(exc).__name__}: {exc}")
        attempts = state.get("attempts", 0)
        cand = state.get("candidate")
        err = None if (cand is not None and state.get("approved")) else state.get("error")
        notes = {"approved": bool(state.get("approved")), "model": provider.model,
                 "review_parse_failed": state.get("review_parse_failed", 0)}
        return SystemResult(output=cand, raw_text=state.get("raw", ""), error=err, agent_steps=state.get("steps", 0),
                            retries=max(0, attempts - 1), failed_attempts=state.get("failed", 0), notes=notes)

    @classmethod
    def simple(cls, provider: ModelProvider, **kw: Any) -> "MultiAgentSystem":
        return cls(lambda _t: provider, models=[(provider.name, provider.model)], **kw)

    def required_models(self) -> list[tuple[str, str]]:
        return list(self._models)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "max_retries": self.max_retries, "llm_review": self.llm_review,
                "plan_reuse": self.plan_store is not None}
