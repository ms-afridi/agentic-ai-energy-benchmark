"""TEST DOUBLE ONLY. Never used by the experiment runner or dashboard; lives in tests/ on purpose."""
from __future__ import annotations

import json
import re

from benchmark.loader import Task
from providers.base import GenerationResult, ModelProvider
from systems.traditional import SOLVERS

GOOD_T08 = '''```python
import re
def solve(d):
    m = re.search(r"Order #?(\\d+) was placed by (.+?) for (\\d+) units? of (.+?) at (\\d+(?:\\.\\d+)?) each", d["text"])
    return {"order_id": int(m.group(1)), "customer": m.group(2), "product": m.group(4),
            "quantity": int(m.group(3)), "unit_price": float(m.group(5))}
```'''
BAD_CODE = "```python\ndef solve(d):\n    return {'order_id': 0}\n```"


class FakeProvider(ModelProvider):
    name = "fake"
    model = "fake-model"

    def __init__(self, tasks: list[Task], bad_executor_calls: int = 0, reviewer_rejects: int = 0,
                 codegen_responses: list[str] | None = None, fail_all: bool = False) -> None:
        self.tasks = tasks
        self.bad_executor_calls = bad_executor_calls
        self.reviewer_rejects = reviewer_rejects
        self.codegen = list(codegen_responses or [GOOD_T08])
        self.fail_all = fail_all
        self.roles: list[str] = []

    def is_available(self):
        return True, "fake"

    def model_version(self):
        return "fake-v1"

    def _task_for(self, prompt: str) -> Task | None:
        for t in self.tasks:
            if json.dumps(t.input, ensure_ascii=False) in prompt:
                return t
        return None

    def generate(self, prompt, system=None, json_mode=False, max_tokens=None):
        role = re.search(r"ROLE: (\w+)", system or "").group(1)
        self.roles.append(role)
        res = GenerationResult(provider=self.name, model=self.model, wall_s=0.001)
        if self.fail_all:
            res.error = "ConnectionError: fake outage"
            return res
        task = self._task_for(prompt)
        if role in ("SINGLE", "EXECUTOR"):
            if role == "EXECUTOR" and self.bad_executor_calls > 0:
                self.bad_executor_calls -= 1
                text = "this is not json"
            elif task.solver:
                text = json.dumps(SOLVERS[task.solver](task.input))
            else:
                text = json.dumps({"summary": "Delivery was delayed twice but support offered a refund."})
        elif role == "PLANNER":
            text = json.dumps({"steps": ["read input", "produce json"]})
        elif role == "REVIEWER":
            if self.reviewer_rejects > 0:
                self.reviewer_rejects -= 1
                text = json.dumps({"approved": False, "feedback": "looks wrong"})
            else:
                text = json.dumps({"approved": True, "feedback": ""})
        elif role == "CODEGEN":
            text = self.codegen.pop(0) if len(self.codegen) > 1 else self.codegen[0]
        else:
            text = "{}"
        res.text = text
        res.prompt_tokens, res.completion_tokens = len(prompt) // 4, len(text) // 4
        res.token_source = "runtime_reported"
        return res
