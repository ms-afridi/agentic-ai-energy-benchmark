"""Experiment 2 helper: LLM-generated conventional software (generation, screening, validation, execution).

SECURITY NOTE: generated code is screened with an AST allow-list and executed with restricted builtins. This is a
best-effort guard, NOT a hardened sandbox. Validation runs in a separate process with a timeout; steady-state
execution happens in-process only after the code passed validation. Do not use for untrusted/adversarial models.
"""
from __future__ import annotations

import ast
import builtins as _b
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from benchmark.evaluator import evaluate_output, parse_json_object, validate_against_schema
from benchmark.loader import Task
from measurement.token_tracker import TokenTracker, TrackedModel
from providers.base import ModelProvider
from systems.base import BaseSystem, SystemResult
from systems.prompts import CODEGEN_SYSTEM, codegen_prompt

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ALLOWED = ["re", "json", "math", "datetime", "string", "collections", "itertools", "functools", "typing",
                   "statistics", "decimal", "unicodedata"]
FORBIDDEN_CALLS = {"open", "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr", "globals",
                   "locals", "vars", "input", "breakpoint", "exit", "quit"}
_SAFE_NAMES = ["abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "isinstance", "len", "list",
               "map", "max", "min", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
               "repr", "ord", "chr", "divmod", "pow", "format", "bytes", "slice", "frozenset", "hasattr",
               "Exception", "ValueError", "TypeError", "KeyError", "IndexError", "AttributeError", "StopIteration",
               "ZeroDivisionError", "None", "True", "False", "print", "iter", "next", "callable"]


def extract_code(text: str) -> str | None:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    code = (m.group(1) if m else text).strip()
    return code if "def solve" in code else None


def screen_code(code: str, allowed: list[str]) -> list[str]:
    """Return a list of violations (empty = passes the static screen)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax_error: {exc.msg} (line {exc.lineno})"]
    problems: list[str] = []
    has_solve = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            problems += [f"import not allowed: {a.name}" for a in node.names if a.name.split(".")[0] not in allowed]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in allowed:
                problems.append(f"import not allowed: {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            problems.append(f"call not allowed: {node.func.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            problems.append(f"dunder attribute not allowed: {node.attr}")
        elif isinstance(node, ast.FunctionDef) and node.name == "solve":
            has_solve = True
    if not has_solve:
        problems.append("no function named solve")
    return problems


def load_function(code: str, allowed: list[str]) -> Callable[[dict], dict]:
    problems = screen_code(code, allowed)
    if problems:
        raise ValueError("; ".join(problems))

    def safe_import(name: str, *a: Any, **k: Any):
        if name.split(".")[0] not in allowed:
            raise ImportError(f"import of {name} not allowed")
        return _b.__import__(name, *a, **k)

    safe = {n: getattr(_b, n) for n in _SAFE_NAMES if hasattr(_b, n)}
    safe["__import__"] = safe_import
    glb: dict[str, Any] = {"__builtins__": safe, "__name__": "generated"}
    exec(compile(code, "<generated>", "exec"), glb)  # noqa: S102 - screened above
    return glb["solve"]


_HARNESS = r"""
import sys, json
sys.path.insert(0, sys.argv[1])
from experiments.codegen import load_function
d = json.load(sys.stdin)
res = []
try:
    fn = load_function(d["code"], d["allowed"])
except Exception as e:
    print(json.dumps([{"ok": False, "error": "load: " + type(e).__name__ + ": " + str(e)}] * len(d["inputs"]))); sys.exit(0)
for inp in d["inputs"]:
    try:
        res.append({"ok": True, "output": fn(inp)})
    except Exception as e:
        res.append({"ok": False, "error": type(e).__name__ + ": " + str(e)})
print(json.dumps(res, default=str))
"""


def run_in_subprocess(code: str, inputs: list[dict], allowed: list[str], timeout_s: float = 20) -> list[dict[str, Any]]:
    try:
        proc = subprocess.run([sys.executable, "-c", _HARNESS, str(ROOT)], input=json.dumps(
            {"code": code, "inputs": inputs, "allowed": allowed}), capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return [{"ok": False, "error": "timeout"}] * len(inputs)
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return [{"ok": False, "error": f"harness_failure: {proc.stderr[-200:]}"}] * len(inputs)


def validate_code(task: Task, code: str, allowed: list[str]) -> list[str]:
    """Run code on the task's validation_examples (NOT the evaluation input). Returns failure messages."""
    problems = screen_code(code, allowed)
    if problems:
        return problems
    examples = task.validation_examples
    outs = run_in_subprocess(code, [e["input"] for e in examples], allowed)
    fails: list[str] = []
    for i, (ex, o) in enumerate(zip(examples, outs)):
        if not o["ok"]:
            fails.append(f"example {i}: {o['error']}")
            continue
        ev = evaluate_output(o["output"], task.evaluation, task.output_schema, ex["expected"])
        if not ev.success:
            fails.append(f"example {i}: wrong output {json.dumps(o['output'], default=str)[:150]}; expected {json.dumps(ex['expected'])}")
    return fails


class CodegenSystem(BaseSystem):
    """One-time cost of Approach B: ask the LLM for code, validate, retry (bounded)."""
    name = "E2_generation"
    uses_llm = True

    def __init__(self, provider: ModelProvider, allowed: list[str], max_attempts: int = 3) -> None:
        self.provider, self.allowed, self.max_attempts = provider, allowed, max_attempts
        self.code: str | None = None

    def required_models(self) -> list[tuple[str, str]]:
        return [(self.provider.name, self.provider.model)]

    def run(self, task: Task, tracker: TokenTracker) -> SystemResult:
        self.code = None
        model, feedback, attempts, failed = TrackedModel(self.provider, tracker), "", 0, 0
        if not task.validation_examples:
            return SystemResult(error="no_validation_examples")
        last_err = "no_attempt"
        for _ in range(self.max_attempts):
            attempts += 1
            res = model.generate(codegen_prompt(task, feedback), system=CODEGEN_SYSTEM, max_tokens=700)
            if res.error:
                last_err, feedback = f"llm_error: {res.error}", ""
                failed += 1
                continue
            code = extract_code(res.text)
            if code is None:
                last_err, feedback = "no_code_block", "Return a python code block defining solve(input_data)."
                failed += 1
                continue
            fails = validate_code(task, code, self.allowed)
            if not fails:
                self.code = code
                try:
                    out = load_function(code, self.allowed)(task.input)
                except Exception as exc:
                    out = None
                    last_err = f"execution_error: {exc}"
                return SystemResult(output=out if isinstance(out, dict) else None, agent_steps=attempts,
                                    retries=attempts - 1, failed_attempts=failed,
                                    notes={"attempts": attempts, "validated": True, "code_chars": len(code)})
            last_err, feedback = "validation_failed: " + fails[0], "; ".join(fails)[:500]
            failed += 1
        return SystemResult(error=f"generation_failed: {last_err}", agent_steps=attempts, retries=attempts - 1,
                            failed_attempts=failed, notes={"attempts": attempts, "validated": False})


class GeneratedExecSystem(BaseSystem):
    """Steady-state cost of Approach B: run the validated function ``batch`` times (no LLM)."""
    name = "E2_generated_exec"
    uses_llm = False

    def __init__(self, code: str, allowed: list[str], batch: int) -> None:
        self.fn, self.batch = load_function(code, allowed), batch

    def run(self, task: Task, tracker: TokenTracker) -> SystemResult:
        out: Any = None
        try:
            for _ in range(self.batch):
                out = self.fn(task.input)
        except Exception as exc:
            return SystemResult(error=f"execution_error: {type(exc).__name__}: {exc}", notes={"batch_size": self.batch})
        return SystemResult(output=out if isinstance(out, dict) else None, notes={"batch_size": self.batch})
