"""Deterministic evaluation of task outputs (no LLM judge).

Methods
-------
field_match : every key in ``expected`` must match. Strings are normalised (case/whitespace/trailing
              period; optional 'digits' normaliser for phone numbers), numbers use a tolerance, lists are
              compared as multisets. Quality = fraction of expected keys correct. Exact matching is a good
              fit when a single correct answer exists (extraction, classification, validation).
rules       : a list of rule checks (numeric equality, containment, max words ...). Used where exact matching
              is unsuitable (free-text summaries). Rules are proxies: a text can satisfy every rule and still be
              a poor summary, so rule-based quality is weaker evidence than exact matching.

Success = quality == 1.0 AND output conforms to the task's output schema.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from benchmark.loader import Task


# ---------------------------------------------------------------- JSON helpers
def parse_json_object(text: str | None) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a JSON object from model text. Accepts fenced blocks or surrounding prose. Returns (obj, error)."""
    if text is None or not text.strip():
        return None, "empty_output"
    candidate = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", candidate, re.DOTALL | re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start == -1 or end <= start:
            return None, "invalid_json"
        try:
            obj = json.loads(candidate[start:end + 1])
        except json.JSONDecodeError:
            return None, "invalid_json"
    if not isinstance(obj, dict):
        return None, "json_not_object"
    return obj, None


_TYPE_CHECKS = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "null": lambda v: v is None,
}


def validate_against_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Minimal JSON-schema subset validator: type, required, properties, enum, items. Returns error list."""
    errors: list[str] = []
    t = schema.get("type")
    if t and not _TYPE_CHECKS[t](value):
        return [f"{path}: expected {t}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']}")
    if t == "object":
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required key '{key}'")
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                errors.extend(validate_against_schema(value[key], sub, f"{path}.{key}"))
    if t == "array" and "items" in schema:
        for i, item in enumerate(value):
            errors.extend(validate_against_schema(item, schema["items"], f"{path}[{i}]"))
    return errors


# ---------------------------------------------------------------- comparison helpers
def _norm_str(s: str, mode: str | None = None) -> str:
    s = s.strip().lower()
    if mode == "digits":
        return re.sub(r"\D", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(".").strip()


def _values_equal(actual: Any, expected: Any, mode: str | None, tol: float) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and abs(float(actual) - float(expected)) <= tol
    if isinstance(expected, str):
        return isinstance(actual, str) and _norm_str(actual, mode) == _norm_str(expected, mode)
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        a = sorted(_norm_str(x, mode) if isinstance(x, str) else json.dumps(x, sort_keys=True) for x in actual)
        e = sorted(_norm_str(x, mode) if isinstance(x, str) else json.dumps(x, sort_keys=True) for x in expected)
        return a == e
    return actual == expected


@dataclass
class EvalResult:
    success: bool
    quality: float
    valid_json: bool
    schema_ok: bool
    details: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _word_count(s: Any) -> int:
    return len(str(s).split())


def _check_rule(rule: dict[str, Any], output: dict[str, Any], expected: dict[str, Any]) -> bool:
    f = rule.get("field")
    val = output.get(f)
    rtype = rule["type"]
    if val is None:
        return False
    if rtype == "numeric_equals":
        return isinstance(val, (int, float)) and not isinstance(val, bool) and \
            abs(float(val) - float(expected[f])) <= rule.get("tolerance", 1e-6)
    if rtype == "equals_ci":
        return isinstance(val, str) and _norm_str(val) == _norm_str(str(expected[f]))
    if rtype == "contains_expected":
        return str(expected[rule["expected_field"]]).lower() in str(val).lower()
    if rtype == "contains_any":
        text = str(val).lower()
        return any(v.lower() in text for v in rule["values"])
    if rtype == "max_words":
        return isinstance(val, str) and 0 < _word_count(val) <= rule["value"]
    raise ValueError(f"Unknown rule type {rtype}")


def evaluate_output(output: dict[str, Any] | None, spec: dict[str, Any], schema: dict[str, Any],
                    expected: dict[str, Any]) -> EvalResult:
    """Evaluate a parsed output object against an evaluation spec."""
    if output is None:
        return EvalResult(False, 0.0, False, False, errors=["no_parsed_output"])
    schema_errors = validate_against_schema(output, schema)
    details: dict[str, bool] = {}
    if spec["method"] == "field_match":
        norm = spec.get("normalise", {})
        tol = spec.get("numeric_tolerance", 1e-6)
        for key, exp in expected.items():
            details[key] = key in output and _values_equal(output[key], exp, norm.get(key), tol)
    else:
        for i, rule in enumerate(spec["rules"]):
            details[f"{rule['type']}:{rule.get('field')}#{i}"] = _check_rule(rule, output, expected)
    quality = sum(details.values()) / len(details) if details else 0.0
    return EvalResult(success=quality == 1.0 and not schema_errors, quality=quality, valid_json=True,
                      schema_ok=not schema_errors, details=details, errors=schema_errors)


def evaluate_task_output(task: Task, output: dict[str, Any] | None) -> EvalResult:
    return evaluate_output(output, task.evaluation, task.output_schema, task.expected)
