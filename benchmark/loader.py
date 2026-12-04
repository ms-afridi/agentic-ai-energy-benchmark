"""Benchmark task loading and validation."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REQUIRED_KEYS = ["id", "name", "category", "difficulty", "instruction", "input", "output_schema",
                 "expected", "evaluation", "deterministic_solvable"]
DIFFICULTIES = {"easy", "medium", "hard"}


@dataclass(frozen=True)
class Task:
    id: str
    name: str
    category: str
    difficulty: str
    instruction: str
    input: dict[str, Any]
    output_schema: dict[str, Any]
    expected: dict[str, Any]
    evaluation: dict[str, Any]
    deterministic_solvable: bool
    solver: str | None = None
    validation_examples: list[dict[str, Any]] = field(default_factory=list)


class BenchmarkError(ValueError):
    pass


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_tasks(path: str | Path, task_ids: list[str] | None = None, limit: int | None = None) -> list[Task]:
    """Load + validate tasks. Raises BenchmarkError on malformed datasets."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = data.get("tasks")
    if not isinstance(raw, list) or not raw:
        raise BenchmarkError("tasks.json must contain a non-empty 'tasks' list")
    tasks: list[Task] = []
    seen: set[str] = set()
    for item in raw:
        missing = [k for k in REQUIRED_KEYS if k not in item]
        if missing:
            raise BenchmarkError(f"Task {item.get('id', '?')} missing keys: {missing}")
        if item["id"] in seen:
            raise BenchmarkError(f"Duplicate task id {item['id']}")
        seen.add(item["id"])
        if item["difficulty"] not in DIFFICULTIES:
            raise BenchmarkError(f"Task {item['id']}: bad difficulty {item['difficulty']!r}")
        if item["evaluation"].get("method") not in {"field_match", "rules"}:
            raise BenchmarkError(f"Task {item['id']}: unknown evaluation method")
        tasks.append(Task(
            id=item["id"], name=item["name"], category=item["category"], difficulty=item["difficulty"],
            instruction=item["instruction"], input=item["input"], output_schema=item["output_schema"],
            expected=item["expected"], evaluation=item["evaluation"],
            deterministic_solvable=bool(item["deterministic_solvable"]), solver=item.get("solver"),
            validation_examples=item.get("validation_examples", []),
        ))
    if task_ids:
        wanted = set(task_ids)
        unknown = wanted - seen
        if unknown:
            raise BenchmarkError(f"Unknown task ids: {sorted(unknown)}")
        tasks = [t for t in tasks if t.id in wanted]
    if limit:
        tasks = tasks[:limit]
    return tasks
