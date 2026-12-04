"""Prompt templates (versioned). Change PROMPT_VERSION whenever any template changes."""
from __future__ import annotations

import hashlib
import json

from benchmark.loader import Task

PROMPT_VERSION = "1.0"

SINGLE_SYSTEM = ("ROLE: SINGLE. You are a precise data-processing assistant. Follow the instruction exactly and "
                 "reply with ONE JSON object only. No explanations, no markdown.")
PLANNER_SYSTEM = ("ROLE: PLANNER. You break a data-processing task into at most 3 short steps. "
                  'Reply with JSON only: {"steps": ["step 1", "step 2"]}')
EXECUTOR_SYSTEM = ("ROLE: EXECUTOR. You carry out the task following the plan and reply with ONE JSON object that "
                   "matches the required schema. No explanations, no markdown.")
REVIEWER_SYSTEM = ("ROLE: REVIEWER. You check whether a candidate JSON output correctly solves the task for the given "
                   'input. Reply with JSON only: {"approved": true, "feedback": ""} or '
                   '{"approved": false, "feedback": "what is wrong"}')
CODEGEN_SYSTEM = ("ROLE: CODEGEN. You write deterministic Python 3 code. Reply with ONE python code block that defines "
                  "`solve(input_data: dict) -> dict`. Use only the standard-library modules re, json, math, datetime, "
                  "string, collections, itertools, functools, typing, statistics, decimal. No file, network or OS access.")


def task_block(task: Task) -> str:
    return (f"Instruction: {task.instruction}\n\nInput:\n{json.dumps(task.input, ensure_ascii=False)}\n\n"
            f"Required output JSON schema:\n{json.dumps(task.output_schema)}\n\nReply with only the JSON object.")


def planner_prompt(task: Task) -> str:
    return task_block(task) + "\n\nProduce the plan (do not solve the task)."


def executor_prompt(task: Task, plan: str, feedback: str = "") -> str:
    extra = f"\n\nReviewer feedback on your previous attempt (fix it): {feedback}" if feedback else ""
    return task_block(task) + f"\n\nPlan:\n{plan}{extra}"


def reviewer_prompt(task: Task, candidate: dict) -> str:
    return (f"Instruction: {task.instruction}\n\nInput:\n{json.dumps(task.input, ensure_ascii=False)}\n\n"
            f"Candidate output:\n{json.dumps(candidate, ensure_ascii=False)}\n\nIs the candidate correct and complete?")


def codegen_prompt(task: Task, feedback: str = "") -> str:
    ex = task.validation_examples[0] if task.validation_examples else None
    example = (f"\nExample input_data: {json.dumps(ex['input'], ensure_ascii=False)}"
               f"\nExample output: {json.dumps(ex['expected'], ensure_ascii=False)}") if ex else ""
    fb = f"\n\nYour previous code failed validation: {feedback}\nFix it." if feedback else ""
    return (f"Task: {task.instruction}\nThe function receives input_data with the same keys as this example "
            f"input (different values) and must return a dict matching this schema: {json.dumps(task.output_schema)}."
            f"{example}{fb}\n\nReturn only the python code block.")


def prompt_fingerprint() -> str:
    blob = "|".join([SINGLE_SYSTEM, PLANNER_SYSTEM, EXECUTOR_SYSTEM, REVIEWER_SYSTEM, CODEGEN_SYSTEM])
    return f"{PROMPT_VERSION}-{hashlib.sha256(blob.encode()).hexdigest()[:8]}"
