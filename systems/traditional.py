"""System A: conventional deterministic Python (no LLM).

The solvers are hand-written for the benchmark's task formats. This is a fair representation of conventional
software *given that someone wrote it*; the engineering effort of writing it is NOT part of the measured cost
(see Experiment 2 for LLM-generated software where generation cost is included).
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Callable

from benchmark.loader import Task
from measurement.token_tracker import TokenTracker
from systems.base import BaseSystem, SystemResult

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
PHONE_RE = re.compile(r"\+?\(?\d[\d\s().-]{7,}\d")
COMPANY_RE = re.compile(r"((?:[A-Z][A-Za-z0-9&'\-]*\s+){1,4}(?:Ltd|Inc|LLC|GmbH|Corp|Corporation|Limited|AG|SA|Co))\b")
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}


def extract_contact(inp: dict) -> dict:
    t = inp["text"]
    company = COMPANY_RE.search(t)
    email = EMAIL_RE.search(t)
    phone = PHONE_RE.search(t)
    return {"company": company.group(1) if company else "", "email": email.group(0) if email else "",
            "phone": phone.group(0).strip() if phone else ""}


def find_missing(inp: dict) -> dict:
    rec = inp["record"]
    missing = [f for f in inp["required_fields"]
               if f not in rec or rec[f] is None or (isinstance(rec[f], str) and not rec[f].strip())]
    return {"missing_fields": missing}


KEYWORDS = {
    "billing": ["charged", "invoice", "bill", "refund", "payment", "subscription", "receipt"],
    "technical_issue": ["crash", "error", "bug", "freez", "cannot log in", "can't log in", "not working", "app "],
    "shipping": ["package", "parcel", "tracking", "delivery", "arrive", "shipped", "courier"],
    "praise": ["fantastic", "great", "thank", "excellent", "love", "amazing"],
}


def classify_feedback(inp: dict) -> dict:
    text = inp["text"].lower() + " "
    scores = {cat: sum(k in text for k in kws) for cat, kws in KEYWORDS.items()}
    best = max(scores.items(), key=lambda kv: kv[1])
    return {"category": best[0] if best[1] > 0 else "other"}


def text_to_order(inp: dict) -> dict:
    m = re.search(r"Order #?(\d+) was placed by (.+?) for (\d+) units? of (.+?) at (\d+(?:\.\d+)?) each", inp["text"])
    if not m:
        raise ValueError("order pattern not found")
    price = float(m.group(5))
    return {"order_id": int(m.group(1)), "customer": m.group(2), "product": m.group(4), "quantity": int(m.group(3)),
            "unit_price": int(price) if price.is_integer() else price}


def text_to_person(inp: dict) -> dict:
    m = re.search(r"^(.+?),\s*(\d+),\s*lives in (.+?) and works as an? (.+?)\.?$", inp["text"].strip())
    if not m:
        raise ValueError("person pattern not found")
    return {"name": m.group(1), "age": int(m.group(2)), "city": m.group(3), "occupation": m.group(4)}


def validate_record(inp: dict) -> dict:
    r = inp["record"]
    bad = []
    email = r.get("email")
    if not (isinstance(email, str) and email.count("@") == 1 and "." in email.split("@")[1]):
        bad.append("email")
    age = r.get("age")
    if not (isinstance(age, int) and not isinstance(age, bool) and 0 <= age <= 120):
        bad.append("age")
    country = r.get("country")
    if not (isinstance(country, str) and re.fullmatch(r"[A-Z]{2}", country)):
        bad.append("country")
    return {"valid": not bad, "invalid_fields": bad}


def normalise_date(inp: dict) -> dict:
    t = inp["text"]
    names = "|".join(MONTHS)
    m = re.search(rf"\b({names})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})", t, re.I)
    if m:
        mon, day, year = MONTHS[m.group(1).lower()], int(m.group(2)), int(m.group(3))
    else:
        m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({names}),?\s+(\d{{4}})", t, re.I)
        if not m:
            raise ValueError("date pattern not found")
        day, mon, year = int(m.group(1)), MONTHS[m.group(2).lower()], int(m.group(3))
    return {"date": date(year, mon, day).isoformat()}


def sales_report(inp: dict) -> dict:
    per: dict[str, float] = {}
    for row in inp["sales"]:
        per[row["product"]] = per.get(row["product"], 0.0) + row["units"] * row["price"]
    total = round(sum(per.values()), 2)
    top = max(per.items(), key=lambda kv: kv[1])[0]
    return {"total_revenue": total, "top_product": top,
            "summary": f"{top} was the top product; total revenue was {total:.2f}."}


SOLVERS: dict[str, Callable[[dict], dict]] = {
    "extract_contact": extract_contact, "find_missing": find_missing, "classify_feedback": classify_feedback,
    "text_to_order": text_to_order, "text_to_person": text_to_person, "validate_record": validate_record,
    "normalise_date": normalise_date, "sales_report": sales_report,
}


class TraditionalSystem(BaseSystem):
    name = "A_traditional"
    uses_llm = False

    def run(self, task: Task, tracker: TokenTracker) -> SystemResult:
        if not task.deterministic_solvable or task.solver not in SOLVERS:
            return SystemResult(error="unsupported_task: no deterministic solver", notes={"status": "unsupported"})
        try:
            out: dict[str, Any] = SOLVERS[task.solver](task.input)
        except Exception as exc:
            return SystemResult(error=f"solver_error: {type(exc).__name__}: {exc}")
        return SystemResult(output=out, agent_steps=0)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "solvers": sorted(SOLVERS)}
