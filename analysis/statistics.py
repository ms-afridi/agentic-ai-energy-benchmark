"""Descriptive statistics. Deliberately no p-values: with few trials results are exploratory only."""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd

_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086, 25: 2.060, 30: 2.042}


def t_critical_95(df: int) -> float:
    if df < 1:
        return float("nan")
    if df in _T95:
        return _T95[df]
    if df > 30:
        return 1.96 if df > 120 else 2.0
    lo = max(k for k in _T95 if k < df)
    hi = min(k for k in _T95 if k > df)
    return _T95[lo] + (_T95[hi] - _T95[lo]) * (df - lo) / (hi - lo)


def summarise(values: Iterable[float | None]) -> dict[str, float | int | None]:
    v = np.array([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], dtype=float)
    n = len(v)
    if n == 0:
        return dict(n=0, mean=None, median=None, std=None, min=None, max=None, ci95_low=None, ci95_high=None)
    mean = float(v.mean())
    std = float(v.std(ddof=1)) if n > 1 else None
    ci = (mean - t_critical_95(n - 1) * std / math.sqrt(n), mean + t_critical_95(n - 1) * std / math.sqrt(n)) if std is not None else (None, None)
    return dict(n=n, mean=mean, median=float(np.median(v)), std=std, min=float(v.min()), max=float(v.max()),
                ci95_low=ci[0], ci95_high=ci[1])


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def evidence_label(n_per_group: int) -> str:
    return "exploratory only (n < 10 per group)" if n_per_group < 10 else "descriptive; no significance test performed"


METRIC_COLS = {"exec_time_s": "Execution time (s)", "cpu_time_s": "CPU time (s)", "cpu_util_pct_by_cpu_time": "CPU util (%)",
               "ram_python_peak_mb": "Python RAM peak (MB)", "ram_ollama_peak_mb": "Ollama RAM peak (MB)",
               "energy_wh": "Energy (Wh, see type)", "total_tokens": "Tokens", "llm_calls": "LLM calls",
               "retries": "Retries", "failed_attempts": "Failed attempts", "agent_steps": "Agent steps"}


def system_summary(df: pd.DataFrame, group: str = "system") -> pd.DataFrame:
    """One row per group with success rate (Wilson CI) and mean/std/CI of the key metrics."""
    rows = []
    for key, g in df.groupby(group):
        n = len(g)
        succ = int(g["task_success"].fillna(0).sum())
        lo, hi = wilson_interval(succ, n)
        row = {group: key, "trials": n, "success_rate": succ / n if n else None, "success_ci_low": lo,
               "success_ci_high": hi, "mean_quality": g["quality_score"].mean()}
        for col in METRIC_COLS:
            s = summarise(g[col].tolist())
            row[f"{col}_mean"], row[f"{col}_median"], row[f"{col}_std"] = s["mean"], s["median"], s["std"]
            row[f"{col}_min"], row[f"{col}_max"] = s["min"], s["max"]
            row[f"{col}_ci_low"], row[f"{col}_ci_high"] = s["ci95_low"], s["ci95_high"]
        types = sorted(set(g["energy_type"].dropna()))
        row["energy_types"] = ",".join(types) if types else "unavailable"
        rows.append(row)
    return pd.DataFrame(rows)


def compare_to_baseline(summary: pd.DataFrame, metric: str, baseline: str, key: str = "system") -> pd.DataFrame:
    """Ratio of group mean to baseline mean (descriptive, not a significance test)."""
    col = f"{metric}_mean"
    base = summary.loc[summary[key] == baseline, col]
    b = base.iloc[0] if len(base) else None
    out = summary[[key, col]].copy()
    out["ratio_vs_baseline"] = [(v / b) if (b not in (None, 0) and v is not None and not pd.isna(v) and not pd.isna(b)) else None for v in out[col]]
    return out
