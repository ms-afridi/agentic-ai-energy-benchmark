"""Plotly figure builders (return figures; no data is invented)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#9D755D"]


def bar_metric(summary: pd.DataFrame, metric: str, title: str, ylabel: str, key: str = "system") -> go.Figure:
    col = f"{metric}_mean" if f"{metric}_mean" in summary.columns else metric
    df = summary.copy()
    err = None
    if f"{metric}_std" in df.columns:
        err = df[f"{metric}_std"].fillna(0)
    fig = px.bar(df, x=key, y=col, color=key, color_discrete_sequence=PALETTE, error_y=err, title=title)
    fig.update_layout(showlegend=False, yaxis_title=ylabel, xaxis_title="", margin=dict(t=50, b=10))
    return fig


def success_bar(summary: pd.DataFrame, key: str = "system") -> go.Figure:
    df = summary.copy()
    fig = go.Figure(go.Bar(x=df[key], y=df["success_rate"] * 100, marker_color=PALETTE[0],
                           error_y=dict(type="data", symmetric=False,
                                        array=(df["success_ci_high"] - df["success_rate"]) * 100,
                                        arrayminus=(df["success_rate"] - df["success_ci_low"]) * 100)))
    fig.update_layout(title="Task success rate (%) with 95% Wilson interval", yaxis_title="%", yaxis_range=[0, 105],
                      margin=dict(t=50, b=10))
    return fig


def break_even_chart(curve: pd.DataFrame, metric: str, task_id: str, title: str, ylabel: str,
                     break_even_n: int | None = None) -> go.Figure:
    d = curve[(curve["metric"] == metric) & (curve["task_id"] == task_id)].sort_values("repetitions")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["repetitions"], y=d["agent_cumulative"], mode="lines+markers", name="AI agent every time"))
    fig.add_trace(go.Scatter(x=d["repetitions"], y=d["software_cumulative"], mode="lines+markers",
                             name="Generated software (incl. one-time generation)"))
    if break_even_n:
        fig.add_vline(x=break_even_n, line_dash="dash", annotation_text=f"break-even (tested) n={break_even_n}")
    fig.update_layout(title=title, xaxis_title="Repetitions (log scale)", yaxis_title=ylabel, xaxis_type="log",
                      margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.25))
    return fig


def grouped_bars(df: pd.DataFrame, x: str, ys: list[str], title: str, ylabel: str = "") -> go.Figure:
    long = df.melt(id_vars=[x], value_vars=ys, var_name="metric", value_name="value")
    fig = px.bar(long, x=x, y="value", color="metric", barmode="group", title=title, color_discrete_sequence=PALETTE)
    fig.update_layout(yaxis_title=ylabel, xaxis_title="", margin=dict(t=50, b=10))
    return fig
