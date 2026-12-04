from __future__ import annotations

import streamlit as st

from analysis import charts
from dashboard import empty_state, pick_experiment
from experiments.break_even import METRICS


def render(repo, settings) -> None:
    st.title("Break-even analysis")
    eid = pick_experiment(repo, "break_even", "Experiment 2 run")
    if eid is None:
        empty_state("break-even experiments", "python -m experiments.runner break-even --tasks T08 --agent-trials 2")
        return
    curve, summ = repo.curve_df(eid), repo.break_even_summary_df(eid)
    st.warning("Cumulative curves are EXTRAPOLATED linearly from measured per-run costs (real agent trials; real generation "
               "run; real batched executions of the generated code). Energy values are estimates unless labelled measured.")
    if summ.empty:
        st.info("This experiment has no summary (it may have been interrupted or failed). Raw trials are in Experiment History.")
        return
    st.dataframe(summ.drop(columns=["id", "experiment_id"]), use_container_width=True)
    failed = summ[summ["status"] == "generation_failed"]
    if not failed.empty:
        st.error("Code generation failed (no validated software) for: " + ", ".join(failed["task_id"]))
    tasks = sorted(curve["task_id"].unique())
    if not tasks:
        return
    task = st.selectbox("Task", tasks)
    labels = {**METRICS, "successful_completions": "Successful completions (expected)"}
    for metric, label in labels.items():
        row = summ[(summ["task_id"] == task) & (summ["metric"] == metric)]
        be = None if row.empty or row["break_even_tested"].isna().all() else int(row["break_even_tested"].iloc[0])
        if not curve[(curve["task_id"] == task) & (curve["metric"] == metric)].empty:
            st.plotly_chart(charts.break_even_chart(curve, metric, task, f"Cumulative {label.lower()}", label, be), use_container_width=True)
        if not row.empty:
            r = row.iloc[0]
            st.markdown(f"**{label}:** {r['status'].replace('_', ' ')}" + (f" - first tested n = {be}" if be else "")
                        + (f"; analytic crossover ~ {r['break_even_analytic']:.2f}" if r["break_even_analytic"] == r["break_even_analytic"] and r["break_even_analytic"] is not None else "")
                        + (f". {r['note']}" if r["note"] else ""))
    st.dataframe(curve[curve["task_id"] == task].pivot_table(index="repetitions", columns="metric", values=["agent_cumulative", "software_cumulative"]),
                 use_container_width=True)
