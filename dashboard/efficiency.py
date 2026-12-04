from __future__ import annotations

import pandas as pd
import streamlit as st

from analysis import charts
from analysis.statistics import system_summary
from dashboard import empty_state, pick_experiment
from experiments.caching import caching_summary


def render(repo, settings) -> None:
    st.title("Agent efficiency")
    eid = pick_experiment(repo, "comparison", "Experiment 1 run")
    if eid is None:
        empty_state("comparison experiments", "python -m experiments.runner comparison --trials 3")
    else:
        df = repo.trials_df(experiment_id=eid)
        llm = df[df["system"] != "A_traditional"]
        sm = system_summary(llm)
        st.subheader("Calls, retries, failed steps, tokens")
        st.dataframe(sm[["system", "trials", "agent_steps_mean", "llm_calls_mean", "retries_mean", "failed_attempts_mean", "total_tokens_mean"]], use_container_width=True)
        st.plotly_chart(charts.grouped_bars(sm, "system", ["llm_calls_mean", "retries_mean", "failed_attempts_mean"], "LLM calls, retries and failed attempts per task"), use_container_width=True)
        st.subheader("Optimisation improvements (System D vs System C)")
        if {"C_multi_agent", "D_optimised"} <= set(sm["system"]):
            rows = []
            full = system_summary(df).set_index("system")
            for col, name in [("exec_time_s_mean", "Execution time"), ("llm_calls_mean", "LLM calls"), ("total_tokens_mean", "Tokens"),
                              ("energy_wh_mean", "Energy (see type)"), ("task_success", "Success rate")]:
                c = full.loc["C_multi_agent", "success_rate" if col == "task_success" else col]
                d = full.loc["D_optimised", "success_rate" if col == "task_success" else col]
                rows.append({"metric": name, "C_multi_agent": c, "D_optimised": d,
                             "change_%": (100 * (d - c) / c) if c not in (None, 0) and pd.notna(c) and pd.notna(d) else None})
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
            st.caption("Descriptive differences from a small number of trials: exploratory, not statistically established.")
        else:
            st.info("Run both C_multi_agent and D_optimised in the comparison experiment to see this table.")
        abl = sm[sm["system"].str.startswith("D_optimised-no_")]
        if not abl.empty:
            st.subheader("Ablation: D with one optimisation disabled")
            st.dataframe(abl[["system", "success_rate", "exec_time_s_mean", "llm_calls_mean", "total_tokens_mean", "energy_wh_mean"]], use_container_width=True)
    st.divider()
    st.subheader("Caching experiment (Experiment 4)")
    cid = pick_experiment(repo, "caching", "Experiment 4 run")
    if cid is None:
        empty_state("caching experiments", "python -m experiments.runner caching --repeats 3 --tasks T01,T05")
    else:
        cdf = repo.trials_df(experiment_id=cid)
        st.dataframe(caching_summary(cdf), use_container_width=True)
        st.caption("Savings are measured differences between the cache_off and cache_on runs, not modelled values.")
