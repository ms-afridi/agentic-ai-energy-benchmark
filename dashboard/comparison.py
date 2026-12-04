from __future__ import annotations

import streamlit as st

from analysis import charts
from analysis.statistics import evidence_label, system_summary
from dashboard import empty_state, energy_caption, pick_experiment


def render(repo, settings) -> None:
    st.title("System comparison")
    eid = pick_experiment(repo, "comparison", "Experiment 1 run")
    if eid is None:
        empty_state("system-comparison experiments", "python -m experiments.runner comparison --trials 3")
    else:
        df = repo.trials_df(experiment_id=eid)
        sm = system_summary(df)
        st.caption(f"{len(df)} trials. Evidence level: {evidence_label(int(sm['trials'].min()))}. No significance tests are performed.")
        show = sm[["system", "trials", "success_rate", "mean_quality", "exec_time_s_mean", "exec_time_s_std", "cpu_time_s_mean",
                   "cpu_util_pct_by_cpu_time_mean", "ram_python_peak_mb_mean", "ram_ollama_peak_mb_mean", "energy_wh_mean",
                   "energy_types", "total_tokens_mean", "llm_calls_mean"]]
        st.dataframe(show, use_container_width=True)
        energy_caption(df)
        c1, c2 = st.columns(2)
        c1.plotly_chart(charts.success_bar(sm), use_container_width=True)
        c2.plotly_chart(charts.bar_metric(sm, "exec_time_s", "Mean execution time per task", "seconds"), use_container_width=True)
        c3, c4 = st.columns(2)
        c3.plotly_chart(charts.bar_metric(sm, "cpu_util_pct_by_cpu_time", "Mean CPU utilisation (from CPU time)", "% of all logical cores"), use_container_width=True)
        c4.plotly_chart(charts.bar_metric(sm, "ram_ollama_peak_mb", "Mean Ollama RAM peak", "MB"), use_container_width=True)
        c5, c6 = st.columns(2)
        c5.plotly_chart(charts.bar_metric(sm, "energy_wh", "Mean energy per task (type shown above)", "Wh"), use_container_width=True)
        c6.plotly_chart(charts.bar_metric(sm, "total_tokens", "Mean tokens per task", "tokens"), use_container_width=True)
        st.plotly_chart(charts.bar_metric(sm, "llm_calls", "Mean LLM calls per task", "calls"), use_container_width=True)
        st.caption("Token source per system: " + "; ".join(f"{k}={','.join(sorted(set(g['token_source'].dropna())))}" for k, g in df.groupby("system")))
    st.divider()
    st.subheader("Model comparison (Experiment 3)")
    mid = pick_experiment(repo, "model_comparison", "Experiment 3 run")
    if mid is None:
        empty_state("model-comparison experiments", "python -m experiments.runner model-comparison --trials 2")
    else:
        mdf = repo.trials_df(experiment_id=mid)
        mdf["system"] = mdf["provider"].fillna("?") + ":" + mdf["model"].fillna("?")
        st.dataframe(system_summary(mdf)[["system", "trials", "success_rate", "exec_time_s_mean", "total_tokens_mean", "energy_wh_mean", "energy_types"]],
                     use_container_width=True)
        energy_caption(mdf)
        st.caption("Provider-reported (Groq) values and client-side laptop measurements are different things; provider GPU energy is unavailable.")
