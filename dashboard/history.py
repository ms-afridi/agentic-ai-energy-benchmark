from __future__ import annotations

import io
import zipfile

import streamlit as st

from analysis.statistics import system_summary
from dashboard import empty_state


def render(repo, settings) -> None:
    st.title("Experiment history")
    exps = repo.experiments_df()
    if exps.empty:
        empty_state("experiments", "python -m experiments.runner comparison --trials 1 --limit-tasks 3 --systems A_traditional,B_single_llm")
        return
    st.dataframe(exps.drop(columns=["config_json", "hardware_json", "software_json", "energy_backends_json"]), use_container_width=True)
    trials = repo.trials_df()
    c1, c2, c3 = st.columns(3)
    exp_f = c1.multiselect("Experiment", sorted(trials["experiment_id"].unique()))
    sys_f = c2.multiselect("System", sorted(trials["system"].unique()))
    task_f = c3.multiselect("Task", sorted(trials["task_id"].dropna().unique()))
    view = trials
    if exp_f: view = view[view["experiment_id"].isin(exp_f)]
    if sys_f: view = view[view["system"].isin(sys_f)]
    if task_f: view = view[view["task_id"].isin(task_f)]
    st.write(f"{len(view)} trials (failed trials are included, never hidden)")
    st.dataframe(view, use_container_width=True)
    st.download_button("Download filtered trials (CSV)", view.to_csv(index=False).encode("utf-8"), "agentenergy_trials_filtered.csv", "text/csv")
    if not view.empty:
        st.download_button("Download summary of filtered trials (CSV)", system_summary(view).to_csv(index=False).encode("utf-8"),
                           "agentenergy_summary.csv", "text/csv")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("trials.csv", trials.to_csv(index=False))
        z.writestr("experiments.csv", exps.to_csv(index=False))
        z.writestr("break_even_curve.csv", repo.curve_df().to_csv(index=False))
        z.writestr("break_even_summary.csv", repo.break_even_summary_df().to_csv(index=False))
    st.download_button("Export complete raw dataset (ZIP)", buf.getvalue(), "agentenergy_full_export.zip", "application/zip")
