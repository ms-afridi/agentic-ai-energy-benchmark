"""Shared dashboard helpers."""
from __future__ import annotations

import pandas as pd
import streamlit as st

ENERGY_LEGEND = {"measured": "directly measured (hardware counter, component-level)",
                 "estimated": "software-estimated (NOT measured electricity)",
                 "unavailable": "unavailable"}


def empty_state(what: str, command: str) -> None:
    st.info(f"No {what} recorded yet. Nothing is shown here until real experiments have been run.")
    st.code(command, language="powershell")


def energy_caption(df: pd.DataFrame) -> None:
    types = sorted(set(df["energy_type"].dropna())) if "energy_type" in df else []
    if not types:
        st.warning("Energy: unavailable for these trials.")
        return
    st.caption("Energy values in this view are: " + "; ".join(f"**{t}** = {ENERGY_LEGEND.get(t, t)}" for t in types)
               + ". Estimated energy must not be read as measured electricity consumption.")
    if len(types) > 1:
        st.warning("Mixed energy types in one view: do not compare these energy numbers directly.")


def pick_experiment(repo, kind: str, label: str = "Experiment") -> str | None:
    exps = repo.experiments_df()
    exps = exps[exps["kind"] == kind]
    if exps.empty:
        return None
    options = exps["experiment_id"].tolist()
    return st.selectbox(label, options, format_func=lambda e: f"{e}  ({exps.set_index('experiment_id').loc[e, 'status']})")
