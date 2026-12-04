"""AgentEnergy Lab - Streamlit dashboard.  Run:  streamlit run app.py"""
from __future__ import annotations

import streamlit as st

from common import load_settings, resolve_path
from dashboard import break_even, comparison, efficiency, history, methodology, overview
from database.repository import Repository

st.set_page_config(page_title="AgentEnergy Lab", layout="wide")

PAGES = {"Overview": overview, "System Comparison": comparison, "Break-Even Analysis": break_even,
         "Agent Efficiency": efficiency, "Experiment History": history, "Methodology": methodology}


def main() -> None:
    settings = load_settings()
    repo = Repository(resolve_path(settings, "database"))
    try:
        page = st.sidebar.radio("Page", list(PAGES))
        st.sidebar.caption("Shows only real recorded results. No sample data.")
        PAGES[page].render(repo, settings)
    finally:
        repo.close()


main()
