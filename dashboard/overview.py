from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from common import ROOT, cfg_get
from dashboard import empty_state
from measurement.hardware_info import collect_hardware_info

KINDS = {"comparison": "Experiment 1 - four-system comparison", "break_even": "Experiment 2 - generated software vs repeated agent",
         "model_comparison": "Experiment 3 - model comparison", "caching": "Experiment 4 - repeated-request caching"}


@st.cache_data(show_spinner=False)
def _hw(host: str) -> dict:
    return collect_hardware_info(host)


def render(repo, settings) -> None:
    st.title("AgentEnergy Lab")
    st.subheader("Energy-Efficient Agentic AI: measuring when AI is worth its energy")
    st.write("A reproducible research prototype comparing deterministic software with single-LLM, multi-agent and "
             "optimised-agent solutions on the same benchmark, recording time, CPU/RAM, tokens, LLM calls and "
             "energy (measured, estimated or unavailable - always labelled).")
    rq = Path(ROOT / "research" / "research_questions.md")
    with st.expander("Research questions", expanded=True):
        st.markdown(rq.read_text(encoding="utf-8") if rq.exists() else "research/research_questions.md not found")
    st.markdown("### Experiments")
    exps = repo.experiments_df()
    for kind, label in KINDS.items():
        n = int((exps["kind"] == kind).sum()) if not exps.empty else 0
        st.write(f"- **{label}**: {n} run(s) recorded")
    st.markdown("### Latest experiment status")
    if exps.empty:
        empty_state("experiments", "python -m experiments.runner comparison --trials 1 --limit-tasks 3 --systems A_traditional,B_single_llm")
    else:
        last = exps.iloc[0]
        st.write(f"`{last['experiment_id']}` - **{last['status']}** (started {last['started_at']}, finished {last['finished_at'] or 'n/a'})")
        st.caption(f"Total trials in database: {repo.count_trials()}")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Hardware")
        st.json(_hw(cfg_get(settings, "llm.ollama.host", "http://localhost:11434")))
    with c2:
        st.markdown("### Current model")
        o = cfg_get(settings, "llm.ollama", {})
        st.json({"provider": cfg_get(settings, "llm.default_provider"), "model": o.get("model"), "host": o.get("host"),
                 "num_ctx": o.get("num_ctx"), "temperature": o.get("temperature"), "groq_enabled": cfg_get(settings, "llm.groq.enabled")})
        if not exps.empty and exps["model_version"].notna().any():
            st.caption(f"Latest recorded model version: {exps['model_version'].dropna().iloc[0]}")
