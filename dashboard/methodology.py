from __future__ import annotations

import streamlit as st

from common import ROOT
from measurement.energy_monitor import EnergyMonitor


def render(repo, settings) -> None:
    st.title("Methodology")
    st.markdown("""
**Energy provenance (every energy value carries one of three labels)**
- **Directly measured**: a hardware counter (Intel RAPL on Linux, NVIDIA NVML). Component energy (CPU package / GPU), never the whole laptop. On Windows RAPL is not available through a user-accessible interface, so this label is normally *not* achievable on the target laptop.
- **Software-estimated**: CodeCarbon (offline mode) and a transparent *TDP x CPU-time* model. These are model-based estimates, **not** electricity measurements.
- **Unavailable**: no backend produced a value. Nothing is invented.

**Other limitations**: no wall-socket power meter is used; display, SSD, Wi-Fi and idle baseline are excluded; Ollama runs as separate processes whose CPU time and RAM are attributed to LLM calls; token counts come from the Ollama runtime when reported (otherwise labelled *estimated*); the OS, thermal throttling and battery/AC state affect results; 8 GB RAM means swapping can distort timings.
""")
    st.markdown("**Energy backends on this machine**")
    st.json(EnergyMonitor(settings).describe())
    p = ROOT / "research" / "methodology.md"
    with st.expander("Full methodology document", expanded=False):
        st.markdown(p.read_text(encoding="utf-8") if p.exists() else "research/methodology.md not found")
