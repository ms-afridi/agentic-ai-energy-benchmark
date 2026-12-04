"""One measurement window = resources + energy. Used around every trial / batch."""
from __future__ import annotations

import json
from typing import Any

from common import cfg_get
from measurement.energy_monitor import EnergyMonitor
from measurement.resource_monitor import ResourceMonitor


class MeasurementSession:
    def __init__(self, settings: dict[str, Any], energy: EnergyMonitor) -> None:
        self.energy = energy
        self.resources = ResourceMonitor(cfg_get(settings, "measurement.sample_interval_s", 0.25),
                                         cfg_get(settings, "measurement.process_name_filters", ["ollama"]))
        self.result: dict[str, Any] = {}

    def __enter__(self) -> "MeasurementSession":
        self.energy.start()
        self.resources.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        st = self.resources.stop()
        primary, readings = self.energy.stop(st.wall_s, st.cpu_time_total_s)
        self.result = {
            "exec_time_s": st.wall_s, "cpu_time_s": st.cpu_time_total_s,
            "cpu_time_ollama_s": st.cpu_time_ollama_s, "cpu_util_pct_by_cpu_time": st.cpu_util_pct_by_cpu_time,
            "cpu_percent_system_mean": st.cpu_percent_system_mean,
            "ram_python_peak_mb": st.ram_python_peak_mb, "ram_ollama_peak_mb": st.ram_ollama_peak_mb,
            "ram_system_peak_mb": st.ram_system_used_peak_mb, "resource_samples": st.samples,
            "energy_wh": primary.energy_wh, "energy_type": primary.kind, "energy_method": primary.backend,
            "energy_details_json": json.dumps([r.as_dict() for r in readings]),
        }
