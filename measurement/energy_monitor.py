"""Energy measurement/estimation with explicit provenance.

Every reading is labelled:
  measured     hardware counter (Intel RAPL on Linux, NVIDIA NVML). COMPONENT energy (CPU package / GPU), not wall-socket.
  estimated    software model (CodeCarbon, or the transparent TDP x CPU-time model below). NOT measured electricity.
  unavailable  no data. Never replaced by invented numbers.

On Windows RAPL is not exposed through a user-accessible interface, so on the target laptop the primary value is
an ESTIMATE. Whole-laptop energy (display, SSD, Wi-Fi, idle baseline) is not captured by any backend here.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import psutil

from common import cfg_get

RAPL_DIR = Path("/sys/class/powercap/intel-rapl:0")


@dataclass
class EnergyReading:
    backend: str
    kind: str                       # measured | estimated | unavailable
    energy_wh: float | None
    scope: str
    note: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


class _Backend:
    name = "base"

    def available(self) -> tuple[bool, str]:
        return False, "not implemented"

    def start(self) -> None: ...

    def stop(self, wall_s: float, cpu_time_s: float) -> EnergyReading:
        raise NotImplementedError


class RaplBackend(_Backend):
    name = "rapl"

    def available(self) -> tuple[bool, str]:
        f = RAPL_DIR / "energy_uj"
        try:
            f.read_text()
            return True, "Intel RAPL package counter readable"
        except Exception as exc:
            return False, f"RAPL counter not accessible ({type(exc).__name__}); not exposed on Windows"

    def _read(self) -> float:
        return float((RAPL_DIR / "energy_uj").read_text())

    def start(self) -> None:
        self._e0 = self._read()

    def stop(self, wall_s: float, cpu_time_s: float) -> EnergyReading:
        e1 = self._read()
        if e1 < self._e0:  # counter wrapped
            e1 += float((RAPL_DIR / "max_energy_range_uj").read_text())
        return EnergyReading(self.name, "measured", (e1 - self._e0) / 1e6 / 3600.0, "CPU package (RAPL domain 0)")


class NvmlBackend(_Backend):
    name = "nvml"

    def available(self) -> tuple[bool, str]:
        try:
            import pynvml

            pynvml.nvmlInit()
            n = pynvml.nvmlDeviceGetCount()
            return (n > 0), (f"{n} NVIDIA GPU(s)" if n else "no NVIDIA GPU")
        except Exception as exc:
            return False, f"NVML unavailable ({type(exc).__name__})"

    def _total_mj(self) -> float:
        import pynvml

        return sum(pynvml.nvmlDeviceGetTotalEnergyConsumption(pynvml.nvmlDeviceGetHandleByIndex(i))
                   for i in range(pynvml.nvmlDeviceGetCount()))

    def start(self) -> None:
        self._e0 = self._total_mj()

    def stop(self, wall_s: float, cpu_time_s: float) -> EnergyReading:
        return EnergyReading(self.name, "measured", (self._total_mj() - self._e0) / 1000.0 / 3600.0, "NVIDIA GPU board")


class CodeCarbonBackend(_Backend):
    name = "codecarbon"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self._tracker = None

    def available(self) -> tuple[bool, str]:
        try:
            import codecarbon  # noqa: F401

            return True, f"CodeCarbon {codecarbon.__version__} (offline mode, estimate)"
        except Exception as exc:
            return False, f"CodeCarbon not usable ({type(exc).__name__})"

    def start(self) -> None:
        from codecarbon import OfflineEmissionsTracker

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._tracker = OfflineEmissionsTracker(
                country_iso_code=self.cfg.get("country_iso_code", "IND"),
                measure_power_secs=self.cfg.get("measure_power_secs", 1), save_to_file=False,
                log_level="error", allow_multiple_runs=True, tracking_mode="machine")
            self._tracker.start()

    def stop(self, wall_s: float, cpu_time_s: float) -> EnergyReading:
        self._tracker.stop()
        data = self._tracker.final_emissions_data
        kwh = float(data.energy_consumed)
        return EnergyReading(self.name, "estimated", kwh * 1000.0,
                             "machine-level software estimate (CPU+RAM, CodeCarbon-chosen power mode)",
                             "CodeCarbon estimate; not directly measured electricity")


class TdpModelBackend(_Backend):
    """energy = TDP_W x (cpu_seconds / logical_cores) / 3600. Transparent, load-proportional CPU-package estimate."""
    name = "tdp_model"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.tdp = float(cfg.get("tdp_watts", 15.0))

    def available(self) -> tuple[bool, str]:
        return True, f"TDP x CPU-time model, TDP={self.tdp} W"

    def stop(self, wall_s: float, cpu_time_s: float) -> EnergyReading:
        n = psutil.cpu_count(logical=True) or 1
        return EnergyReading(self.name, "estimated", self.tdp * (cpu_time_s / n) / 3600.0,
                             f"CPU-package estimate at TDP={self.tdp} W; excludes display, RAM, storage, idle baseline",
                             "Model-based estimate; not directly measured electricity")


def energy_wh_from_cpu_seconds(cpu_s: float, tdp_w: float, logical_cores: int) -> float:
    return tdp_w * (cpu_s / logical_cores) / 3600.0


class EnergyMonitor:
    def __init__(self, settings: dict[str, Any]) -> None:
        ecfg = cfg_get(settings, "measurement.energy", {})
        self.priority = ecfg.get("estimate_priority", ["codecarbon", "tdp_model"])
        self.backends: dict[str, _Backend] = {}
        self.status: dict[str, tuple[bool, str]] = {}
        candidates: list[_Backend] = [RaplBackend(), NvmlBackend()]
        if cfg_get(ecfg, "codecarbon.enabled", True):
            candidates.append(CodeCarbonBackend(ecfg.get("codecarbon", {})))
        if cfg_get(ecfg, "tdp_model.enabled", True):
            candidates.append(TdpModelBackend(ecfg.get("tdp_model", {})))
        for b in candidates:
            ok, msg = b.available()
            self.status[b.name] = (ok, msg)
            if ok:
                self.backends[b.name] = b
        self._active: list[_Backend] = []
        self._failed: dict[str, str] = {}

    def describe(self) -> dict[str, dict[str, Any]]:
        return {k: {"available": v[0], "detail": v[1]} for k, v in self.status.items()}

    def start(self) -> None:
        self._active, self._failed = [], {}
        for b in self.backends.values():
            try:
                b.start()
                self._active.append(b)
            except Exception as exc:
                self._failed[b.name] = f"start failed: {type(exc).__name__}: {exc}"

    def stop(self, wall_s: float, cpu_time_s: float) -> tuple[EnergyReading, list[EnergyReading]]:
        readings: list[EnergyReading] = []
        for b in self._active:
            try:
                readings.append(b.stop(wall_s, cpu_time_s))
            except Exception as exc:
                self._failed[b.name] = f"stop failed: {type(exc).__name__}: {exc}"
        for name, why in self._failed.items():
            readings.append(EnergyReading(name, "unavailable", None, "n/a", why))
        measured = [r for r in readings if r.kind == "measured" and r.energy_wh is not None]
        if measured:
            primary = EnergyReading("+".join(r.backend for r in measured), "measured",
                                    sum(r.energy_wh for r in measured), " + ".join(r.scope for r in measured),
                                    "Hardware counter(s): component energy, not whole-laptop")
        else:
            by_name = {r.backend: r for r in readings if r.kind == "estimated" and r.energy_wh is not None}
            primary = next((by_name[n] for n in self.priority if n in by_name), None) or EnergyReading(
                "none", "unavailable", None, "n/a", "No energy backend produced a value")
        return primary, readings
