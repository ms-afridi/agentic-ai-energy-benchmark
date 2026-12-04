"""CPU / RAM monitoring with psutil.

LLM inference runs in the *Ollama* process(es), not in this Python process, so both are tracked.
Reported values:
  cpu_time_*_s            exact CPU seconds consumed (delta of process cpu_times) - robust even for very short runs
  cpu_percent_system_*    system-wide CPU utilisation sampled by psutil (noisy for runs shorter than ~0.5 s)
  ram_*_peak_mb           peak resident memory of this process / Ollama processes / whole-system used RAM
Limitation: Ollama processes that exit during the window cannot be read at the end (their last sample is used).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, asdict

import psutil


@dataclass
class ResourceStats:
    wall_s: float = 0.0
    cpu_time_python_s: float = 0.0
    cpu_time_ollama_s: float = 0.0
    cpu_time_total_s: float = 0.0
    cpu_util_pct_by_cpu_time: float | None = None
    cpu_percent_system_mean: float | None = None
    cpu_percent_system_max: float | None = None
    ram_python_peak_mb: float | None = None
    ram_ollama_peak_mb: float | None = None
    ram_system_used_peak_mb: float | None = None
    samples: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def _cpu_seconds(p: psutil.Process) -> float:
    t = p.cpu_times()
    return t.user + t.system


class ResourceMonitor:
    def __init__(self, interval_s: float = 0.25, name_filters: list[str] | None = None) -> None:
        self.interval_s = interval_s
        self.filters = [f.lower() for f in (name_filters or ["ollama"])]
        self._self = psutil.Process()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.stats = ResourceStats()

    # -- process discovery
    def _scan(self) -> None:
        for p in psutil.process_iter(["name"]):
            try:
                if p.pid not in self._base and any(f in (p.info["name"] or "").lower() for f in self.filters):
                    self._procs[p.pid] = p
                    # processes created before the window start at their current CPU time; newer ones from 0
                    self._base[p.pid] = _cpu_seconds(p) if p.create_time() < self._t_wall0 else 0.0
                    self._last[p.pid] = self._base[p.pid]
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

    def _sample(self) -> None:
        self._cpu.append(psutil.cpu_percent(interval=None))
        self._ram_sys.append(psutil.virtual_memory().used)
        self._ram_py.append(self._self.memory_info().rss)
        total = 0
        for pid, p in list(self._procs.items()):
            try:
                total += p.memory_info().rss
                self._last[pid] = _cpu_seconds(p)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                self._procs.pop(pid, None)
        self._ram_ol.append(total)

    def _loop(self) -> None:
        n = 0
        while not self._stop.wait(self.interval_s):
            self._sample()
            n += 1
            if n % 8 == 0:
                self._scan()

    def start(self) -> None:
        self._cpu: list[float] = []
        self._ram_sys: list[int] = []
        self._ram_py: list[int] = []
        self._ram_ol: list[int] = []
        self._procs: dict[int, psutil.Process] = {}
        self._base: dict[int, float] = {}
        self._last: dict[int, float] = {}
        self._t_wall0 = time.time()
        self._scan()
        psutil.cpu_percent(interval=None)  # prime
        self._py_cpu0 = _cpu_seconds(self._self)
        self._stop.clear()
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> ResourceStats:
        wall = time.perf_counter() - self._t0
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self._scan()
        self._sample()  # final sample (covers window since last psutil.cpu_percent call)
        py_cpu = _cpu_seconds(self._self) - self._py_cpu0
        ol_cpu = sum(max(0.0, self._last[pid] - self._base[pid]) for pid in self._base)
        total = py_cpu + ol_cpu
        n_log = psutil.cpu_count(logical=True) or 1
        mb = 1024 ** 2
        self.stats = ResourceStats(
            wall_s=wall, cpu_time_python_s=py_cpu, cpu_time_ollama_s=ol_cpu, cpu_time_total_s=total,
            cpu_util_pct_by_cpu_time=(100.0 * total / (wall * n_log)) if wall > 0 else None,
            cpu_percent_system_mean=sum(self._cpu) / len(self._cpu), cpu_percent_system_max=max(self._cpu),
            ram_python_peak_mb=max(self._ram_py) / mb, ram_ollama_peak_mb=max(self._ram_ol) / mb,
            ram_system_used_peak_mb=max(self._ram_sys) / mb, samples=len(self._cpu))
        return self.stats
