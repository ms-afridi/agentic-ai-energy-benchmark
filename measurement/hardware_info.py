"""Collect hardware / software information for reproducibility records."""
from __future__ import annotations

import importlib.metadata as md
import platform
import subprocess
import sys
from typing import Any

import psutil

KEY_PACKAGES = ["ollama", "langgraph", "codecarbon", "psutil", "pandas", "numpy", "streamlit", "plotly",
                "pyyaml", "httpx", "pytest"]


def _cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _gpus() -> dict[str, Any]:
    names: list[str] = []
    if sys.platform == "win32":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"],
                                 capture_output=True, text=True, timeout=15)
            names = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
        except Exception:
            names = []
    nvidia = False
    try:
        import pynvml  # optional

        pynvml.nvmlInit()
        nvidia = pynvml.nvmlDeviceGetCount() > 0
    except Exception:
        nvidia = False
    return {"gpu_names": names or ["unknown (not detected)"], "nvidia_gpu_detected": nvidia}


def _ollama_version(host: str) -> str | None:
    try:
        import httpx

        r = httpx.get(f"{host.rstrip('/')}/api/version", timeout=3)
        return r.json().get("version")
    except Exception:
        return None


def package_versions() -> dict[str, str]:
    out = {}
    for p in KEY_PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = "not installed"
    return out


def collect_hardware_info(ollama_host: str = "http://localhost:11434") -> dict[str, Any]:
    battery = None
    try:
        b = psutil.sensors_battery()
        battery = {"percent": b.percent, "plugged_in": b.power_plugged} if b else None
    except Exception:
        pass
    vm = psutil.virtual_memory()
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "cpu_name": _cpu_name(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / 1024 ** 3, 2),
        "python": sys.version.split()[0],
        "battery": battery,
        "ollama_server_version": _ollama_version(ollama_host),
    }
    info.update(_gpus())
    return info


def collect_software_info() -> dict[str, Any]:
    return {"python": sys.version.split()[0], "packages": package_versions()}
