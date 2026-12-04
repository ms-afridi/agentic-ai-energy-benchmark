"""`check` command: environment diagnostics (no experiment data is written)."""
from __future__ import annotations

from benchmark.loader import file_sha256
from common import cfg_get
from measurement.hardware_info import collect_hardware_info, package_versions


def run_checks(runner) -> int:
    s = runner.settings
    print("== Hardware ==")
    for k, v in collect_hardware_info(cfg_get(s, "llm.ollama.host", "http://localhost:11434")).items():
        print(f"  {k}: {v}")
    print("== Packages ==")
    for k, v in package_versions().items():
        print(f"  {k}: {v}")
    print("== Benchmark ==")
    tasks = runner.load_tasks()
    print(f"  {len(tasks)} tasks, sha256={file_sha256(runner.tasks_path)[:16]}...")
    print("== Energy backends ==")
    for k, v in runner.energy.describe().items():
        print(f"  {k}: {'OK' if v['available'] else 'unavailable'} - {v['detail']}")
    print("== Ollama / model ==")
    ok, msg = runner.get_provider().is_available()
    print(f"  {'OK' if ok else 'PROBLEM'}: {msg}")
    return 0 if ok else 1
