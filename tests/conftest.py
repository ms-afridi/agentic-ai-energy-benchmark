import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.loader import load_tasks  # noqa: E402
from common import ROOT, load_experiment_config, load_settings  # noqa: E402


@pytest.fixture(scope="session")
def tasks():
    return load_tasks(ROOT / "benchmark" / "tasks.json")


@pytest.fixture
def settings(tmp_path):
    s = load_settings()
    s["paths"].update(database=str(tmp_path / "t.db"), raw_dir=str(tmp_path / "raw"), processed_dir=str(tmp_path / "proc"),
                      log_dir=str(tmp_path / "logs"))
    s["measurement"]["idle_baseline_s"] = 0
    s["measurement"]["energy"]["codecarbon"]["enabled"] = False   # keep unit tests fast
    s["llm"]["ollama"]["warmup"] = False
    return s


@pytest.fixture
def exp_cfg():
    return copy.deepcopy(load_experiment_config())
