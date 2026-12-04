"""Shared helpers: paths, settings loading, logging, identifiers."""
from __future__ import annotations

import logging
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_experiment_id(kind: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{kind}-{stamp}-{secrets.token_hex(3)}"


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_settings(path: str | Path = "config/settings.yaml") -> dict[str, Any]:
    return load_yaml(path)


def load_experiment_config(path: str | Path = "config/experiment_config.yaml") -> dict[str, Any]:
    return load_yaml(path)


def cfg_get(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    """Read nested dict value with 'a.b.c' notation."""
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def resolve_path(settings: dict[str, Any], key: str) -> Path:
    p = Path(cfg_get(settings, f"paths.{key}"))
    return p if p.is_absolute() else ROOT / p


def load_env() -> None:
    """Load .env if python-dotenv is installed. Never prints values."""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except Exception:  # pragma: no cover - optional
        pass


def get_env_secret(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def setup_logging(settings: dict[str, Any], name: str = "agentenergy", level: int = logging.INFO) -> logging.Logger:
    """Console + daily file logging. Idempotent."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    try:
        log_dir = resolve_path(settings, "log_dir")
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / f"agentenergy_{datetime.now().strftime('%Y%m%d')}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError:  # pragma: no cover
        pass
    return logger
