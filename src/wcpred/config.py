"""Configuration loading and path resolution.

Core modelling functions take explicit arguments and never read global config,
which keeps them pure and unit-testable offline. Only scripts and the dashboard
read config and pass values down.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

_CONFIG_CACHE: dict[str, Any] | None = None


def project_root() -> Path:
    """Repo root: src/wcpred/config.py -> parents[2]."""
    return Path(__file__).resolve().parents[2]


def _load_dotenv(root: Path) -> None:
    """Load KEY=VALUE pairs from a .env file at the project root into the
    environment. Existing environment variables take precedence, and no third-
    party dependency is required."""
    env_path = root / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML config and stamp the resolved project root under ``_root``.
    Also loads a .env file if present so API keys are available."""
    root = project_root()
    _load_dotenv(root)
    cfg_path = Path(path) if path is not None else root / "config" / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_root"] = str(root)
    return cfg


def get_api_key(cfg: dict[str, Any]) -> str | None:
    """Resolve the fixtures API key from, in order: the environment (including
    anything loaded from .env), then ``fixtures.api_key`` in the config."""
    fixtures_cfg = cfg.get("fixtures", {})
    env_var = fixtures_cfg.get("api_key_env", "FOOTBALL_DATA_API_KEY")
    return os.environ.get(env_var) or (fixtures_cfg.get("api_key") or None)


def get_config() -> dict[str, Any]:
    """Cached default config for scripts/dashboard."""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is None:
        _CONFIG_CACHE = load_config()
    return _CONFIG_CACHE


def resolve_path(cfg: dict[str, Any], rel: str | Path) -> Path:
    """Resolve a config-relative path against the project root."""
    return Path(cfg["_root"]) / rel


def load_groups(cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Load the tournament group draw referenced by the config."""
    groups_path = resolve_path(cfg, cfg["simulation"]["groups_file"])
    with open(groups_path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data["groups"]
