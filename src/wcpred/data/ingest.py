"""Download and load the raw free datasets.

Source: martj42/international_results (CC0), the canonical free archive of
international football results from 1872 to the present, plus goalscorers and
penalty-shootout files.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

_FILES = {
    "results": "results_url",
    "goalscorers": "goalscorers_url",
    "shootouts": "shootouts_url",
}


def _is_stale(path: Path, max_age_hours: float | None) -> bool:
    """True if the file is missing or older than ``max_age_hours``.

    This is what lets the model see freshly played matches: during a live
    tournament the cached results refresh automatically once they age out,
    so each run trains on the latest completed games without a manual --force.
    """
    if not path.exists():
        return True
    if max_age_hours is None:
        return False
    age_hours = (time.time() - path.stat().st_mtime) / 3600.0
    return age_hours > max_age_hours


def download_raw(cfg: dict[str, Any], force: bool = False) -> dict[str, Path]:
    """Download each raw CSV into ``data.raw_dir``. Re-downloads when forced or
    when the cached copy is older than ``data.max_age_hours``."""
    raw_dir = Path(cfg["_root"]) / cfg["data"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    max_age_hours = cfg["data"].get("max_age_hours")

    paths: dict[str, Path] = {}
    for name, url_key in _FILES.items():
        url = cfg["data"][url_key]
        dest = raw_dir / f"{name}.csv"
        if not force and not _is_stale(dest, max_age_hours):
            paths[name] = dest
            continue
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        paths[name] = dest
    return paths


def load_raw(cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Load the raw CSVs, downloading them first if absent."""
    paths = download_raw(cfg, force=False)
    return {name: pd.read_csv(path) for name, path in paths.items()}
