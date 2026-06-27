"""Clean raw results into a tidy match table the rest of the pipeline consumes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .names import normalize_team

_TRUE = {"true", "t", "yes", "1"}
_REQUIRED = {
    "date", "home_team", "away_team", "home_score", "away_score",
    "tournament", "neutral",
}


def _coerce_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin(_TRUE)


def clean_results(results: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted, typed match table with normalised names and an outcome
    label in {"H", "D", "A"} (home win / draw / away win)."""
    df = results.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    missing = _REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"results is missing columns: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "home_score", "away_score"])
    df["home_team"] = df["home_team"].map(normalize_team)
    df["away_team"] = df["away_team"].map(normalize_team)
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["neutral"] = _coerce_bool(df["neutral"])

    df["outcome"] = np.where(
        df["home_score"] > df["away_score"], "H",
        np.where(df["home_score"] == df["away_score"], "D", "A"),
    )
    return df.sort_values("date").reset_index(drop=True)


def filter_window(
    df: pd.DataFrame,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Inclusive date filter."""
    out = df
    if start is not None:
        out = out[out["date"] >= pd.to_datetime(start)]
    if end is not None:
        out = out[out["date"] <= pd.to_datetime(end)]
    return out.reset_index(drop=True)


def recency_weights(
    dates: pd.Series, ref_date: str | pd.Timestamp, half_life_days: float
) -> np.ndarray:
    """Exponential time-decay weights: weight halves every ``half_life_days``."""
    ref = pd.to_datetime(ref_date)
    age = (ref - pd.to_datetime(dates)).dt.days.clip(lower=0).to_numpy(dtype=float)
    return 0.5 ** (age / float(half_life_days))


def known_teams(df: pd.DataFrame) -> set[str]:
    """Set of all team names appearing as home or away."""
    return set(df["home_team"]).union(set(df["away_team"]))
