"""Per-team rolling form features.

Each match is expanded into two team-perspective rows. Rolling statistics are
shifted by one appearance so a team's current match never contributes to its own
pre-match features (no leakage). Recent-match counts use a trailing time window
and feed the data-sufficiency check in the uncertainty module.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def to_team_long(matches: pd.DataFrame) -> pd.DataFrame:
    """Expand matches (RangeIndex assumed) into one row per team appearance."""
    m = matches
    match_id = np.arange(len(m))
    home = pd.DataFrame({
        "match_id": match_id,
        "date": m["date"].values,
        "team": m["home_team"].values,
        "opponent": m["away_team"].values,
        "neutral": m["neutral"].values,
        "is_home": True,
        "goals_for": m["home_score"].values,
        "goals_against": m["away_score"].values,
    })
    away = pd.DataFrame({
        "match_id": match_id,
        "date": m["date"].values,
        "team": m["away_team"].values,
        "opponent": m["home_team"].values,
        "neutral": m["neutral"].values,
        "is_home": False,
        "goals_for": m["away_score"].values,
        "goals_against": m["home_score"].values,
    })
    long = pd.concat([home, away], ignore_index=True)
    long["points"] = np.where(
        long["goals_for"] > long["goals_against"], 3,
        np.where(long["goals_for"] == long["goals_against"], 1, 0),
    )
    long["win"] = (long["goals_for"] > long["goals_against"]).astype(float)
    return long.sort_values(["team", "date", "match_id"]).reset_index(drop=True)


def _recent_counts(long: pd.DataFrame, window_days: int) -> np.ndarray:
    """For each appearance, number of that team's prior matches within the
    trailing window (current match excluded)."""
    counts = np.zeros(len(long), dtype=int)
    dates_all = long["date"].values.astype("datetime64[D]")
    for _, pos in long.groupby("team", sort=False).indices.items():
        d = dates_all[pos]  # ascending within a team
        lower = d - np.timedelta64(int(window_days), "D")
        left = np.searchsorted(d, lower, side="left")
        local = np.arange(len(pos))
        counts[pos] = local - left
    return counts


def add_rolling_form(
    long: pd.DataFrame,
    windows: tuple[int, ...] = (5, 10),
    recent_window_days: int = 730,
) -> pd.DataFrame:
    """Attach shifted rolling-form, rest, and recent-count columns."""
    grp = long.groupby("team", sort=False)
    for w in windows:
        long[f"form_points_{w}"] = grp["points"].transform(
            lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        long[f"gf_{w}"] = grp["goals_for"].transform(
            lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        long[f"ga_{w}"] = grp["goals_against"].transform(
            lambda s: s.shift(1).rolling(w, min_periods=1).mean())
    long["winrate_10"] = grp["win"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    long["days_rest"] = (long["date"] - grp["date"].shift(1)).dt.days.clip(0, 365)
    long["n_recent"] = _recent_counts(long, recent_window_days)
    return long
