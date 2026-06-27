"""Likely goal scorers from the free goalscorers dataset.

This is a squad-agnostic approximation: with no official 2026 team sheets in the
free data, it uses each team's recently active scorers. A player's share of the
team's recent goals is multiplied by the match expected goals to get an expected
contribution, and the anytime-scorer probability follows a Poisson tail. Treat
these as indicative, not lineup-aware predictions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data.names import normalize_team


def prepare_goalscorers(goalscorers: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw goalscorers table: parse dates, normalise team names, drop
    own goals (they do not reflect attacking output)."""
    df = goalscorers.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "team", "scorer"])
    df["team"] = df["team"].map(normalize_team)
    if "own_goal" in df.columns:
        own = df["own_goal"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
        df = df[~own]
    return df


def likely_scorers(
    goalscorers: pd.DataFrame,
    team: str,
    expected_team_goals: float,
    ref_date: str | pd.Timestamp | None = None,
    window_days: int = 900,
    top_k: int = 5,
) -> pd.DataFrame:
    """Return the top likely scorers for ``team`` with expected goals and an
    anytime-scorer probability."""
    team = normalize_team(team)
    df = goalscorers[goalscorers["team"] == team]
    if ref_date is not None:
        ref = pd.to_datetime(ref_date)
        df = df[df["date"] <= ref]
    else:
        ref = df["date"].max() if len(df) else None
    if ref is not None:
        df = df[df["date"] > ref - pd.Timedelta(days=window_days)]
    columns = ["Player", "Recent goals", "Share of goals", "Expected goals", "Chance to score"]
    if len(df) == 0:
        return pd.DataFrame(columns=columns)

    total = len(df)
    counts = df.groupby("scorer").size().sort_values(ascending=False).head(top_k)
    recent = counts.to_numpy()
    share = recent / total
    expected = share * float(expected_team_goals)
    chance = 1.0 - np.exp(-expected)
    return pd.DataFrame({
        "Player": counts.index,
        "Recent goals": recent,
        "Share of goals": [f"{s * 100:.0f}%" for s in share],
        "Expected goals": np.round(expected, 2),
        "Chance to score": [f"{c * 100:.0f}%" for c in chance],
    }).reset_index(drop=True)
