"""Shared synthetic data so the suite runs offline and fast."""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session")
def synth_matches() -> pd.DataFrame:
    """48 teams, ~3000 matches, in the same shape clean_results produces."""
    rng = np.random.default_rng(0)
    teams = [f"T{i}" for i in range(48)]
    strength = {t: rng.normal(0, 0.3) for t in teams}
    base = pd.Timestamp("2014-01-01")
    rows = []
    for k in range(3000):
        i, j = rng.choice(len(teams), size=2, replace=False)
        home, away = teams[i], teams[j]
        mu_h = np.exp(0.2 + strength[home] - strength[away])
        mu_a = np.exp(strength[away] - strength[home])
        hs, as_ = int(rng.poisson(mu_h)), int(rng.poisson(mu_a))
        rows.append({
            "date": base + pd.Timedelta(days=k),
            "home_team": home,
            "away_team": away,
            "home_score": hs,
            "away_score": as_,
            "tournament": "Friendly",
            "neutral": False,
        })
    df = pd.DataFrame(rows)
    df["outcome"] = np.where(df["home_score"] > df["away_score"], "H",
                             np.where(df["home_score"] == df["away_score"], "D", "A"))
    return df.sort_values("date").reset_index(drop=True)
