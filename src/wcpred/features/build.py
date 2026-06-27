"""Assemble per-match feature rows from Elo and rolling form.

Features are mostly home-minus-away differences, which encodes the natural
symmetry of a fixture and keeps the feature count small. Debut/sparse teams get
neutral default values so a single missing history never produces a NaN row.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .form import add_rolling_form, to_team_long

# Columns fed to the classifier. Kept explicit so the model, SHAP, and the
# dashboard all agree on the feature set.
FEATURE_COLUMNS: list[str] = [
    "elo_diff", "elo_home_pre", "elo_away_pre", "elo_expected_home",
    "form_points_diff_5", "form_points_diff_10",
    "gf_diff_5", "ga_diff_5", "gf_diff_10", "ga_diff_10",
    "winrate_diff_10", "rest_diff", "h2h_home", "neutral",
    "n_recent_home", "n_recent_away",
]

# Neutral fallbacks for a side with no prior history.
_FILL = {"form_points": 1.3, "gf": 1.2, "ga": 1.2, "winrate": 0.4, "rest": 120.0}


def _h2h_home_edge(matches: pd.DataFrame, last_k: int = 10) -> np.ndarray:
    """Home team's win share in the last ``last_k`` meetings of this pair,
    centred at 0. Built in date order from prior meetings only."""
    edges = np.zeros(len(matches))
    history: dict[tuple, list] = defaultdict(list)
    for i, row in enumerate(matches.itertuples(index=False)):
        key = tuple(sorted((row.home_team, row.away_team)))
        past = history[key][-last_k:]
        if past:
            vals = [1.0 if w == row.home_team else (0.5 if w == "draw" else 0.0) for w in past]
            edges[i] = float(np.mean(vals)) - 0.5
        if row.home_score > row.away_score:
            winner = row.home_team
        elif row.home_score == row.away_score:
            winner = "draw"
        else:
            winner = row.away_team
        history[key].append(winner)
    return edges


def build_match_features(
    matches: pd.DataFrame,
    home_advantage: float = 65.0,
    windows: tuple[int, ...] = (5, 10),
    recent_window_days: int = 730,
    h2h_k: int = 10,
) -> pd.DataFrame:
    """Return one row per match with FEATURE_COLUMNS plus identifiers, the
    ``outcome`` target, and recent-match counts. ``matches`` must already carry
    ``elo_home_pre`` / ``elo_away_pre`` from :class:`EloModel`."""
    m = matches.reset_index(drop=True).copy()
    long = add_rolling_form(to_team_long(m), windows, recent_window_days)
    home = long[long["is_home"]].set_index("match_id").reindex(range(len(m)))
    away = long[~long["is_home"]].set_index("match_id").reindex(range(len(m)))

    feat = pd.DataFrame(index=range(len(m)))
    feat["date"] = m["date"].values
    feat["home_team"] = m["home_team"].values
    feat["away_team"] = m["away_team"].values
    feat["tournament"] = m["tournament"].values if "tournament" in m else "Friendly"
    feat["neutral"] = m["neutral"].astype(int).values
    feat["outcome"] = m["outcome"].values

    feat["elo_home_pre"] = m["elo_home_pre"].values
    feat["elo_away_pre"] = m["elo_away_pre"].values
    feat["elo_diff"] = feat["elo_home_pre"] - feat["elo_away_pre"]
    hfa = np.where(feat["neutral"].to_numpy(bool), 0.0, home_advantage)
    feat["elo_expected_home"] = 1.0 / (
        1.0 + 10.0 ** (-((feat["elo_home_pre"] + hfa) - feat["elo_away_pre"]) / 400.0)
    )

    for w in windows:
        h_fp = home[f"form_points_{w}"].fillna(_FILL["form_points"]).to_numpy()
        a_fp = away[f"form_points_{w}"].fillna(_FILL["form_points"]).to_numpy()
        feat[f"form_points_diff_{w}"] = h_fp - a_fp
        feat[f"gf_diff_{w}"] = (
            home[f"gf_{w}"].fillna(_FILL["gf"]).to_numpy()
            - away[f"gf_{w}"].fillna(_FILL["gf"]).to_numpy()
        )
        feat[f"ga_diff_{w}"] = (
            home[f"ga_{w}"].fillna(_FILL["ga"]).to_numpy()
            - away[f"ga_{w}"].fillna(_FILL["ga"]).to_numpy()
        )

    feat["winrate_diff_10"] = (
        home["winrate_10"].fillna(_FILL["winrate"]).to_numpy()
        - away["winrate_10"].fillna(_FILL["winrate"]).to_numpy()
    )
    feat["rest_diff"] = (
        home["days_rest"].fillna(_FILL["rest"]).to_numpy()
        - away["days_rest"].fillna(_FILL["rest"]).to_numpy()
    )
    feat["n_recent_home"] = home["n_recent"].fillna(0).to_numpy()
    feat["n_recent_away"] = away["n_recent"].fillna(0).to_numpy()
    feat["h2h_home"] = _h2h_home_edge(m, h2h_k)

    return feat


def feature_matrix(feat: pd.DataFrame) -> pd.DataFrame:
    """Select the model input columns in canonical order."""
    return feat[FEATURE_COLUMNS].astype(float)


def latest_team_state(
    matches: pd.DataFrame,
    final_elo: dict[str, float],
    recent_window_days: int = 730,
    ref_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Snapshot each team's current strength for predicting future fixtures.

    Unlike the training features (shifted to exclude the current match), this
    uses each team's most recent matches *inclusive*, i.e. the state a team
    carries into its next game.
    """
    long = to_team_long(matches)
    ref = pd.to_datetime(ref_date) if ref_date is not None else matches["date"].max()
    window_start = ref - pd.Timedelta(days=recent_window_days)

    records: dict[str, dict] = {}
    for team, g in long.groupby("team", sort=False):
        g = g.sort_values("date")
        last5, last10 = g.tail(5), g.tail(10)
        records[team] = {
            "elo": float(final_elo.get(team, 1500.0)),
            "form_points_5": float(last5["points"].mean()),
            "form_points_10": float(last10["points"].mean()),
            "gf_5": float(last5["goals_for"].mean()),
            "ga_5": float(last5["goals_against"].mean()),
            "gf_10": float(last10["goals_for"].mean()),
            "ga_10": float(last10["goals_against"].mean()),
            "winrate_10": float(last10["win"].mean()),
            "n_recent": int((g["date"] > window_start).sum()),
        }
    return pd.DataFrame.from_dict(records, orient="index")


def build_fixture_row(
    home: str,
    away: str,
    neutral: bool,
    state: pd.DataFrame,
    home_advantage: float = 65.0,
    h2h_home: float = 0.0,
    rest_diff: float = 0.0,
) -> dict:
    """Build a single FEATURE_COLUMNS row for a hypothetical fixture from the
    team-state snapshot. Missing teams fall back to neutral defaults."""

    def value(team: str, col: str, default: float) -> float:
        if team in state.index and pd.notna(state.loc[team, col]):
            return float(state.loc[team, col])
        return default

    elo_home = value(home, "elo", 1500.0)
    elo_away = value(away, "elo", 1500.0)
    hfa = 0.0 if neutral else home_advantage
    elo_expected_home = 1.0 / (1.0 + 10.0 ** (-((elo_home + hfa) - elo_away) / 400.0))

    return {
        "elo_diff": elo_home - elo_away,
        "elo_home_pre": elo_home,
        "elo_away_pre": elo_away,
        "elo_expected_home": elo_expected_home,
        "form_points_diff_5": value(home, "form_points_5", _FILL["form_points"]) - value(away, "form_points_5", _FILL["form_points"]),
        "form_points_diff_10": value(home, "form_points_10", _FILL["form_points"]) - value(away, "form_points_10", _FILL["form_points"]),
        "gf_diff_5": value(home, "gf_5", _FILL["gf"]) - value(away, "gf_5", _FILL["gf"]),
        "ga_diff_5": value(home, "ga_5", _FILL["ga"]) - value(away, "ga_5", _FILL["ga"]),
        "gf_diff_10": value(home, "gf_10", _FILL["gf"]) - value(away, "gf_10", _FILL["gf"]),
        "ga_diff_10": value(home, "ga_10", _FILL["ga"]) - value(away, "ga_10", _FILL["ga"]),
        "winrate_diff_10": value(home, "winrate_10", _FILL["winrate"]) - value(away, "winrate_10", _FILL["winrate"]),
        "rest_diff": rest_diff,
        "h2h_home": h2h_home,
        "neutral": int(bool(neutral)),
        "n_recent_home": value(home, "n_recent", 0.0),
        "n_recent_away": value(away, "n_recent", 0.0),
    }
