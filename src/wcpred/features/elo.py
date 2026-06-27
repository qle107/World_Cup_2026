"""World Football Elo ratings.

Standard Elo with two football-specific adjustments:
  * a goal-difference multiplier so blowouts move ratings more, and
  * a per-match importance weight K (World Cup > continental > qualifier > friendly).

The ratings serve two purposes: a standalone baseline predictor (via
:func:`elo_probabilities`) and pre-match strength features for the classifier.
Running over the match table records each side's rating *before* the match, so
the resulting columns are leakage-free by construction.
"""
from __future__ import annotations

import pandas as pd


def gd_multiplier(goal_diff: int) -> float:
    """World Football Elo goal-difference multiplier."""
    agd = abs(int(goal_diff))
    if agd <= 1:
        return 1.0
    if agd == 2:
        return 1.5
    return (11.0 + agd) / 8.0


def elo_expected(r_home: float, r_away: float, home_advantage: float = 0.0) -> float:
    """Expected score (points fraction) for the home side, in [0, 1]."""
    return 1.0 / (1.0 + 10.0 ** (-((r_home + home_advantage) - r_away) / 400.0))


def elo_probabilities(e_home: float, draw_max: float = 0.32) -> tuple[float, float, float]:
    """Map an expected score to (P(home), P(draw), P(away)).

    Draw probability peaks for even matches and shrinks toward lopsided ones via
    a simple, bounded parametric form. This is a baseline; the Dixon-Coles model
    and the classifier are the primary sources of W/D/L probabilities.
    """
    p_draw = draw_max * (1.0 - abs(2.0 * e_home - 1.0))
    p_home = e_home - 0.5 * p_draw
    p_away = 1.0 - e_home - 0.5 * p_draw
    p_home, p_draw, p_away = max(p_home, 0.0), max(p_draw, 0.0), max(p_away, 0.0)
    total = p_home + p_draw + p_away
    return p_home / total, p_draw / total, p_away / total


class EloModel:
    """Sequential Elo rating tracker."""

    def __init__(
        self,
        initial: float = 1500.0,
        k_factor: float = 30.0,
        home_advantage: float = 65.0,
        tournament_weights: dict[str, float] | None = None,
        draw_max: float = 0.32,
    ) -> None:
        self.initial = initial
        self.k_factor = k_factor
        self.home_advantage = home_advantage
        self.tournament_weights = tournament_weights or {}
        self.draw_max = draw_max
        self.ratings: dict[str, float] = {}
        self.history: list[tuple] = []

    def rating(self, team: str) -> float:
        return self.ratings.get(team, self.initial)

    def k_for(self, tournament: str) -> float:
        weights = self.tournament_weights
        if tournament in weights:
            return float(weights[tournament])
        return float(weights.get("default", self.k_factor))

    def update_one(
        self,
        home: str,
        away: str,
        home_score: int,
        away_score: int,
        tournament: str = "Friendly",
        neutral: bool = False,
    ) -> tuple[float, float]:
        """Apply one match. Returns the pre-match ratings (home, away)."""
        r_home, r_away = self.rating(home), self.rating(away)
        hfa = 0.0 if neutral else self.home_advantage
        e_home = elo_expected(r_home, r_away, hfa)
        if home_score > away_score:
            actual = 1.0
        elif home_score == away_score:
            actual = 0.5
        else:
            actual = 0.0
        k = self.k_for(tournament)
        delta = k * gd_multiplier(home_score - away_score) * (actual - e_home)
        self.ratings[home] = r_home + delta
        self.ratings[away] = r_away - delta
        return r_home, r_away

    def run(self, matches: pd.DataFrame, record_history: bool = False) -> tuple[pd.DataFrame, dict[str, float]]:
        """Process matches in order, returning the table with pre-match ratings
        (``elo_home_pre``, ``elo_away_pre``) and the final rating dict.

        ``matches`` must be sorted by date.
        """
        pre_home: list[float] = []
        pre_away: list[float] = []
        self.history = []
        for row in matches.itertuples(index=False):
            tournament = getattr(row, "tournament", "Friendly")
            r_home, r_away = self.update_one(
                row.home_team, row.away_team,
                row.home_score, row.away_score,
                tournament, bool(row.neutral),
            )
            pre_home.append(r_home)
            pre_away.append(r_away)
            if record_history:
                self.history.append((row.date, row.home_team, self.ratings[row.home_team]))
                self.history.append((row.date, row.away_team, self.ratings[row.away_team]))

        out = matches.copy()
        out["elo_home_pre"] = pre_home
        out["elo_away_pre"] = pre_away
        return out, dict(self.ratings)

    def history_frame(self) -> pd.DataFrame:
        """Long-format rating history (date, team, rating) if recorded."""
        return pd.DataFrame(self.history, columns=["date", "team", "rating"])
