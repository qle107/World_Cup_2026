"""Dixon-Coles bivariate Poisson goal model.

Team attack/defence strengths and a home-advantage term are fitted with a
recency-weighted Poisson regression (each match contributes two observations:
the home team's goals and the away team's goals). The Dixon-Coles low-score
dependence parameter ``rho`` is then estimated by a one-dimensional weighted MLE
holding the fitted means fixed.

From a fitted model, any fixture yields a full scoreline probability matrix, and
every market (W/D/L, expected goals, clean sheet, both-teams-to-score, exact
score, over/under) is derived from that single matrix, so the outputs are always
mutually consistent.

Rare teams (fewer than ``min_matches`` appearances in the training window) are
not given their own strength parameters; ridge shrinkage maps them to a neutral,
league-average profile, which is the desired cold-start behaviour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

from ..data.prepare import recency_weights


def match_importance(tournament, friendly_weight: float = 0.4) -> float:
    """Down-weight friendlies relative to competitive matches when estimating
    team strength, so padding a record against weak friendly opposition does not
    inflate a team's attack and defence."""
    if "friendly" in str(tournament).lower():
        return friendly_weight
    return 1.0


def score_matrix_from_means(
    mu_home: float, mu_away: float, rho: float, max_goals: int = 8
) -> np.ndarray:
    """Scoreline probability matrix ``M[i, j] = P(home=i, away=j)``."""
    goals = np.arange(max_goals + 1)
    p_home = poisson.pmf(goals, mu_home)
    p_away = poisson.pmf(goals, mu_away)
    matrix = np.outer(p_home, p_away)

    tau = np.ones_like(matrix)
    tau[0, 0] = 1.0 - mu_home * mu_away * rho
    tau[0, 1] = 1.0 + mu_home * rho
    tau[1, 0] = 1.0 + mu_away * rho
    tau[1, 1] = 1.0 - rho
    matrix = np.clip(matrix * tau, 0.0, None)

    total = matrix.sum()
    if total <= 0:  # pathological rho; fall back to the independent product
        matrix = np.outer(p_home, p_away)
        total = matrix.sum()
    return matrix / total


def markets_from_matrix(matrix: np.ndarray) -> dict:
    """Derive every prediction market from a scoreline matrix."""
    n = matrix.shape[0]
    idx = np.arange(n)
    p_home = float(np.tril(matrix, -1).sum())   # home goals > away goals
    p_away = float(np.triu(matrix, 1).sum())    # away goals > home goals
    p_draw = float(np.trace(matrix))
    exp_home = float((idx[:, None] * matrix).sum())
    exp_away = float((idx[None, :] * matrix).sum())
    p_home_cs = float(matrix[:, 0].sum())       # away fails to score
    p_away_cs = float(matrix[0, :].sum())       # home fails to score
    p_btts = float(1.0 - matrix[0, :].sum() - matrix[:, 0].sum() + matrix[0, 0])
    i, j = np.unravel_index(int(np.argmax(matrix)), matrix.shape)
    over25 = 0.0
    for a in range(n):
        for b in range(n):
            if a + b >= 3:
                over25 += matrix[a, b]
    return {
        "p_home_win": p_home,
        "p_draw": p_draw,
        "p_away_win": p_away,
        "exp_home_goals": exp_home,
        "exp_away_goals": exp_away,
        "p_home_clean_sheet": p_home_cs,
        "p_away_clean_sheet": p_away_cs,
        "p_btts": p_btts,
        "p_over_2_5": float(over25),
        "most_likely_score": (int(i), int(j)),
    }


def _fit_rho(
    mu_home: np.ndarray,
    mu_away: np.ndarray,
    goals_home: np.ndarray,
    goals_away: np.ndarray,
    weights: np.ndarray,
    bounds: tuple[float, float] = (-0.2, 0.2),
) -> float:
    """Weighted 1-D MLE for the Dixon-Coles low-score correction."""
    m00 = (goals_home == 0) & (goals_away == 0)
    m01 = (goals_home == 0) & (goals_away == 1)
    m10 = (goals_home == 1) & (goals_away == 0)
    m11 = (goals_home == 1) & (goals_away == 1)

    def neg_loglik(rho: float) -> float:
        tau = np.ones_like(mu_home)
        tau[m00] = 1.0 - mu_home[m00] * mu_away[m00] * rho
        tau[m01] = 1.0 + mu_home[m01] * rho
        tau[m10] = 1.0 + mu_away[m10] * rho
        tau[m11] = 1.0 - rho
        tau = np.clip(tau, 1e-9, None)
        return -float(np.sum(weights * np.log(tau)))

    result = minimize_scalar(neg_loglik, bounds=bounds, method="bounded")
    return float(result.x)


class DixonColesModel:
    """Recency-weighted Dixon-Coles bivariate Poisson model."""

    def __init__(self, max_goals: int = 8) -> None:
        self.max_goals = max_goals
        self.intercept_ = 0.0
        self.home_coef_ = 0.0
        self.attack_: dict[str, float] = {}
        self.defense_: dict[str, float] = {}
        self.rho_ = 0.0
        self.modeled_teams_: set[str] = set()

    # -- fitting -----------------------------------------------------------
    def fit(
        self,
        matches: pd.DataFrame,
        ref_date: str | pd.Timestamp | None = None,
        half_life_days: float = 730.0,
        fit_rho: bool = True,
        default_rho: float = -0.05,
        min_matches: int = 8,
        alpha: float = 1e-4,
        friendly_weight: float = 0.4,
    ) -> "DixonColesModel":
        if ref_date is None:
            ref_date = matches["date"].max()

        counts = pd.concat([matches["home_team"], matches["away_team"]]).value_counts()
        self.modeled_teams_ = set(counts[counts >= min_matches].index)
        teams = sorted(self.modeled_teams_)
        team_index = {t: k for k, t in enumerate(teams)}

        weights = recency_weights(matches["date"], ref_date, half_life_days)
        importance = np.array([match_importance(t, friendly_weight) for t in matches["tournament"]])
        weights = weights * importance
        neutral = matches["neutral"].to_numpy(dtype=bool)

        # Two observations per match: home goals, then away goals.
        goals = np.concatenate([
            matches["home_score"].to_numpy(dtype=float),
            matches["away_score"].to_numpy(dtype=float),
        ])
        attack = np.concatenate([matches["home_team"].to_numpy(), matches["away_team"].to_numpy()])
        defense = np.concatenate([matches["away_team"].to_numpy(), matches["home_team"].to_numpy()])
        home_flag = np.concatenate([np.where(neutral, 0.0, 1.0), np.zeros(len(matches))])
        obs_weights = np.concatenate([weights, weights])
        # Normalise weights to mean 1 so the ridge penalty does not dominate when
        # recency weights are small; this keeps team strengths (and therefore
        # expected goals) from being over-shrunk toward the league average.
        if obs_weights.sum() > 0:
            obs_weights = obs_weights * (len(obs_weights) / obs_weights.sum())

        n_teams = len(teams)
        n_obs = len(goals)
        att_design = np.zeros((n_obs, n_teams))
        def_design = np.zeros((n_obs, n_teams))
        for row, (a, d) in enumerate(zip(attack, defense)):
            if a in team_index:
                att_design[row, team_index[a]] = 1.0
            if d in team_index:
                def_design[row, team_index[d]] = 1.0
        design = np.column_stack([home_flag, att_design, def_design])

        reg = PoissonRegressor(alpha=alpha, fit_intercept=True, max_iter=500)
        reg.fit(design, goals, sample_weight=obs_weights)

        self.intercept_ = float(reg.intercept_)
        self.home_coef_ = float(reg.coef_[0])
        self.attack_ = {t: float(reg.coef_[1 + k]) for t, k in team_index.items()}
        self.defense_ = {t: float(reg.coef_[1 + n_teams + k]) for t, k in team_index.items()}

        if fit_rho:
            mu_h, mu_a = self._mu_arrays(
                matches["home_team"].to_numpy(),
                matches["away_team"].to_numpy(),
                neutral,
            )
            self.rho_ = _fit_rho(
                mu_h, mu_a,
                matches["home_score"].to_numpy(dtype=int),
                matches["away_score"].to_numpy(dtype=int),
                weights,
            )
        else:
            self.rho_ = default_rho
        return self

    # -- prediction --------------------------------------------------------
    def _mu_arrays(self, home_teams, away_teams, neutral) -> tuple[np.ndarray, np.ndarray]:
        att = self.attack_
        dfs = self.defense_
        a_home = np.array([att.get(t, 0.0) for t in home_teams])
        d_home = np.array([dfs.get(t, 0.0) for t in home_teams])
        a_away = np.array([att.get(t, 0.0) for t in away_teams])
        d_away = np.array([dfs.get(t, 0.0) for t in away_teams])
        home_term = np.where(np.asarray(neutral, dtype=bool), 0.0, self.home_coef_)
        mu_home = np.exp(self.intercept_ + home_term + a_home + d_away)
        mu_away = np.exp(self.intercept_ + a_away + d_home)
        return mu_home, mu_away

    def predict_means(self, home: str, away: str, neutral: bool = True) -> tuple[float, float]:
        mu_h, mu_a = self._mu_arrays([home], [away], [neutral])
        return float(mu_h[0]), float(mu_a[0])

    def score_matrix(self, home: str, away: str, neutral: bool = True) -> np.ndarray:
        mu_h, mu_a = self.predict_means(home, away, neutral)
        return score_matrix_from_means(mu_h, mu_a, self.rho_, self.max_goals)

    def predict_proba(self, home: str, away: str, neutral: bool = True) -> tuple[float, float, float]:
        markets = markets_from_matrix(self.score_matrix(home, away, neutral))
        return markets["p_home_win"], markets["p_draw"], markets["p_away_win"]

    def predict_markets(self, home: str, away: str, neutral: bool = True) -> dict:
        return markets_from_matrix(self.score_matrix(home, away, neutral))

    def is_known(self, team: str) -> bool:
        return team in self.modeled_teams_
