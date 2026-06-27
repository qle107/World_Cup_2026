"""Prediction service: ties the fitted models and team-state snapshot together
and turns any fixture into a full prediction payload.

The Monte Carlo simulator deliberately uses the goal model directly (fast Poisson
sampling); this service is for detailed single-match predictions in the dashboard
and match reports, where the classifier, ensemble, and confidence/warnings matter.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .data.names import resolve_against_known
from .explain.shap_explain import explain_prediction
from .features.build import FEATURE_COLUMNS, build_fixture_row
from .features.elo import elo_probabilities
from .models.ensemble import build_match_prediction

_DEFAULT_WEIGHTS = {"weight_goal_model": 0.35, "weight_classifier": 0.2, "weight_elo": 0.45}
_DEFAULT_THRESHOLDS = {
    "low_confidence_threshold": 0.40,
    "disagreement_threshold": 0.20,
    "min_recent_matches": 8,
}


class PredictionService:
    def __init__(
        self,
        goal_model,
        classifier,
        team_state: pd.DataFrame,
        home_advantage: float = 65.0,
        weights: dict | None = None,
        thresholds: dict | None = None,
        feature_means: np.ndarray | None = None,
        metadata: dict | None = None,
    ) -> None:
        self.goal_model = goal_model
        self.classifier = classifier
        self.team_state = team_state
        self.home_advantage = home_advantage
        self.weights = weights or dict(_DEFAULT_WEIGHTS)
        self.thresholds = thresholds or dict(_DEFAULT_THRESHOLDS)
        self.feature_means = feature_means
        self.metadata = metadata or {}
        self.known_names = set(team_state.index)

    def resolve(self, name: str) -> str:
        """Map a user-supplied name onto a dataset name, or return it unchanged."""
        return resolve_against_known(name, self.known_names) or name

    def predict_fixture(self, home: str, away: str, neutral: bool = True, h2h_home: float = 0.0) -> dict:
        home_r, away_r = self.resolve(home), self.resolve(away)
        row = build_fixture_row(home_r, away_r, neutral, self.team_state, self.home_advantage, h2h_home)
        features = pd.DataFrame([row])[FEATURE_COLUMNS].astype(float)

        p_classifier = self.classifier.predict_proba(features)[0]
        p_elo = elo_probabilities(row["elo_expected_home"])
        matrix = self.goal_model.score_matrix(home_r, away_r, neutral)

        return build_match_prediction(
            home_r, away_r, neutral, matrix, p_classifier, p_elo,
            int(row["n_recent_home"]), int(row["n_recent_away"]),
            self.goal_model.is_known(home_r), self.goal_model.is_known(away_r),
            self.weights, self.thresholds,
        )

    def explain_fixture(self, home: str, away: str, neutral: bool = True, target: str | None = None, top_k: int = 8) -> dict:
        """Rank the features driving the prediction toward an outcome.

        If ``target`` is None, explains the most likely outcome from the blended
        prediction.
        """
        home_r, away_r = self.resolve(home), self.resolve(away)
        row = build_fixture_row(home_r, away_r, neutral, self.team_state, self.home_advantage)
        features = pd.DataFrame([row])[FEATURE_COLUMNS].astype(float)
        if target is None:
            pred = self.predict_fixture(home, away, neutral)
            probs = [pred["prob"]["home"], pred["prob"]["draw"], pred["prob"]["away"]]
            target = ["H", "D", "A"][int(np.argmax(probs))]
        return explain_prediction(
            self.classifier, features.to_numpy(), FEATURE_COLUMNS, target,
            self.feature_means, top_k,
        )

    def team_names(self) -> list[str]:
        return sorted(self.known_names)

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "goal_model": self.goal_model,
            "classifier": self.classifier,
            "team_state": self.team_state,
            "home_advantage": self.home_advantage,
            "weights": self.weights,
            "thresholds": self.thresholds,
            "feature_means": self.feature_means,
            "metadata": self.metadata,
        }
        with open(path, "wb") as fh:
            pickle.dump(bundle, fh)

    @classmethod
    def load(cls, path: str | Path) -> "PredictionService":
        with open(path, "rb") as fh:
            bundle = pickle.load(fh)
        return cls(
            bundle["goal_model"], bundle["classifier"], bundle["team_state"],
            bundle["home_advantage"], bundle["weights"], bundle["thresholds"],
            bundle.get("feature_means"), bundle.get("metadata"),
        )
