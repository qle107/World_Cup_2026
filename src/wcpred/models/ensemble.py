"""Blend the goal model and classifier into a single, self-consistent prediction."""
from __future__ import annotations

import numpy as np

from . import uncertainty
from .poisson import markets_from_matrix


def blend(p_goal, p_classifier, p_elo, w_goal: float = 0.35,
          w_classifier: float = 0.2, w_elo: float = 0.45) -> np.ndarray:
    """Weighted average of the goal-model, classifier, and Elo W/D/L
    distributions, renormalised. Elo earns the largest default weight because it
    is the strongest single model in the backtest."""
    p = (w_goal * np.asarray(p_goal, dtype=float)
         + w_classifier * np.asarray(p_classifier, dtype=float)
         + w_elo * np.asarray(p_elo, dtype=float))
    total = p.sum()
    return p / total if total > 0 else np.array([1 / 3, 1 / 3, 1 / 3])


def top_scorelines(matrix: np.ndarray, k: int = 5) -> list[tuple[tuple[int, int], float]]:
    flat = [((i, j), float(matrix[i, j]))
            for i in range(matrix.shape[0]) for j in range(matrix.shape[1])]
    flat.sort(key=lambda item: item[1], reverse=True)
    return flat[:k]


def build_match_prediction(
    home: str,
    away: str,
    neutral: bool,
    score_matrix: np.ndarray,
    p_classifier,
    p_elo,
    n_recent_home: int,
    n_recent_away: int,
    known_home: bool,
    known_away: bool,
    weights: dict,
    thresholds: dict,
) -> dict:
    """Assemble the full prediction payload from the goal-model matrix, the
    classifier probabilities, and the Elo baseline."""
    markets = markets_from_matrix(score_matrix)
    p_goal = np.array([markets["p_home_win"], markets["p_draw"], markets["p_away_win"]])
    p_clf = np.asarray(p_classifier, dtype=float)
    p_elo_arr = np.asarray(p_elo, dtype=float)
    blended = blend(
        p_goal, p_clf, p_elo_arr,
        weights.get("weight_goal_model", 0.35),
        weights.get("weight_classifier", 0.2),
        weights.get("weight_elo", 0.45),
    )

    unc = uncertainty.assess(
        blended, p_goal, p_clf, n_recent_home, n_recent_away, known_home, known_away,
        low_confidence_threshold=thresholds["low_confidence_threshold"],
        disagreement_threshold=thresholds["disagreement_threshold"],
        min_recent_matches=thresholds["min_recent_matches"],
    )

    i, j = markets["most_likely_score"]
    return {
        "home_team": home,
        "away_team": away,
        "neutral": bool(neutral),
        "prob": {"home": float(blended[0]), "draw": float(blended[1]), "away": float(blended[2])},
        "prob_goal_model": {"home": float(p_goal[0]), "draw": float(p_goal[1]), "away": float(p_goal[2])},
        "prob_classifier": {"home": float(p_clf[0]), "draw": float(p_clf[1]), "away": float(p_clf[2])},
        "prob_elo": {"home": float(p_elo_arr[0]), "draw": float(p_elo_arr[1]), "away": float(p_elo_arr[2])},
        "expected_goals": {"home": markets["exp_home_goals"], "away": markets["exp_away_goals"]},
        "predicted_score": {"home": int(i), "away": int(j)},
        "clean_sheet": {"home": markets["p_home_clean_sheet"], "away": markets["p_away_clean_sheet"]},
        "btts": markets["p_btts"],
        "over_2_5": markets["p_over_2_5"],
        "top_scorelines": [{"score": [int(a), int(b)], "prob": p} for (a, b), p in top_scorelines(score_matrix)],
        "confidence": unc["confidence"],
        "confidence_components": unc["components"],
        "warnings": unc["warnings"],
        "scoreline_matrix": score_matrix.tolist(),
    }
