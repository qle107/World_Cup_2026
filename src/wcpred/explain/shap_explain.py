"""Explain a single W/D/L prediction.

Uses SHAP's TreeExplainer on the underlying boosting model when available and
falls back to a signed feature-importance heuristic otherwise (for example when
the sklearn HistGradientBoosting backend is in use, which TreeExplainer does not
support). Either way the output is a ranked list of plain-language reasons for a
chosen outcome class.
"""
from __future__ import annotations

import numpy as np

_CLASS_INDEX = {"H": 0, "D": 1, "A": 2}

# Readable labels; the sign note explains which direction helps the home side.
FEATURE_LABELS: dict[str, str] = {
    "elo_diff": "Elo rating gap",
    "elo_home_pre": "home Elo rating",
    "elo_away_pre": "away Elo rating",
    "elo_expected_home": "Elo win expectancy",
    "form_points_diff_5": "recent form gap (last 5)",
    "form_points_diff_10": "form gap (last 10)",
    "gf_diff_5": "attacking form gap (last 5)",
    "ga_diff_5": "defensive form gap (last 5)",
    "gf_diff_10": "attacking form gap (last 10)",
    "ga_diff_10": "defensive form gap (last 10)",
    "winrate_diff_10": "win-rate gap (last 10)",
    "rest_diff": "rest-days gap",
    "h2h_home": "head-to-head record",
    "neutral": "neutral venue",
    "n_recent_home": "home data volume",
    "n_recent_away": "away data volume",
}


def _shap_row(classifier, x_row: np.ndarray):
    """Return per-class SHAP arrays for one row, or None if unavailable."""
    try:
        import shap

        explainer = shap.TreeExplainer(classifier.base_)
        values = explainer.shap_values(x_row)
    except Exception:
        return None

    if isinstance(values, list):  # older shap: list per class
        return [np.asarray(v)[0] for v in values]
    values = np.asarray(values)
    if values.ndim == 3:  # (n_samples, n_features, n_classes)
        return [values[0, :, c] for c in range(values.shape[2])]
    if values.ndim == 2:  # single-output fallback
        return [values[0], -values[0], np.zeros_like(values[0])]
    return None


def _fallback_contributions(
    classifier, x_row: np.ndarray, background_mean: np.ndarray, class_index: int
) -> np.ndarray:
    """Model-agnostic occlusion: for each feature, measure how much the target
    probability drops when that feature is reset to its typical value. Works on
    any backend (no ``feature_importances_`` required)."""
    base = float(classifier.predict_proba(x_row)[0, class_index])
    contributions = np.zeros(x_row.shape[1])
    for i in range(x_row.shape[1]):
        perturbed = x_row.copy()
        perturbed[0, i] = background_mean[i]
        contributions[i] = base - float(classifier.predict_proba(perturbed)[0, class_index])
    return contributions


def explain_prediction(
    classifier,
    x_row: np.ndarray,
    feature_names: list[str],
    target: str = "H",
    background_mean: np.ndarray | None = None,
    top_k: int = 8,
) -> dict:
    """Rank features by contribution toward ``target`` (H/D/A) for one fixture.

    ``x_row`` is shaped (1, n_features). Returns the method used and a list of
    reasons, each with the feature, its value, signed contribution, and whether
    it pushed toward or against the target outcome.
    """
    x_row = np.asarray(x_row, dtype=float).reshape(1, -1)
    class_index = _CLASS_INDEX[target]

    per_class = _shap_row(classifier, x_row)
    if per_class is not None:
        contributions = np.asarray(per_class[class_index], dtype=float)
        method = "shap"
    else:
        if background_mean is None:
            background_mean = np.zeros(x_row.shape[1])
        contributions = _fallback_contributions(classifier, x_row, np.asarray(background_mean, dtype=float), class_index)
        method = "occlusion_fallback"

    order = np.argsort(np.abs(contributions))[::-1][:top_k]
    reasons = []
    for i in order:
        name = feature_names[i]
        reasons.append({
            "feature": name,
            "label": FEATURE_LABELS.get(name, name),
            "value": float(x_row[0, i]),
            "contribution": float(contributions[i]),
            "direction": "supports" if contributions[i] >= 0 else "opposes",
        })
    return {"target": target, "method": method, "reasons": reasons}


def reasons_as_text(explanation: dict, home: str, away: str) -> list[str]:
    """Render an explanation as ranked sentences for a match report."""
    target = explanation["target"]
    who = {"H": home, "D": "a draw", "A": away}[target]
    lines = []
    for rank, r in enumerate(explanation["reasons"], 1):
        verb = "favours" if r["direction"] == "supports" else "works against"
        lines.append(f"{rank}. {r['label']} ({r['value']:.2f}) {verb} {who}.")
    return lines
