"""Confidence scoring and warnings.

A prediction is only as trustworthy as the data and model agreement behind it.
The confidence score blends three signals:

  * sharpness        - how far the W/D/L distribution is from a 1/3-1/3-1/3 guess
  * model agreement  - how closely the goal model and the classifier agree
  * data sufficiency - whether both teams have enough recent matches

When any signal is weak (or a team is essentially unseen), the module emits
plain-language warnings so a low-confidence prediction is never presented as if
it were solid.
"""
from __future__ import annotations

import numpy as np

_LOG3 = np.log(3.0)


def normalized_entropy(probs) -> float:
    """Shannon entropy of a 3-way distribution scaled to [0, 1]."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    p = p / p.sum()
    return float(-np.sum(p * np.log(p)) / _LOG3)


def total_variation(p, q) -> float:
    """Total-variation distance between two distributions, in [0, 1]."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    return float(0.5 * np.abs(p - q).sum())


def assess(
    blended: np.ndarray,
    p_goal_model: np.ndarray,
    p_classifier: np.ndarray,
    n_recent_home: int,
    n_recent_away: int,
    known_home: bool,
    known_away: bool,
    low_confidence_threshold: float = 0.40,
    disagreement_threshold: float = 0.20,
    min_recent_matches: int = 8,
) -> dict:
    """Return confidence (0-100), its components, and any warnings."""
    sharpness = 1.0 - normalized_entropy(blended)
    disagreement = total_variation(p_goal_model, p_classifier)
    agreement = 1.0 - disagreement
    sufficiency = float(np.clip(min(n_recent_home, n_recent_away) / (2 * min_recent_matches), 0.0, 1.0))

    confidence = 0.5 * sharpness + 0.3 * agreement + 0.2 * sufficiency

    warnings: list[str] = []
    if not known_home or not known_away:
        unseen = ", ".join(t for t, k in (("home", known_home), ("away", known_away)) if not k)
        warnings.append(
            f"Cold start: the {unseen} side has little or no modelled history; "
            "this prediction is unreliable."
        )
    if min(n_recent_home, n_recent_away) < min_recent_matches:
        warnings.append(
            f"Sparse data: one side has fewer than {min_recent_matches} recent matches "
            f"(home={n_recent_home}, away={n_recent_away})."
        )
    if disagreement > disagreement_threshold:
        warnings.append(
            f"Model disagreement: the goal model and classifier differ on the outcome "
            f"(total-variation distance {disagreement:.2f})."
        )
    if float(np.max(blended)) < 0.40:
        warnings.append("No clear favourite: the three outcomes are close, so the result is highly open.")
    if confidence < low_confidence_threshold:
        warnings.append(
            f"Low overall confidence ({confidence * 100:.0f}%): treat this as a weak lean, not a strong call."
        )

    return {
        "confidence": round(confidence * 100, 1),
        "components": {
            "sharpness": round(sharpness, 3),
            "agreement": round(agreement, 3),
            "data_sufficiency": round(sufficiency, 3),
            "disagreement": round(disagreement, 3),
        },
        "warnings": warnings,
    }
