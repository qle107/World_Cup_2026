"""Lightweight classifier tuning.

Selects classifier hyperparameters by a single time-based holdout (the most
recent slice of matches is the validation set), scoring candidates by validation
log loss. Calibration is turned off during the search for speed; the final model
is trained separately by the pipeline with the chosen parameters.

This tunes the classifier only. The Dixon-Coles goal model is a statistical fit,
not a hyperparameter search, so it is left as is.
"""
from __future__ import annotations

import itertools

import pandas as pd

from .evaluate import metrics as M
from .features.build import build_match_features, feature_matrix
from .features.elo import EloModel
from .models.classifier import WDLClassifier, encode_labels

DEFAULT_GRID = {
    "max_depth": [3, 4, 5],
    "learning_rate": [0.05, 0.1],
}


def _features_for_tuning(matches: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    hfa = cfg["elo"]["home_advantage"]
    elo = EloModel(
        initial=cfg["elo"]["initial_rating"],
        k_factor=cfg["elo"]["k_factor"],
        home_advantage=hfa,
        tournament_weights=cfg["elo"]["tournament_weights"],
    )
    elo_df, _ = elo.run(matches)
    feats = build_match_features(elo_df, home_advantage=hfa)
    start = pd.to_datetime(cfg["data"]["start_date"])
    return feats[feats["date"] >= start].sort_values("date").reset_index(drop=True)


def search_best(matches: pd.DataFrame, cfg: dict, grid: dict | None = None,
                valid_fraction: float = 0.15) -> tuple[dict, pd.DataFrame]:
    """Return the best classifier hyperparameters and the full results table."""
    grid = grid or DEFAULT_GRID
    feats = _features_for_tuning(matches, cfg)
    cut = int(len(feats) * (1 - valid_fraction))
    train, valid = feats.iloc[:cut], feats.iloc[cut:]

    X_train = feature_matrix(train)
    y_train = train["outcome"].to_numpy()
    X_valid = feature_matrix(valid)
    y_valid = encode_labels(valid["outcome"].to_numpy())

    base = cfg["classifier"]
    keys = list(grid)
    rows = []
    best_params, best_loss = None, float("inf")
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, combo))
        clf = WDLClassifier(
            backend=base["backend"],
            n_estimators=base["n_estimators"],
            max_depth=params.get("max_depth", base["max_depth"]),
            learning_rate=params.get("learning_rate", base["learning_rate"]),
            subsample=base["subsample"],
            colsample_bytree=base["colsample_bytree"],
            calibrate=False,
            random_state=cfg["project"]["random_seed"],
        ).fit(X_train, y_train)
        scores = M.summary(clf.predict_proba(X_valid), y_valid)
        scores.update(params)
        rows.append(scores)
        if scores["log_loss"] < best_loss:
            best_loss, best_params = scores["log_loss"], params

    table = pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)
    return best_params, table
