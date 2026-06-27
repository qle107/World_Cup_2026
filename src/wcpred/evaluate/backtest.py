"""Walk-forward backtest over past World Cups.

For each tournament the models are trained strictly on matches up to the day
before kick-off, then used to predict every group and knockout match. Elo and
form features for the test matches are computed sequentially over the full
history, so in-tournament form is reflected without ever using a match's own
result. Four methods are scored side by side: an Elo baseline, the goal model,
the classifier, and the blended ensemble.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.build import FEATURE_COLUMNS, build_match_features, feature_matrix
from ..features.elo import EloModel, elo_expected, elo_probabilities
from ..models.classifier import WDLClassifier, encode_labels
from ..models.ensemble import blend
from ..models.poisson import DixonColesModel, markets_from_matrix
from . import metrics

_METHODS = ["elo", "goal_model", "classifier", "ensemble"]


def _goal_probs(model: DixonColesModel, rows: pd.DataFrame) -> np.ndarray:
    out = np.zeros((len(rows), 3))
    for k, row in enumerate(rows.itertuples(index=False)):
        matrix = model.score_matrix(row.home_team, row.away_team, bool(row.neutral))
        mk = markets_from_matrix(matrix)
        out[k] = [mk["p_home_win"], mk["p_draw"], mk["p_away_win"]]
    return out


def _elo_probs(rows: pd.DataFrame, home_advantage: float) -> np.ndarray:
    out = np.zeros((len(rows), 3))
    for k, row in enumerate(rows.itertuples(index=False)):
        hfa = 0.0 if bool(row.neutral) else home_advantage
        e_home = elo_expected(row.elo_home_pre, row.elo_away_pre, hfa)
        out[k] = elo_probabilities(e_home)
    return out


def backtest_one(matches: pd.DataFrame, tournament: dict, cfg: dict) -> dict:
    train_end = pd.to_datetime(tournament["train_end"])
    start = pd.to_datetime(tournament["start"])
    end = pd.to_datetime(tournament["end"])
    start_date = pd.to_datetime(cfg["data"]["start_date"])
    hfa = cfg["elo"]["home_advantage"]

    upto = matches[matches["date"] <= end].reset_index(drop=True)
    elo = EloModel(
        initial=cfg["elo"]["initial_rating"],
        k_factor=cfg["elo"]["k_factor"],
        home_advantage=hfa,
        tournament_weights=cfg["elo"]["tournament_weights"],
    )
    elo_df, _ = elo.run(upto)
    feats = build_match_features(elo_df, home_advantage=hfa)

    is_world_cup = feats["tournament"] == "FIFA World Cup"
    train_feat = feats[(feats["date"] <= train_end) & (feats["date"] >= start_date)]
    test_feat = feats[(feats["date"] >= start) & (feats["date"] <= end) & is_world_cup].reset_index(drop=True)
    if len(test_feat) == 0:
        return {"name": tournament["name"], "metrics": {}, "predictions": pd.DataFrame()}

    train_matches = upto[(upto["date"] <= train_end) & (upto["date"] >= start_date)]
    goal_model = DixonColesModel(max_goals=cfg["goal_model"]["max_goals"]).fit(
        train_matches,
        ref_date=train_end,
        half_life_days=cfg["goal_model"]["recency_half_life_days"],
        fit_rho=cfg["goal_model"]["fit_rho"],
        default_rho=cfg["goal_model"]["default_rho"],
        min_matches=cfg["goal_model"]["min_matches_per_team"],
        alpha=cfg["goal_model"].get("ridge_alpha", 1e-4),
        friendly_weight=cfg["goal_model"].get("friendly_weight", 0.4),
    )

    clf = WDLClassifier(
        backend=cfg["classifier"]["backend"],
        n_estimators=cfg["classifier"]["n_estimators"],
        max_depth=cfg["classifier"]["max_depth"],
        learning_rate=cfg["classifier"]["learning_rate"],
        subsample=cfg["classifier"]["subsample"],
        colsample_bytree=cfg["classifier"]["colsample_bytree"],
        calibrate=cfg["classifier"]["calibrate"],
        random_state=cfg["project"]["random_seed"],
    ).fit(feature_matrix(train_feat), train_feat["outcome"].to_numpy())

    y_true = encode_labels(test_feat["outcome"].to_numpy())
    p_goal = _goal_probs(goal_model, test_feat)
    p_clf = clf.predict_proba(feature_matrix(test_feat))
    p_elo = _elo_probs(test_feat, hfa)
    w_goal = cfg["ensemble"]["weight_goal_model"]
    w_clf = cfg["ensemble"]["weight_classifier"]
    w_elo = cfg["ensemble"].get("weight_elo", 0.45)
    p_ens = np.vstack([blend(g, c, e, w_goal, w_clf, w_elo) for g, c, e in zip(p_goal, p_clf, p_elo)])

    probs = {"elo": p_elo, "goal_model": p_goal, "classifier": p_clf, "ensemble": p_ens}
    tournament_metrics = {}
    for method in _METHODS:
        s = metrics.summary(probs[method], y_true)
        s["tournament"] = tournament["name"]
        s["method"] = method
        tournament_metrics[method] = s

    preds = pd.DataFrame({
        "tournament": tournament["name"],
        "date": test_feat["date"].values,
        "home_team": test_feat["home_team"].values,
        "away_team": test_feat["away_team"].values,
        "neutral": test_feat["neutral"].values,
        "y": y_true,
    })
    for method in _METHODS:
        preds[f"{method}_H"] = probs[method][:, 0]
        preds[f"{method}_D"] = probs[method][:, 1]
        preds[f"{method}_A"] = probs[method][:, 2]
    return {"name": tournament["name"], "metrics": tournament_metrics, "predictions": preds}


def run_backtest(matches: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the backtest across all configured tournaments.

    Returns a tidy metrics table (one row per tournament x method, plus an
    "Overall" pooled row per method) and the per-match predictions.
    """
    rows: list[dict] = []
    pred_frames: list[pd.DataFrame] = []
    for tournament in cfg["backtest"]["tournaments"]:
        result = backtest_one(matches, tournament, cfg)
        rows.extend(result["metrics"].values())
        if len(result["predictions"]):
            pred_frames.append(result["predictions"])

    predictions = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()

    if len(predictions):
        y = predictions["y"].to_numpy(dtype=int)
        for method in _METHODS:
            cols = [f"{method}_H", f"{method}_D", f"{method}_A"]
            s = metrics.summary(predictions[cols].to_numpy(), y)
            s["tournament"] = "Overall"
            s["method"] = method
            rows.append(s)

    metrics_df = pd.DataFrame(rows)
    ordered = ["tournament", "method", "n", "accuracy", "log_loss", "brier", "rps", "ece"]
    metrics_df = metrics_df[[c for c in ordered if c in metrics_df.columns]]
    return metrics_df, predictions
