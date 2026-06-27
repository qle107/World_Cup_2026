"""End-to-end build pipeline: ingest -> features -> fit -> persist.

Produces a single serialised ``PredictionService`` plus processed artifacts
(Elo ratings, cleaned matches, cleaned goalscorers) used by the dashboard and
scripts.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import get_api_key, resolve_path
from .data.ingest import download_raw, load_raw
from .data.prepare import clean_results
from .features.build import build_match_features, feature_matrix, latest_team_state
from .features.elo import EloModel
from .models.classifier import WDLClassifier
from .models.poisson import DixonColesModel
from .scorers import prepare_goalscorers
from .service import PredictionService


def run_ingest(cfg: dict, force: bool = False) -> None:
    download_raw(cfg, force=force)


def _live_results_raw(cfg: dict) -> pd.DataFrame | None:
    """Finished matches from football-data.org, if live results are enabled and a
    key is available. Returned in the raw results schema for merging."""
    if not cfg["data"].get("use_live_results"):
        return None
    fixtures_cfg = cfg.get("fixtures", {})
    api_key = get_api_key(cfg)
    if not api_key:
        print("use_live_results is on but no API key found "
              "(.env FOOTBALL_DATA_API_KEY or fixtures.api_key); skipping live merge.")
        return None
    from .data.fixtures import fetch_footballdata_results

    live = fetch_footballdata_results(
        api_key, fixtures_cfg.get("competition_code", "WC"),
        host_teams=cfg["simulation"]["host_teams"],
    )
    print(f"Merged {len(live)} finished matches from football-data.org.")
    return live


def load_matches(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Load and clean the match table, merging live finished results if enabled.
    Returns (matches, raw); ``raw`` still holds the goalscorers frame for saving."""
    raw = load_raw(cfg)
    results_df = raw["results"]
    live = _live_results_raw(cfg)
    if live is not None and len(live):
        results_df = pd.concat([results_df, live], ignore_index=True)
    matches = clean_results(results_df)
    # If a live match duplicates a dataset row, keep the live one.
    matches = matches.drop_duplicates(subset=["date", "home_team", "away_team"], keep="last")
    return matches.sort_values("date").reset_index(drop=True), raw


def build_service(cfg: dict, save: bool = True) -> PredictionService:
    matches, raw = load_matches(cfg)
    ref_date = matches["date"].max()
    start_date = pd.to_datetime(cfg["data"]["start_date"])
    hfa = cfg["elo"]["home_advantage"]

    elo = EloModel(
        initial=cfg["elo"]["initial_rating"],
        k_factor=cfg["elo"]["k_factor"],
        home_advantage=hfa,
        tournament_weights=cfg["elo"]["tournament_weights"],
    )
    elo_df, final_elo = elo.run(matches)

    feats = build_match_features(elo_df, home_advantage=hfa)
    train_feats = feats[feats["date"] >= start_date]
    window_matches = matches[matches["date"] >= start_date]

    goal_model = DixonColesModel(max_goals=cfg["goal_model"]["max_goals"]).fit(
        window_matches,
        ref_date=ref_date,
        half_life_days=cfg["goal_model"]["recency_half_life_days"],
        fit_rho=cfg["goal_model"]["fit_rho"],
        default_rho=cfg["goal_model"]["default_rho"],
        min_matches=cfg["goal_model"]["min_matches_per_team"],
        alpha=cfg["goal_model"].get("ridge_alpha", 1e-4),
        friendly_weight=cfg["goal_model"].get("friendly_weight", 0.4),
    )

    X_train = feature_matrix(train_feats)
    classifier = WDLClassifier(
        backend=cfg["classifier"]["backend"],
        n_estimators=cfg["classifier"]["n_estimators"],
        max_depth=cfg["classifier"]["max_depth"],
        learning_rate=cfg["classifier"]["learning_rate"],
        subsample=cfg["classifier"]["subsample"],
        colsample_bytree=cfg["classifier"]["colsample_bytree"],
        calibrate=cfg["classifier"]["calibrate"],
        random_state=cfg["project"]["random_seed"],
    ).fit(X_train, train_feats["outcome"].to_numpy())

    team_state = latest_team_state(matches, final_elo, ref_date=ref_date)

    metadata = {
        "trained_at": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "data_through": str(pd.Timestamp(ref_date).date()),
        "n_matches": int(len(matches)),
        "n_teams": int(len(team_state)),
        "includes_wc2026": bool(
            ((matches["date"] >= pd.Timestamp("2026-06-01")) & (matches["tournament"] == "FIFA World Cup")).any()
        ),
    }

    service = PredictionService(
        goal_model=goal_model,
        classifier=classifier,
        team_state=team_state,
        home_advantage=hfa,
        weights=cfg["ensemble"],
        thresholds=cfg["uncertainty"],
        feature_means=X_train.mean().to_numpy(),
        metadata=metadata,
    )

    if save:
        models_dir = resolve_path(cfg, cfg["project"]["models_dir"])
        service.save(models_dir / "service.pkl")
        processed = resolve_path(cfg, cfg["data"]["processed_dir"])
        processed.mkdir(parents=True, exist_ok=True)
        pd.Series(final_elo, name="elo").sort_values(ascending=False).to_csv(processed / "elo_ratings.csv")
        matches.to_csv(processed / "matches.csv", index=False)
        prepare_goalscorers(raw["goalscorers"]).to_csv(processed / "goalscorers.csv", index=False)

    return service


def load_service(cfg: dict) -> PredictionService:
    path = resolve_path(cfg, cfg["project"]["models_dir"]) / "service.pkl"
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No trained model at {path}. Run: python scripts/run_pipeline.py --stage all"
        )
    return PredictionService.load(path)
