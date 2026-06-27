"""Predict a single fixture from the command line.

Requires a trained model (run scripts/run_pipeline.py first).

Usage:
    python scripts/predict_match.py "Brazil" "Germany"
    python scripts/predict_match.py "United States" "Mexico" --host home --report
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from wcpred.config import load_config, resolve_path
from wcpred.explain.shap_explain import reasons_as_text
from wcpred.pipeline import load_service
from wcpred.report import generate_match_report
from wcpred.scorers import likely_scorers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home")
    parser.add_argument("away")
    parser.add_argument("--host", choices=["neutral", "home"], default="neutral",
                        help="'home' gives the first team home advantage; default neutral")
    parser.add_argument("--report", action="store_true", help="write a full Markdown report")
    args = parser.parse_args()

    cfg = load_config()
    service = load_service(cfg)
    neutral = args.host == "neutral"
    pred = service.predict_fixture(args.home, args.away, neutral=neutral)

    home, away = pred["home_team"], pred["away_team"]
    prob = pred["prob"]
    eg = pred["expected_goals"]
    print(f"\n{home} vs {away}{'' if neutral else '  (home advantage to ' + home + ')'}")
    print(f"  {home} win: {prob['home']*100:.1f}%   Draw: {prob['draw']*100:.1f}%   {away} win: {prob['away']*100:.1f}%")
    print(f"  Expected goals: {eg['home']:.2f} - {eg['away']:.2f}")
    print(f"  Most likely score: {pred['predicted_score']['home']}-{pred['predicted_score']['away']}")
    print(f"  Confidence: {pred['confidence']}%")
    for w in pred["warnings"]:
        print(f"  ! {w}")

    if args.report:
        explanation = service.explain_fixture(args.home, args.away, neutral=neutral)
        reasons = reasons_as_text(explanation, home, away)
        gs_path = resolve_path(cfg, cfg["data"]["processed_dir"]) / "goalscorers.csv"
        scorers_home = scorers_away = None
        if gs_path.exists():
            gs = pd.read_csv(gs_path, parse_dates=["date"])
            scorers_home = likely_scorers(gs, home, eg["home"])
            scorers_away = likely_scorers(gs, away, eg["away"])
        report = generate_match_report(pred, reasons, scorers_home, scorers_away)
        out = resolve_path(cfg, cfg["project"]["outputs_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "match_report.md").write_text(report, encoding="utf-8")
        print(f"\nReport written to {out / 'match_report.md'}")


if __name__ == "__main__":
    main()
