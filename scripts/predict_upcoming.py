"""Predict upcoming matches.

By default the fixtures come from the 2026 group draw (no network needed). With a
free football-data.org key you can pull the live schedule instead. Use --refresh
during the tournament to re-download the latest results and retrain on every game
played so far before predicting.

Usage:
    python scripts/predict_upcoming.py
    python scripts/predict_upcoming.py --refresh
    python scripts/predict_upcoming.py --source football-data --refresh
    python scripts/predict_upcoming.py --source csv --csv config/upcoming_fixtures.csv
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from wcpred import pipeline
from wcpred.config import load_config, resolve_path
from wcpred.data.fixtures import get_upcoming_fixtures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["wc_draw", "football-data", "csv"], default=None)
    parser.add_argument("--csv", default=None, help="path for --source csv")
    parser.add_argument("--refresh", action="store_true",
                        help="re-download latest results and retrain before predicting")
    args = parser.parse_args()

    cfg = load_config()
    if args.refresh:
        print("Refreshing data and retraining on all matches played so far...")
        pipeline.run_ingest(cfg, force=True)
        service = pipeline.build_service(cfg)
    else:
        service = pipeline.load_service(cfg)

    fixtures = get_upcoming_fixtures(cfg, source=args.source, csv_path=args.csv)
    if len(fixtures) == 0:
        print("No upcoming fixtures found.")
        return

    rows = []
    for fixture in fixtures.itertuples(index=False):
        neutral = bool(getattr(fixture, "neutral", True))
        pred = service.predict_fixture(fixture.home_team, fixture.away_team, neutral=neutral)
        rows.append({
            "date": getattr(fixture, "date", ""),
            "stage": getattr(fixture, "stage", ""),
            "home": pred["home_team"],
            "away": pred["away_team"],
            "p_home%": round(pred["prob"]["home"] * 100, 1),
            "p_draw%": round(pred["prob"]["draw"] * 100, 1),
            "p_away%": round(pred["prob"]["away"] * 100, 1),
            "xg": f'{pred["expected_goals"]["home"]:.2f}-{pred["expected_goals"]["away"]:.2f}',
            "pick": f'{pred["predicted_score"]["home"]}-{pred["predicted_score"]["away"]}',
            "conf%": pred["confidence"],
            "warnings": len(pred["warnings"]),
        })

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print("\n" + table.to_string(index=False))

    out = resolve_path(cfg, cfg["project"]["outputs_dir"])
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "upcoming_predictions.csv", index=False)
    print(f"\nSaved {out / 'upcoming_predictions.csv'}")


if __name__ == "__main__":
    main()
