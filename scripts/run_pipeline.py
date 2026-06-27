"""Build the prediction model end to end.

Usage:
    python scripts/run_pipeline.py --stage all       # download + train (default)
    python scripts/run_pipeline.py --stage ingest    # download data only
    python scripts/run_pipeline.py --stage build     # train from cached data
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from wcpred import pipeline
from wcpred.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["ingest", "build", "all"], default="all")
    parser.add_argument("--force", action="store_true", help="re-download raw data")
    args = parser.parse_args()

    cfg = load_config()
    if args.stage in ("ingest", "all"):
        print("Downloading free datasets...")
        pipeline.run_ingest(cfg, force=args.force)
    if args.stage in ("build", "all"):
        print("Building features and training models (a few minutes on first run)...")
        service = pipeline.build_service(cfg)
        print(f"Done. Trained on {len(service.team_names())} teams; model saved to models/service.pkl")


if __name__ == "__main__":
    main()
