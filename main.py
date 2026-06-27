"""One-command entry point: fetch latest data, train the best model, launch the app.

    python main.py                 # refresh data, tune + train, open the dashboard
    python main.py --fast          # skip tuning (train with default hyperparameters)
    python main.py --no-refresh    # use cached data
    python main.py --skip-train    # just open the dashboard with the existing model
    python main.py --no-dashboard  # train only, do not launch Streamlit
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from wcpred import pipeline
from wcpred.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch data, train, and launch the dashboard.")
    parser.add_argument("--fast", action="store_true", help="skip hyperparameter tuning")
    parser.add_argument("--no-refresh", action="store_true", help="use cached data, do not re-download")
    parser.add_argument("--skip-train", action="store_true", help="launch the dashboard without retraining")
    parser.add_argument("--no-dashboard", action="store_true", help="train only, do not launch Streamlit")
    args = parser.parse_args()

    cfg = load_config()

    if not args.skip_train:
        if args.no_refresh:
            print("[1/3] Using cached data.")
        else:
            print("[1/3] Fetching latest data...")
            pipeline.run_ingest(cfg, force=True)

        if args.fast:
            print("[2/3] Training with default hyperparameters (--fast).")
        else:
            print("[2/3] Tuning classifier for best validation accuracy...")
            try:
                from wcpred import tune

                matches, _ = pipeline.load_matches(cfg)
                best_params, table = tune.search_best(matches, cfg)
                cfg["classifier"].update(best_params)
                top = table.iloc[0]
                print(f"      best: {best_params}  "
                      f"(val accuracy {top['accuracy']:.3f}, log loss {top['log_loss']:.3f})")
            except Exception as exc:  # tuning must never block training
                print(f"      tuning skipped ({exc}); using default hyperparameters.")

        print("[3/3] Training final model on all data (a few minutes)...")
        service = pipeline.build_service(cfg)
        print(f"      trained on {len(service.team_names())} teams; saved to models/service.pkl")
    else:
        print("Skipping training (--skip-train).")

    if args.no_dashboard:
        print("Done. Launch later with:  streamlit run app/dashboard.py")
        return

    print("Launching the Streamlit dashboard (press Ctrl+C to stop)...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "dashboard.py")], check=False)


if __name__ == "__main__":
    main()
