"""Walk-forward backtest over past World Cups (2010-2022).

Trains strictly on pre-tournament data and scores an Elo baseline, the goal
model, the classifier, and the ensemble. Writes a metrics table, per-match
predictions, and an ensemble calibration plot to outputs/.

Usage:
    python scripts/backtest.py
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from wcpred.config import load_config, resolve_path
from wcpred.data.ingest import load_raw
from wcpred.data.prepare import clean_results
from wcpred.evaluate import metrics as M
from wcpred.evaluate.backtest import run_backtest


def main() -> None:
    cfg = load_config()
    matches = clean_results(load_raw(cfg)["results"])

    print("Running backtest (training a model per tournament; this takes a while)...")
    metrics_df, preds = run_backtest(matches, cfg)
    pd.set_option("display.width", 140)
    print("\n" + metrics_df.round(4).to_string(index=False))

    out = resolve_path(cfg, cfg["project"]["outputs_dir"])
    out.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(out / "backtest_metrics.csv", index=False)
    preds.to_csv(out / "backtest_predictions.csv", index=False)

    if len(preds):
        y = preds["y"].to_numpy()
        probs = preds[["ensemble_H", "ensemble_D", "ensemble_A"]].to_numpy()
        bins = M.calibration_bins(probs, y)
        plt.figure(figsize=(5, 5))
        plt.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
        plt.plot(bins["confidence"], bins["accuracy"], "o-", label="ensemble")
        plt.xlabel("Predicted confidence")
        plt.ylabel("Observed accuracy")
        plt.title("Ensemble calibration (pooled World Cups)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / "calibration_ensemble.png", dpi=120)
    print(f"\nSaved metrics, predictions, and calibration plot to {out}")


if __name__ == "__main__":
    main()
