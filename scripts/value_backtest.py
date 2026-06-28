"""Value-bet bankroll backtest.

Joins the model's historical probabilities (outputs/backtest_predictions.csv) onto a
table of decimal closing odds, places fractional-Kelly stakes on every +EV outcome, and
reports ROI/yield, hit rate, and drawdown. This is the bottom-line test of whether the
model's disagreements with the market actually make money.

Prereqs:
    python scripts/backtest.py            # produces outputs/backtest_predictions.csv
    edit data/odds/closing_odds.csv       # real decimal closing odds

Usage:
    python scripts/value_backtest.py
    python scripts/value_backtest.py --odds data/odds/closing_odds.csv --kelly 0.25 \
        --bankroll 100 --min-ev 0.0 --method ensemble
    python scripts/value_backtest.py --compare-methods --min-ev 0.03 --devig shin
"""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".claude" / "skills" / "wc-quant"))

import pandas as pd

import odds_tools as q
from wcpred.config import load_config, resolve_path
from wcpred.data.names import resolve_against_known

METHODS = ["ensemble", "elo", "goal_model", "classifier"]


def _norm_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.strftime("%Y-%m-%d")


def _load_merged(odds_path: str, out: pathlib.Path) -> pd.DataFrame:
    """Join model predictions onto the odds table once; keep every method's columns."""
    preds_path = out / "backtest_predictions.csv"
    if not preds_path.exists():
        sys.exit(f"Missing {preds_path}. Run `python scripts/backtest.py` first.")

    preds = pd.read_csv(preds_path, parse_dates=["date"])
    odds = pd.read_csv(odds_path, comment="#")
    if odds.empty:
        sys.exit(f"No odds rows in {odds_path}. Fill in real decimal closing odds and retry.")

    # Predictions use home_team/away_team; the odds CSV uses home/away.
    preds = preds.rename(columns={"home_team": "home", "away_team": "away"})

    # Resolve odds team names onto the dataset's known names so the join lands.
    known = set(preds["home"]) | set(preds["away"])
    for col in ("home", "away"):
        odds[col] = odds[col].map(lambda n: resolve_against_known(str(n), known) or n)

    preds["date"] = _norm_date(preds["date"])
    odds["date"] = _norm_date(odds["date"])

    keys = ["date", "home", "away"]
    prob_cols = [f"{m}_{s}" for m in METHODS for s in ("H", "D", "A")]
    merged = preds[keys + prob_cols + ["y"]].merge(
        odds[keys + ["odds_H", "odds_D", "odds_A"]], on=keys, how="inner",
    )

    n_odds = len(odds)
    if merged.empty:
        sys.exit(
            f"0 of {n_odds} odds rows matched a backtest fixture on (date, home, away).\n"
            "Check that team names and dates match the dataset (see backtest_predictions.csv)."
        )
    if len(merged) < n_odds:
        print(f"Note: matched {len(merged)}/{n_odds} odds rows; the rest had no model prediction.\n")
    return merged


def _evaluate(merged: pd.DataFrame, method: str, args) -> tuple[pd.DataFrame, dict]:
    """Run the bankroll sim for one method off its own probability columns."""
    keys = ["date", "home", "away"]
    preds_in = merged[keys + [f"{method}_H", f"{method}_D", f"{method}_A", "y"]].rename(
        columns={f"{method}_H": "ensemble_H", f"{method}_D": "ensemble_D", f"{method}_A": "ensemble_A"}
    )
    odds_in = merged[keys + ["odds_H", "odds_D", "odds_A"]]
    return q.simulate_bankroll(
        preds_in, odds_in, bankroll=args.bankroll, kelly=args.kelly,
        min_ev=args.min_ev, devig_method=args.devig,
    )


def _print_summary(method: str, args, summary: dict) -> None:
    print(f"Value-bet backtest  -  method={method}, {args.kelly:g}-Kelly, start bankroll {args.bankroll:g}")
    print("-" * 60)
    if summary["n_bets"] == 0:
        print("No +EV bets found at this threshold. The model never beat the price.")
        return
    print(f"  bets placed     : {summary['n_bets']}")
    print(f"  hit rate        : {summary['hit_rate']*100:.1f}%")
    print(f"  total staked    : {summary['total_staked']:.2f}")
    print(f"  profit          : {summary['profit']:+.2f}")
    print(f"  ROI / yield     : {summary['roi_yield']*100:+.2f}%")
    print(f"  final bankroll  : {summary['final_bankroll']:.2f}")
    print(f"  max drawdown    : {summary['max_drawdown']*100:.1f}%")
    if summary["n_bets"] < 30:
        print("\n  ! Fewer than 30 bets - treat any ROI here as noise, not proven edge.")


def _print_comparison(rows: list[dict], args, out: pathlib.Path) -> None:
    df = pd.DataFrame(rows)
    print(f"Method comparison  -  {args.kelly:g}-Kelly, min-EV {args.min_ev:g}, "
          f"devig {args.devig}, start bankroll {args.bankroll:g}")
    print("=" * 66)
    header = f"{'method':<11} {'bets':>5} {'hit%':>6} {'yield%':>8} {'profit':>9} {'maxDD%':>7}"
    print(header)
    print("-" * 66)
    for r in rows:
        if r["n_bets"] == 0:
            print(f"{r['method']:<11} {'0':>5} {'-':>6} {'-':>8} {'-':>9} {'-':>7}")
        else:
            print(f"{r['method']:<11} {r['n_bets']:>5} {r['hit_rate']*100:>6.1f} "
                  f"{r['roi_yield']*100:>+8.2f} {r['profit']:>+9.2f} {r['max_drawdown']*100:>7.1f}")
    print("=" * 66)

    placed = [r for r in rows if r["n_bets"] > 0]
    if placed:
        best = max(placed, key=lambda r: r["roi_yield"])
        elo = next((r for r in rows if r["method"] == "elo"), None)
        print(f"\nBest yield: {best['method']} ({best['roi_yield']*100:+.2f}%).")
        if elo and best["method"] != "elo" and elo["n_bets"] > 0:
            gap = (best["roi_yield"] - elo["roi_yield"]) * 100
            verdict = "beats" if gap > 0 else "does NOT beat"
            print(f"{best['method']} {verdict} the Elo baseline by {gap:+.2f} pts of yield.")
        if any(r["n_bets"] < 30 for r in placed):
            print("! Some methods placed <30 bets - yields here are noise, not proven edge.")

    cmp_path = out / "value_backtest_compare.csv"
    df.to_csv(cmp_path, index=False)
    print(f"\nComparison table written to {cmp_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--odds", default="data/odds/closing_odds.csv",
                        help="CSV: date,home,away,odds_H,odds_D,odds_A (decimal)")
    parser.add_argument("--method", default="ensemble", choices=METHODS,
                        help="which model's probabilities to bet on")
    parser.add_argument("--compare-methods", action="store_true",
                        help="run all four methods with identical settings and print a yield table")
    parser.add_argument("--kelly", type=float, default=0.25, help="Kelly fraction (¼ default)")
    parser.add_argument("--bankroll", type=float, default=100.0, help="starting bankroll")
    parser.add_argument("--min-ev", type=float, default=0.0, help="only bet outcomes with EV above this")
    parser.add_argument("--devig", default="proportional", choices=["proportional", "shin"])
    args = parser.parse_args()

    cfg = load_config()
    out = resolve_path(cfg, cfg["project"]["outputs_dir"])
    merged = _load_merged(args.odds, out)

    if args.compare_methods:
        rows = []
        for method in METHODS:
            _, summary = _evaluate(merged, method, args)
            rows.append({"method": method, **summary})
        _print_comparison(rows, args, out)
        return

    ledger, summary = _evaluate(merged, args.method, args)
    _print_summary(args.method, args, summary)
    if not ledger.empty:
        ledger_path = out / "value_backtest_ledger.csv"
        ledger.to_csv(ledger_path, index=False)
        print(f"\nPer-bet ledger written to {ledger_path}")


if __name__ == "__main__":
    main()
