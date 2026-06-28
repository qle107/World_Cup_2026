"""Live value finder for upcoming fixtures.

The companion to value_backtest.py, but forward-looking: it takes the model's live
probabilities for the upcoming WC2026 fixtures (outputs/upcoming_predictions.csv) and the
current bookmaker odds, then flags which fixtures are value bets and sizes a fractional-
Kelly stake for each. This is the "what should I actually bet this week" view.

Workflow:
    python scripts/predict_upcoming.py              # writes outputs/upcoming_predictions.csv
    python scripts/value_upcoming.py --init-odds    # scaffold data/odds/upcoming_odds.csv
    # ...fill in current decimal odds for each fixture...
    python scripts/value_upcoming.py                # print the value-bet card

Options mirror value_backtest.py: --kelly, --bankroll, --min-ev, --devig.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".claude" / "skills" / "wc-quant"))

import numpy as np
import pandas as pd

import odds_tools as q
from wcpred.config import load_config, resolve_path
from wcpred.data.names import resolve_against_known


def _init_odds(preds: pd.DataFrame, odds_path: pathlib.Path) -> None:
    """Write an odds template pre-filled with the upcoming fixtures, blank prices."""
    odds_path.parent.mkdir(parents=True, exist_ok=True)
    tmpl = preds[["date", "home", "away"]].copy()
    tmpl["odds_H"] = ""
    tmpl["odds_D"] = ""
    tmpl["odds_A"] = ""
    header = (
        "# Current decimal 1X2 odds for upcoming fixtures. Fill odds_H/odds_D/odds_A.\n"
        "# Rows are pre-filled from outputs/upcoming_predictions.csv; delete any you won't bet.\n"
    )
    with open(odds_path, "w", encoding="utf-8", newline="") as f:
        f.write(header)
        tmpl.to_csv(f, index=False)
    print(f"Wrote odds template for {len(tmpl)} fixtures to {odds_path}")
    print("Fill in the decimal odds, then re-run without --init-odds.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--odds", default="data/odds/upcoming_odds.csv",
                        help="CSV: date,home,away,odds_H,odds_D,odds_A (current decimal odds)")
    parser.add_argument("--init-odds", action="store_true",
                        help="scaffold the odds CSV from upcoming_predictions.csv and exit")
    parser.add_argument("--kelly", type=float, default=0.25, help="Kelly fraction (¼ default)")
    parser.add_argument("--bankroll", type=float, default=100.0, help="bankroll for stake sizing")
    parser.add_argument("--min-ev", type=float, default=0.0, help="only flag outcomes with EV above this")
    parser.add_argument("--devig", default="proportional", choices=["proportional", "shin"])
    args = parser.parse_args()

    cfg = load_config()
    out = resolve_path(cfg, cfg["project"]["outputs_dir"])
    preds_path = out / "upcoming_predictions.csv"
    if not preds_path.exists():
        sys.exit(f"Missing {preds_path}. Run `python scripts/predict_upcoming.py` first.")

    preds = pd.read_csv(preds_path)
    preds = preds.rename(columns={"p_home%": "p_home", "p_draw%": "p_draw", "p_away%": "p_away"})
    preds["date"] = preds["date"].astype(str)

    odds_path = pathlib.Path(args.odds)
    if args.init_odds:
        _init_odds(preds, odds_path)
        return
    if not odds_path.exists():
        sys.exit(f"Missing {odds_path}. Run with --init-odds to scaffold it, then fill in odds.")

    odds = pd.read_csv(odds_path, comment="#")
    odds = odds.dropna(subset=["odds_H", "odds_D", "odds_A"])
    if odds.empty:
        sys.exit(f"No odds filled in {odds_path}. Add decimal odds and retry.")
    odds["date"] = odds["date"].astype(str)

    known = set(preds["home"]) | set(preds["away"])
    for col in ("home", "away"):
        odds[col] = odds[col].map(lambda n: resolve_against_known(str(n), known) or n)

    keys = ["date", "home", "away"]
    merged = preds.merge(odds[keys + ["odds_H", "odds_D", "odds_A"]], on=keys, how="inner")
    if merged.empty:
        sys.exit("No upcoming fixtures matched the odds rows on (date, home, away).")

    cards = []
    for r in merged.itertuples(index=False):
        p = [r.p_home / 100, r.p_draw / 100, r.p_away / 100]
        d = [r.odds_H, r.odds_D, r.odds_A]
        vb = q.value_bets(p, d, devig_method=args.devig, kelly=args.kelly)
        for row in vb.itertuples(index=False):
            if row.is_value and row.ev > args.min_ev:
                side = {"H": r.home, "D": "Draw", "A": r.away}[row.outcome]
                cards.append({
                    "date": r.date, "fixture": f"{r.home} v {r.away}", "bet": side,
                    "odds": round(d[{"H": 0, "D": 1, "A": 2}[row.outcome]], 2),
                    "model_p%": round(row.model_p * 100, 1), "market_q%": round(row.market_q * 100, 1),
                    "ev%": round(row.ev * 100, 1), "stake_u": round(row.stake_frac * args.bankroll, 2),
                })

    if not cards:
        print("No value bets among the upcoming fixtures at this threshold.")
        print("The model agrees with the market (no priced-in edge) on everything supplied.")
        return

    card = pd.DataFrame(cards).sort_values("ev%", ascending=False)
    pd.set_option("display.width", 160)
    print(f"\nValue-bet card  -  {args.kelly:g}-Kelly on {args.bankroll:g}u bankroll, "
          f"min-EV {args.min_ev:g}, devig {args.devig}")
    print("=" * 78)
    print(card.to_string(index=False))
    print("=" * 78)
    print(f"{len(card)} value bet(s); total recommended stake {card['stake_u'].sum():.2f}u "
          f"({card['stake_u'].sum()/args.bankroll*100:.1f}% of bankroll).")
    print("Edges are only as trustworthy as the model's calibration - see backtest_metrics.csv.")

    card_path = out / "value_upcoming.csv"
    card.to_csv(card_path, index=False)
    print(f"\nCard written to {card_path}")


if __name__ == "__main__":
    main()
