"""Suggest which bets to play: model probabilities vs live bookmaker odds.

Fetches current 1X2 odds (The Odds API), asks the model for each match's calibrated
win/draw/loss probabilities, and flags the outcomes where the model's number beats the
vig-free market consensus by enough to be +EV. Output is a ranked card of plays with the
best price, the book offering it, the edge, and a fractional-Kelly stake.

Setup:
    1. Get a free key at https://the-odds-api.com (500 requests/month).
    2. Add to .env:   ODDS_API_KEY=your_key_here
    3. python scripts/suggest_bets.py

Options:
    python scripts/suggest_bets.py --min-ev 0.03 --kelly 0.25 --bankroll 100 --regions eu,uk

No key? scripts/value_upcoming.py does the same from a hand-filled odds CSV instead.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".claude" / "skills" / "wc-quant"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import pandas as pd

import odds_tools as q
from wcpred.config import load_config, resolve_path
from wcpred.data.odds_api import DEFAULT_SPORT, fetch_odds
from wcpred.pipeline import load_service

_OUTCOMES = ("home", "draw", "away")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-ev", type=float, default=0.02, help="only suggest outcomes with EV above this (0.02 default)")
    p.add_argument("--legs", type=int, default=5, help="how many high-win-chance legs to show and combine")
    p.add_argument("--kelly", type=float, default=0.25, help="Kelly fraction for stake sizing (¼ default)")
    p.add_argument("--bankroll", type=float, default=100.0, help="bankroll for stake sizing")
    p.add_argument("--regions", default="eu,uk", help="Odds API bookmaker regions (eu,uk,us,au)")
    p.add_argument("--sport", default=DEFAULT_SPORT, help="Odds API sport key")
    args = p.parse_args()

    cfg = load_config()
    api_key = os.environ.get("ODDS_API_KEY")
    if not api_key:
        sys.exit(
            "No ODDS_API_KEY set. Get a free key at https://the-odds-api.com and add\n"
            "  ODDS_API_KEY=your_key   to .env\n"
            "Or run scripts/value_upcoming.py to use a hand-filled odds CSV instead."
        )

    try:
        events = fetch_odds(api_key, sport=args.sport, regions=args.regions)
    except Exception as exc:
        sys.exit(f"Odds fetch failed: {exc}")
    if not events:
        sys.exit("No matches with odds returned (the tournament may be between rounds, or "
                 "the sport key is wrong). Nothing to suggest.")

    service = load_service(cfg)
    host = {str(t).strip().lower() for t in cfg["simulation"]["host_teams"]}

    plays, picks = [], []
    for ev in events:
        home, away = ev["home"], ev["away"]
        neutral = home.lower() not in host  # only a host nation plays a true home game
        try:
            pred = service.predict_fixture(home, away, neutral=neutral)
        except Exception:
            continue
        model = pred["prob"]  # {home, draw, away} as fractions

        # the model's single most-likely outcome in this match -> a high-confidence "leg"
        top_oc = max(_OUTCOMES, key=lambda k: model[k])
        picks.append({
            "fixture": f"{home} v {away}",
            "pick": {"home": home, "draw": "Draw", "away": away}[top_oc],
            "win_p": model[top_oc], "win%": round(model[top_oc] * 100, 1),
            "odds": round(ev["best_price"][top_oc], 2),
        })

        for oc in _OUTCOMES:
            d = ev["best_price"][oc]
            p_model = model[oc]
            q_market = ev["consensus"][oc]
            ev_unit = float(q.expected_value(p_model, d))
            if p_model <= q_market or ev_unit <= args.min_ev:
                continue
            stake = float(q.kelly_fraction(p_model, d, fraction=args.kelly)) * args.bankroll
            side = {"home": home, "draw": "Draw", "away": away}[oc]
            plays.append({
                "fixture": f"{home} v {away}", "bet": side,
                "odds": round(d, 2), "book": ev["best_book"][oc],
                "model_p%": round(p_model * 100, 1), "market_q%": round(q_market * 100, 1),
                "ev%": round(ev_unit * 100, 1), "stake_u": round(stake, 2),
                "books": ev["books"],
            })

    pd.set_option("display.width", 200)
    out = resolve_path(cfg, cfg["project"]["outputs_dir"])
    out.mkdir(parents=True, exist_ok=True)

    # ---- value plays: where the model beats the price (+EV) -----------------
    print(f"\nValue plays  -  {len(events)} matches scanned, {args.kelly:g}-Kelly on "
          f"{args.bankroll:g}u, min-EV {args.min_ev:g}, regions {args.regions}")
    print("=" * 92)
    if plays:
        card = pd.DataFrame(plays).sort_values("ev%", ascending=False).reset_index(drop=True)
        print(card[["fixture", "bet", "odds", "book", "model_p%", "market_q%", "ev%", "stake_u"]].to_string(index=False))
        total = card["stake_u"].sum()
        print("-" * 92)
        print(f"{len(card)} +EV play(s); total stake {total:.2f}u ({total/args.bankroll*100:.1f}% of bankroll). "
              "Edge = model vs vig-free consensus; bet at the listed book.")
        card.to_csv(out / "bet_suggestions.csv", index=False)
    else:
        print("No +EV plays at this threshold. The model agrees with the market everywhere it was priced.")

    # ---- high-confidence legs: the model's most-likely picks ----------------
    import math

    legs = sorted(picks, key=lambda r: r["win_p"], reverse=True)[: args.legs]
    print(f"\nHigh-confidence legs  -  the model's {len(legs)} most-likely picks")
    print("=" * 92)
    if legs:
        legtab = pd.DataFrame(legs)[["fixture", "pick", "win%", "odds"]]
        print(legtab.to_string(index=False))
        print("-" * 92)
        combo_p = math.prod(r["win_p"] for r in legs)
        combo_odds = math.prod(r["odds"] for r in legs)
        ret = combo_odds * args.bankroll
        print(f"Each leg's win% is the model's probability. Played as a {len(legs)}-leg accumulator "
              "(assuming matches are independent):")
        print(f"  combined win chance  ~{combo_p*100:.1f}%")
        print(f"  combined odds         {combo_odds:.2f}   ->  {args.bankroll:g}u returns "
              f"{ret:.0f}u if every leg lands")
        pd.DataFrame(legs)[["fixture", "pick", "win%", "odds"]].to_csv(out / "bet_legs.csv", index=False)
    else:
        print("No matches available to build legs from.")

    print("\nOnly as trustworthy as the model's calibration (~breaks even vs Elo on backtest). "
          "Not betting advice.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
