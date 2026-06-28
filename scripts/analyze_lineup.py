"""Fetch, score, and predict from starting lineups.

Fetches the two starting XIs for a fixture (inline, a manual CSV, or the live feed),
runs the lineup-aware neural model, and reports:
  * the lineup-adjusted W/D/L vs the Elo prior,
  * a team lineup score (how much each XI lifts its side's win probability), and
  * a per-player score (leave-one-out marginal contribution).
Optionally turns the lineup-adjusted probabilities into a value bet against odds.

Usage:
    # inline XIs (names; ; or , separated). Surnames are resolved against the dataset.
    python scripts/analyze_lineup.py "Brazil" "Japan" \
        --home-xi "Alisson;Marquinhos;Vinicius Junior;Rodrygo;Casemiro;..." \
        --away-xi "Endo;Kubo;Mitoma;..."

    # from a manual CSV (date,home_team,away_team,side,players,formation)
    python scripts/analyze_lineup.py "Brazil" "Japan" --lineups data/lineups/manual_xi.csv

    # live lineups (~1h pre-kickoff, paid football-data tier); --match-id optional
    python scripts/analyze_lineup.py "Brazil" "Japan" --live

    # add odds to get the lineup-adjusted value bet
    python scripts/analyze_lineup.py "Brazil" "Japan" --home-xi "..." --away-xi "..." \
        --odds 1.30 5.50 9.00

    # export the global player-rating table from the model embeddings
    python scripts/analyze_lineup.py --player-ratings
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".claude" / "skills" / "wc-quant"))

import pandas as pd

try:  # accented player names break the default Windows cp1252 console
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from wcpred import lineup_analysis as LA
from wcpred.config import load_config, resolve_path
from wcpred.data.fixtures import get_match_lineups, get_upcoming_fixtures


def _split_names(s: str) -> list[str]:
    sep = ";" if ";" in s else ","
    return [n.strip() for n in s.split(sep) if n.strip()]


def _from_csv(path: str, home: str, away: str) -> dict:
    df = pd.read_csv(path, comment="#")
    df.columns = [c.strip().lower() for c in df.columns]
    mask = (df["home_team"].str.lower() == home.lower()) & (df["away_team"].str.lower() == away.lower())
    sub = df[mask]
    if sub.empty:
        sys.exit(f"No rows in {path} for {home} v {away}.")
    out = {"home": [], "away": [], "fh": None, "fa": None}
    for r in sub.itertuples(index=False):
        side = str(r.side).strip().lower()
        names = _split_names(str(r.players))
        if side == "home":
            out["home"], out["fh"] = names, getattr(r, "formation", None)
        elif side == "away":
            out["away"], out["fa"] = names, getattr(r, "formation", None)
    return out


def _from_live(cfg: dict, home: str, away: str, match_id) -> dict:
    if match_id is None:
        fx = get_upcoming_fixtures(cfg, source="football-data")
        hit = fx[(fx["home_team"].str.lower() == home.lower())
                 & (fx["away_team"].str.lower() == away.lower())]
        if hit.empty or "match_id" not in hit.columns:
            sys.exit(f"Could not find a live match id for {home} v {away}.")
        match_id = hit.iloc[0]["match_id"]
    lu = get_match_lineups(cfg, match_id)
    if not lu:
        sys.exit("Live lineups not available yet (publish ~1h pre-kickoff; paid tier only).")
    return {"home": lu["home"]["lineup"], "away": lu["away"]["lineup"],
            "fh": lu["home"].get("formation"), "fa": lu["away"].get("formation")}


def _print_resolution(label: str, rows: list[dict]) -> None:
    weak = [r for r in rows if r["status"] in ("matched", "ambiguous", "unknown")]
    if weak:
        print(f"  {label} name notes:")
        for r in weak:
            tag = {"matched": "partial match", "ambiguous": "AMBIGUOUS - using first match",
                   "unknown": "UNKNOWN - treated as generic (no effect)"}[r["status"]]
            print(f"    {r['input']!r:<24} -> {r['matched'] or '(none)':<28} [{tag}]")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("home", nargs="?", help="home team")
    p.add_argument("away", nargs="?", help="away team")
    p.add_argument("--home-xi", help="home XI names, ; or , separated")
    p.add_argument("--away-xi", help="away XI names, ; or , separated")
    p.add_argument("--lineups", help="manual CSV: date,home_team,away_team,side,players,formation")
    p.add_argument("--live", action="store_true", help="fetch live lineups from football-data")
    p.add_argument("--match-id", type=int, default=None, help="explicit football-data match id for --live")
    p.add_argument("--host", choices=["neutral", "home"], default="neutral")
    p.add_argument("--odds", nargs=3, type=float, metavar=("H", "D", "A"),
                   help="decimal 1X2 odds -> lineup-adjusted value bet")
    p.add_argument("--player-ratings", action="store_true",
                   help="export the global player-rating table and exit")
    args = p.parse_args()

    cfg = load_config()
    out = resolve_path(cfg, cfg["project"]["outputs_dir"])
    out.mkdir(parents=True, exist_ok=True)

    if args.player_ratings:
        model, vocab = LA.load_neural(cfg)
        players = LA.load_players(cfg)
        id_to_name = dict(zip(players["player_id"].astype(int), players["player_name"]))
        table = LA.player_ratings_table(model, vocab, id_to_name)
        path = resolve_path(cfg, "models") / "player_ratings.csv"
        table.to_csv(path, index=False)
        print(f"Exported {len(table)} player ratings to {path}\n")
        print("Top 15 by model rating:")
        print(table.head(15)[["rank", "player", "rating"]].to_string(index=False))
        return

    if not args.home or not args.away:
        sys.exit("Provide home and away teams (or use --player-ratings).")

    # Gather the two XIs.
    if args.lineups:
        d = _from_csv(args.lineups, args.home, args.away)
    elif args.live:
        d = _from_live(cfg, args.home, args.away, args.match_id)
    elif args.home_xi and args.away_xi:
        d = {"home": _split_names(args.home_xi), "away": _split_names(args.away_xi), "fh": None, "fa": None}
    else:
        sys.exit("Supply XIs via --home-xi/--away-xi, --lineups CSV, or --live.")

    if len(d["home"]) < 11 or len(d["away"]) < 11:
        print(f"! Partial XI ({len(d['home'])} home, {len(d['away'])} away). Missing slots = generic.\n")

    res = LA.analyze_lineup(cfg, args.home, args.away, d["home"], d["away"],
                            neutral=(args.host == "neutral"),
                            formation_home=d["fh"], formation_away=d["fa"])

    pr, adj = res["prior"], res["adjusted"]
    fh, fa = res["formation"]["home"], res["formation"]["away"]
    print(f"\n{args.home} vs {args.away}  ({'neutral' if res['neutral'] else 'home: ' + args.home})")
    if fh or fa:
        print(f"  formation: {args.home} {fh or '?'}   |   {args.away} {fa or '?'}")
    print(f"  coverage : {res['coverage']*100:.0f}% of 22 starters recognised by the model")
    if res["coverage"] < 0.6:
        print("  ! low coverage - the lineup shift reflects the model's average residual,")
        print("    not these specific players. Treat the adjustment as unreliable.")
    print("\n  W/D/L           home    draw    away")
    print(f"  Elo prior     {pr['home']*100:6.1f}% {pr['draw']*100:6.1f}% {pr['away']*100:6.1f}%")
    print(f"  + lineups     {adj['home']*100:6.1f}% {adj['draw']*100:6.1f}% {adj['away']*100:6.1f}%")
    print(f"  lineup lift   {res['home_lift']*100:+6.1f}pp{'':8}{res['away_lift']*100:+6.1f}pp  (own win prob)")

    for label, key in ((args.home, "home_players"), (args.away, "away_players")):
        ranked = [pl for pl in res[key] if pl["known"]]
        if not ranked:
            continue
        print(f"\n  {label} player scores (Δ own win prob, pp):")
        for pl in ranked[:5]:
            print(f"    +{pl['score']*100:5.2f}  {pl['player']}")
        if len(ranked) > 6:
            worst = ranked[-1]
            print(f"    ...  lowest: {worst['score']*100:+5.2f}  {worst['player']}")

    _print_resolution(args.home, res["resolution"]["home"])
    _print_resolution(args.away, res["resolution"]["away"])

    if args.odds:
        import odds_tools as q
        probs = [adj["home"], adj["draw"], adj["away"]]
        vb = q.value_bets(probs, args.odds)
        print("\n  Lineup-adjusted value (vs your odds):")
        print(vb.round(3).to_string(index=False))

    payload = resolve_path(cfg, cfg["project"]["outputs_dir"]) / "lineup_analysis.json"
    payload.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(f"\nFull analysis written to {payload}")


if __name__ == "__main__":
    main()
