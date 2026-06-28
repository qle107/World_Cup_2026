"""Live betting odds from The Odds API (the-odds-api.com).

The free tier (500 requests/month) covers the World Cup with decimal 1X2 (h2h) odds
across many bookmakers. Set ODDS_API_KEY in .env, then build_bet_suggestions reads it.

Per match we keep two things:
  * the **best** available decimal price per outcome (what you would actually bet at,
    and which book offers it), and
  * a **vig-free consensus** probability per outcome, averaged across books (the fair
    market probability to compare the model against).

The parse step is split out (`parse_events`) so it can be tested without a network call.
"""
from __future__ import annotations

import requests

from .names import normalize_team

_BASE = "https://api.the-odds-api.com/v4"
DEFAULT_SPORT = "soccer_fifa_world_cup"
_OUTCOMES = ("home", "draw", "away")


def _devig3(prices: list[float]) -> list[float]:
    """Three decimal prices -> vig-free probabilities (proportional method)."""
    inv = [1.0 / p for p in prices]
    s = sum(inv)
    return [x / s for x in inv]


def parse_events(events: list[dict]) -> list[dict]:
    """Turn raw Odds API events into tidy per-match best-price + consensus records."""
    out = []
    for ev in events:
        home, away = ev.get("home_team"), ev.get("away_team")
        if not home or not away:
            continue
        best = {k: (0.0, None) for k in _OUTCOMES}   # (price, bookmaker title)
        acc = {k: [] for k in _OUTCOMES}
        nbooks = 0
        for bk in ev.get("bookmakers", []):
            market = next((m for m in bk.get("markets", []) if m.get("key") == "h2h"), None)
            if not market:
                continue
            price = {k: None for k in _OUTCOMES}
            for oc in market.get("outcomes", []):
                nm, pr = oc.get("name"), oc.get("price")
                if nm == home:
                    price["home"] = pr
                elif nm == away:
                    price["away"] = pr
                elif str(nm).lower() == "draw":
                    price["draw"] = pr
            if any(price[k] is None for k in _OUTCOMES):
                continue
            nbooks += 1
            title = bk.get("title") or bk.get("key")
            for k in _OUTCOMES:
                if price[k] > best[k][0]:
                    best[k] = (price[k], title)
            for k, q in zip(_OUTCOMES, _devig3([price[k] for k in _OUTCOMES])):
                acc[k].append(q)
        if nbooks == 0:
            continue
        out.append({
            "home": normalize_team(home),
            "away": normalize_team(away),
            "commence_time": ev.get("commence_time"),
            "books": nbooks,
            "best_price": {k: best[k][0] for k in _OUTCOMES},
            "best_book": {k: best[k][1] for k in _OUTCOMES},
            "consensus": {k: sum(acc[k]) / len(acc[k]) for k in _OUTCOMES},
        })
    return out


def fetch_odds(api_key: str, sport: str = DEFAULT_SPORT, regions: str = "eu,uk") -> list[dict]:
    """Fetch and parse current 1X2 odds for the given sport key."""
    resp = requests.get(
        f"{_BASE}/sports/{sport}/odds/",
        params={"apiKey": api_key, "regions": regions, "markets": "h2h", "oddsFormat": "decimal"},
        timeout=30,
    )
    resp.raise_for_status()
    return parse_events(resp.json())
