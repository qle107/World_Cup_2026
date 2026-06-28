"""Transfermarkt market values as a player-quality prior.

The neural embeddings need far more data than international football provides. Market
value is the data-efficient shortcut: one number per player that already encodes the
market's quality estimate, so a lineup's strength is just the aggregate of its players'
values - no 1000-parameter embedding table to fit.

This module scrapes Transfermarkt's *most valuable players* ranking (the top few hundred,
which is essentially the set of international starters), caches it to
``data/raw/market_values.csv`` as ``player,market_value_eur``, and resolves those names
onto the project's StatsBomb player ids for joining against the lineup table.

    from wcpred.data.market_values import fetch_market_values, load_value_map
    fetch_market_values(cfg, pages=30)        # writes data/raw/market_values.csv
    vmap, floor = load_value_map(cfg, players) # {player_id: eur}, fallback floor

Caveat: values are *current*, not as-of-match-date, so they describe present squads best
(WC2026 / recent tournaments) and are anachronistic for older backtests.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ..config import resolve_path
from ..lineup_analysis import build_name_index, normalize_person, resolve_player

_URL = "https://www.transfermarkt.com/spieler-statistik/wertvollstespieler/marktwertetop"
_HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}
_ROW = re.compile(r'class="hauptlink"><a title="([^"]+)" href="/[^"]*?/profil/spieler/(\d+)"')
_VAL = re.compile(r'class="rechts hauptlink"><a[^>]*>(€[\d.,]+[mk]?)')


def _to_eur(token: str) -> float | None:
    """'€180.00m' -> 180000000.0 ; '€900k' -> 900000.0 ; '€-' -> None."""
    t = token.replace("€", "").strip()
    if not t or t == "-":
        return None
    mult = 1.0
    if t.endswith("m"):
        mult, t = 1e6, t[:-1]
    elif t.endswith("k"):
        mult, t = 1e3, t[:-1]
    try:
        return float(t.replace(",", "")) * mult
    except ValueError:
        return None


def fetch_market_values(cfg: dict, pages: int = 30, force: bool = False) -> pd.DataFrame:
    """Scrape the top ``pages``*25 players by current market value; cache to CSV."""
    out_path = resolve_path(cfg, cfg["data"]["raw_dir"]) / "market_values.csv"
    if out_path.exists() and not force:
        return pd.read_csv(out_path)

    rows: list[dict] = []
    for page in range(1, pages + 1):
        resp = requests.get(_URL, headers=_HDR, params={"page": page}, timeout=30)
        resp.raise_for_status()
        resp.encoding = "utf-8"
        html = resp.text
        players = _ROW.findall(html)
        values = _VAL.findall(html)
        if not players:
            break
        for (name, tm_id), val in zip(players, values):
            eur = _to_eur(val)
            if eur:
                rows.append({"player": name, "tm_id": int(tm_id), "market_value_eur": eur})
        time.sleep(0.3)  # be polite

    df = pd.DataFrame(rows).drop_duplicates("tm_id").reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def load_value_map(cfg: dict, players: pd.DataFrame,
                   values: pd.DataFrame | None = None) -> tuple[dict[int, float], float]:
    """Resolve scraped names onto StatsBomb player ids.

    Returns ({statsbomb_player_id: market_value_eur}, floor) where ``floor`` is the
    lowest scraped value - the value imputed for any starter who is not in the (top-N)
    scrape, i.e. 'below the cutoff', which is the right prior for an unlisted player.
    """
    if values is None:
        path = resolve_path(cfg, cfg["data"]["raw_dir"]) / "market_values.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing - run fetch_market_values(cfg) first.")
        values = pd.read_csv(path)

    index = build_name_index(players)  # statsbomb token sets
    vmap: dict[int, float] = {}
    for name, eur in zip(values["player"], values["market_value_eur"]):
        pid, status = resolve_player(str(name), index)
        if pid is not None and status in ("exact", "matched"):
            # keep the higher value if a name resolves twice (dedup safety)
            vmap[int(pid)] = max(float(eur), vmap.get(int(pid), 0.0))
    floor = float(values["market_value_eur"].min()) if len(values) else 1e6
    return vmap, floor


# --------------------------------------------------------------- as-of-date values
# Current values are anachronistic for past matches. Transfermarkt publishes each
# player's full market-value *history*, so we can look up the value as it stood on the
# match date - the correct, leakage-free quality signal for a backtest.

_GRAPH = "https://www.transfermarkt.com/ceapi/marketValueDevelopment/graph/{}"
_SEARCH = "https://www.transfermarkt.com/schnellsuche/ergebnis/schnellsuche"


def _query_variants(name: str) -> list[str]:
    """Search queries to try in order. Full name first; then first+each later token
    (handles Spanish/Portuguese order where the family name is mid-string, e.g.
    'Lionel Andrés Messi Cuccittini' -> 'lionel messi'); then the last two tokens."""
    t = normalize_person(name).split()
    out = [" ".join(t)]
    if len(t) > 2:
        out += [f"{t[0]} {t[i]}" for i in range(1, len(t))]
        out.append(" ".join(t[-2:]))
    seen, uniq = set(), []
    for q in out:
        if q and q not in seen:
            seen.add(q)
            uniq.append(q)
    return uniq


def search_tm_id(name: str) -> int | None:
    """Top Transfermarkt player-profile id for a free-text name (fuzzy, with fallbacks)."""
    for q in _query_variants(name):
        try:
            r = requests.get(_SEARCH, headers=_HDR, params={"query": q}, timeout=20)
            m = re.search(r"/profil/spieler/(\d+)", r.text)
            if m:
                return int(m.group(1))
        except Exception:
            continue
        time.sleep(0.1)
    return None


def fetch_value_history(tm_id: int, cache_dir: Path) -> list[tuple[str, float]]:
    """[(YYYY-MM-DD, eur), ...] market-value history for a TM id, cached as JSON."""
    import json as _json

    cache = cache_dir / f"{tm_id}.json"
    if cache.exists():
        pts = _json.loads(cache.read_text(encoding="utf-8"))
    else:
        try:
            r = requests.get(_GRAPH.format(tm_id), headers=_HDR, timeout=20)
            r.raise_for_status()
            pts = r.json().get("list", [])
        except Exception:
            pts = []
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(_json.dumps(pts), encoding="utf-8")
        time.sleep(0.25)
    out = []
    for p in pts:
        ts, val = p.get("x"), p.get("y")
        if ts and val:
            out.append((pd.to_datetime(int(ts), unit="ms").strftime("%Y-%m-%d"), float(val)))
    return out


def build_value_history(cfg: dict, force: bool = False) -> pd.DataFrame:
    """Resolve every StatsBomb lineup player to a TM id and pull its value history.

    Writes a long table data/raw/value_history.csv (statsbomb_id, date, value_eur) and a
    name->id map data/raw/tm_player_map.csv. Heavy first run (~2 requests/player); cached.
    """
    raw = resolve_path(cfg, cfg["data"]["raw_dir"])
    hist_path = raw / "value_history.csv"
    if hist_path.exists() and not force:
        return pd.read_csv(hist_path)

    players = pd.read_csv(resolve_path(cfg, cfg["data"]["processed_dir"]) / "players.csv")
    # seed the map from the already-scraped top players (statsbomb id <- name match)
    index = build_name_index(players)
    seed: dict[int, int] = {}
    tv_path = raw / "market_values.csv"
    if tv_path.exists():
        tv = pd.read_csv(tv_path)
        for nm, tmid in zip(tv["player"], tv.get("tm_id", [])):
            pid, status = resolve_player(str(nm), index)
            if pid is not None and status in ("exact", "matched"):
                seed[int(pid)] = int(tmid)

    map_rows, hist_rows = [], []
    cache_dir = raw / "tm_history"
    for pid, raw_name in zip(players["player_id"], players["player_name"]):
        pid = int(pid)
        tm_id = seed.get(pid) or search_tm_id(normalize_person(raw_name))
        if not tm_id:
            map_rows.append({"statsbomb_id": pid, "player": raw_name, "tm_id": None})
            continue
        map_rows.append({"statsbomb_id": pid, "player": raw_name, "tm_id": tm_id})
        for date, val in fetch_value_history(tm_id, cache_dir):
            hist_rows.append({"statsbomb_id": pid, "date": date, "value_eur": val})
        if pid not in seed:
            time.sleep(0.25)  # politeness for the search hit

    pd.DataFrame(map_rows).to_csv(raw / "tm_player_map.csv", index=False)
    hist = pd.DataFrame(hist_rows).sort_values(["statsbomb_id", "date"]).reset_index(drop=True)
    hist.to_csv(hist_path, index=False)
    return hist


def asof_value_lookup(cfg: dict):
    """Return f(statsbomb_id, date) -> value as of that date (step function), and the floor."""
    hist = pd.read_csv(resolve_path(cfg, cfg["data"]["raw_dir"]) / "value_history.csv")
    by_player: dict[int, tuple] = {}
    for pid, grp in hist.groupby("statsbomb_id"):
        dates = grp["date"].to_numpy()
        vals = grp["value_eur"].to_numpy()
        order = np.argsort(dates)
        by_player[int(pid)] = (dates[order], vals[order])
    floor = float(hist["value_eur"].quantile(0.10)) if len(hist) else 1e6

    def lookup(pid: int, date: str) -> float | None:
        rec = by_player.get(int(pid))
        if rec is None:
            return None
        dates, vals = rec
        i = np.searchsorted(dates, date, side="right") - 1
        return float(vals[i]) if i >= 0 else None

    return lookup, floor


if __name__ == "__main__":
    from ..config import load_config

    cfg = load_config()
    df = fetch_market_values(cfg, pages=30, force="--force" in __import__("sys").argv)
    print(f"Scraped {len(df)} players; value range "
          f"€{df['market_value_eur'].min()/1e6:.1f}m - €{df['market_value_eur'].max()/1e6:.0f}m")
    players = pd.read_csv(resolve_path(cfg, cfg["data"]["processed_dir"]) / "players.csv")
    vmap, floor = load_value_map(cfg, players, df)
    print(f"Matched {len(vmap)} StatsBomb players; floor €{floor/1e6:.1f}m")
