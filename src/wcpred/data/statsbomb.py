"""Fetch historical starting lineups from StatsBomb Open Data.

The results dataset (martj42) carries no team sheets, so the model is roster
blind: it knows "Brazil", not which eleven took the field. StatsBomb publish free,
no-key event data for a set of men's internationals, including the 2018 and 2022
World Cups, Euro 2020/2024 and Copa America 2024. Players recur across these
tournaments (Mbappe, Messi, ...), which is exactly what makes a player-embedding
model learnable.

This module pulls, per match, the two starting elevens (player ids) and the
result, normalises team names onto the dataset spelling, and caches the joined
table to ``data/processed/lineups.csv`` plus a ``players.csv`` lookup. Everything
is cached on disk so re-runs cost nothing.

    from wcpred.data.statsbomb import build_lineups_table
    build_lineups_table(cfg)            # writes data/processed/lineups.csv
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

from ..config import resolve_path
from .names import normalize_team

_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

# Modern men's internationals with full lineups. Older World Cups (1958-1990)
# exist too but share no players with the present squads, so they add noise to
# the embeddings rather than signal; kept out of the default set.
COMPETITIONS: list[tuple[int, int, str]] = [
    (43, 106, "FIFA World Cup 2022"),
    (43, 3, "FIFA World Cup 2018"),
    (55, 282, "UEFA Euro 2024"),
    (55, 43, "UEFA Euro 2020"),
    (223, 282, "Copa America 2024"),
]

# Club competitions in the open data that are dense with current internationals
# (Mbappe/PSG, Messi & co. via La Liga, Champions League fixtures). Pulling these
# gives the player embeddings far more appearances to learn from than the few
# hundred international matches alone -- the "club pretraining" the lineup model
# needs to move off the Elo prior. NOT in the default set: each La Liga season is
# ~380 matches of lineup fetches, so opt in explicitly (build_lineups_table(..,
# include_clubs=True) or `python -m wcpred.data.statsbomb --clubs`).
CLUB_COMPETITIONS: list[tuple[int, int, str]] = [
    (7, 235, "Ligue 1 2022/2023"),       # Mbappe + PSG internationals
    (7, 108, "Ligue 1 2021/2022"),       # Messi, Neymar, Mbappe at PSG
    (9, 281, "1. Bundesliga 2023/2024"),  # Kane, Musiala, Bundesliga internationals
    (11, 90, "La Liga 2020/2021"),       # Messi's last Barca season + La Liga core
    (11, 42, "La Liga 2019/2020"),
    (16, 4, "Champions League 2018/2019"),
]


def _get_json(url: str, cache: Path) -> object:
    """Fetch JSON with a simple on-disk cache (the open data is immutable)."""
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    with urllib.request.urlopen(url, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(raw, encoding="utf-8")
    time.sleep(0.05)  # be polite to the CDN
    return json.loads(raw)


def _starting_xi(lineup_entry: dict) -> list[int]:
    """Player ids whose first recorded position began as the Starting XI."""
    xi = []
    for player in lineup_entry.get("lineup", []):
        positions = player.get("positions", [])
        if positions and positions[0].get("start_reason") == "Starting XI":
            xi.append(int(player["player_id"]))
    return xi


def _outcome(home_goals: int, away_goals: int) -> int:
    """0 = home win, 1 = draw, 2 = away win (matches the model's label scheme)."""
    if home_goals > away_goals:
        return 0
    if home_goals == away_goals:
        return 1
    return 2


def build_lineups_table(cfg: dict, cache_dir: str | Path | None = None,
                        include_clubs: bool = False) -> pd.DataFrame:
    """Build (and cache) the per-match starting-XI table.

    By default covers the international COMPETITIONS only. With ``include_clubs=True``
    the CLUB_COMPETITIONS are appended too, giving the player embeddings many more
    appearances to learn from (club pretraining). That is a large download on the
    first run (a few thousand lineup files), all cached on disk afterwards.
    """
    cache_root = Path(cache_dir) if cache_dir else resolve_path(cfg, "data/statsbomb_cache")
    out_path = resolve_path(cfg, cfg["data"]["processed_dir"]) / "lineups.csv"
    players_path = resolve_path(cfg, cfg["data"]["processed_dir"]) / "players.csv"

    rows: list[dict] = []
    players: dict[int, str] = {}

    competitions = COMPETITIONS + (CLUB_COMPETITIONS if include_clubs else [])
    for comp_id, season_id, label in competitions:
        matches = _get_json(
            f"{_BASE}/matches/{comp_id}/{season_id}.json",
            cache_root / "matches" / f"{comp_id}_{season_id}.json",
        )
        for m in matches:
            if m.get("match_status") != "available":
                continue
            mid = int(m["match_id"])
            try:
                lineups = _get_json(f"{_BASE}/lineups/{mid}.json", cache_root / "lineups" / f"{mid}.json")
            except Exception:
                continue
            sides = {entry["team_id"]: entry for entry in lineups}
            home_id = m["home_team"]["home_team_id"]
            away_id = m["away_team"]["away_team_id"]
            if home_id not in sides or away_id not in sides:
                continue
            home_xi = _starting_xi(sides[home_id])
            away_xi = _starting_xi(sides[away_id])
            if len(home_xi) < 11 or len(away_xi) < 11:
                continue  # incomplete sheet, skip rather than train on a partial XI
            for entry in lineups:
                for p in entry.get("lineup", []):
                    players[int(p["player_id"])] = p.get("player_name", "")
            hg, ag = int(m["home_score"]), int(m["away_score"])
            rows.append({
                "competition": label,
                "match_id": mid,
                "date": str(m["match_date"]),
                "home_team": normalize_team(m["home_team"]["home_team_name"]),
                "away_team": normalize_team(m["away_team"]["away_team_name"]),
                "home_score": hg,
                "away_score": ag,
                "outcome": _outcome(hg, ag),
                "home_xi": ";".join(str(p) for p in home_xi),
                "away_xi": ";".join(str(p) for p in away_xi),
            })

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    pd.DataFrame(sorted(players.items()), columns=["player_id", "player_name"]).to_csv(players_path, index=False)
    return df


if __name__ == "__main__":
    import sys

    from ..config import load_config
    include_clubs = "--clubs" in sys.argv
    if include_clubs:
        print("Including club competitions (large first-time download; cached afterwards)...")
    frame = build_lineups_table(load_config(), include_clubs=include_clubs)
    print(f"Wrote {len(frame)} matches with full starting XIs.")
    print(f"  Competitions: {frame['competition'].nunique()}, "
          f"date range {frame['date'].min()} to {frame['date'].max()}")
    n_players = pd.concat([
        frame["home_xi"].str.split(";").explode(),
        frame["away_xi"].str.split(";").explode(),
    ]).nunique()
    print(f"  Distinct players in starting XIs: {n_players}")
