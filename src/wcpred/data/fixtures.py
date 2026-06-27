"""Upcoming fixtures.

Three sources, selected in config under ``fixtures.source``:

  * ``wc_draw``       - the group-stage schedule generated from the 2026 draw,
                        no network required (the dependable default).
  * ``football-data`` - live upcoming matches from football-data.org, which has
                        a free tier (set your key in the configured env var).
  * ``csv``           - a local CSV with columns date, home_team, away_team and
                        an optional neutral flag.

World Cup matches are neutral-venue except where a host nation plays, so the
host gets home advantage; that logic is applied to both the generated and the
live fixtures.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

from ..config import get_api_key, load_groups, resolve_path
from .names import normalize_team

_TRUE = {"true", "t", "yes", "1"}


def _venue(a: str, b: str, host: set[str]) -> tuple[str, str, bool]:
    """Return (home, away, neutral). A host plays at home; otherwise neutral."""
    a_host, b_host = a in host, b in host
    if a_host and not b_host:
        return a, b, False
    if b_host and not a_host:
        return b, a, False
    return a, b, True


def generate_wc_fixtures(groups: dict[str, list[str]], host_teams: list[str] | None = None) -> pd.DataFrame:
    """All group-stage fixtures (round robin) from the draw."""
    host = {normalize_team(t) for t in (host_teams or [])}
    rows = []
    for group, teams in groups.items():
        norm = [normalize_team(t) for t in teams]
        for i in range(len(norm)):
            for j in range(i + 1, len(norm)):
                home, away, neutral = _venue(norm[i], norm[j], host)
                rows.append({"stage": f"Group {group}", "home_team": home, "away_team": away, "neutral": neutral})
    return pd.DataFrame(rows)


def _apply_wc_venue(df: pd.DataFrame, host_teams: list[str]) -> pd.DataFrame:
    host = {normalize_team(t) for t in host_teams}
    homes, aways, neutrals = [], [], []
    for row in df.itertuples(index=False):
        home, away, neutral = _venue(row.home_team, row.away_team, host)
        homes.append(home)
        aways.append(away)
        neutrals.append(neutral)
    out = df.copy()
    out["home_team"], out["away_team"], out["neutral"] = homes, aways, neutrals
    return out


def fetch_footballdata_upcoming(
    api_key: str,
    competition_code: str = "WC",
    status: str = "SCHEDULED",
    host_teams: list[str] | None = None,
) -> pd.DataFrame:
    """Live upcoming matches from football-data.org."""
    resp = requests.get(
        f"https://api.football-data.org/v4/competitions/{competition_code}/matches",
        headers={"X-Auth-Token": api_key},
        params={"status": status},
        timeout=30,
    )
    resp.raise_for_status()
    rows = []
    for match in resp.json().get("matches", []):
        rows.append({
            "match_id": match.get("id"),
            "date": match.get("utcDate", ""),
            "stage": match.get("stage", ""),
            "home_team": normalize_team(match["homeTeam"]["name"]),
            "away_team": normalize_team(match["awayTeam"]["name"]),
            "neutral": True,
        })
    df = pd.DataFrame(rows)
    if len(df) and host_teams:
        df = _apply_wc_venue(df, host_teams)
    return df


def fetch_footballdata_results(
    api_key: str,
    competition_code: str = "WC",
    host_teams: list[str] | None = None,
) -> pd.DataFrame:
    """Finished matches from football-data.org, in the raw results schema so they
    can be merged into training. Used to learn from games already played in a
    live tournament."""
    resp = requests.get(
        f"https://api.football-data.org/v4/competitions/{competition_code}/matches",
        headers={"X-Auth-Token": api_key},
        params={"status": "FINISHED"},
        timeout=30,
    )
    resp.raise_for_status()
    host = {normalize_team(t) for t in (host_teams or [])}
    rows = []
    for match in resp.json().get("matches", []):
        full_time = match.get("score", {}).get("fullTime", {})
        home_goals, away_goals = full_time.get("home"), full_time.get("away")
        if home_goals is None or away_goals is None:
            continue
        home_name, away_name = match["homeTeam"]["name"], match["awayTeam"]["name"]
        rows.append({
            "date": str(match.get("utcDate", ""))[:10],
            "home_team": home_name,
            "away_team": away_name,
            "home_score": int(home_goals),
            "away_score": int(away_goals),
            "tournament": "FIFA World Cup",
            # Neutral venue unless a host nation is the designated home side.
            "neutral": normalize_team(home_name) not in host,
        })
    return pd.DataFrame(rows)


def fetch_footballdata_live(
    api_key: str,
    competition_code: str = "WC",
    host_teams: list[str] | None = None,
) -> pd.DataFrame:
    """Matches currently being played (in-play or at half time), with live score."""
    resp = requests.get(
        f"https://api.football-data.org/v4/competitions/{competition_code}/matches",
        headers={"X-Auth-Token": api_key},
        params={"status": "IN_PLAY,PAUSED"},
        timeout=30,
    )
    resp.raise_for_status()
    host = {normalize_team(t) for t in (host_teams or [])}
    rows = []
    for match in resp.json().get("matches", []):
        full_time = match.get("score", {}).get("fullTime", {})
        home_name, away_name = match["homeTeam"]["name"], match["awayTeam"]["name"]
        rows.append({
            "match_id": match.get("id"),
            "date": str(match.get("utcDate", "")),
            "stage": match.get("stage", ""),
            "status": match.get("status", ""),
            "home_team": normalize_team(home_name),
            "away_team": normalize_team(away_name),
            "home_score": full_time.get("home"),
            "away_score": full_time.get("away"),
            "neutral": normalize_team(home_name) not in host,
        })
    return pd.DataFrame(rows)


def fetch_match_lineups(api_key: str, match_id: int) -> dict:
    """Starting lineups for one match from football-data.org, when the data plan
    provides them. Lineups are usually published about an hour before kickoff and
    are not available on every tier; callers should handle an empty result."""
    resp = requests.get(
        f"https://api.football-data.org/v4/matches/{match_id}",
        headers={"X-Auth-Token": api_key},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()

    def side(key: str) -> dict:
        team = data.get(key) or {}
        lineup = [p.get("name") for p in (team.get("lineup") or []) if p.get("name")]
        bench = [p.get("name") for p in (team.get("bench") or []) if p.get("name")]
        return {
            "team": normalize_team(team.get("name", "")),
            "formation": team.get("formation"),
            "lineup": lineup,
            "bench": bench,
        }

    home, away = side("homeTeam"), side("awayTeam")
    if not home["lineup"] and not away["lineup"]:
        return {}
    return {"home": home, "away": away}


def get_match_lineups(cfg: dict, match_id) -> dict:
    """Best-effort lineups for one match id; empty when no key, no id, or the tier
    does not provide lineups."""
    api_key = get_api_key(cfg)
    if not api_key or match_id is None or pd.isna(match_id):
        return {}
    try:
        return fetch_match_lineups(api_key, int(match_id))
    except Exception:
        return {}


def load_fixtures_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["home_team"] = df["home_team"].map(normalize_team)
    df["away_team"] = df["away_team"].map(normalize_team)
    if "neutral" not in df.columns:
        df["neutral"] = True
    else:
        df["neutral"] = df["neutral"].astype(str).str.strip().str.lower().isin(_TRUE)
    return df


def _drop_played(fixtures: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Remove draw fixtures whose result already exists in the processed matches
    (so once a group game is played it stops showing as upcoming)."""
    path = resolve_path(cfg, cfg["data"]["processed_dir"]) / "matches.csv"
    if len(fixtures) == 0 or not Path(path).exists():
        return fixtures
    played = pd.read_csv(path, usecols=["date", "home_team", "away_team", "tournament"])
    played["date"] = pd.to_datetime(played["date"], errors="coerce")
    mask = (played["date"] >= pd.Timestamp("2026-06-01")) & (played["tournament"] == "FIFA World Cup")
    pairs = {frozenset((r.home_team, r.away_team)) for r in played[mask].itertuples(index=False)}
    if not pairs:
        return fixtures
    keep = [frozenset((r.home_team, r.away_team)) not in pairs for r in fixtures.itertuples(index=False)]
    return fixtures[keep].reset_index(drop=True)


def _valid_team_rows(fixtures: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows where both teams are real names. Live knockout fixtures with
    teams still to be decided come through as null and must be dropped."""
    if len(fixtures) == 0:
        return fixtures
    def ok(value) -> bool:
        return isinstance(value, str) and value.strip() != ""
    keep = fixtures["home_team"].apply(ok) & fixtures["away_team"].apply(ok)
    return fixtures[keep].reset_index(drop=True)


def get_upcoming_fixtures(cfg: dict, source: str | None = None, csv_path: str | None = None) -> pd.DataFrame:
    """Return upcoming fixtures from the configured (or requested) source."""
    fixtures_cfg = cfg.get("fixtures", {})
    source = source or fixtures_cfg.get("source", "auto")
    host = cfg["simulation"]["host_teams"]

    if source == "auto":
        # Live feed when a key is available; otherwise the draw.
        source = "football-data" if get_api_key(cfg) else "wc_draw"

    if source == "wc_draw":
        fixtures = _drop_played(generate_wc_fixtures(load_groups(cfg), host), cfg)
    elif source == "football-data":
        api_key = get_api_key(cfg)
        if not api_key:
            raise RuntimeError(
                "football-data source selected but no API key found. Get a free key at "
                "football-data.org, then copy .env.example to .env and set "
                "FOOTBALL_DATA_API_KEY, or set fixtures.api_key in config.yaml."
            )
        fixtures = fetch_footballdata_upcoming(
            api_key, fixtures_cfg.get("competition_code", "WC"), host_teams=host,
        )
    elif source == "csv":
        path = csv_path or resolve_path(cfg, fixtures_cfg.get("csv_path", "config/upcoming_fixtures.csv"))
        fixtures = load_fixtures_csv(str(path))
    else:
        raise ValueError(f"Unknown fixtures source: {source!r}")

    return _valid_team_rows(fixtures)


def get_current_matches(cfg: dict) -> pd.DataFrame:
    """In-play matches from the live feed, or an empty frame when there is no key
    or no live game. Best effort: a feed error never breaks the caller."""
    api_key = get_api_key(cfg)
    if not api_key:
        return pd.DataFrame()
    try:
        df = fetch_footballdata_live(
            api_key,
            cfg.get("fixtures", {}).get("competition_code", "WC"),
            host_teams=cfg["simulation"]["host_teams"],
        )
    except Exception:
        return pd.DataFrame()
    return _valid_team_rows(df) if len(df) else df
