"""Refresh the landing-page data assets: landing/fixture.json (the most upcoming
World Cup 2026 match and its forecast, for the hero) and, as a final step,
landing/title.json (championship odds, via build_landing_title.py).

This is the landing refresh routine: point a scheduler at this one script and both
assets stay current. The landing page (landing/index.html) fetches each file on
load and renders the real data; if a file is absent or the fetch fails, the page
falls back to its baked-in values, so it always renders standalone.

"Most upcoming" needs kickoff times, which only the live football-data feed
carries. With a free football-data.org key set (FOOTBALL_DATA_API_KEY in .env),
this picks the earliest-dated upcoming match. Without a key, the source is the
undated group draw: there is no real ordering, so the first unplayed fixture is
used and the kickoff time is omitted rather than faked.

    python scripts/build_landing_fixture.py
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
from datetime import datetime

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import pandas as pd

from wcpred.config import load_config
from wcpred.data.fixtures import get_upcoming_fixtures
from wcpred.pipeline import load_service

OUT = _ROOT / "landing" / "fixture.json"
PAGE = _ROOT / "landing" / "index.html"
LOG = _ROOT / "outputs" / "refresh_fixture.log"

# The inline fixture block in index.html, kept in sync so the rail shows the real
# match even when the page is opened from file:// (where fetch() is blocked).
_INLINE_RE = re.compile(
    r'(<script type="application/json" id="fixture-data">)(.*?)(</script>)',
    re.DOTALL,
)


def _bake_into_page(payload: dict) -> bool:
    """Replace the inline fixture-data block in index.html. Returns True if updated."""
    if not PAGE.exists():
        return False
    html = PAGE.read_text(encoding="utf-8")
    block = "\n" + json.dumps(payload, indent=2) + "\n"
    new_html, n = _INLINE_RE.subn(lambda m: m.group(1) + block + m.group(3), html)
    if n:
        PAGE.write_text(new_html, encoding="utf-8")
    return bool(n)


def _log(msg: str, *, reset: bool = False) -> None:
    """Print and record a timestamped line. The log is truncated at the start of
    each run, so it always holds just the latest refresh, readable with pythonw."""
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    with open(LOG, "w" if reset else "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(line)


def main() -> int:
    _log("refresh started", reset=True)
    cfg = load_config()
    service = load_service(cfg)

    fixtures = get_upcoming_fixtures(cfg)
    if len(fixtures) == 0:
        _log("no upcoming fixtures available (group games may all be played, and "
             "knockout matches need the live football-data feed); fixture.json left "
             "unchanged, landing page keeps its fallback")
        return 1

    # Order by kickoff when the feed gives dates; otherwise take the first unplayed.
    dated = "date" in fixtures.columns and fixtures["date"].notna().any()
    if dated:
        fixtures = fixtures.copy()
        fixtures["_dt"] = pd.to_datetime(fixtures["date"], utc=True, errors="coerce")
        fixtures = fixtures.sort_values("_dt", na_position="last")

    row = fixtures.iloc[0]
    neutral = bool(row.get("neutral", True))
    pred = service.predict_fixture(row["home_team"], row["away_team"], neutral=neutral)
    p = pred["prob"]

    kickoff = str(row.get("date", "")) if dated else ""
    payload = {
        "home": pred["home_team"],
        "away": pred["away_team"],
        "prob": {k: round(p[k] * 100) for k in ("home", "draw", "away")},
        "confidence": round(float(pred["confidence"])),
        "predicted_score": f'{pred["predicted_score"]["home"]}-{pred["predicted_score"]["away"]}',
        "btts": round(pred["btts"] * 100),
        "over_2_5": round(pred["over_2_5"] * 100),
        "flagged": bool(pred.get("warnings")),
        "stage": str(row.get("stage", "") or ""),
        "kickoff_utc": kickoff or None,
        "neutral": neutral,
        "is_real": True,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    baked = _bake_into_page(payload)
    when = kickoff or "time TBD (group draw, no live feed)"
    if not baked:
        _log("note: inline fixture-data block not found in landing/index.html; "
             "page will rely on fetch() only")
    _log(f"wrote {OUT.relative_to(_ROOT)} :: {payload['home']} vs {payload['away']} "
         f"[{payload['stage'] or 'stage TBD'}]  "
         f"{payload['prob']['home']}/{payload['prob']['draw']}/{payload['prob']['away']} "
         f"conf {payload['confidence']}  kickoff {when}")
    return 0


def _refresh_title() -> None:
    """Also rebuild the title-race asset (landing/title.json). Best effort and
    fully isolated: the title sim has its own logging and error capture, and a
    failure here never affects the fixture refresh result above."""
    try:
        subprocess.run(
            [sys.executable, str(_ROOT / "scripts" / "build_landing_title.py")],
            check=False,
        )
    except Exception as exc:
        _log("note: title refresh could not be launched: " + repr(exc))


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:  # unattended run: capture the failure instead of dying silent
        import traceback
        _log("ERROR: " + repr(exc))
        _log(traceback.format_exc())
        code = 2
    _refresh_title()  # the landing refresh now produces both fixture.json and title.json
    raise SystemExit(code)
