"""Generate landing/title.json: real championship odds from the Monte Carlo
tournament simulation, for the landing page "Who lifts the trophy" section.

Mirrors build_landing_fixture.py. The landing page fetches this file on load and
renders the real top contenders; if it is absent or the fetch fails, the page
falls back to its baked-in illustrative values, so it always renders standalone.

    python scripts/build_landing_title.py            # uses config n_simulations
    python scripts/build_landing_title.py --sims 20000 --top 8
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from datetime import datetime

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from wcpred.config import load_config, load_groups
from wcpred.pipeline import load_service
from wcpred.simulate.tournament import TournamentSimulator

OUT = _ROOT / "landing" / "title.json"
LOG = _ROOT / "outputs" / "refresh_title.log"


def _log(msg: str, *, reset: bool = False) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    with open(LOG, "w" if reset else "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(line)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sims", type=int, default=None, help="number of simulations")
    parser.add_argument("--top", type=int, default=7, help="contenders to show on the page")
    args = parser.parse_args()

    _log("title refresh started", reset=True)
    cfg = load_config()
    service = load_service(cfg)
    groups = load_groups(cfg)
    n = args.sims or cfg["simulation"]["n_simulations"]

    simulator = TournamentSimulator(
        service.goal_model, groups,
        host_teams=cfg["simulation"]["host_teams"],
        max_goals=cfg["goal_model"]["max_goals"],
        seed=cfg["project"]["random_seed"],
    )
    _log(f"running {n} simulations...")
    table = simulator.run(n)

    top = table.head(args.top)
    teams = [{"team": str(t), "pct": round(float(pw), 1)} for t, pw in top["P_win"].items()]
    payload = {"teams": teams, "sims": int(n), "is_real": True}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    leaders = ", ".join(f"{t['team']} {t['pct']}%" for t in teams[:3])
    _log(f"wrote {OUT.relative_to(_ROOT)} :: {len(teams)} contenders from {n} sims  ({leaders})")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:  # unattended run: capture the failure instead of dying silent
        import traceback
        _log("ERROR: " + repr(exc))
        _log(traceback.format_exc())
        code = 2
    raise SystemExit(code)
