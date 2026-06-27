"""Sanity-check the model against reality.

Prints the strongest teams by Elo and the simulated title odds, next to the
real-world reference numbers (Opta pre-tournament sim and bookmaker prices), so
you can see at a glance whether the model is realistic or skewed.

Usage:
    python scripts/diagnose.py
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from wcpred.config import load_config, load_groups
from wcpred.pipeline import load_service
from wcpred.simulate.tournament import TournamentSimulator

# Reference points gathered 26 Jun 2026 for comparison (not used by the model).
OPTA_PRETOURNAMENT = {
    "Spain": 16.1, "France": 13.0, "England": 11.2, "Argentina": 10.4,
    "Portugal": 7.0, "Brazil": 6.6, "Germany": 5.1, "Netherlands": 3.6,
}


def main() -> None:
    cfg = load_config()
    service = load_service(cfg)

    meta = service.metadata
    if meta:
        print(f"Model trained {meta.get('trained_at', '?')}; data through {meta.get('data_through', '?')}; "
              f"{meta.get('n_matches', '?')} matches, {meta.get('n_teams', '?')} teams; "
              f"2026 WC games included: {meta.get('includes_wc2026', False)}\n")

    print("Top 20 teams by Elo rating (model):")
    top_elo = service.team_state.sort_values("elo", ascending=False)["elo"].head(20)
    for team, rating in top_elo.items():
        print(f"  {team:<22} {rating:6.0f}")

    print("\nSimulating title odds (5000 runs)...")
    simulator = TournamentSimulator(
        service.goal_model, load_groups(cfg),
        host_teams=cfg["simulation"]["host_teams"],
        seed=cfg["project"]["random_seed"],
    )
    table = simulator.run(5000)

    print("\n  team                  model%   Opta%")
    for team in table.head(12).index:
        opta = OPTA_PRETOURNAMENT.get(team)
        opta_str = f"{opta:5.1f}" if opta is not None else "    -"
        print(f"  {team:<22}{table.loc[team, 'P_win']:6.1f}  {opta_str}")

    print("\nReference (Opta pre-tournament): Spain 16, France 13, England 11, "
          "Argentina 10, Portugal 7, Brazil 7, Germany 5, Netherlands 4.")
    print("If the model's order is wildly different, suspect stale data (refresh) "
          "or a team-name mismatch in config/wc2026_groups.yaml.")


if __name__ == "__main__":
    main()
