"""Monte Carlo simulation of the 2026 World Cup.

Requires a trained model (run scripts/run_pipeline.py first).

Usage:
    python scripts/simulate_wc2026.py --sims 10000
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from wcpred.config import load_config, load_groups, resolve_path
from wcpred.pipeline import load_service
from wcpred.simulate.tournament import TournamentSimulator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sims", type=int, default=None, help="number of simulations")
    args = parser.parse_args()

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
    print(f"Running {n} simulations...")
    table = simulator.run(n)
    print("\nTitle and progression probabilities (%):\n")
    print(table.head(16).to_string())

    out = resolve_path(cfg, cfg["project"]["outputs_dir"])
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "wc2026_simulation.csv")
    print(f"\nFull table saved to {out / 'wc2026_simulation.csv'}")


if __name__ == "__main__":
    main()
