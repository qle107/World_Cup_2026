"""Monte Carlo simulation of the 48-team tournament.

Group matches are sampled as full scorelines from the goal model (needed for
goal-difference tie-breaks); knockout matches are resolved from the goal model's
win/draw/win probabilities, with draws decided by a strength-weighted shootout.

The round of 32 is filled by seeding the 32 qualifiers (12 group winners, 12
runners-up, 8 best third-placed teams) by group performance into a standard
single-elimination bracket. This is a faithful model of each team's *path
difficulty* but does not reproduce FIFA's exact slot-allocation table for
third-placed teams; see docs/methodology.md.

Host nations get the home-advantage term in group matches; knockout matches are
treated as neutral.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from ..data.names import resolve_against_known
from ..models.poisson import markets_from_matrix

_SIZE_TO_LEVEL = {16: 1, 8: 2, 4: 3, 2: 4, 1: 5}  # survivors after a round -> level
_LEVEL_NAMES = ["P_qualify", "P_R16", "P_QF", "P_SF", "P_final", "P_win"]

# Fixed round-of-32 bracket by group position (W = group winner, R = runner-up,
# T0..T7 = the eight best third-placed teams). Winners are paired with another
# group's runner-up or a third-placed team, spread across the two halves. This is
# determined by where teams finish, not by their strength, so the favourite does
# not get an artificially easy path. It is a strength-neutral stand-in for FIFA's
# exact slot table (see docs/methodology.md).
_BRACKET = [
    ("WA", "RB"), ("WI", "T0"), ("WC", "RD"), ("WK", "T2"),
    ("WE", "RF"), ("RA", "T4"), ("WG", "RH"), ("RK", "T6"),
    ("WB", "RC"), ("WJ", "T1"), ("WD", "RE"), ("WL", "T3"),
    ("WF", "RG"), ("RJ", "T5"), ("WH", "RI"), ("RL", "T7"),
]


def bracket_order(n: int) -> list[int]:
    """Standard single-elimination seed order so seeds 1 and 2 can only meet in
    the final (e.g. 1 plays 32, 2 plays 31, ...)."""
    order = [1]
    while len(order) < n:
        m = len(order) * 2
        nxt: list[int] = []
        for seed in order:
            nxt.append(seed)
            nxt.append(m + 1 - seed)
        order = nxt
    return order


class TournamentSimulator:
    def __init__(self, goal_model, groups, host_teams=None, max_goals=8, seed=42) -> None:
        self.gm = goal_model
        self.groups = {g: [self._resolve(t) for t in teams] for g, teams in groups.items()}
        self.host = {self._resolve(t) for t in (host_teams or [])}
        self.max_goals = max_goals
        self.rng = np.random.default_rng(seed)
        self._ko_cache: dict[tuple[str, str], tuple[float, float, float]] = {}
        self.group_fixtures: dict[str, list] = {}

    def _resolve(self, team: str) -> str:
        return resolve_against_known(team, self.gm.modeled_teams_) or team

    def _venue(self, a: str, b: str) -> tuple[str, str, bool]:
        """Return (home, away, neutral). A host plays at home; otherwise neutral."""
        a_host, b_host = a in self.host, b in self.host
        if a_host and not b_host:
            return a, b, False
        if b_host and not a_host:
            return b, a, False
        return a, b, True

    def _sample_scores(self, home: str, away: str, neutral: bool, n: int):
        matrix = self.gm.score_matrix(home, away, neutral)
        flat = matrix.ravel()
        flat = flat / flat.sum()
        idx = self.rng.choice(flat.size, size=n, p=flat)
        hg, ag = np.unravel_index(idx, matrix.shape)
        return hg, ag

    def _prepare_groups(self, n: int) -> None:
        self.group_fixtures = {}
        for g, teams in self.groups.items():
            fixtures = []
            for i in range(len(teams)):
                for j in range(i + 1, len(teams)):
                    x, y = teams[i], teams[j]
                    home, away, neutral = self._venue(x, y)
                    hg, ag = self._sample_scores(home, away, neutral, n)
                    gx, gy = (hg, ag) if home == x else (ag, hg)
                    fixtures.append((x, y, gx, gy))
            self.group_fixtures[g] = fixtures

    def _group_standings(self, g: str, sim: int):
        teams = self.groups[g]
        pts = defaultdict(int)
        gd = defaultdict(int)
        gf = defaultdict(int)
        for x, y, gx, gy in self.group_fixtures[g]:
            a, b = int(gx[sim]), int(gy[sim])
            gf[x] += a
            gf[y] += b
            gd[x] += a - b
            gd[y] += b - a
            if a > b:
                pts[x] += 3
            elif a < b:
                pts[y] += 3
            else:
                pts[x] += 1
                pts[y] += 1
        order = sorted(teams, key=lambda t: (pts[t], gd[t], gf[t], self.rng.random()), reverse=True)
        stats = {t: (pts[t], gd[t], gf[t]) for t in teams}
        return order, stats

    def _qualifiers(self, sim: int):
        winners: dict[str, str] = {}
        runners: dict[str, str] = {}
        thirds: list[tuple] = []
        for g in self.groups:
            order, stats = self._group_standings(g, sim)
            winners[g] = order[0]
            runners[g] = order[1]
            thirds.append((order[2], stats[order[2]]))

        def rank_key(item):
            (_, (p, d, f)) = item
            return (p, d, f, self.rng.random())

        best_thirds = [t for t, _ in sorted(thirds, key=rank_key, reverse=True)[:8]]
        return winners, runners, best_thirds

    def _ko_probs(self, a: str, b: str) -> tuple[float, float, float]:
        key = (a, b)
        if key not in self._ko_cache:
            mk = markets_from_matrix(self.gm.score_matrix(a, b, True))
            self._ko_cache[key] = (mk["p_home_win"], mk["p_draw"], mk["p_away_win"])
        return self._ko_cache[key]

    def _ko_winner(self, a: str, b: str) -> str:
        p_a, p_draw, p_b = self._ko_probs(a, b)
        r = self.rng.random()
        if r < p_a:
            return a
        if r < p_a + p_b:
            return b
        denom = p_a + p_b  # draw -> shootout, weighted by relative strength
        return a if (denom > 0 and self.rng.random() < p_a / denom) else b

    def _build_bracket(self, winners: dict, runners: dict, thirds: list) -> list[str]:
        """Fill the fixed bracket template with the teams that finished in each slot."""
        slot: dict[str, str] = {}
        for group, team in winners.items():
            slot[f"W{group}"] = team
        for group, team in runners.items():
            slot[f"R{group}"] = team
        for i, team in enumerate(thirds):
            slot[f"T{i}"] = team
        return [slot[code] for pair in _BRACKET for code in pair]

    def _knockout(self, bracket_teams: list[str]) -> dict[str, int]:
        current = list(bracket_teams)
        reached = {t: 0 for t in current}
        while len(current) > 1:
            current = [self._ko_winner(current[i], current[i + 1]) for i in range(0, len(current), 2)]
            level = _SIZE_TO_LEVEL[len(current)]
            for t in current:
                reached[t] = level
        return reached

    def run(self, n_simulations: int = 10000) -> pd.DataFrame:
        self._prepare_groups(n_simulations)
        all_teams = [t for teams in self.groups.values() for t in teams]
        furthest = {t: np.zeros(6) for t in all_teams}
        group_winner = defaultdict(int)
        runner_up = defaultdict(int)

        for sim in range(n_simulations):
            winners, runners, thirds = self._qualifiers(sim)
            for team in winners.values():
                group_winner[team] += 1
            for team in runners.values():
                runner_up[team] += 1
            bracket = self._build_bracket(winners, runners, thirds)
            for team, level in self._knockout(bracket).items():
                furthest[team][level] += 1

        rows = []
        for t in all_teams:
            cumulative = np.cumsum(furthest[t][::-1])[::-1]  # P(reach >= level k)
            row = {name: 100.0 * cumulative[k] / n_simulations for k, name in enumerate(_LEVEL_NAMES)}
            row["team"] = t
            row["P_group_winner"] = 100.0 * group_winner[t] / n_simulations
            row["P_runner_up"] = 100.0 * runner_up[t] / n_simulations
            rows.append(row)

        df = pd.DataFrame(rows).set_index("team")
        cols = ["P_group_winner", "P_runner_up"] + _LEVEL_NAMES
        return df[cols].sort_values("P_win", ascending=False).round(2)
