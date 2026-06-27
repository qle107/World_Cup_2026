"""Generate a readable match report from a prediction."""
from __future__ import annotations

import pandas as pd


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def generate_match_report(
    prediction: dict,
    reasons: list[str] | None = None,
    scorers_home: pd.DataFrame | None = None,
    scorers_away: pd.DataFrame | None = None,
) -> str:
    """Return a Markdown match report."""
    p = prediction
    home, away = p["home_team"], p["away_team"]
    prob, eg, score = p["prob"], p["expected_goals"], p["predicted_score"]

    lines = [
        f"# {home} vs {away}",
        "",
        f"Win probability: {home} {_pct(prob['home'])}, draw {_pct(prob['draw'])}, {away} {_pct(prob['away'])}",
        f"Expected goals: {home} {eg['home']:.2f} - {eg['away']:.2f} {away}",
        f"Most likely score: {home} {score['home']}-{score['away']} {away}",
        f"Clean sheet: {home} {_pct(p['clean_sheet']['home'])}, {away} {_pct(p['clean_sheet']['away'])}",
        f"Both teams to score: {_pct(p['btts'])}; over 2.5 goals: {_pct(p['over_2_5'])}",
        f"Prediction confidence: {p['confidence']}%",
    ]

    if p["warnings"]:
        lines += ["", "## Warnings"]
        lines += [f"- {w}" for w in p["warnings"]]

    if reasons:
        lines += ["", "## Top reasons"]
        lines += [f"- {r}" for r in reasons]

    for label, scorers in ((home, scorers_home), (away, scorers_away)):
        if scorers is not None and len(scorers):
            lines += ["", f"## Likely scorers: {label}"]
            for _, r in scorers.iterrows():
                lines.append(f"- {r['Player']}: {r['Chance to score']} to score (expected goals {r['Expected goals']:.2f})")

    return "\n".join(lines)
