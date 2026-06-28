"""Betting quant helpers for the wc-quant skill.

Pure, unit-tested-by-construction functions that turn model probabilities + decimal
bookmaker odds into edges, Kelly stakes, value bets, and a bankroll backtest. No model
code here — probabilities come from wcpred's PredictionService or backtest CSV.

Conventions:
    p           model "true" probability of an outcome (0..1)
    d           decimal odds for that outcome (e.g. 2.50)
    1X2 arrays  ordered (Home, Draw, Away)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OUTCOMES = ("H", "D", "A")


def implied_prob(decimal_odds):
    """Raw implied probability of a decimal price (includes the vig)."""
    d = np.asarray(decimal_odds, dtype=float)
    return 1.0 / d


def overround(decimal_odds_1x2):
    """Bookmaker overround for a 1X2 market: sum of raw implied probs (≈1.05-1.08)."""
    return float(np.sum(implied_prob(decimal_odds_1x2)))


def devig(decimal_odds_1x2, method: str = "proportional"):
    """Strip the vig from a 1X2 market -> fair probabilities that sum to 1.

    method:
        "proportional"  q = (1/d) / overround           (simple, most common)
        "shin"          Shin (1993) insider-trade model  (slightly de-favourite-biases)
    Returns an array (qH, qD, qA).
    """
    q_raw = implied_prob(decimal_odds_1x2)
    if method == "proportional":
        return q_raw / q_raw.sum()
    if method == "shin":
        # Solve for insider fraction z, then back out fair probs.
        s = q_raw.sum()
        z = 0.0
        for _ in range(100):
            denom = np.sqrt(z**2 + 4 * (1 - z) * q_raw**2 / s)
            q = (denom - z) / (2 * (1 - z))
            z_new = (q.sum() - 1) / (q.sum() - 1 + 1e-12)  # converges toward consistency
            if abs(z_new - z) < 1e-9:
                break
            z = max(0.0, min(z_new, 0.2))
        q = q / q.sum()
        return q
    raise ValueError(f"unknown devig method: {method!r}")


def expected_value(p, d):
    """EV per 1 unit staked: p*d - 1. Positive => +EV bet."""
    return np.asarray(p, float) * np.asarray(d, float) - 1.0


def kelly_fraction(p, d, fraction: float = 0.25, cap: float = 0.05):
    """Stake as a fraction of bankroll.

    Full-Kelly f* = (p*d - 1)/(d - 1) = edge/(d-1). Scaled by `fraction` (¼-Kelly
    default), floored at 0 (no bet on -EV), capped at `cap` of bankroll per bet.
    """
    p = np.asarray(p, float)
    d = np.asarray(d, float)
    f_star = (p * d - 1.0) / (d - 1.0)
    f = np.clip(f_star * fraction, 0.0, cap)
    return f


def value_bets(model_probs_1x2, decimal_odds_1x2, devig_method: str = "proportional",
               kelly: float = 0.25):
    """One-fixture value report as a DataFrame over (H, D, A).

    Columns: model_p, market_q (vig-free), implied_raw, ev, kelly_full, stake_frac, is_value.
    is_value := model_p > market_q AND ev > 0.
    """
    p = np.asarray(model_probs_1x2, float)
    d = np.asarray(decimal_odds_1x2, float)
    q = devig(d, devig_method)
    ev = expected_value(p, d)
    f_full = np.clip((p * d - 1.0) / (d - 1.0), 0.0, None)
    stake = kelly_fraction(p, d, fraction=kelly)
    return pd.DataFrame(
        {
            "outcome": OUTCOMES,
            "model_p": p,
            "market_q": q,
            "implied_raw": implied_prob(d),
            "ev": ev,
            "kelly_full": f_full,
            "stake_frac": stake,
            "is_value": (p > q) & (ev > 0),
        }
    )


def simulate_bankroll(preds: pd.DataFrame, odds: pd.DataFrame, *, bankroll: float = 100.0,
                      kelly: float = 0.25, min_ev: float = 0.0, devig_method: str = "proportional"):
    """Walk-forward bankroll backtest over value bets.

    preds: rows with ensemble_H/D/A and y (0=H,1=D,2=A), keyed by (date, home, away)
           or already aligned row-for-row with `odds`.
    odds:  same key with odds_H/odds_D/odds_A (decimal closing odds preferred).

    Stakes ¼-Kelly on every outcome whose EV > min_ev, updates bankroll on settlement.
    Returns (ledger_df, summary_dict). summary has roi/yield, n_bets, hit_rate,
    final_bankroll, max_drawdown.
    """
    keys = ["date", "home", "away"]
    if all(k in preds.columns for k in keys) and all(k in odds.columns for k in keys):
        df = preds.merge(odds, on=keys, how="inner")
    else:  # assume already aligned
        df = pd.concat([preds.reset_index(drop=True), odds.reset_index(drop=True)], axis=1)

    bank = bankroll
    peak = bankroll
    max_dd = 0.0
    rows, total_staked, wins, n = [], 0.0, 0, 0

    for _, r in df.iterrows():
        p = np.array([r["ensemble_H"], r["ensemble_D"], r["ensemble_A"]], float)
        d = np.array([r["odds_H"], r["odds_D"], r["odds_A"]], float)
        ev = expected_value(p, d)
        stake_frac = kelly_fraction(p, d, fraction=kelly)
        y = int(r["y"]) if "y" in r else None
        for i, oc in enumerate(OUTCOMES):
            if ev[i] <= min_ev or stake_frac[i] <= 0:
                continue
            stake = stake_frac[i] * bank
            total_staked += stake
            n += 1
            won = (y == i)
            pnl = stake * (d[i] - 1.0) if won else -stake
            bank += pnl
            wins += int(won)
            peak = max(peak, bank)
            max_dd = max(max_dd, (peak - bank) / peak if peak else 0.0)
            rows.append(
                {**{k: r.get(k) for k in keys if k in r}, "outcome": oc, "model_p": p[i],
                 "odds": d[i], "ev": ev[i], "stake": stake, "won": won, "pnl": pnl,
                 "bankroll": bank}
            )

    ledger = pd.DataFrame(rows)
    summary = {
        "n_bets": n,
        "hit_rate": wins / n if n else float("nan"),
        "total_staked": total_staked,
        "profit": bank - bankroll,
        "roi_yield": (bank - bankroll) / total_staked if total_staked else float("nan"),
        "final_bankroll": bank,
        "max_drawdown": max_dd,
    }
    return ledger, summary
