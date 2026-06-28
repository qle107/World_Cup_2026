"""Prototype: market-value lineup model vs the Elo baseline.

Hypothesis: a lineup's quality is captured by the aggregate Transfermarkt market value
of its eleven, so the *value differential* between the two XIs should sharpen the Elo
prior - with a single fitted parameter instead of 1000+ player embeddings.

Model:
    value_score(XI) = mean over the 11 of log10(market_value), missing -> log10(floor)
    vdiff           = value_score(home) - value_score(away)
    e_adj           = sigmoid( logit(e_home_elo) + beta * vdiff )
    P(H/D/A)        = elo_probabilities(e_adj)
``beta`` is fit by minimizing training log loss (1-D search). beta=0 reproduces Elo.

Evaluated leave-one-tournament-out, same metrics as the neural model, so the two
approaches are directly comparable.

    python scripts/train_value.py            # fetches values if not cached, runs CV

Caveat: market values are *current*, so older tournaments are judged by present-day
prices (anachronistic). The 2024 fold is the fairest read; the live payoff is WC2026.
"""
from __future__ import annotations

import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import json

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from wcpred.config import load_config, resolve_path
from wcpred.data.market_values import asof_value_lookup, build_value_history
from wcpred.data.statsbomb import build_lineups_table
from wcpred.evaluate.metrics import summary
from wcpred.features.elo import EloModel, elo_expected, elo_probabilities


def _attach_elo_prior(cfg: dict, lineups: pd.DataFrame) -> pd.DataFrame:
    """Attach leakage-free Elo P(H/D/A) per match, looked up by (date, team)."""
    matches = pd.read_csv(resolve_path(cfg, cfg["data"]["processed_dir"]) / "matches.csv")
    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
    matches = matches.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    elo = EloModel(
        initial=cfg["elo"]["initial_rating"], k_factor=cfg["elo"]["k_factor"],
        home_advantage=cfg["elo"]["home_advantage"], tournament_weights=cfg["elo"]["tournament_weights"],
    )
    elo_df, _ = elo.run(matches)
    rating = {}
    for r in elo_df.itertuples(index=False):
        d = r.date.strftime("%Y-%m-%d")
        rating[(d, r.home_team)] = r.elo_home_pre
        rating[(d, r.away_team)] = r.elo_away_pre

    draw_max = cfg["elo"].get("draw_max", 0.32)
    priors, keep = [], []
    for r in lineups.itertuples(index=False):
        rh, ra = rating.get((r.date, r.home_team)), rating.get((r.date, r.away_team))
        if rh is None or ra is None:
            keep.append(False)
            continue
        priors.append(elo_probabilities(elo_expected(rh, ra, 0.0), draw_max=draw_max))
        keep.append(True)
    out = lineups[keep].reset_index(drop=True)
    out[["p_home", "p_draw", "p_away"]] = np.array(priors)
    return out


def _value_score(xi: str, lookup, date: str, log_floor: float) -> float:
    """Mean log10 of each starter's value *as of the match date* (missing -> floor)."""
    ids = [int(p) for p in str(xi).split(";") if p]
    if not ids:
        return log_floor
    vals = []
    for i in ids:
        v = lookup(i, date)
        vals.append(np.log10(v) if v else log_floor)
    return float(np.mean(vals))


def _coverage(xi: str, lookup, date: str) -> tuple[int, int]:
    ids = [int(p) for p in str(xi).split(";") if p]
    return sum(1 for i in ids if lookup(i, date) is not None), len(ids)


def _predict(df: pd.DataFrame, beta: float, draw_max: float) -> np.ndarray:
    e_home = (df["p_home"] + 0.5 * df["p_draw"]).to_numpy()
    e_home = np.clip(e_home, 1e-4, 1 - 1e-4)
    logit = np.log(e_home / (1 - e_home))
    e_adj = 1.0 / (1.0 + np.exp(-(logit + beta * df["vdiff"].to_numpy())))
    return np.array([elo_probabilities(e, draw_max=draw_max) for e in e_adj])


def _fit_beta(train: pd.DataFrame, draw_max: float) -> float:
    """1-D search for the beta that minimises training log loss."""
    y = train["outcome"].to_numpy()
    best_b, best_l = 0.0, summary(_predict(train, 0.0, draw_max), y)["log_loss"]
    for b in np.linspace(-0.5, 3.0, 71):
        ll = summary(_predict(train, b, draw_max), y)["log_loss"]
        if ll < best_l:
            best_b, best_l = float(b), ll
    return best_b


def _row(name: str, probs: np.ndarray, y: np.ndarray) -> str:
    s = summary(probs, y)
    return (f"  {name:<16} acc {s['accuracy']:.3f}  logloss {s['log_loss']:.4f}  "
            f"brier {s['brier']:.4f}  rps {s['rps']:.4f}  ece {s['ece']:.4f}")


def main() -> int:
    cfg = load_config()
    draw_max = cfg["elo"].get("draw_max", 0.32)

    # data: lineups + elo prior + market values
    lpath = resolve_path(cfg, cfg["data"]["processed_dir"]) / "lineups.csv"
    lineups = pd.read_csv(lpath) if lpath.exists() else build_lineups_table(cfg)
    data = _attach_elo_prior(cfg, lineups).sort_values("date").reset_index(drop=True)

    build_value_history(cfg)  # resolve players -> TM ids and pull value history (cached)
    lookup, floor = asof_value_lookup(cfg)
    log_floor = float(np.log10(floor))
    print(f"as-of-date market values: floor €{floor/1e6:.1f}m")

    data["vdiff"] = [
        _value_score(h, lookup, d, log_floor) - _value_score(a, lookup, d, log_floor)
        for h, a, d in zip(data["home_xi"], data["away_xi"], data["date"])
    ]

    # leave-one-tournament-out
    elo_all, val_all, y_all = [], [], []
    print("\n=== Leave-one-tournament-out (pooled out-of-fold) ===")
    for held in data["competition"].unique():
        test = data[data["competition"] == held].reset_index(drop=True)
        train = data[data["competition"] != held].reset_index(drop=True)
        beta = _fit_beta(train, draw_max)
        elo = test[["p_home", "p_draw", "p_away"]].to_numpy()
        val = _predict(test, beta, draw_max)
        y = test["outcome"].to_numpy()
        known = slots = 0
        for r in test.itertuples(index=False):
            for xi in (r.home_xi, r.away_xi):
                k, s = _coverage(xi, lookup, r.date)
                known += k
                slots += s
        d = summary(elo, y)["log_loss"] - summary(val, y)["log_loss"]
        print(f"  {held:<22} n={len(test):<3} cov {known/max(slots,1):.0%}  beta {beta:+.2f}  "
              f"logloss Elo {summary(elo, y)['log_loss']:.3f} -> val {summary(val, y)['log_loss']:.3f}  ({d:+.3f})")
        elo_all.append(elo); val_all.append(val); y_all.append(y)

    elo_all = np.vstack(elo_all); val_all = np.vstack(val_all); y_all = np.concatenate(y_all)
    print(f"\n  Pooled (n={len(y_all)}):")
    print(_row("Elo prior", elo_all, y_all))
    print(_row("Value model", val_all, y_all))
    dll = summary(elo_all, y_all)["log_loss"] - summary(val_all, y_all)["log_loss"]
    print(f"\n  Pooled log-loss improvement from market value: {dll:+.4f}")

    beta_full = _fit_beta(data, draw_max)
    out = resolve_path(cfg, "models") / "value_lineup.json"
    out.write_text(json.dumps({"beta": beta_full, "draw_max": draw_max, "floor_eur": floor}, indent=2))
    print(f"\nFit beta (all data) {beta_full:+.3f}; saved {out.relative_to(_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
