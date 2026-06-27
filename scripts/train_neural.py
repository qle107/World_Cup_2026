"""Train and evaluate the lineup-aware neural forecaster.

    python scripts/train_neural.py

Pipeline:
  1. load the StatsBomb starting-XI table (built on demand),
  2. attach each side's pre-match Elo from the project's Elo engine and turn it
     into the calibrated Elo prior used as the model's anchor,
  3. split by time (train on 2018-2022 tournaments, test on 2024),
  4. train the residual network with weight decay and early stopping,
  5. temperature-scale on a validation slice,
  6. score the lineup model against the Elo prior on the same metrics the
     project's backtest uses (log loss, RPS, Brier, ECE, accuracy).

The honest question this answers: do starting lineups add calibrated signal on
top of team strength, on the little international data that carries lineups?
"""
from __future__ import annotations

import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from wcpred.config import load_config, resolve_path
from wcpred.evaluate.metrics import summary
from wcpred.features.elo import EloModel, elo_expected, elo_probabilities
from wcpred.models.neural import LineupNet, build_player_vocab, xi_to_indices
from wcpred.data.statsbomb import build_lineups_table

SEED = 17
TEST_FROM = "2024-01-01"   # train on 2018-2022 tournaments, test on the 2024 ones
VAL_FRAC = 0.15            # last slice of the training period, by date, for early stop + temperature


def _elo_prior(cfg: dict, lineups: pd.DataFrame) -> pd.DataFrame:
    """Attach the calibrated Elo prior P(H/D/A) to each lineup match.

    Ratings come from running the project Elo over the full results history, so
    each match's prior uses only earlier matches (leakage-free). Team strength is
    a property of the team on the date, so we look ratings up per (date, team),
    which is robust to home/away ordering differing between sources. The big
    tournaments are played at neutral venues, so the prior drops home advantage
    (this simplification hits the model and its baseline identically)."""
    matches = pd.read_csv(resolve_path(cfg, cfg["data"]["processed_dir"]) / "matches.csv")
    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
    matches = matches.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    elo = EloModel(
        initial=cfg["elo"]["initial_rating"],
        k_factor=cfg["elo"]["k_factor"],
        home_advantage=cfg["elo"]["home_advantage"],
        tournament_weights=cfg["elo"]["tournament_weights"],
    )
    elo_df, _ = elo.run(matches)
    rating = {}
    for r in elo_df.itertuples(index=False):
        d = r.date.strftime("%Y-%m-%d")
        rating[(d, r.home_team)] = r.elo_home_pre
        rating[(d, r.away_team)] = r.elo_away_pre

    priors, keep = [], []
    for r in lineups.itertuples(index=False):
        rh = rating.get((r.date, r.home_team))
        ra = rating.get((r.date, r.away_team))
        if rh is None or ra is None:
            keep.append(False)
            continue
        e_home = elo_expected(rh, ra, 0.0)  # neutral venue
        priors.append(elo_probabilities(e_home, draw_max=cfg["elo"].get("draw_max", 0.32)))
        keep.append(True)
    out = lineups[keep].reset_index(drop=True)
    out[["p_home", "p_draw", "p_away"]] = np.array(priors)
    return out


def _tensors(df: pd.DataFrame, vocab: dict) -> tuple:
    home = torch.tensor([xi_to_indices(x, vocab) for x in df["home_xi"]], dtype=torch.long)
    away = torch.tensor([xi_to_indices(x, vocab) for x in df["away_xi"]], dtype=torch.long)
    prior = df[["p_home", "p_draw", "p_away"]].to_numpy()
    log_prior = torch.tensor(np.log(np.clip(prior, 1e-6, 1.0)), dtype=torch.float32)
    y = torch.tensor(df["outcome"].to_numpy(), dtype=torch.long)
    return home, away, log_prior, y


def _coverage(df: pd.DataFrame, vocab: dict) -> float:
    """Share of test starting-XI slots whose player was seen in training."""
    slots = known = 0
    for col in ("home_xi", "away_xi"):
        for xi in df[col]:
            ids = [int(p) for p in str(xi).split(";") if p]
            slots += len(ids)
            known += sum(1 for p in ids if p in vocab)
    return known / max(slots, 1)


def _fit(train: pd.DataFrame, val: pd.DataFrame, vocab: dict, seed: int = SEED) -> LineupNet:
    """Train the residual net with early stopping, then temperature-scale on val."""
    torch.manual_seed(seed)
    h_tr, a_tr, lp_tr, y_tr = _tensors(train, vocab)
    h_va, a_va, lp_va, y_va = _tensors(val, vocab)

    model = LineupNet(n_players=len(vocab), emb_dim=8, hidden=24, dropout=0.3)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    best_val, best_state, patience, wait = float("inf"), None, 30, 0
    for _ in range(300):
        model.train()
        opt.zero_grad()
        loss_fn(model(h_tr, a_tr, lp_tr), y_tr).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(h_va, a_va, lp_va), y_va).item()
        if vloss < best_val - 1e-4:
            best_val, best_state, wait = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    # temperature scaling (one parameter) on the validation slice
    model.eval()
    with torch.no_grad():
        val_logits = model(h_va, a_va, lp_va) * model.temperature
    log_T = torch.zeros(1, requires_grad=True)
    opt_t = torch.optim.LBFGS([log_T], lr=0.1, max_iter=60)
    tloss = nn.CrossEntropyLoss()

    def _closure():
        opt_t.zero_grad()
        l = tloss(val_logits / log_T.exp(), y_va)
        l.backward()
        return l
    opt_t.step(_closure)
    model.temperature.fill_(float(log_T.exp().item()))
    return model


def _row(name: str, probs: np.ndarray, y: np.ndarray) -> str:
    s = summary(probs, y)
    return (f"  {name:<16} acc {s['accuracy']:.3f}  logloss {s['log_loss']:.4f}  "
            f"brier {s['brier']:.4f}  rps {s['rps']:.4f}  ece {s['ece']:.4f}")


def _split_trainval(df: pd.DataFrame) -> tuple:
    cut = int(len(df) * (1 - VAL_FRAC))
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)


def run_single(cfg: dict, data: pd.DataFrame) -> None:
    """Deployment-realistic split: train on 2018-2022, test on the 2024 tournaments."""
    test = data[data["date"] >= TEST_FROM].reset_index(drop=True)
    train, val = _split_trainval(data[data["date"] < TEST_FROM].reset_index(drop=True))
    vocab = build_player_vocab(list(train["home_xi"]), list(train["away_xi"]))
    print(f"matches: train {len(train)}  val {len(val)}  test {len(test)}  | "
          f"players(train) {len(vocab)}  | test-XI coverage {_coverage(test, vocab):.0%}")

    model = _fit(train, val, vocab)
    print(f"temperature: {model.temperature.item():.3f}")
    h_te, a_te, lp_te, _ = _tensors(test, vocab)
    elo_te = test[["p_home", "p_draw", "p_away"]].to_numpy()
    net_te = model.predict_proba(h_te, a_te, lp_te)
    y = test["outcome"].to_numpy()
    print(f"\n=== Temporal test (2024 tournaments, n={len(test)}) ===")
    print(_row("Elo prior", elo_te, y))
    print(_row("Lineup net", net_te, y))

    out = resolve_path(cfg, "models") / "neural_lineup.pt"
    torch.save({"state_dict": model.state_dict(), "vocab": vocab, "emb_dim": 8, "hidden": 24}, out)
    print(f"\nSaved {out.relative_to(_ROOT)}")


def run_cv(data: pd.DataFrame) -> None:
    """Leave-one-tournament-out: every match is predicted once, out of fold.

    A signal-robustness check (it trains on other tournaments to predict the held
    out one), pooled over all 262 matches so the comparison is not at the mercy of
    a single 59-match split."""
    elo_all, net_all, y_all = [], [], []
    print("\n=== Leave-one-tournament-out (pooled out-of-fold) ===")
    for held in data["competition"].unique():
        test = data[data["competition"] == held].reset_index(drop=True)
        train, val = _split_trainval(data[data["competition"] != held].sort_values("date").reset_index(drop=True))
        vocab = build_player_vocab(list(train["home_xi"]), list(train["away_xi"]))
        model = _fit(train, val, vocab)
        h, a, lp, _ = _tensors(test, vocab)
        net = model.predict_proba(h, a, lp)
        elo = test[["p_home", "p_draw", "p_away"]].to_numpy()
        y = test["outcome"].to_numpy()
        d = summary(elo, y)["log_loss"] - summary(net, y)["log_loss"]
        print(f"  {held:<22} n={len(test):<3} cov {_coverage(test, vocab):.0%}  "
              f"logloss Elo {summary(elo, y)['log_loss']:.3f} -> net {summary(net, y)['log_loss']:.3f}  ({d:+.3f})")
        elo_all.append(elo); net_all.append(net); y_all.append(y)

    elo_all = np.vstack(elo_all); net_all = np.vstack(net_all); y_all = np.concatenate(y_all)
    print(f"\n  Pooled (n={len(y_all)}):")
    print(_row("Elo prior", elo_all, y_all))
    print(_row("Lineup net", net_all, y_all))
    dll = summary(elo_all, y_all)["log_loss"] - summary(net_all, y_all)["log_loss"]
    print(f"\n  Pooled log-loss improvement from lineups: {dll:+.4f}")


def main() -> int:
    np.random.seed(SEED)
    cfg = load_config()
    path = resolve_path(cfg, cfg["data"]["processed_dir"]) / "lineups.csv"
    lineups = pd.read_csv(path) if path.exists() else build_lineups_table(cfg)
    data = _elo_prior(cfg, lineups).sort_values("date").reset_index(drop=True)

    run_single(cfg, data)
    if "--cv" in sys.argv:
        run_cv(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
