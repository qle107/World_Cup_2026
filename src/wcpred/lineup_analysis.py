"""Lineup scoring on top of the trained neural forecaster.

The neural model (``models/neural_lineup.pt``) learns a player-embedding residual on
an Elo anchor. This module reuses those learned embeddings to answer three questions
the raw model does not expose directly:

  * **Lineup prediction** - given the two announced starting XIs and the current Elo
    prior, what does the lineup-aware model forecast (vs the Elo baseline)?
  * **Team lineup score** - how much does *this specific XI* move the team's win
    probability relative to a generic/unknown XI (the residual lift)?
  * **Per-player score** - each starter's leave-one-out marginal contribution to their
    own team's win probability, in the context of this match.

Players are matched from free-text names onto StatsBomb ids via ``players.csv``; anyone
unseen maps to the pad embedding and contributes nothing (the forecast falls back to
Elo), exactly as in training. Nothing here retrains; it is pure inference + attribution.

Note on tactics: the model pools each XI by a *masked mean*, so it is permutation- and
formation-invariant. Formation is reported as context (and can gate a future positional
model), but it does not move the current model's numbers - see ``analyze_lineup``.
"""
from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import load_groups, resolve_path
from .features.elo import EloModel, elo_expected, elo_probabilities
from .models.neural import UNKNOWN, XI_SIZE, LineupNet, xi_to_indices

_OUTCOME_KEYS = ("home", "draw", "away")


# --------------------------------------------------------------------------- names
def normalize_person(name: str) -> str:
    """Accent-folded, lowercased, whitespace-collapsed name for matching."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.lower().split())


def build_name_index(players: pd.DataFrame) -> list[tuple[int, frozenset]]:
    """Per-player normalized token sets, for subset matching.

    Football names are messy (Spanish/Portuguese order puts the family name in the
    middle: 'Lionel Andrés Messi Cuccittini'), so surname-position heuristics fail.
    Instead we match a query's tokens as a *subset* of a player's tokens, which finds
    'Messi', 'Di Maria', 'Vinicius Junior' etc. regardless of position.
    """
    return [(int(pid), frozenset(normalize_person(raw).split()))
            for pid, raw in zip(players["player_id"], players["player_name"])]


def resolve_player(name: str, index: list[tuple[int, frozenset]]) -> tuple[int | None, str]:
    """Resolve one free-text name to a player id by token-subset match.

    Returns (id, status): 'exact' (whole name matched a player uniquely),
    'matched' (a unique partial/surname match), 'ambiguous' (>1 candidate, first
    used), or 'unknown' (no candidate).
    """
    q = frozenset(normalize_person(name).split())
    if not q:
        return None, "unknown"
    cands = [(pid, toks) for pid, toks in index if q <= toks]
    if not cands:
        return None, "unknown"
    cands.sort(key=lambda x: len(x[1]))         # fewest extra tokens = most specific
    fewest = len(cands[0][1])
    top = [pid for pid, toks in cands if len(toks) == fewest]
    if len(top) > 1:
        return top[0], "ambiguous"
    return cands[0][0], ("exact" if fewest == len(q) else "matched")


def resolve_xi(names: list[str], index: list[tuple[int, frozenset]],
               id_to_name: dict[int, str]) -> list[dict]:
    """Resolve a list of names into rows with id, matched dataset name, and status."""
    rows = []
    for n in names:
        pid, status = resolve_player(n, index)
        rows.append({
            "input": n,
            "player_id": pid,
            "matched": id_to_name.get(pid, "") if pid else "",
            "status": status,
        })
    return rows


# --------------------------------------------------------------------------- model
def load_neural(cfg: dict) -> tuple[LineupNet, dict[int, int]]:
    """Load the trained lineup model and its vocab from models/neural_lineup.pt."""
    path = resolve_path(cfg, "models") / "neural_lineup.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python scripts/train_neural.py` first.")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    vocab = {int(k): int(v) for k, v in ckpt["vocab"].items()}
    model = LineupNet(n_players=len(vocab), emb_dim=int(ckpt["emb_dim"]), hidden=int(ckpt["hidden"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, vocab


def load_players(cfg: dict) -> pd.DataFrame:
    path = resolve_path(cfg, cfg["data"]["processed_dir"]) / "players.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python -m wcpred.data.statsbomb` first.")
    return pd.read_csv(path)


def _ids_to_idx(ids: list[int | None], vocab: dict[int, int]) -> list[int]:
    idx = [vocab.get(int(p), UNKNOWN) if p is not None else UNKNOWN for p in ids]
    idx = idx[:XI_SIZE]
    return idx + [UNKNOWN] * (XI_SIZE - len(idx))


def _predict(model: LineupNet, vocab: dict, home_ids: list, away_ids: list, prior: tuple) -> np.ndarray:
    h = torch.tensor([_ids_to_idx(home_ids, vocab)], dtype=torch.long)
    a = torch.tensor([_ids_to_idx(away_ids, vocab)], dtype=torch.long)
    lp = torch.log(torch.clamp(torch.tensor([prior], dtype=torch.float32), 1e-6, 1.0))
    return model.predict_proba(h, a, lp)[0]


# ----------------------------------------------------------------------------- elo
def latest_ratings(cfg: dict) -> dict[str, float]:
    """Current Elo rating per team, from running the engine over all played matches."""
    matches = pd.read_csv(resolve_path(cfg, cfg["data"]["processed_dir"]) / "matches.csv")
    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
    matches = matches.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    elo = EloModel(
        initial=cfg["elo"]["initial_rating"],
        k_factor=cfg["elo"]["k_factor"],
        home_advantage=cfg["elo"]["home_advantage"],
        tournament_weights=cfg["elo"]["tournament_weights"],
    )
    _, ratings = elo.run(matches)
    return ratings


def elo_prior(cfg: dict, home: str, away: str, neutral: bool = True,
              ratings: dict | None = None) -> tuple[float, float, float]:
    ratings = ratings if ratings is not None else latest_ratings(cfg)
    init = cfg["elo"]["initial_rating"]
    rh, ra = ratings.get(home, init), ratings.get(away, init)
    hfa = 0.0 if neutral else cfg["elo"]["home_advantage"]
    e = elo_expected(rh, ra, hfa)
    return elo_probabilities(e, draw_max=cfg["elo"].get("draw_max", 0.32))


# ------------------------------------------------------------------------- scoring
def score_lineup(model: LineupNet, vocab: dict, home_ids: list, away_ids: list,
                 prior: tuple, home_names: list[str], away_names: list[str]) -> dict:
    """Predict with the XIs and attribute the change to each side and each player.

    Team lift = lineup-adjusted win prob minus the Elo prior for that side.
    Player score = leave-one-out drop in the player's own team's win probability
    (positive => the player raises their team's win chance in this matchup).
    """
    adjusted = _predict(model, vocab, home_ids, away_ids, prior)

    def loo(side_ids: list, idx: int, is_home: bool) -> float:
        swapped = list(side_ids)
        swapped[idx] = None  # drop to pad
        probs = _predict(model, vocab, swapped, away_ids, prior) if is_home \
            else _predict(model, vocab, home_ids, swapped, prior)
        win_full = adjusted[0] if is_home else adjusted[2]
        win_loo = probs[0] if is_home else probs[2]
        return float(win_full - win_loo)

    home_players, away_players = [], []
    for i, (pid, nm) in enumerate(zip(home_ids, home_names)):
        known = pid is not None and int(pid) in vocab
        home_players.append({"player": nm, "player_id": pid, "known": known,
                             "score": loo(home_ids, i, True) if known else 0.0})
    for i, (pid, nm) in enumerate(zip(away_ids, away_names)):
        known = pid is not None and int(pid) in vocab
        away_players.append({"player": nm, "player_id": pid, "known": known,
                             "score": loo(away_ids, i, False) if known else 0.0})

    return {
        "prior": dict(zip(_OUTCOME_KEYS, [float(x) for x in prior])),
        "adjusted": dict(zip(_OUTCOME_KEYS, [float(x) for x in adjusted])),
        "home_lift": float(adjusted[0] - prior[0]),
        "away_lift": float(adjusted[2] - prior[2]),
        "home_players": sorted(home_players, key=lambda r: r["score"], reverse=True),
        "away_players": sorted(away_players, key=lambda r: r["score"], reverse=True),
    }


def player_ratings_table(model: LineupNet, vocab: dict, id_to_name: dict[int, str]) -> pd.DataFrame:
    """Global, opponent-neutral player rating from the learned embeddings.

    Each player is dropped into an otherwise-unknown XI against an unknown XI at an
    even prior; the rating is the win-probability lift they create on their own. This
    isolates the embedding's learned effect, comparable across players. It is a model
    attribution, not a scouting metric - read it as 'how the model values this player'.
    """
    even = (0.34, 0.32, 0.34)
    base = _predict(model, vocab, [None] * XI_SIZE, [None] * XI_SIZE, even)[0]
    rows = []
    for pid in vocab:
        probs = _predict(model, vocab, [pid] + [None] * (XI_SIZE - 1), [None] * XI_SIZE, even)
        rows.append({"player_id": pid, "player": id_to_name.get(pid, str(pid)),
                     "rating": float(probs[0] - base)})
    df = pd.DataFrame(rows).sort_values("rating", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df


def analyze_lineup(cfg: dict, home: str, away: str, home_names: list[str], away_names: list[str],
                   neutral: bool = True, formation_home: str | None = None,
                   formation_away: str | None = None) -> dict:
    """End-to-end: resolve names, build the Elo prior, predict and score the lineups."""
    model, vocab = load_neural(cfg)
    players = load_players(cfg)
    id_to_name = dict(zip(players["player_id"].astype(int), players["player_name"]))
    index = build_name_index(players)

    home_res = resolve_xi(home_names, index, id_to_name)
    away_res = resolve_xi(away_names, index, id_to_name)
    home_ids = [r["player_id"] for r in home_res]
    away_ids = [r["player_id"] for r in away_res]

    prior = elo_prior(cfg, home, away, neutral)
    scored = score_lineup(model, vocab, home_ids, away_ids, prior,
                          [r["input"] for r in home_res], [r["input"] for r in away_res])

    n_known = sum(1 for r in home_res + away_res if r["player_id"] and int(r["player_id"]) in vocab)
    return {
        "home_team": home, "away_team": away, "neutral": neutral,
        "formation": {"home": formation_home, "away": formation_away},
        "resolution": {"home": home_res, "away": away_res},
        "coverage": n_known / (2 * XI_SIZE),
        **scored,
    }
