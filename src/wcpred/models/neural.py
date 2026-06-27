"""Lineup-aware neural forecaster: player embeddings on an Elo anchor.

International data is scarce (a few hundred matches with lineups), so a free
neural net on raw lineups would overfit and decalibrate. This model is built the
other way round:

    logits = log(Elo prior)  +  player_residual

The Elo prior is the project's calibrated baseline. The network only learns a
*residual* from the two starting elevens, and that residual is heavily
regularised (small embeddings, weight decay, dropout). Consequences that matter
for a calibration objective:

  * an unseen player (e.g. a 2026 debutant absent from the training data) maps to
    the zero pad embedding, contributes nothing, and the forecast falls back to
    the Elo prior, never to noise;
  * with the residual regularised toward zero the model degrades gracefully to
    Elo, so it cannot be much worse than the baseline;
  * players move the prediction only where they carry signal orthogonal to team
    strength, which is the whole point of adding lineups.

Temperature scaling is applied post-hoc (see scripts/train_neural.py) so the
top-line probabilities stay calibrated.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

XI_SIZE = 11
UNKNOWN = 0  # reserved embedding index for pad / unseen players


def build_player_vocab(home_xi: list[str], away_xi: list[str]) -> dict[int, int]:
    """Map StatsBomb player ids to contiguous indices 1..N (0 = unknown/pad)."""
    ids: set[int] = set()
    for col in (home_xi, away_xi):
        for xi in col:
            ids.update(int(p) for p in str(xi).split(";") if p)
    return {pid: i + 1 for i, pid in enumerate(sorted(ids))}


def xi_to_indices(xi: str, vocab: dict[int, int]) -> list[int]:
    """A semicolon player-id string to a fixed-length index list (pad with 0)."""
    idx = [vocab.get(int(p), UNKNOWN) for p in str(xi).split(";") if p]
    idx = idx[:XI_SIZE]
    return idx + [UNKNOWN] * (XI_SIZE - len(idx))


class LineupNet(nn.Module):
    """Elo prior plus a regularised, lineup-driven residual."""

    def __init__(self, n_players: int, emb_dim: int = 8, hidden: int = 24, dropout: float = 0.3) -> None:
        super().__init__()
        # padding_idx keeps the unknown/pad row pinned at zero throughout training.
        self.emb = nn.Embedding(n_players + 1, emb_dim, padding_idx=UNKNOWN)
        nn.init.normal_(self.emb.weight, std=0.05)
        with torch.no_grad():
            self.emb.weight[UNKNOWN].zero_()
        self.drop = nn.Dropout(dropout)
        self.residual = nn.Sequential(
            nn.Linear(2 * emb_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 3),
        )
        # Start the residual at ~0 so the model begins exactly at the Elo prior.
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.register_buffer("temperature", torch.ones(1))

    def _pool(self, idx: torch.Tensor) -> torch.Tensor:
        """Masked mean of a team's XI embeddings (permutation invariant)."""
        e = self.emb(idx)                       # (B, 11, D)
        mask = (idx != UNKNOWN).unsqueeze(-1).float()
        summed = (e * mask).sum(dim=1)
        count = mask.sum(dim=1).clamp(min=1.0)
        return self.drop(summed / count)        # (B, D)

    def forward(self, home_idx: torch.Tensor, away_idx: torch.Tensor, log_prior: torch.Tensor) -> torch.Tensor:
        home = self._pool(home_idx)
        away = self._pool(away_idx)
        residual = self.residual(torch.cat([home, away], dim=-1))
        return (log_prior + residual) / self.temperature

    @torch.no_grad()
    def predict_proba(self, home_idx: torch.Tensor, away_idx: torch.Tensor, log_prior: torch.Tensor) -> np.ndarray:
        self.eval()
        return torch.softmax(self.forward(home_idx, away_idx, log_prior), dim=-1).cpu().numpy()
