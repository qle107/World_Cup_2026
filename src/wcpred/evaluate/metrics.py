"""Probabilistic evaluation metrics for 3-way (H/D/A) forecasts.

All functions take ``probs`` shaped (n, 3) with columns [P(home), P(draw),
P(away)] and integer ``y`` in {0, 1, 2}. Lower is better for log loss, Brier,
and RPS; higher is better for accuracy.
"""
from __future__ import annotations

import numpy as np


def _one_hot(y: np.ndarray) -> np.ndarray:
    out = np.zeros((len(y), 3))
    out[np.arange(len(y)), y] = 1.0
    return out


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    return float((np.argmax(probs, axis=1) == y).mean())


def log_loss(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs, 1e-15, 1.0)
    return float(-np.log(p[np.arange(len(y)), y]).mean())


def brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    """Multiclass Brier score: mean squared error against the one-hot outcome."""
    return float(((probs - _one_hot(y)) ** 2).sum(axis=1).mean())


def ranked_probability_score(probs: np.ndarray, y: np.ndarray) -> float:
    """RPS for ordered outcomes (home < draw < away). Rewards being close on the
    ordinal scale, which suits football results."""
    cum_p = np.cumsum(probs, axis=1)
    cum_o = np.cumsum(_one_hot(y), axis=1)
    return float(((cum_p[:, :-1] - cum_o[:, :-1]) ** 2).sum(axis=1).mean())


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """ECE on the top predicted class: gap between confidence and accuracy."""
    confidence = probs.max(axis=1)
    predicted = np.argmax(probs, axis=1)
    correct = (predicted == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def calibration_bins(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict:
    """Per-bin confidence vs accuracy for a reliability plot."""
    confidence = probs.max(axis=1)
    predicted = np.argmax(probs, axis=1)
    correct = (predicted == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    conf, acc, count = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            conf.append(float(confidence[mask].mean()))
            acc.append(float(correct[mask].mean()))
            count.append(int(mask.sum()))
    return {"confidence": conf, "accuracy": acc, "count": count}


def summary(probs: np.ndarray, y: np.ndarray) -> dict:
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y, dtype=int)
    return {
        "n": int(len(y)),
        "accuracy": accuracy(probs, y),
        "log_loss": log_loss(probs, y),
        "brier": brier_score(probs, y),
        "rps": ranked_probability_score(probs, y),
        "ece": expected_calibration_error(probs, y),
    }
