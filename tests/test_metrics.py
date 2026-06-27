import numpy as np

from wcpred.evaluate import metrics as M


def test_perfect_forecast():
    probs = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    y = np.array([0, 1, 2])
    assert M.brier_score(probs, y) == 0.0
    assert M.log_loss(probs, y) < 1e-9
    assert M.accuracy(probs, y) == 1.0
    assert M.ranked_probability_score(probs, y) == 0.0


def test_uniform_logloss():
    probs = np.full((3, 3), 1 / 3)
    y = np.array([0, 1, 2])
    assert abs(M.log_loss(probs, y) - np.log(3)) < 1e-9


def test_rps_respects_order():
    y = np.array([0])  # truth is home
    close = np.array([[0.0, 1.0, 0.0]])  # predicts draw (adjacent)
    far = np.array([[0.0, 0.0, 1.0]])    # predicts away (opposite)
    assert M.ranked_probability_score(close, y) < M.ranked_probability_score(far, y)


def test_summary_keys():
    probs = np.full((4, 3), 1 / 3)
    y = np.array([0, 1, 2, 0])
    s = M.summary(probs, y)
    assert {"accuracy", "log_loss", "brier", "rps", "ece", "n"} <= set(s)
