import numpy as np

from wcpred.models import uncertainty as U


def test_entropy_bounds():
    assert abs(U.normalized_entropy([1 / 3, 1 / 3, 1 / 3]) - 1.0) < 1e-9
    assert U.normalized_entropy([1.0, 0.0, 0.0]) < 1e-9


def test_total_variation():
    assert U.total_variation([1, 0, 0], [1, 0, 0]) == 0.0
    assert abs(U.total_variation([1, 0, 0], [0, 0, 1]) - 1.0) < 1e-9


def test_cold_start_warning():
    p = np.array([0.5, 0.3, 0.2])
    result = U.assess(p, p, p, n_recent_home=2, n_recent_away=2, known_home=False, known_away=True)
    assert any("Cold start" in w for w in result["warnings"])


def test_no_clear_favourite_warning_on_three_way_tie():
    p = np.array([0.34, 0.33, 0.33])
    result = U.assess(p, p, p, n_recent_home=20, n_recent_away=20, known_home=True, known_away=True)
    assert result["confidence"] < 60
    assert any("clear favourite" in w.lower() for w in result["warnings"])


def test_model_disagreement_warning():
    blended = np.array([0.4, 0.3, 0.3])
    p_goal = np.array([0.7, 0.2, 0.1])
    p_clf = np.array([0.1, 0.3, 0.6])
    result = U.assess(p_goal, p_goal, p_clf, 20, 20, True, True)
    assert any("disagreement" in w.lower() for w in result["warnings"])
