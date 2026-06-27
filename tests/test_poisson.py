from wcpred.models.poisson import (
    DixonColesModel,
    markets_from_matrix,
    score_matrix_from_means,
)


def test_matrix_normalised():
    matrix = score_matrix_from_means(1.5, 1.1, -0.05, 8)
    assert abs(matrix.sum() - 1.0) < 1e-9
    assert (matrix >= 0).all()


def test_markets_consistent():
    markets = markets_from_matrix(score_matrix_from_means(1.6, 1.0, 0.0, 8))
    total = markets["p_home_win"] + markets["p_draw"] + markets["p_away_win"]
    assert abs(total - 1.0) < 1e-9
    assert markets["exp_home_goals"] > markets["exp_away_goals"]
    assert 0 <= markets["p_btts"] <= 1


def test_symmetric_means():
    markets = markets_from_matrix(score_matrix_from_means(1.3, 1.3, 0.0, 8))
    assert abs(markets["p_home_win"] - markets["p_away_win"]) < 1e-9


def test_fit_and_predict(synth_matches):
    model = DixonColesModel(max_goals=8).fit(synth_matches, min_matches=5)
    p_home, p_draw, p_away = model.predict_proba("T0", "T1", neutral=True)
    assert abs(p_home + p_draw + p_away - 1.0) < 1e-6
    assert p_home > 0 and p_away > 0
    assert model.is_known("T0")
    assert not model.is_known("Atlantis")
