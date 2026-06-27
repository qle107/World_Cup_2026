import numpy as np

from wcpred.features.elo import EloModel, elo_expected, elo_probabilities, gd_multiplier


def test_gd_multiplier():
    assert gd_multiplier(0) == 1.0
    assert gd_multiplier(1) == 1.0
    assert gd_multiplier(2) == 1.5
    assert gd_multiplier(3) == (11 + 3) / 8.0


def test_expected_monotonic():
    assert abs(elo_expected(1500, 1500) - 0.5) < 1e-9
    assert elo_expected(1700, 1500) > 0.5
    assert elo_expected(1300, 1500) < 0.5


def test_probabilities_valid():
    for e in (0.05, 0.5, 0.95):
        p = elo_probabilities(e)
        assert abs(sum(p) - 1.0) < 1e-9
        assert all(x >= 0 for x in p)


def test_update_is_zero_sum_and_directional():
    model = EloModel()
    pre_home, pre_away = model.update_one("A", "B", 2, 0, "Friendly", False)
    assert pre_home == 1500 and pre_away == 1500
    drift = (model.ratings["A"] - 1500) + (model.ratings["B"] - 1500)
    assert abs(drift) < 1e-9
    assert model.ratings["A"] > 1500 > model.ratings["B"]


def test_run_outputs(synth_matches):
    elo_df, final = EloModel().run(synth_matches)
    assert len(elo_df) == len(synth_matches)
    assert {"elo_home_pre", "elo_away_pre"} <= set(elo_df.columns)
    assert len(final) == 48
    assert np.isfinite(list(final.values())).all()
