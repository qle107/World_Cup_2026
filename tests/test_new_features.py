import numpy as np
import pandas as pd

from wcpred.data.fixtures import _valid_team_rows, get_current_matches
from wcpred.models.ensemble import blend, build_match_prediction
from wcpred.models.poisson import score_matrix_from_means
from wcpred.scorers import likely_scorers

_THRESHOLDS = {"low_confidence_threshold": 0.4, "disagreement_threshold": 0.2, "min_recent_matches": 8}
_WEIGHTS = {"weight_goal_model": 0.35, "weight_classifier": 0.2, "weight_elo": 0.45}


def test_blend_normalises_and_weights():
    p = blend([0.6, 0.3, 0.1], [0.2, 0.3, 0.5], [0.4, 0.4, 0.2], 0.5, 0.0, 0.5)
    assert abs(p.sum() - 1.0) < 1e-9
    assert np.allclose(p, [0.5, 0.35, 0.15])  # classifier weight 0 -> mean of goal and elo


def test_build_match_prediction_has_elo_and_sums_to_one():
    matrix = score_matrix_from_means(1.6, 1.0, 0.0, 6)
    pred = build_match_prediction(
        "A", "B", True, matrix, [0.4, 0.3, 0.3], [0.5, 0.3, 0.2],
        20, 20, True, True, _WEIGHTS, _THRESHOLDS,
    )
    for key in ("prob", "prob_goal_model", "prob_classifier", "prob_elo", "expected_goals", "warnings"):
        assert key in pred
    total = pred["prob"]["home"] + pred["prob"]["draw"] + pred["prob"]["away"]
    assert abs(total - 1.0) < 1e-9


def test_scorers_user_friendly_columns():
    goalscorers = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]),
        "team": ["X", "X", "X", "X"],
        "scorer": ["A", "A", "B", "C"],
    })
    out = likely_scorers(goalscorers, "X", expected_team_goals=2.0)
    assert list(out.columns) == ["Player", "Recent goals", "Share of goals", "Expected goals", "Chance to score"]
    assert out.iloc[0]["Player"] == "A"
    assert out.iloc[0]["Chance to score"].endswith("%")


def test_valid_team_rows_drops_unconfirmed():
    df = pd.DataFrame({"home_team": ["A", None, "C"], "away_team": ["B", "D", np.nan]})
    out = _valid_team_rows(df)
    assert len(out) == 1 and out.iloc[0]["home_team"] == "A"


def test_current_matches_empty_without_key(monkeypatch):
    monkeypatch.delenv("FOOTBALL_DATA_API_KEY", raising=False)
    cfg = {"fixtures": {"api_key": ""}, "simulation": {"host_teams": []}}
    assert len(get_current_matches(cfg)) == 0
