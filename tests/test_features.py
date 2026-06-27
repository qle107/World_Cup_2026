from wcpred.features.build import FEATURE_COLUMNS, build_match_features, feature_matrix
from wcpred.features.elo import EloModel
from wcpred.features.form import to_team_long


def test_team_long_doubles_rows(synth_matches):
    long = to_team_long(synth_matches)
    assert len(long) == 2 * len(synth_matches)


def test_feature_matrix_clean(synth_matches):
    elo_df, _ = EloModel().run(synth_matches)
    feats = build_match_features(elo_df)
    X = feature_matrix(feats)
    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == len(synth_matches)
    assert X.isna().sum().sum() == 0


def test_first_match_has_no_history(synth_matches):
    elo_df, _ = EloModel().run(synth_matches)
    feats = build_match_features(elo_df)
    # The earliest match in the table involves two debutants.
    assert feats["n_recent_home"].iloc[0] == 0
    assert feats["n_recent_away"].iloc[0] == 0
