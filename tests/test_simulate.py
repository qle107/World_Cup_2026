from wcpred.models.poisson import DixonColesModel
from wcpred.simulate.tournament import TournamentSimulator, bracket_order


def test_bracket_order_is_permutation():
    order = bracket_order(32)
    assert len(order) == 32
    assert sorted(order) == list(range(1, 33))
    assert order[0] == 1 and order[1] == 32


def _groups_of_48():
    teams = [f"T{i}" for i in range(48)]
    return {chr(65 + g): teams[g * 4: g * 4 + 4] for g in range(12)}


def test_run_produces_valid_probabilities(synth_matches):
    model = DixonColesModel().fit(synth_matches, min_matches=5)
    sim = TournamentSimulator(model, _groups_of_48(), host_teams=[], seed=1)
    table = sim.run(80)

    assert len(table) == 48
    assert (table["P_win"] >= 0).all() and (table["P_win"] <= 100).all()
    # Progression probabilities must be monotonically non-increasing.
    chain = ["P_qualify", "P_R16", "P_QF", "P_SF", "P_final", "P_win"]
    for a, b in zip(chain[:-1], chain[1:]):
        assert (table[a] >= table[b] - 1e-9).all()
    # Exactly one champion per simulation.
    assert abs(table["P_win"].sum() - 100.0) < 1e-6
