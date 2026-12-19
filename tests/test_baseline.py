import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from phase1.baseline import generate_votes, majority_vote, run_election, run_experiment, theoretical_accuracy


def test_majority_known_cases():
    assert majority_vote([1, 0, 1]) == 1
    assert majority_vote([0, 0, 1]) == 0


def test_theoretical_known_cases():
    assert theoretical_accuracy(1, 0.6) == pytest.approx(0.6)
    assert theoretical_accuracy(3, 0.6) == pytest.approx(0.648)
    assert theoretical_accuracy(5, 0.5) == pytest.approx(0.5)


def test_perfect_and_zero_competence():
    for truth in (0, 1):
        assert np.all(generate_votes(11, 1, truth, np.random.default_rng(2)) == truth)
        assert np.all(generate_votes(11, 0, truth, np.random.default_rng(2)) != truth)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        theoretical_accuracy(10, 0.6)
    with pytest.raises(ValueError):
        theoretical_accuracy(11, 1.2)
    with pytest.raises(ValueError):
        majority_vote([1, 0])


def test_election_internal_consistency():
    e = run_election(11, 0.6, np.random.default_rng(7))
    assert e['decision'] == majority_vote(e['votes'])
    assert e['individual_accuracy'] == np.mean(e['votes'] == e['truth'])


def test_reproducible():
    assert run_experiment(11, 0.6, 1000, 42) == run_experiment(11, 0.6, 1000, 42)


@pytest.mark.parametrize('n', [1, 3, 11, 51, 101])
def test_simulation_matches_theory_with_sampling_tolerance(n):
    r = run_experiment(n, 0.6, 10_000, 2026)
    assert abs(r['difference']) < 5 * r['monte_carlo_se'] + 0.005
    assert abs(r['simulated_individual_accuracy'] - 0.6) < 0.02
