import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from phase2.bayesian import BayesianAgent, run_bayesian_election, run_bayesian_experiment


def test_neutral_prior():
    a = BayesianAgent(0)
    assert a.log_odds == pytest.approx(0)
    assert a.belief == pytest.approx(0.5)


def test_one_positive_signal():
    a = BayesianAgent(0)
    a.observe(1, 0.7)
    assert a.log_odds == pytest.approx(np.log(0.7/0.3))
    assert a.belief == pytest.approx(0.7)
    assert a.vote(np.random.default_rng(1)) == 1


def test_two_independent_positive_signals():
    a = BayesianAgent(0)
    a.observe(1, 0.7)
    a.observe(1, 0.7)
    assert a.belief == pytest.approx(0.49/(0.49+0.09))
    assert a.observations == 2


def test_contradictory_signals_cancel():
    a = BayesianAgent(0)
    a.observe(1, 0.7)
    a.observe(0, 0.7)
    assert a.log_odds == pytest.approx(0, abs=1e-12)
    assert a.belief == pytest.approx(0.5)


def test_negative_signal():
    a = BayesianAgent(0)
    a.observe(0, 0.8)
    assert a.belief == pytest.approx(0.2)
    assert a.vote(np.random.default_rng(1)) == 0


def test_non_neutral_prior():
    a = BayesianAgent(0, prior=0.8)
    a.observe(1, 0.7)
    assert a.belief == pytest.approx(0.56/(0.56+0.06))


@pytest.mark.parametrize('prior', [0, 1, -0.1, float('nan')])
def test_invalid_priors(prior):
    with pytest.raises(ValueError):
        BayesianAgent(0, prior)


@pytest.mark.parametrize('signal,q', [(2,0.7),(-1,0.7),(1,0),(1,1),(1,float('nan'))])
def test_invalid_observations(signal,q):
    with pytest.raises(ValueError):
        BayesianAgent(0).observe(signal,q)


def test_tie_breaking_reproducible():
    assert BayesianAgent(0).vote(np.random.default_rng(42)) == BayesianAgent(0).vote(np.random.default_rng(42))


def test_one_signal_vote_matches_signal():
    for truth in [0, 1]:
        a = BayesianAgent(0)
        a.observe(truth, 0.6)
        assert a.vote(np.random.default_rng(3)) == truth


def test_election_internal_consistency():
    r = run_bayesian_election(11, 0.6, np.random.default_rng(5))
    assert np.array_equal(r['votes'], r['signals'])
    assert r['individual_accuracy'] == pytest.approx(np.mean(r['votes'] == r['truth']))


def test_reproducibility():
    assert run_bayesian_experiment(11, 0.6, 200, 42) == run_bayesian_experiment(11, 0.6, 200, 42)


@pytest.mark.parametrize('n', [1, 3, 11, 51, 101])
def test_bayesian_matches_exact_cjt(n):
    r = run_bayesian_experiment(n, 0.6, 10_000, 2026+n)
    assert abs(r['simulated_collective_accuracy']-r['theoretical_collective_accuracy']) < 5*r['monte_carlo_se']+0.005
    assert abs(r['simulated_individual_accuracy']-0.6) < 0.02
