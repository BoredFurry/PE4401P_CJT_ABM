import numpy as np
import pytest
from phase2.integrated import compare_one_election, compare_experiments
from phase2.agent_inspector import trace_signals


@pytest.mark.parametrize('n,p', [(1, .6), (3, .7), (11, .55), (101, .9)])
def test_same_votes_and_majority(n, p):
    x = compare_one_election(n, p, seed=42)
    assert np.array_equal(x['phase1_votes'], x['phase2_votes'])
    assert x['phase1_majority'] == x['phase2_majority']
    assert np.allclose(x['beliefs'], np.where(x['signals'] == 1, p, 1 - p))


def test_shared_trials_exactly_agree():
    x = compare_experiments(n=11, p=.6, repetitions=500, seed=8)
    assert x['phase1_accuracy'] == x['phase2_accuracy']


def test_inspector_sequence():
    rows = trace_signals([1, 1, 0], reliability=.7)
    assert [r['belief'] for r in rows] == pytest.approx([.5, .7, .49 / .58, .7])
    assert [r['observations'] for r in rows] == [0, 1, 2, 3]


def test_inspector_opposite_signals():
    assert trace_signals([1, 0])[-1]['belief'] == pytest.approx(.5)


def test_invalid_reliability():
    with pytest.raises(ValueError):
        trace_signals([1], reliability=1.0)
