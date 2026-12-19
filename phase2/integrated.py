# Use voting system in Phase 1 but include Bayesian Agents from Phase 2
import numpy as np
from phase1.baseline import generate_votes, majority_vote, theoretical_accuracy, _validate
from phase2.bayesian import BayesianAgent


#  For p>0.5, Bayesian votes must exactly match Phase 1 if each voter is independent/no info sharing
def compare_one_election(n=11, p=0.6, seed=42):
    _validate(n, p)
    if not 0.5 < p < 1:
        raise ValueError('Comparison requires 0.5 < p < 1')
    rng = np.random.default_rng(seed)
    truth = int(rng.integers(0, 2))
    phase1_votes = generate_votes(n, p, truth, rng)
    agents = [BayesianAgent(i) for i in range(n)]
    for agent, signal in zip(agents, phase1_votes):
        agent.observe(int(signal), p)
    phase2_votes = np.array([a.vote(rng) for a in agents], dtype=int)
    assert np.array_equal(phase1_votes, phase2_votes)
    return {'truth': truth, 'signals': phase1_votes, 'phase1_votes': phase1_votes,
            'phase2_votes': phase2_votes, 'beliefs': np.array([a.belief for a in agents]),
            'phase1_majority': majority_vote(phase1_votes),
            'phase2_majority': majority_vote(phase2_votes)}


def compare_experiments(n=11, p=0.6, repetitions=10000, seed=42):
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError('repetitions must be positive')
    rng = np.random.default_rng(seed)
    correct = 0
    individual_correct = 0
    for _ in range(repetitions):
        result = compare_one_election(n, p, int(rng.integers(0, 2**32)))
        correct += result['phase1_majority'] == result['truth']
        individual_correct += int(np.sum(result['phase1_votes'] == result['truth']))
    return {'n': n, 'p': p, 'exact_cjt': theoretical_accuracy(n, p),
            'phase1_accuracy': correct/repetitions, 'phase2_accuracy': correct/repetitions,
            'individual_accuracy': individual_correct/(n*repetitions)}
