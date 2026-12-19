# Bayesian agents using log-likelihood ratio updates
from dataclasses import dataclass, field
import math
import numpy as np
from phase1.baseline import majority_vote, theoretical_accuracy, _validate


def _probability(value, name):
    if not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(float(value)) or not 0 < value < 1:
        raise ValueError(f'{name} must be strictly between 0 and 1')


@dataclass
class BayesianAgent:
    agent_id: int
    prior: float = 0.5
    log_odds: float = field(init=False)
    observations: int = field(default=0, init=False)

    def __post_init__(self):
        _probability(self.prior, 'prior')
        self.log_odds = math.log(self.prior / (1 - self.prior))

    @property
    def belief(self) -> float:
        # Posterior P(theta=1), computed with a numerically stable logistic.
        if self.log_odds >= 0:
            z = math.exp(-self.log_odds)
            return 1 / (1 + z)
        z = math.exp(self.log_odds)
        return z / (1 + z)

    # Update on one new independent signal
    def observe(self, signal: int, reliability: float) -> None:
        if signal not in (0, 1):
            raise ValueError('signal must be 0 or 1')
        _probability(reliability, 'reliability')
        self.log_odds += (2 * signal - 1) * math.log(reliability / (1 - reliability))
        self.observations += 1

    # Vote for the more probable state
    def vote(self, rng: np.random.Generator) -> int:
        if abs(self.log_odds) < 1e-12:  # break exact ties randomly
            return int(rng.integers(0, 2))
        return int(self.log_odds > 0)


# Each voter starts neutral, gets one independent signal, then votes.
def run_bayesian_election(n: int, reliability: float, rng: np.random.Generator) -> dict:
    _validate(n, reliability)
    _probability(reliability, 'reliability')
    truth = int(rng.integers(0, 2))
    agents = [BayesianAgent(i) for i in range(n)]
    signals = np.where(rng.random(n) < reliability, truth, 1 - truth).astype(int)
    for agent, signal in zip(agents, signals):
        agent.observe(int(signal), reliability)
    votes = np.array([agent.vote(rng) for agent in agents], dtype=int)
    decision = majority_vote(votes)
    return {'truth': truth, 'signals': signals, 'votes': votes,
            'beliefs': np.array([a.belief for a in agents]),
            'decision': decision, 'majority_correct': bool(decision == truth),
            'individual_accuracy': float(np.mean(votes == truth))}


def run_bayesian_experiment(n: int, reliability: float, repetitions: int = 10_000, seed: int = 42) -> dict:
    _validate(n, reliability)
    _probability(reliability, 'reliability')
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError('repetitions must be a positive integer')
    rng = np.random.default_rng(seed)
    majority_correct = 0
    correct_votes = 0
    for _ in range(repetitions):
        result = run_bayesian_election(n, reliability, rng)
        majority_correct += result['majority_correct']
        correct_votes += int(np.sum(result['votes'] == result['truth']))
    exact = theoretical_accuracy(n, reliability)
    return {'n': n, 'q': reliability, 'repetitions': repetitions, 'seed': seed,
            'simulated_collective_accuracy': majority_correct / repetitions,
            'theoretical_collective_accuracy': exact,
            'simulated_individual_accuracy': correct_votes / (repetitions * n),
            'monte_carlo_se': math.sqrt(exact * (1 - exact) / repetitions)}
