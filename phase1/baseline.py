from math import comb
import numpy as np


# used to validate our simulation results. Follows the summation formula laid out by CJT (Condorset, 1785)
def theoretical_accuracy(n: int, p: float) -> float:
    _validate(n, p)
    return sum(comb(n, k) * p**k * (1-p)**(n-k) for k in range(n//2+1, n+1))


def _validate(n: int, p: float) -> None:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1 or n % 2 == 0:
        raise ValueError('n must be a positive odd integer')
    if not 0 <= p <= 1:
        raise ValueError('p must be between 0 and 1')


# Probabilistic binary voting function to be used in simulation runs
def generate_votes(n: int, competence: float, truth: int, rng: np.random.Generator) -> np.ndarray:
    _validate(n, competence)
    if truth not in (0, 1):
        raise ValueError('truth must be 0 or 1')
    correct = rng.random(n) < competence  # each voter independently has a chance of being correct based on competence
    return np.where(correct, truth, 1-truth).astype(int)


def majority_vote(votes: np.ndarray) -> int:
    votes = np.asarray(votes)
    if votes.ndim != 1 or votes.size == 0 or votes.size % 2 == 0 or not np.isin(votes, [0, 1]).all():
        raise ValueError('votes must be a nonempty odd-length binary array')
    return int(votes.sum() > votes.size // 2)


# note that number of voters should be odd to enforce no ties
def run_election(n: int, competence: float, rng: np.random.Generator) -> dict:
    truth = int(rng.integers(0, 2))
    votes = generate_votes(n, competence, truth, rng)
    decision = majority_vote(votes)
    return {'truth': truth, 'votes': votes, 'decision': decision,
            'majority_correct': bool(decision == truth),
            'individual_accuracy': float(np.mean(votes == truth))}


def run_experiment(n: int, competence: float, repetitions: int = 10_000, seed: int = 42) -> dict:
    _validate(n, competence)
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError('repetitions must be a positive integer')
    rng = np.random.default_rng(seed)
    correct_majorities = 0
    correct_individual_votes = 0
    for _ in range(repetitions):
        election = run_election(n, competence, rng)
        correct_majorities += election['majority_correct']
        correct_individual_votes += int(election['individual_accuracy'] * n + 0.5)
    observed = correct_majorities / repetitions
    theoretical = theoretical_accuracy(n, competence)
    standard_error = (theoretical * (1 - theoretical) / repetitions) ** 0.5
    return {'n': n, 'p': competence, 'repetitions': repetitions, 'seed': seed,
            'simulated_collective_accuracy': observed,
            'theoretical_collective_accuracy': theoretical,
            'simulated_individual_accuracy': correct_individual_votes / (repetitions * n),
            'monte_carlo_se': standard_error,
            'difference': observed - theoretical}
