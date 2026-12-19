# aggregate results over  simulated elections
import math
import numpy as np


def summarize_runs(runs):
    if not runs:
        raise ValueError('runs cannot be empty')
    modes = runs[0]['conditions'].keys()
    output = []
    for mode in modes:
        length = len(runs[0]['conditions'][mode]['history'])
        for t in range(length):
            rows = [r['conditions'][mode]['history'][t] for r in runs]
            collective = np.array([r['collective_correct'] for r in rows], dtype=float)
            vote_correct = np.stack([r['votes'] == run['truth'] for r, run in zip(rows, runs)]).astype(float)

            # Mean pairwise correctness correlation across independent elections.
            # Undefined for zero-variance voters, returns NaN
            if vote_correct.shape[0] >= 2 and vote_correct.shape[1] >= 2:
                variances = np.var(vote_correct, axis=0)
                valid_voters = variances > 0
                if np.sum(valid_voters) >= 2:
                    valid_votes = vote_correct[:, valid_voters]
                    corr = np.corrcoef(valid_votes, rowvar=False)
                    upper = corr[np.triu_indices_from(corr, k=1)]
                    mean_corr = float(np.mean(upper))
                else:
                    mean_corr = float('nan')
            else:
                mean_corr = float('nan')

            acc = float(collective.mean())
            output.append({'mode': mode, 'round': t, 'repetitions': len(runs),
                           'collective_accuracy': acc,
                           'collective_se': math.sqrt(acc * (1-acc)/len(runs)),
                           'individual_accuracy': float(vote_correct.mean()),
                           'error_correlation': mean_corr,
                           'mean_confidence': float(np.mean([r['mean_confidence'] for r in rows])),
                           'mean_belief_A': float(np.mean([r['mean_belief_A'] for r in rows]))})
    return output
