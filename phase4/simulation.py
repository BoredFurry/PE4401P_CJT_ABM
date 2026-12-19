# Includes shared setup, independent / naive / source-aware counterfactuals, for phase 5
import numpy as np
from phase1.baseline import majority_vote
from phase4.communication import CommunicatingAgent, Evidence, communication_round
from phase3.networks import make_network


# Run one condition with FIXED initial signals and graph (paired comparison).
# For individual ties we use a seeded RNG. Baseline uses one signal per voter.
def run_condition(truth, signals, reliability, graph, rounds=0, mode='independent', seed=0):
    if mode not in ('independent', 'naive', 'source_aware'):
        raise ValueError('invalid mode')
    if rounds < 0:
        raise ValueError('rounds must be nonnegative')
    n = len(signals)
    if set(graph.nodes) != set(range(n)):
        raise ValueError('graph nodes must match agents')
    rng = np.random.default_rng(seed)
    agents = [CommunicatingAgent(i) for i in range(n)]
    for i, s in enumerate(signals):
        agents[i].receive(Evidence(i, i, int(s), reliability), 'source_aware')
    history = []
    for t in range(rounds + 1):
        votes = np.array([a.vote(rng) for a in agents], dtype=int)
        beliefs = np.array([a.belief for a in agents])
        history.append({'round': t, 'votes': votes.copy(), 'beliefs': beliefs.copy(),
                        'collective_correct': int(majority_vote(votes) == truth),
                        'individual_accuracy': float(np.mean(votes == truth)),
                        'mean_confidence': float(np.mean(np.maximum(beliefs, 1 - beliefs))),
                        'mean_belief_A': float(np.mean(beliefs)),
                        'messages': 0, 'duplicate_messages': 0})
        if t < rounds and mode != 'independent':
            stats = communication_round(agents, graph, mode)
            # communication stats are attached to the resulting round
            history[-1]['outgoing_messages'] = stats['messages']
            history[-1]['outgoing_duplicates'] = stats['duplicate_messages']
    return {'history': history, 'agents': agents}


def paired_election(n=51, q=0.6, rounds=3, network='small_world', seed=42, degree=4,
                    rewiring=0.1, modes=('independent', 'naive', 'source_aware')):
    if n < 1 or n % 2 == 0 or not 0.5 < q < 1:
        raise ValueError('n must be odd positive and q in (0.5,1)')
    rng = np.random.default_rng(seed)
    truth = int(rng.integers(0, 2))
    signals = np.where(rng.random(n) < q, truth, 1 - truth).astype(int)
    graph = make_network(n, network, degree, rewiring, seed)
    conditions = {mode: run_condition(truth, signals, q, graph, rounds, mode, seed + 1)
                  for mode in modes}
    return {'truth': truth, 'signals': signals, 'graph': graph, 'conditions': conditions}
