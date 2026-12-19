# Evidence provenance and message passing.
from dataclasses import dataclass
from phase2.bayesian import BayesianAgent


@dataclass(frozen=True)
class Evidence:
    evidence_id: int
    origin: int
    signal: int
    reliability: float


class CommunicatingAgent(BayesianAgent):
    def __init__(self, agent_id, prior=0.5):
        super().__init__(agent_id, prior)
        self.known = {}  # Evidence available for retransmission.
        self.seen = set()  # Evidence already incorporated.

    def receive(self, item: Evidence, mode='source_aware'):
        if mode not in ('naive', 'source_aware'):
            raise ValueError('mode must be naive or source_aware')
        duplicate = item.evidence_id in self.seen
        self.known[item.evidence_id] = item
        if mode == 'naive' or not duplicate:
            self.observe(item.signal, item.reliability)
        self.seen.add(item.evidence_id)
        return duplicate


# Each agent sends all currently known evidence to each neighbor connected by an edge.
# Naive agents count every received transmission as independent, even duplicates.
# Source-aware agents incorporate each evidence once.
def communication_round(agents, graph, mode='source_aware'):

    if mode not in ('naive', 'source_aware'):
        raise ValueError('invalid mode')
    messages = [(j, item) for i, agent in enumerate(agents)
                for j in graph.neighbors(i) for item in agent.known.values()]
    duplicates = sum(agents[j].receive(item, mode) for j, item in messages)
    return {'messages': len(messages), 'duplicate_messages': duplicates}
