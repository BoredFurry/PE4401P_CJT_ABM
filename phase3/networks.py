# create undirected graphs for use in future phases.
import networkx as nx


# Networks selected reflect papers about CJT/Voting/Networks. Discussed more in write-up.
def make_network(n, kind='ring', degree=4, rewiring=0.1, seed=42):
    if n < 1:
        raise ValueError('n must be positive')
    if kind == 'empty':
        return nx.empty_graph(n)
    if kind == 'complete':
        return nx.complete_graph(n)
    if kind == 'ring':
        return nx.cycle_graph(n)
    if kind == 'small_world':
        if not 0 <= rewiring <= 1 or degree < 2 or degree >= n or degree % 2:
            raise ValueError('small_world requires even degree in [2,n) and rewiring in [0,1]')
        return nx.watts_strogatz_graph(n, degree, rewiring, seed=seed)
    if kind == 'random':
        return nx.gnp_random_graph(n, min(1, degree / max(n - 1, 1)), seed=seed)
    if kind == 'hub':
        return nx.star_graph(n - 1)
    raise ValueError(f'Unknown network type: {kind}')
