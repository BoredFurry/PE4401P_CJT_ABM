# Contains test for phases 3, 4 and 5
import csv

import networkx as nx
import numpy as np
import pytest
from phase4.communication import CommunicatingAgent, Evidence, communication_round
from phase3.networks import make_network
from phase4.simulation import paired_election, run_condition
from phase5.experiments import run_batch, save_results
from phase5.metrics import summarize_runs


# Phase 3
def test_networks():
    n = 11

    for kind in ('empty', 'ring', 'complete', 'small_world', 'random', 'hub'):
        g = make_network(n, kind, seed=3)

        assert len(g) == n

        assert not g.is_directed()

        assert nx.number_of_selfloops(g) == 0

        assert set(g.nodes()) == set(range(n))

    # Empty network
    empty = make_network(n, 'empty')
    assert empty.number_of_edges() == 0

    # Ring network
    ring = make_network(n, 'ring')
    assert ring.number_of_edges() == n
    assert all(
        degree == 2
        for _, degree in ring.degree()
    )

    # Complete network
    complete = make_network(n, 'complete')
    assert complete.number_of_edges() == n * (n - 1) // 2
    assert all(
        degree == n - 1
        for _, degree in complete.degree()
    )

    # Hub-and-spoke network
    hub = make_network(n, 'hub')
    degrees = [degree for _, degree in hub.degree()]

    assert hub.number_of_edges() == n - 1
    assert degrees.count(n - 1) == 1
    assert degrees.count(1) == n - 1

    # Small-world network
    small_world = make_network(
        n, 'small_world', seed=3
    )

    assert small_world.number_of_edges() > 0

    # Random network
    random_network = make_network(
        n, 'random', seed=3
    )

    assert 0 <= random_network.number_of_edges() <= n * (n - 1) // 2


# Phase 4
def test_provenance_prevents_double_counting():
    a = CommunicatingAgent(0)
    e = Evidence(10, 0, 1, 0.7)
    a.receive(e, 'source_aware')
    a.receive(e, 'source_aware')
    assert a.belief == pytest.approx(0.7)
    assert a.observations == 1
    b = CommunicatingAgent(1)
    b.receive(e, 'naive')
    b.receive(e, 'naive')
    assert b.belief == pytest.approx(0.49 / 0.58)
    assert b.observations == 2


def test_synchronous_propagation():
    g = nx.path_graph(3)
    agents = [CommunicatingAgent(i) for i in range(3)]
    agents[0].receive(Evidence(0, 0, 1, 0.7))
    communication_round(agents, g)
    assert 0 in agents[1].known
    assert 0 not in agents[2].known
    communication_round(agents, g)
    assert 0 in agents[2].known


def test_zero_rounds_match_baseline_votes():
    run = paired_election(n=11, q=0.6, rounds=0, seed=8)
    for result in run['conditions'].values():
        assert np.array_equal(result['history'][0]['votes'], run['signals'])


def test_empty_network_has_no_effect():
    run = paired_election(n=11, q=0.6, rounds=4, network='empty', seed=8)
    for result in run['conditions'].values():
        assert np.array_equal(result['history'][-1]['votes'], run['signals'])


def test_source_aware_once_only_in_cycle():
    g = nx.cycle_graph(3)
    signals = np.array([1, 0, 0])
    a = run_condition(1, signals, 0.7, g, rounds=4, mode='source_aware')
    b = run_condition(1, signals, 0.7, g, rounds=4, mode='naive')
    assert all(agent.observations == 3 for agent in a['agents'])
    assert all(agent.observations > 3 for agent in b['agents'])


def test_evidence_returns_to_origin():
    network = nx.cycle_graph(3)
    evidence = Evidence(10, 0, 1, 0.7)

    for mode in ("naive", "source_aware"):
        agents = [CommunicatingAgent(i) for i in range(3)]
        agents[0].receive(evidence, mode)

        assert agents[0].observations == 1
        assert agents[1].observations == 0
        assert agents[2].observations == 0

        # A sends E1 to B and C. A > B > C is the same as A > B and A > C as agent is source agnostic
        communication_round(agents, network, mode=mode)

        assert 10 in agents[1].known
        assert 10 in agents[2].known

        # C send E1 back to A
        communication_round(agents, network, mode=mode)

        assert 10 in agents[0].known

        if mode == "source_aware":
            # E1 should be incorporated only once
            assert agents[0].observations == 1
            assert agents[0].belief == pytest.approx(0.7)

        else:
            # Repeated transmissions are counted again
            assert agents[0].observations > 1
            assert agents[0].belief > 0.7


# Phase 5
def test_paired_reproducibility():
    a = paired_election(seed=99, n=11, rounds=2)
    b = paired_election(seed=99, n=11, rounds=2)
    assert np.array_equal(a['signals'], b['signals'])
    for mode in a['conditions']:
        assert np.array_equal(a['conditions'][mode]['history'][-1]['votes'],
                              b['conditions'][mode]['history'][-1]['votes'])


def test_replication_count():
    repetitions = 20

    rows = run_batch(
        n=11,
        q=0.6,
        rounds=2,
        repetitions=repetitions,
        seed=42
    )

    assert len(rows) == 9

    assert all(
        row["repetitions"] == repetitions
        for row in rows
    )


def test_round_zero_accuracy():
    rows = run_batch(
        n=11,
        q=0.6,
        rounds=2,
        repetitions=30,
        seed=42
    )

    round_zero = [
        row for row in rows
        if row["round"] == 0
    ]

    assert len(round_zero) == 3

    collective = [
        row["collective_accuracy"]
        for row in round_zero
    ]

    individual = [
        row["individual_accuracy"]
        for row in round_zero
    ]

    assert all(x == collective[0] for x in collective)
    assert all(x == individual[0] for x in individual)


def test_batch_reproducibility():
    a = run_batch(
        n=11,
        q=0.6,
        rounds=2,
        repetitions=20,
        seed=42
    )

    b = run_batch(
        n=11,
        q=0.6,
        rounds=2,
        repetitions=20,
        seed=42
    )

    assert a == b


def test_save_results(tmp_path):
    rows = run_batch(
        n=11,
        q=0.6,
        rounds=1,
        repetitions=10,
        seed=42
    )

    save_results(
        rows,
        outdir=tmp_path,
        n=11,
        q=0.6
    )

    csv_file = tmp_path / "experiment_results.csv"
    graph_file = tmp_path / "collective_accuracy.png"

    assert csv_file.exists()
    assert graph_file.exists()

    assert csv_file.stat().st_size > 0
    assert graph_file.stat().st_size > 0

    with csv_file.open(newline="") as f:
        saved_rows = list(csv.DictReader(f))

    assert len(saved_rows) == len(rows)


def test_metrics_range():
    rows = summarize_runs([paired_election(n=11, rounds=2, seed=i) for i in range(30)])
    assert len(rows) == 9
    assert all(0 <= r['collective_accuracy'] <= 1 for r in rows)
    assert all(0 <= r['individual_accuracy'] <= 1 for r in rows)
