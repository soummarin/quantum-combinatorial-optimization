import json
import math

import networkx as nx
import numpy as np
import pytest

from qopti.formulations import index_to_bits
from qopti.problems import (
    TSP,
    GraphColoring,
    JobShop,
    MaxCut,
    generate,
    problem_from_dict,
    random_maxcut,
)  # fmt: skip
from qopti.problems.maxcut import generate_graph


def test_maxcut_objective_by_hand():
    w = np.zeros((3, 3))
    w[0, 1] = w[1, 0] = 2
    w[1, 2] = w[2, 1] = 5
    problem = MaxCut(w)
    assert problem.objective([0, 1, 0]) == 7
    assert problem.objective([0, 0, 1]) == 5
    assert problem.objective([1, 1, 1]) == 0


def test_maxcut_rejects_invalid_weights():
    with pytest.raises(ValueError):
        MaxCut(np.array([[0, -1], [-1, 0]]))
    with pytest.raises(ValueError):
        MaxCut(np.array([[0, 1], [2, 0]]))


def test_coloring_modes_and_violations():
    triangle = [(0, 1), (1, 2), (0, 2)]
    problem = GraphColoring(3, triangle, 3)
    assert problem.objective([0, 1, 2]) == 3
    assert problem.violations([0, 0, 1]) == ("edge (0,1) is monochromatic",)
    assert GraphColoring(3, triangle, 2, "decision").objective([0, 0, 1]) == 1


def test_coloring_decoder_reports_each_violation():
    problem = GraphColoring(2, [(0, 1)], 2)
    two_colors = problem.evaluate_bits(np.array([1, 1, 0, 1, 1, 1]))
    assert not two_colors.feasible and "vertex 0 has 2 colors" in two_colors.violations
    unlinked = problem.evaluate_bits(np.array([1, 0, 0, 1, 1, 0]))
    assert not unlinked.feasible and "y[1] = 0" in unlinked.violations[0]


def test_tsp_never_accepts_an_invalid_tour():
    problem = generate("tsp", n=4, seed=0)
    for index in range(2**problem.num_qubits):
        bits = index_to_bits(index, problem.num_qubits)
        matrix = bits.reshape(3, 3)
        valid = (matrix.sum(0) == 1).all() and (matrix.sum(1) == 1).all()
        candidate = problem.evaluate_bits(bits)
        assert candidate.feasible == valid
        assert math.isnan(candidate.objective) != valid
        assert bool(candidate.violations) != valid
    assert problem.violations([0, 1, 1, 2])


def test_tsp_asymmetric_objective_by_hand():
    d = np.array([[0, 1, 9], [9, 0, 2], [3, 9, 0]])
    assert TSP(d).objective([0, 1, 2]) == 6
    assert TSP(d).objective([0, 2, 1]) == 27


def test_jobshop_constraints_by_hand():
    problem = JobShop([[(0, 2), (1, 1)], [(0, 1), (1, 2)]])
    assert problem.is_feasible([[0, 2], [2, 3]])
    assert problem.objective([[0, 2], [2, 3]]) == 5
    assert "starts before operation 0 ends" in problem.violations([[0, 1], [2, 3]])[0]
    assert "overlap" in problem.violations([[0, 2], [1, 3]])[0]
    assert problem.lower_bound() == 3


def test_jobshop_rejects_impossible_horizon():
    with pytest.raises(ValueError):
        JobShop([[(0, 2), (1, 2)]], horizon=3)


def test_greedy_is_feasible_and_roundtrip_preserves_identity(small_problem):
    assert small_problem.is_feasible(small_problem.greedy_solution())
    data = json.loads(json.dumps(small_problem.to_dict()))
    assert problem_from_dict(data).instance_id == small_problem.instance_id


def test_tampered_instance_is_rejected(small_maxcut):
    data = small_maxcut.to_dict()
    data["payload"]["edges"][0][2] += 1
    with pytest.raises(ValueError, match="hash mismatch"):
        problem_from_dict(data)


def test_search_moves_keep_states_valid(small_problem):
    rng = np.random.default_rng(0)
    a, b = small_problem.random_state(rng), small_problem.random_state(rng)
    for _ in range(50):
        child = small_problem.crossover_states(a, b, rng)
        a, b = small_problem.neighbor_state(child, rng), a
        solution = small_problem.state_solution(a)
        if small_problem.kind in ("maxcut", "tsp", "jobshop"):
            assert small_problem.is_feasible(solution)
        else:
            assert len(solution) == small_problem.n


@pytest.mark.parametrize(
    "family", ["erdos_renyi", "regular", "barabasi_albert", "watts_strogatz", "complete"]
)
def test_graph_generation_is_connected_and_reproducible(family):
    first, second = (generate_graph(12, family, 0.4, seed=5) for _ in range(2))
    assert nx.is_connected(first)
    assert set(first.edges) == set(second.edges)
    if family != "complete":
        assert abs(nx.density(first) - 0.4) < 0.25


def test_generator_seed_changes_the_instance():
    assert random_maxcut(10, seed=1).instance_id != random_maxcut(10, seed=2).instance_id


def test_unknown_problem():
    with pytest.raises(ValueError, match="unknown problem"):
        generate("knapsack")
