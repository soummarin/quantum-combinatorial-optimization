import pytest

from qopti.problems import random_coloring, random_jobshop, random_maxcut, random_tsp

SMALL_PROBLEMS = {
    "maxcut_unit": lambda: random_maxcut(8, "regular", 0.43, seed=1),
    "maxcut_weighted": lambda: random_maxcut(9, "erdos_renyi", 0.5, weighted=True, seed=2),
    "coloring_min": lambda: random_coloring(3, density=0.7, num_colors=3, seed=1),
    "coloring_decision": lambda: random_coloring(4, density=0.6, num_colors=3, mode="decision"),
    "tsp": lambda: random_tsp(4, seed=3),
    "jobshop": lambda: random_jobshop(2, 2, 2, seed=1),
}


@pytest.fixture(params=SMALL_PROBLEMS, scope="session")
def small_problem(request):
    """One tractable instance of every problem and mode (at most 12 qubits)."""
    return SMALL_PROBLEMS[request.param]()


@pytest.fixture(scope="session")
def small_maxcut():
    return SMALL_PROBLEMS["maxcut_weighted"]()
