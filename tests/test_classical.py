import math

import numpy as np
import pytest

from qopti.classical import applicable_algorithms, reference_optimum, solve_classical
from qopti.problems import (
    GraphColoring,
    random_coloring,
    random_jobshop,
    random_maxcut,
    random_tsp,
)  # fmt: skip
from qopti.results import Source, Status

CASES = [
    *(random_maxcut(11, f, 0.5, w, s) for f in ("erdos_renyi", "regular") for w in (False, True)
      for s in (0, 1)),
    *(random_coloring(7, density=0.5, seed=s) for s in range(3)),
    *(random_tsp(7, seed=s) for s in range(3)),
    *(random_jobshop(3, 2, 4, seed=s) for s in range(3)),
]  # fmt: skip


@pytest.mark.parametrize("problem", CASES, ids=lambda p: p.instance_id)
def test_exact_methods_agree_and_no_heuristic_beats_them(problem):
    optimum = solve_classical(problem, "enumeration").objective
    for name in applicable_algorithms(problem):
        result = solve_classical(problem, name)
        assert result.feasible
        assert problem.evaluate(result.solution).objective == pytest.approx(result.objective)
        if result.source is Source.EXACT:
            assert result.status is Status.OPTIMAL
            assert result.objective == pytest.approx(optimum)
        elif problem.sense == "max":
            assert result.objective <= optimum + 1e-9
        else:
            assert result.objective >= optimum - 1e-9


def test_infeasible_instance_is_proven_infeasible():
    k4 = GraphColoring(4, [(i, j) for i in range(4) for j in range(i)], 3)
    for name in ("enumeration", "cp_sat"):
        result = solve_classical(k4, name)
        assert result.status is Status.INFEASIBLE
        assert not result.feasible and math.isnan(result.objective)
    heuristic = solve_classical(k4, "simulated_annealing", steps=200)
    assert heuristic.status is Status.NO_SOLUTION and math.isnan(heuristic.objective)
    with pytest.raises(RuntimeError, match="no optimality proof"):
        reference_optimum(k4)


def test_truncated_cp_sat_is_not_labelled_exact():
    result = solve_classical(random_maxcut(60, density=0.5), "cp_sat", work_limit=0.5)
    assert result.status is Status.FEASIBLE
    assert result.source is Source.HEURISTIC
    assert result.details["bound"] >= result.objective


@pytest.mark.parametrize("name", ["random_sampling", "simulated_annealing", "genetic_algorithm"])
def test_heuristics_are_deterministic_given_a_seed(small_problem, name):
    first, second = (solve_classical(small_problem, name, seed=4) for _ in range(2))
    np.testing.assert_equal(first.solution, second.solution)
    assert first.details == second.details


def test_annealing_finds_known_optimum_of_a_larger_graph():
    problem = random_maxcut(30, "regular", 0.1, seed=0)
    assert solve_classical(problem, "simulated_annealing").objective == pytest.approx(
        reference_optimum(problem).objective
    )


def test_sdp_relaxation_bounds_the_optimum():
    problem = random_maxcut(14, weighted=True, seed=3)
    result = solve_classical(problem, "goemans_williamson")
    assert result.details["relaxation_value"] >= reference_optimum(problem).objective - 1e-4


def test_problem_specific_algorithms_are_refused_elsewhere(small_maxcut):
    with pytest.raises(ValueError):
        solve_classical(small_maxcut, "held_karp")
