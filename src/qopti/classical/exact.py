"""Exact solvers: enumeration, Held-Karp, and CP-SAT integer programming."""

from __future__ import annotations

import itertools
import math

import numpy as np
from ortools.sat.python import cp_model

from qopti.formulations.qubo import index_to_bits
from qopti.problems import TSP, GraphColoring, JobShop, MaxCut, Problem
from qopti.results import SolveResult, Source, Status, timed

MAX_ENUMERATED_STATES = 1_000_000


def solve_by_enumeration(problem: Problem) -> SolveResult:
    """Walk the native solution space. Max-Cut uses the vectorized QUBO enumeration."""
    count = problem.state_count()
    if isinstance(problem, MaxCut):
        with timed() as clock:
            solution = index_to_bits(int(np.argmin(problem.to_qubo().all_energies())), problem.size)
        count = 2**problem.size
    else:
        if count > MAX_ENUMERATED_STATES:
            raise ValueError(f"{count} states exceed the limit of {MAX_ENUMERATED_STATES}")
        best, solution = math.inf, None
        with timed() as clock:
            for state in problem.iter_states():
                candidate = problem.evaluate(problem.state_solution(state))
                if candidate.feasible and candidate.objective < best:
                    best, solution = candidate.objective, candidate.solution
    return _exact_result("enumeration", problem, solution, clock, count)


def solve_held_karp(problem: TSP) -> SolveResult:
    """Dynamic programming over subsets, O(2^n n^2)."""
    n, d = problem.size, problem.distances
    if n > 16:
        raise ValueError("Held-Karp is limited to 16 cities here")
    with timed() as clock:
        cost = {(1 << i, i): (d[0, i], 0) for i in range(1, n)}
        for r in range(2, n):
            for subset in itertools.combinations(range(1, n), r):
                mask = sum(1 << i for i in subset)
                for last in subset:
                    rest = mask ^ (1 << last)
                    cost[mask, last] = min(
                        (cost[rest, k][0] + d[k, last], k) for k in subset if k != last
                    )
        mask = (1 << n) - 2
        last = min(range(1, n), key=lambda k: cost[mask, k][0] + d[k, 0])
        tour = []
        while last:
            tour.append(last)
            mask, last = mask ^ (1 << last), cost[mask, last][1]
        solution = np.array([0, *reversed(tour)])
    return _exact_result("held_karp", problem, solution, clock, len(cost))


def _exact_result(name, problem, solution, clock, count) -> SolveResult:
    found = solution is not None
    return SolveResult(
        algorithm=name,
        source=Source.EXACT,
        status=Status.OPTIMAL if found else Status.INFEASIBLE,
        solution=solution,
        objective=problem.evaluate(solution).objective if found else math.nan,
        feasible=found,
        runtime_s=clock.wall,
        cpu_time_s=clock.cpu,
        num_evaluations=count,
    )


def _integer_scale(values: np.ndarray) -> int:
    """Smallest power of ten that turns ``values`` into integers (at most 10^6)."""
    for exponent in range(7):
        if np.allclose(values * 10**exponent, np.round(values * 10**exponent), atol=1e-6):
            return 10**exponent
    raise ValueError("CP-SAT needs coefficients with at most 6 decimals")


def solve_cp_sat(problem: Problem, work_limit: float = 30.0, seed: int = 0) -> SolveResult:
    """Integer programming with OR-Tools CP-SAT.

    ``work_limit`` is CP-SAT *deterministic time* (roughly seconds), so whether a run stops
    early does not depend on machine load. One worker is used, which keeps the search
    deterministic and the CPU comparison with the other single-threaded methods fair.
    """
    builders = {
        MaxCut: _maxcut_model, GraphColoring: _coloring_model,
        TSP: _tsp_model, JobShop: _jobshop_model,
    }  # fmt: skip
    model, extract, scale = builders[type(problem)](problem)
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = seed
    solver.parameters.max_deterministic_time = work_limit
    with timed() as clock:
        code = solver.solve(model)
    status = {
        cp_model.OPTIMAL: Status.OPTIMAL,
        cp_model.FEASIBLE: Status.FEASIBLE,
        cp_model.INFEASIBLE: Status.INFEASIBLE,
    }.get(code, Status.NO_SOLUTION)
    found = status in (Status.OPTIMAL, Status.FEASIBLE)
    solution = extract(solver) if found else None
    evaluation = problem.evaluate(solution) if found else None
    if found and not evaluation.feasible:
        raise RuntimeError(f"CP-SAT returned an invalid solution: {evaluation.violations}")
    return SolveResult(
        algorithm="cp_sat",
        # Without an optimality proof the incumbent is only as good as a heuristic's.
        source=Source.EXACT if status in (Status.OPTIMAL, Status.INFEASIBLE) else Source.HEURISTIC,
        status=status,
        solution=solution,
        objective=evaluation.objective if found else math.nan,
        feasible=found,
        runtime_s=clock.wall,
        cpu_time_s=clock.cpu,
        num_evaluations=int(solver.num_branches),
        seed=seed,
        parameters={"work_limit": work_limit, "workers": 1},
        details={
            "bound": solver.best_objective_bound / scale if found else None,
            "conflicts": int(solver.num_conflicts),
        },
    )


def _maxcut_model(problem: MaxCut):
    model = cp_model.CpModel()
    x = [model.new_bool_var(f"x{i}") for i in range(problem.size)]
    scale = _integer_scale(np.array([w for *_, w in problem.edges]))
    terms = []
    for i, j, w in problem.edges:
        cut = model.new_bool_var(f"e{i}_{j}")
        model.add(cut <= x[i] + x[j])
        model.add(cut <= 2 - x[i] - x[j])
        terms.append(round(w * scale) * cut)
    model.add(x[-1] == 0)
    model.maximize(sum(terms))
    return model, lambda s: np.array([s.value(v) for v in x], dtype=np.int8), scale


def _coloring_model(problem: GraphColoring):
    model = cp_model.CpModel()
    k = problem.num_colors
    color = [model.new_int_var(0, k - 1, f"c{v}") for v in range(problem.n)]
    for u, v in problem.edges:
        model.add(color[u] != color[v])
    # Vertex v may only open color v: breaks the color-permutation symmetry.
    for v in range(min(problem.n, k)):
        model.add(color[v] <= v)
    if problem.mode == "min_colors":
        highest = model.new_int_var(0, k - 1, "highest")
        model.add_max_equality(highest, color)
        model.minimize(highest + 1)
    return model, lambda s: np.array([s.value(c) for c in color]), 1


def _tsp_model(problem: TSP):
    model = cp_model.CpModel()
    n, scale = problem.size, _integer_scale(problem.distances)
    arcs = [(i, j, model.new_bool_var(f"a{i}_{j}")) for i, j in itertools.permutations(range(n), 2)]
    model.add_circuit(arcs)
    model.minimize(sum(round(problem.distances[i, j] * scale) * a for i, j, a in arcs))

    def extract(solver: cp_model.CpSolver) -> np.ndarray:
        following = {i: j for i, j, a in arcs if solver.value(a)}
        tour = [0]
        while len(tour) < n:
            tour.append(following[tour[-1]])
        return np.array(tour)

    return model, extract, scale


def _jobshop_model(problem: JobShop):
    model = cp_model.CpModel()
    horizon = sum(p for job in problem.jobs for _, p in job)
    starts, by_machine = {}, {}
    makespan = model.new_int_var(0, horizon, "makespan")
    for j, k in problem.operations:
        machine, duration = problem.jobs[j][k]
        start = model.new_int_var(0, horizon, f"s{j}_{k}")
        starts[j, k] = start
        interval = model.new_fixed_size_interval_var(start, duration, f"i{j}_{k}")
        by_machine.setdefault(machine, []).append(interval)
        if k:
            model.add(start >= starts[j, k - 1] + problem.jobs[j][k - 1][1])
        model.add(makespan >= start + duration)
    for intervals in by_machine.values():
        model.add_no_overlap(intervals)
    model.minimize(makespan)

    def extract(solver: cp_model.CpSolver) -> list[list[int]]:
        return [
            [solver.value(starts[j, k]) for k in range(len(job))]
            for j, job in enumerate(problem.jobs)
        ]

    return model, extract, 1
