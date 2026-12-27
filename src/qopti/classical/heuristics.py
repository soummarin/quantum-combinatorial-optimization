"""Classical heuristics: greedy, random sampling, simulated annealing, genetic, SDP."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from qopti.problems import MaxCut, Problem
from qopti.results import SolveResult, Source, Status, timed


def _heuristic_result(
    name: str, problem: Problem, solution: Any, clock, evaluations: int, seed: int | None,
    parameters: dict[str, Any] | None = None, details: dict[str, Any] | None = None,
) -> SolveResult:  # fmt: skip
    evaluation = problem.evaluate(solution)
    return SolveResult(
        algorithm=name,
        source=Source.HEURISTIC,
        status=Status.HEURISTIC if evaluation.feasible else Status.NO_SOLUTION,
        solution=solution,
        objective=evaluation.objective,
        feasible=evaluation.feasible,
        runtime_s=clock.wall,
        cpu_time_s=clock.cpu,
        num_evaluations=evaluations,
        seed=seed,
        parameters=parameters or {},
        details=details or {},
    )


def solve_greedy(problem: Problem) -> SolveResult:
    """The problem's own constructive heuristic (local search, DSATUR, NN+2-opt, dispatch)."""
    with timed() as clock:
        solution = problem.greedy_solution()
    return _heuristic_result("greedy", problem, solution, clock, 1, None)


def solve_random(problem: Problem, samples: int = 1024, seed: int = 0) -> SolveResult:
    """Best of ``samples`` uniform states: the floor any useful method must clear."""
    rng = np.random.default_rng(seed)
    with timed() as clock:
        states = [problem.random_state(rng) for _ in range(samples)]
        costs = np.array([problem.state_cost(s) for s in states])
        best = states[int(np.argmin(costs))]
    return _heuristic_result(
        "random_sampling", problem, problem.state_solution(best), clock, samples, seed,
        {"samples": samples},
        # For Max-Cut the state cost is minus the cut, so this is the mean random cut.
        {"mean_cut": -float(costs.mean())} if isinstance(problem, MaxCut) else {},
    )  # fmt: skip


def solve_simulated_annealing(
    problem: Problem, steps: int | None = None, restarts: int = 4, seed: int = 0
) -> SolveResult:
    """Metropolis annealing on the native search space with geometric cooling.

    Temperatures are set from sampled uphill moves: the start accepts a typical one with
    probability 0.8 and the end with probability 0.001. Max-Cut switches to an incremental
    multi-replica version of the same algorithm. ``steps`` defaults to 200 per unit of
    problem size (at least 4000), so larger instances are not under-annealed.
    """
    steps = max(4000, 200 * problem.size) if steps is None else steps
    parameters = {"steps": steps, "restarts": restarts}
    rng = np.random.default_rng(seed)
    with timed() as clock:
        if isinstance(problem, MaxCut):
            solution, history = _anneal_maxcut(problem, steps, restarts, rng)
            evaluations = steps * restarts
        else:
            solution, history, evaluations = _anneal_generic(problem, steps, restarts, rng)
    return _heuristic_result(
        "simulated_annealing", problem, solution, clock, evaluations, seed, parameters,
        {"history": history},
    )  # fmt: skip


def _temperatures(uphill: np.ndarray, steps: int) -> np.ndarray:
    typical = float(np.mean(uphill)) if uphill.size else 1.0
    return np.geomspace(typical / -math.log(0.8), typical / -math.log(0.001), steps)


def _anneal_generic(problem, steps, restarts, rng) -> tuple[Any, list[float], int]:
    probe = problem.random_state(rng)
    probe_cost, deltas = problem.state_cost(probe), []
    for _ in range(100):
        probe = problem.neighbor_state(probe, rng)
        cost = problem.state_cost(probe)
        deltas.append(cost - probe_cost)
        probe_cost = cost
    schedule = _temperatures(np.array([d for d in deltas if d > 0]), steps)
    best, best_cost, history = None, math.inf, []
    for _ in range(restarts):
        state = problem.random_state(rng)
        cost = problem.state_cost(state)
        for temperature, u in zip(schedule, rng.random(steps), strict=True):
            candidate = problem.neighbor_state(state, rng)
            new_cost = problem.state_cost(candidate)
            if new_cost <= cost or u < math.exp((cost - new_cost) / temperature):
                state, cost = candidate, new_cost
            if cost < best_cost:
                best, best_cost = state, cost
            history.append(best_cost)
    stride = max(1, len(history) // 200)
    return problem.state_solution(best), history[::stride], restarts * (steps + 1) + 101


def _anneal_maxcut(problem, steps, restarts, rng) -> tuple[np.ndarray, list[float]]:
    """All replicas flip the same randomly chosen vertex index, accepted independently."""
    w, n = problem.weights, problem.size
    spins = rng.choice([-1.0, 1.0], (restarts, n))
    field = spins @ w
    total = np.triu(w).sum()
    cut = (total - 0.5 * np.einsum("ri,ri->r", spins, field)) / 2
    loss = np.abs(field).ravel()
    schedule = _temperatures(loss[loss > 0], steps)
    vertices = np.concatenate([rng.permutation(n) for _ in range(steps // n + 1)])[:steps]
    best_cut, best = cut.copy(), spins.copy()
    history = []
    for temperature, v, u in zip(schedule, vertices, rng.random((steps, restarts)), strict=True):
        gain = spins[:, v] * field[:, v]
        accept = u < np.exp(np.minimum(gain / temperature, 0.0))
        flip = np.where(accept, -2.0 * spins[:, v], 0.0)
        spins[:, v] += flip
        field += flip[:, None] * w[v]
        cut += np.where(accept, gain, 0.0)
        better = cut > best_cut + 1e-9
        if better.any():
            best_cut[better], best[better] = cut[better], spins[better]
        history.append(-float(best_cut.max()))
    stride = max(1, steps // 200)
    return ((1 - best[np.argmax(best_cut)]) / 2).astype(np.int8), history[::stride]


def solve_genetic(
    problem: Problem, population: int = 40, generations: int = 100, seed: int = 0
) -> SolveResult:
    """Generational GA: tournament-of-3 selection, crossover, mutation, two elites."""
    rng = np.random.default_rng(seed)
    history = []
    with timed() as clock:
        states = [problem.random_state(rng) for _ in range(population)]
        costs = np.array([problem.state_cost(s) for s in states])
        for _ in range(generations):
            order = np.argsort(costs, kind="stable")
            children = [states[order[0]], states[order[1]]]
            while len(children) < population:
                parents = [
                    min(rng.integers(population, size=3), key=costs.__getitem__) for _ in range(2)
                ]
                child = states[parents[0]]
                if rng.random() < 0.9:
                    child = problem.crossover_states(child, states[parents[1]], rng)
                if rng.random() < 0.5:
                    child = problem.neighbor_state(child, rng)
                children.append(child)
            states = children
            costs = np.array([problem.state_cost(s) for s in states])
            history.append(float(costs.min()))
        solution = problem.state_solution(states[int(np.argmin(costs))])
    return _heuristic_result(
        "genetic_algorithm", problem, solution, clock, population * (generations + 1), seed,
        {"population": population, "generations": generations}, {"history": history},
    )  # fmt: skip


def goemans_williamson_vectors(
    problem: MaxCut, seed: int = 0, tolerance: float = 1e-7, max_sweeps: int = 2000
) -> np.ndarray:
    """Unit vectors for the Max-Cut SDP relaxation, by low-rank coordinate descent.

    Burer-Monteiro factorization of rank ceil(sqrt(2n)) + 1. Each update is the exact
    minimizer for one row. Convergence to the *global* SDP optimum is observed in practice
    but not certified here, so the 0.878 guarantee is not claimed for the output.
    """
    n, w = problem.size, problem.weights
    rank = math.ceil(math.sqrt(2 * n)) + 1
    v = np.random.default_rng(seed).normal(size=(n, rank))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    previous = math.inf
    for _ in range(max_sweeps):
        for i in range(n):
            g = w[i] @ v
            norm = np.linalg.norm(g)
            if norm > 1e-12:
                v[i] = -g / norm
        value = float(np.sum(w * (v @ v.T)))
        if previous - value < tolerance * max(1.0, abs(value)):
            break
        previous = value
    return v


def solve_goemans_williamson(problem: MaxCut, roundings: int = 100, seed: int = 0) -> SolveResult:
    """SDP relaxation followed by the best of ``roundings`` random hyperplanes."""
    rng = np.random.default_rng([seed, 1])
    with timed() as clock:
        v = goemans_williamson_vectors(problem, seed)
        sides = (rng.normal(size=(roundings, v.shape[1])) @ v.T < 0).astype(float)
        cuts = np.einsum("ri,ij,rj->r", sides, problem.weights, 1 - sides, optimize=True)
        solution = sides[int(np.argmax(cuts))].astype(np.int8)
    relaxation = float(np.sum(problem.weights * (1 - v @ v.T)) / 4)
    return _heuristic_result(
        "goemans_williamson", problem, solution, clock, roundings, seed,
        {"roundings": roundings},
        {"relaxation_value": relaxation, "mean_cut": float(cuts.mean())},
    )  # fmt: skip


HEURISTICS: dict[str, Callable[..., SolveResult]] = {
    "greedy": lambda problem, seed=0: solve_greedy(problem),
    "random_sampling": solve_random,
    "simulated_annealing": solve_simulated_annealing,
    "genetic_algorithm": solve_genetic,
    "goemans_williamson": solve_goemans_williamson,
}
