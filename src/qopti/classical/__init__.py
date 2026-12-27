"""Classical solvers behind one entry point."""

from __future__ import annotations

from typing import Any

from qopti.classical.exact import solve_by_enumeration, solve_cp_sat, solve_held_karp
from qopti.classical.heuristics import HEURISTICS
from qopti.problems import Problem
from qopti.results import SolveResult

CLASSICAL_ALGORITHMS = ("enumeration", "held_karp", "cp_sat", *HEURISTICS)


def applicable_algorithms(problem: Problem) -> tuple[str, ...]:
    """Classical algorithms defined for this problem kind (size limits still apply)."""
    special = {"held_karp": "tsp", "goemans_williamson": "maxcut"}
    return tuple(a for a in CLASSICAL_ALGORITHMS if special.get(a, problem.kind) == problem.kind)


def solve_classical(
    problem: Problem, algorithm: str, seed: int = 0, **parameters: Any
) -> SolveResult:
    """Run one classical algorithm by name."""
    if algorithm not in applicable_algorithms(problem):
        raise ValueError(f"{algorithm!r} is not available for {problem.kind}")
    if algorithm == "enumeration":
        return solve_by_enumeration(problem)
    if algorithm == "held_karp":
        return solve_held_karp(problem)
    if algorithm == "cp_sat":
        return solve_cp_sat(problem, seed=seed, **parameters)
    return HEURISTICS[algorithm](problem, seed=seed, **parameters)


def reference_optimum(problem: Problem) -> SolveResult:
    """Proven optimum used as the denominator of every ratio.

    Raises instead of returning an unproven incumbent, so no ratio can silently be
    computed against something that is not an optimum.
    """
    result = solve_cp_sat(problem, work_limit=120.0)
    if result.status.value != "optimal":
        raise RuntimeError(f"no optimality proof for {problem.instance_id}: {result.status}")
    return result


__all__ = ["CLASSICAL_ALGORITHMS", "applicable_algorithms", "reference_optimum", "solve_classical"]
