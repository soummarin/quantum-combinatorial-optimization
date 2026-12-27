"""Problem modules and the instance registry."""

from __future__ import annotations

from typing import Any

from qopti.problems.base import Evaluation, Problem
from qopti.problems.coloring import GraphColoring, random_coloring
from qopti.problems.jobshop import JobShop, random_jobshop
from qopti.problems.maxcut import MaxCut, random_maxcut
from qopti.problems.tsp import TSP, random_tsp

PROBLEM_TYPES: dict[str, type[Problem]] = {
    cls.kind: cls for cls in (MaxCut, GraphColoring, TSP, JobShop)
}
GENERATORS = {
    "maxcut": random_maxcut,
    "coloring": random_coloring,
    "tsp": random_tsp,
    "jobshop": random_jobshop,
}


def generate(kind: str, **parameters: Any) -> Problem:
    """Generate an instance by problem kind; see each generator for its parameters."""
    if kind not in GENERATORS:
        raise ValueError(f"unknown problem {kind!r}; expected one of {sorted(GENERATORS)}")
    return GENERATORS[kind](**parameters)


def problem_from_dict(data: dict[str, Any]) -> Problem:
    """Rebuild an instance from :meth:`Problem.to_dict` and verify its content hash."""
    problem = PROBLEM_TYPES[data["kind"]].from_payload(data["payload"], data.get("metadata", {}))
    expected = data.get("instance_id")
    if expected is not None and expected != problem.instance_id:
        raise ValueError(f"instance hash mismatch: {expected} != {problem.instance_id}")
    return problem


__all__ = [
    "GENERATORS",
    "PROBLEM_TYPES",
    "TSP",
    "Evaluation",
    "GraphColoring",
    "JobShop",
    "MaxCut",
    "Problem",
    "generate",
    "problem_from_dict",
    "random_coloring",
    "random_jobshop",
    "random_maxcut",
    "random_tsp",
]
