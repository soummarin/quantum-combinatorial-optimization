"""Result container and provenance labels shared by every solver."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np


class Source(StrEnum):
    """Where a result came from. Shown verbatim in the API and dashboard."""

    EXACT = "exact_classical"
    HEURISTIC = "classical_heuristic"
    IDEAL_SIMULATION = "ideal_quantum_simulation"
    NOISY_SIMULATION = "noisy_quantum_simulation"
    HARDWARE = "real_quantum_hardware"


class Status(StrEnum):
    """Termination status. Only ``OPTIMAL`` carries a proof of optimality."""

    OPTIMAL = "optimal"
    FEASIBLE = "feasible_not_proven_optimal"
    HEURISTIC = "heuristic_completed"
    INFEASIBLE = "proven_infeasible"
    NO_SOLUTION = "no_feasible_solution_found"


@dataclass
class SolveResult:
    """One solver run. ``objective`` is NaN when no feasible solution was found."""

    algorithm: str
    source: Source
    status: Status
    solution: Any
    objective: float
    feasible: bool
    runtime_s: float = 0.0
    cpu_time_s: float = 0.0
    num_evaluations: int = 0
    seed: int | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class Timer:
    wall: float = 0.0
    cpu: float = 0.0


@contextmanager
def timed() -> Iterator[Timer]:
    """Measure wall-clock and process CPU time."""
    timer = Timer()
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        yield timer
    finally:
        timer.wall = time.perf_counter() - wall
        timer.cpu = time.process_time() - cpu


def to_jsonable(value: Any) -> Any:
    """Recursively convert numpy containers and scalars to plain Python types."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(v) for v in value]
    return value
