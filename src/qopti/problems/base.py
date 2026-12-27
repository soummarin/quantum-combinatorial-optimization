"""Common interface shared by the four optimization problems."""

from __future__ import annotations

import hashlib
import json
import math
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np

from qopti.formulations.qubo import Qubo

Sense = Literal["max", "min"]


@dataclass(frozen=True)
class Evaluation:
    """Outcome of checking one candidate against the *original* problem.

    ``objective`` is NaN whenever ``feasible`` is False: an invalid candidate never
    receives a score, and ``violations`` says what is wrong with it.
    """

    solution: Any
    objective: float
    feasible: bool
    violations: tuple[str, ...] = ()


class Problem(ABC):
    """A problem instance with a native objective, constraints and a QUBO encoding.

    The ``*_state`` methods define the search space used by simulated annealing and the
    genetic algorithm. States are always cheap to vary, and need not equal solutions
    (job-shop states are operation sequences, its solutions are start times).
    """

    kind: ClassVar[str]
    sense: ClassVar[Sense]

    def __init__(self, metadata: dict[str, Any] | None = None) -> None:
        self.metadata: dict[str, Any] = dict(metadata or {})

    # --- original problem -----------------------------------------------------------
    @property
    @abstractmethod
    def size(self) -> int:
        """Natural size: vertices, cities or operations."""

    @abstractmethod
    def objective(self, solution: Any) -> float:
        """Native objective, without any penalty term."""

    @abstractmethod
    def violations(self, solution: Any) -> tuple[str, ...]:
        """Human-readable list of violated constraints; empty means feasible."""

    @abstractmethod
    def greedy_solution(self) -> Any:
        """Deterministic, feasible, problem-specific constructive heuristic."""

    def is_feasible(self, solution: Any) -> bool:
        return not self.violations(solution)

    def evaluate(self, solution: Any) -> Evaluation:
        problems = self.violations(solution)
        value = math.nan if problems else float(self.objective(solution))
        return Evaluation(solution, value, not problems, problems)

    # --- QUBO encoding --------------------------------------------------------------
    @property
    @abstractmethod
    def num_qubits(self) -> int:
        """Number of binary variables in the QUBO encoding."""

    @abstractmethod
    def default_penalty(self) -> float:
        """A penalty weight proven to make every QUBO ground state feasible."""

    @abstractmethod
    def to_qubo(self, penalty: float | None = None) -> Qubo:
        """QUBO whose minimum encodes the optimum of the original problem."""

    @abstractmethod
    def encode(self, solution: Any) -> np.ndarray:
        """Bit vector of a feasible solution."""

    @abstractmethod
    def evaluate_bits(self, bits: np.ndarray) -> Evaluation:
        """Decode without repair, then check against the original constraints."""

    def encoded_objective(self, solution: Any) -> float:
        """QUBO energy expected for a feasible solution."""
        value = float(self.objective(solution))
        return -value if self.sense == "max" else value

    # --- search space ---------------------------------------------------------------
    @abstractmethod
    def random_state(self, rng: np.random.Generator) -> Any: ...

    @abstractmethod
    def neighbor_state(self, state: Any, rng: np.random.Generator) -> Any: ...

    @abstractmethod
    def crossover_states(self, a: Any, b: Any, rng: np.random.Generator) -> Any: ...

    @abstractmethod
    def state_cost(self, state: Any) -> float:
        """Cost to minimize; may price constraint violations."""

    @abstractmethod
    def state_solution(self, state: Any) -> Any: ...

    @abstractmethod
    def state_count(self) -> int:
        """Size of the space walked by :meth:`iter_states`."""

    @abstractmethod
    def iter_states(self) -> Iterator[Any]:
        """Enumerate a set of states guaranteed to contain an optimum."""

    # --- serialization --------------------------------------------------------------
    @abstractmethod
    def payload(self) -> dict[str, Any]:
        """JSON-ready data that fully determines the instance."""

    @classmethod
    @abstractmethod
    def from_payload(cls, payload: dict[str, Any], metadata: dict[str, Any]) -> Problem: ...

    @property
    def instance_id(self) -> str:
        """Content hash: equal data gives an equal ID, whatever generated it."""
        canonical = json.dumps(self.payload(), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode()).hexdigest()[:10]
        return f"{self.kind}-{self.size}-{digest}"

    def rng(self, seed: int, stream: int) -> np.random.Generator:
        """Generator that depends on the instance too.

        Seeding by run seed alone would give every instance the same random angles, so
        results averaged over instances would rest on only as many draws as there are seeds.
        """
        return np.random.default_rng([seed, stream, int(self.instance_id[-8:], 16)])

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "instance_id": self.instance_id,
            "size": self.size,
            "num_qubits": self.num_qubits,
            "payload": self.payload(),
            "metadata": self.metadata,
        }

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.instance_id} qubits={self.num_qubits}>"
