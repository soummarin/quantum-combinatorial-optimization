"""Symmetric or asymmetric Traveling Salesperson Problem.

City 0 is fixed at position 0, which removes the rotational symmetry and reduces the
position encoding from ``n^2`` to ``(n - 1)^2`` qubits. ``x[i,t] = 1`` means city i is
visited at position t, for i, t in 1..n-1::

    E = sum_i D[0,i] x[i,1] + sum_i D[i,0] x[i,n-1]
      + sum_{t=1}^{n-2} sum_{i != j} D[i,j] x[i,t] x[j,t+1]
      + A sum_i (1 - sum_t x[i,t])^2 + A sum_t (1 - sum_i x[i,t])^2
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from typing import Any, ClassVar

import numpy as np

from qopti.formulations.qubo import Qubo, QuboBuilder
from qopti.problems.base import Evaluation, Problem, Sense


class TSP(Problem):
    """Minimum-cost Hamiltonian tour. Solutions are city orders starting with city 0."""

    kind: ClassVar[str] = "tsp"
    sense: ClassVar[Sense] = "min"

    def __init__(
        self,
        distances: np.ndarray,
        coordinates: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(metadata)
        d = np.asarray(distances, dtype=float)
        if d.ndim != 2 or d.shape[0] != d.shape[1] or d.shape[0] < 3:
            raise ValueError("distances must be a square matrix over at least 3 cities")
        if np.any(d < 0) or np.any(np.diag(d) != 0):
            raise ValueError("distances must be non-negative with a zero diagonal")
        self.distances = d
        self.coordinates = None if coordinates is None else np.asarray(coordinates, dtype=float)

    @property
    def size(self) -> int:
        return self.distances.shape[0]

    def objective(self, solution: np.ndarray) -> float:
        tour = np.asarray(solution, dtype=int)
        return float(self.distances[tour, np.roll(tour, -1)].sum())

    def violations(self, solution: np.ndarray) -> tuple[str, ...]:
        tour = [int(c) for c in solution]
        if sorted(tour) != list(range(self.size)):
            return ("tour does not visit every city exactly once",)
        return ()

    def greedy_solution(self) -> np.ndarray:
        """Nearest neighbor from every start city, best one improved by 2-opt."""
        tours = [self._nearest_neighbor(start) for start in range(self.size)]
        return self._canonical(self._two_opt(min(tours, key=self.objective)))

    def _nearest_neighbor(self, start: int) -> np.ndarray:
        tour, left = [start], set(range(self.size)) - {start}
        while left:
            here = tour[-1]
            nearest = min(left, key=lambda c: (self.distances[here, c], c))
            tour.append(nearest)
            left.remove(nearest)
        return np.array(tour)

    def _two_opt(self, tour: np.ndarray) -> np.ndarray:
        best, best_cost = tour, self.objective(tour)
        improved = True
        while improved:
            improved = False
            for i, j in itertools.combinations(range(1, self.size), 2):
                candidate = np.concatenate([best[:i], best[i : j + 1][::-1], best[j + 1 :]])
                cost = self.objective(candidate)
                if cost < best_cost - 1e-9:
                    best, best_cost, improved = candidate, cost, True
        return best

    @staticmethod
    def _canonical(tour: np.ndarray) -> np.ndarray:
        """Rotate so that city 0 comes first."""
        return np.roll(tour, -int(np.flatnonzero(tour == 0)[0]))

    # --- encoding -------------------------------------------------------------------
    @property
    def num_qubits(self) -> int:
        return (self.size - 1) ** 2

    def _x(self, city: int, position: int) -> int:
        return (city - 1) * (self.size - 1) + (position - 1)

    def default_penalty(self) -> float:
        """Heuristic tour length + 1.

        Distances are non-negative, so an assignment violating any constraint has energy of
        at least one penalty unit, which already exceeds a known feasible tour.
        """
        return self.objective(self.greedy_solution()) + 1.0

    def to_qubo(self, penalty: float | None = None) -> Qubo:
        a = self.default_penalty() if penalty is None else penalty
        n, d = self.size, self.distances
        builder = QuboBuilder(self.num_qubits)
        inner = range(1, n)
        for i in inner:
            builder.add_linear(self._x(i, 1), d[0, i])
            builder.add_linear(self._x(i, n - 1), d[i, 0])
            builder.add_exactly_one([self._x(i, t) for t in inner], a)
            builder.add_exactly_one([self._x(j, i) for j in inner], a)
        for t in range(1, n - 1):
            for i, j in itertools.permutations(inner, 2):
                builder.add_quadratic(self._x(i, t), self._x(j, t + 1), d[i, j])
        return builder.build()

    def encode(self, solution: np.ndarray) -> np.ndarray:
        bits = np.zeros(self.num_qubits, dtype=np.int8)
        for position, city in enumerate(self._canonical(np.asarray(solution))):
            if position:
                bits[self._x(int(city), position)] = 1
        return bits

    def evaluate_bits(self, bits: np.ndarray) -> Evaluation:
        m = self.size - 1
        x = np.asarray(bits).reshape(m, m)
        bad = [f"city {i + 1} visited {int(k)} times" for i, k in enumerate(x.sum(1)) if k != 1]
        bad += [f"position {t + 1} holds {int(k)} cities" for t, k in enumerate(x.sum(0)) if k != 1]
        if bad:
            return Evaluation(None, math.nan, False, tuple(bad))
        return self.evaluate(np.concatenate([[0], x.argmax(axis=0) + 1]))

    # --- search space ---------------------------------------------------------------
    def random_state(self, rng: np.random.Generator) -> np.ndarray:
        return np.concatenate([[0], rng.permutation(np.arange(1, self.size))])

    def neighbor_state(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Random 2-opt move (segment reversal) that keeps city 0 first."""
        i, j = np.sort(rng.integers(1, self.size, 2))
        return np.concatenate([state[:i], state[i : j + 1][::-1], state[j + 1 :]])

    def crossover_states(
        self, a: np.ndarray, b: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Order crossover: keep a slice of one parent, fill in the other's order."""
        i, j = np.sort(rng.integers(1, self.size, 2))
        kept = a[i : j + 1]
        rest = b[~np.isin(b, kept)]
        return np.concatenate([rest[:i], kept, rest[i:]])

    def state_cost(self, state: np.ndarray) -> float:
        return self.objective(state)

    def state_solution(self, state: np.ndarray) -> np.ndarray:
        return state

    def state_count(self) -> int:
        return math.factorial(self.size - 1)

    def iter_states(self) -> Iterator[np.ndarray]:
        for order in itertools.permutations(range(1, self.size)):
            yield np.array((0, *order))

    # --- serialization --------------------------------------------------------------
    def payload(self) -> dict[str, Any]:
        coords = None if self.coordinates is None else self.coordinates.tolist()
        return {"distances": self.distances.tolist(), "coordinates": coords}

    @classmethod
    def from_payload(cls, payload: dict[str, Any], metadata: dict[str, Any]) -> TSP:
        return cls(np.array(payload["distances"]), payload.get("coordinates"), metadata)


def random_tsp(n: int, seed: int = 0) -> TSP:
    """Cities uniform on a 100 x 100 integer grid, Euclidean distances rounded to 0.01."""
    rng = np.random.default_rng([seed, n, 202])
    cells = rng.choice(101 * 101, size=n, replace=False)
    coords = np.stack([cells // 101, cells % 101], axis=1).astype(float)
    distances = np.round(np.linalg.norm(coords[:, None] - coords[None], axis=2), 2)
    return TSP(distances, coords, {"family": "euclidean", "generator_seed": seed})
