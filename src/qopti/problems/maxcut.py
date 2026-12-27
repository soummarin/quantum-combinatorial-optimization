"""Weighted Maximum Cut.

maximize  C(x) = sum_{(i,j) in E} w_ij (x_i + x_j - 2 x_i x_j),   x in {0,1}^n

There are no constraints, so the QUBO is simply ``-C(x)`` and needs no penalty.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar, Literal

import networkx as nx
import numpy as np

from qopti.formulations.qubo import Qubo, index_to_bits
from qopti.problems.base import Evaluation, Problem, Sense

GraphFamily = Literal["erdos_renyi", "regular", "barabasi_albert", "watts_strogatz", "complete"]


class MaxCut(Problem):
    """Max-Cut on an undirected graph with non-negative edge weights."""

    kind: ClassVar[str] = "maxcut"
    sense: ClassVar[Sense] = "max"

    def __init__(self, weights: np.ndarray, metadata: dict[str, Any] | None = None) -> None:
        super().__init__(metadata)
        w = np.asarray(weights, dtype=float)
        if w.ndim != 2 or w.shape[0] != w.shape[1] or not np.allclose(w, w.T):
            raise ValueError("weights must be a symmetric square matrix")
        if np.any(np.diag(w) != 0):
            raise ValueError("self-loops are not allowed")
        if np.any(w < 0):
            # With negative weights the optimum can be 0 and C/C* stops being a ratio.
            raise ValueError("negative weights are not supported")
        self.weights = w

    @property
    def size(self) -> int:
        return self.weights.shape[0]

    @property
    def edges(self) -> list[tuple[int, int, float]]:
        rows, cols = np.nonzero(np.triu(self.weights))
        return [
            (int(i), int(j), float(self.weights[i, j])) for i, j in zip(rows, cols, strict=True)
        ]

    def objective(self, solution: np.ndarray) -> float:
        s = np.asarray(solution, dtype=float)
        return float(s @ self.weights @ (1.0 - s))

    def violations(self, solution: np.ndarray) -> tuple[str, ...]:
        s = np.asarray(solution)
        if s.shape != (self.size,) or not np.isin(s, (0, 1)).all():
            return ("solution is not a 0/1 vector over all vertices",)
        return ()

    def greedy_solution(self) -> np.ndarray:
        """Place vertices by decreasing weighted degree, then 1-flip to a local optimum."""
        side = np.zeros(self.size)  # +1/-1 once placed
        for v in np.argsort(-self.weights.sum(axis=1), kind="stable"):
            side[v] = -1.0 if self.weights[v] @ side > 0 else 1.0
        field = self.weights @ side
        while True:
            gain = side * field  # cut change when flipping each vertex
            v = int(np.argmax(gain))
            if gain[v] <= 1e-9:
                return ((1 - side) / 2).astype(np.int8)
            side[v] = -side[v]
            field += 2 * side[v] * self.weights[v]

    # --- encoding -------------------------------------------------------------------
    @property
    def num_qubits(self) -> int:
        return self.size

    def default_penalty(self) -> float:
        return 0.0

    def to_qubo(self, penalty: float | None = None) -> Qubo:
        return Qubo(np.triu(2.0 * self.weights, 1) - np.diag(self.weights.sum(axis=1)))

    def encode(self, solution: np.ndarray) -> np.ndarray:
        return np.asarray(solution, dtype=np.int8)

    def evaluate_bits(self, bits: np.ndarray) -> Evaluation:
        return self.evaluate(np.asarray(bits, dtype=np.int8))

    # --- search space ---------------------------------------------------------------
    def random_state(self, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, 2, self.size, dtype=np.int8)

    def neighbor_state(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        new = state.copy()
        new[rng.integers(self.size)] ^= 1
        return new

    def crossover_states(
        self, a: np.ndarray, b: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        # x and its complement are the same cut: align the parents before mixing them.
        mate = b if np.count_nonzero(a != b) * 2 <= self.size else 1 - b
        return np.where(rng.random(self.size) < 0.5, a, mate).astype(np.int8)

    def state_cost(self, state: np.ndarray) -> float:
        return -self.objective(state)

    def state_solution(self, state: np.ndarray) -> np.ndarray:
        return state

    def state_count(self) -> int:
        return 2 ** (self.size - 1)

    def iter_states(self) -> Iterator[np.ndarray]:
        # The last vertex is fixed to side 0, removing the global flip symmetry.
        for index in range(self.state_count()):
            yield index_to_bits(index, self.size)

    # --- serialization --------------------------------------------------------------
    def payload(self) -> dict[str, Any]:
        return {"n": self.size, "edges": [list(e) for e in self.edges]}

    @classmethod
    def from_payload(cls, payload: dict[str, Any], metadata: dict[str, Any]) -> MaxCut:
        w = np.zeros((payload["n"], payload["n"]))
        for i, j, value in payload["edges"]:
            w[i, j] = w[j, i] = value
        return cls(w, metadata)


def generate_graph(n: int, family: GraphFamily, density: float, seed: int) -> nx.Graph:
    """Connected random graph whose expected edge density is close to ``density``.

    ``density`` sets the edge probability (Erdos-Renyi), the degree (regular and
    Watts-Strogatz) or the attachment count (Barabasi-Albert); it is ignored for complete
    graphs. The realized density is recorded in the instance metadata.
    """
    if n < 2:
        raise ValueError("a graph needs at least two vertices")
    if not 0 < density <= 1:
        raise ValueError("density must be in (0, 1]")
    target_degree = density * (n - 1)
    for attempt in range(1000):
        graph_seed = seed * 1000 + attempt
        if family == "erdos_renyi":
            graph = nx.gnp_random_graph(n, density, seed=graph_seed)
        elif family == "regular":
            degree = min(n - 1, max(2, round(target_degree)))
            degree -= (degree * n) % 2
            graph = nx.random_regular_graph(max(degree, 1), n, seed=graph_seed)
        elif family == "barabasi_albert":
            # A BA graph has m (n - m) edges; pick m closest to the requested density.
            wanted = density * n * (n - 1) / 2
            m = min(range(1, n), key=lambda k: abs(k * (n - k) - wanted))
            graph = nx.barabasi_albert_graph(n, m, seed=graph_seed)
        elif family == "watts_strogatz":
            k = min(n - 1, max(2, 2 * round(target_degree / 2)))
            graph = nx.watts_strogatz_graph(n, k, 0.3, seed=graph_seed)
        elif family == "complete":
            graph = nx.complete_graph(n)
        else:
            raise ValueError(f"unknown graph family {family!r}")
        if nx.is_connected(graph):
            return graph
    raise RuntimeError(f"no connected {family} graph found for n={n}, density={density}")


def random_maxcut(
    n: int,
    family: GraphFamily = "erdos_renyi",
    density: float = 0.5,
    weighted: bool = False,
    seed: int = 0,
) -> MaxCut:
    """Random instance; weights are 1, or uniform integers in 1..10 when ``weighted``."""
    graph = generate_graph(n, family, density, seed)
    rng = np.random.default_rng([seed, n, 101])
    w = np.zeros((n, n))
    for i, j in sorted(tuple(sorted(e)) for e in graph.edges):
        w[i, j] = w[j, i] = float(rng.integers(1, 11)) if weighted else 1.0
    return MaxCut(
        w,
        {
            "family": family,
            "density_requested": density,
            "density": round(nx.density(graph), 4),
            "weighted": weighted,
            "generator_seed": seed,
        },
    )
