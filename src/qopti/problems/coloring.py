"""Graph coloring, as a fixed-k decision problem or as color minimization.

Binary variables: ``x[v,c] = 1`` if vertex v has color c, plus ``y[c] = 1`` if color c is
used (minimization mode only).

decision    E = A sum_v (1 - sum_c x_vc)^2 + A sum_{uv in E} sum_c x_uc x_vc
min_colors  the same, plus  sum_c y_c + A sum_{v,c} x_vc (1 - y_c)

The one-hot encoding costs ``n k`` (decision) or ``(n + 1) k`` (minimization) qubits.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import Any, ClassVar, Literal

import numpy as np

from qopti.formulations.qubo import Qubo, QuboBuilder
from qopti.problems.base import Evaluation, Problem, Sense
from qopti.problems.maxcut import GraphFamily, generate_graph

ColoringMode = Literal["decision", "min_colors"]


class GraphColoring(Problem):
    """Color ``n`` vertices with at most ``num_colors`` colors.

    In decision mode the objective is the number of monochromatic edges, so every feasible
    solution scores exactly 0 and only the feasibility rate is informative.
    """

    kind: ClassVar[str] = "coloring"
    sense: ClassVar[Sense] = "min"

    def __init__(
        self,
        n: int,
        edges: list[tuple[int, int]],
        num_colors: int,
        mode: ColoringMode = "min_colors",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(metadata)
        if mode not in ("decision", "min_colors"):
            raise ValueError(f"unknown coloring mode {mode!r}")
        if num_colors < 1:
            raise ValueError("num_colors must be positive")
        self.n = n
        self.edges = sorted({(min(u, v), max(u, v)) for u, v in edges})
        if any(u == v or u < 0 or v >= n for u, v in self.edges):
            raise ValueError("edges must join two distinct vertices in range")
        self.num_colors = num_colors
        self.mode: ColoringMode = mode
        self._edge_array = np.array(self.edges, dtype=int).reshape(-1, 2)

    @property
    def size(self) -> int:
        return self.n

    def conflicts(self, colors: np.ndarray) -> int:
        """Number of monochromatic edges."""
        c = np.asarray(colors)
        return int(np.count_nonzero(c[self._edge_array[:, 0]] == c[self._edge_array[:, 1]]))

    def objective(self, solution: np.ndarray) -> float:
        if self.mode == "decision":
            return float(self.conflicts(solution))
        return float(np.unique(solution).size)

    def violations(self, solution: np.ndarray) -> tuple[str, ...]:
        colors = np.asarray(solution)
        if colors.shape != (self.n,) or ((colors < 0) | (colors >= self.num_colors)).any():
            return (f"every vertex needs one color in 0..{self.num_colors - 1}",)
        return tuple(
            f"edge ({u},{v}) is monochromatic" for u, v in self.edges if colors[u] == colors[v]
        )

    def greedy_solution(self) -> np.ndarray:
        """DSATUR. May need more than ``num_colors`` colors, which then reads as infeasible."""
        return dsatur(self.n, self.edges)

    # --- encoding -------------------------------------------------------------------
    @property
    def num_qubits(self) -> int:
        return self.n * self.num_colors + (self.num_colors if self.mode == "min_colors" else 0)

    def _x(self, v: int, c: int) -> int:
        return v * self.num_colors + c

    def _y(self, c: int) -> int:
        return self.n * self.num_colors + c

    def default_penalty(self) -> float:
        """``num_colors + 1``.

        The objective is non-negative and at most ``num_colors`` on a feasible point, while
        any violation costs at least one penalty unit, so no infeasible state can win.
        In decision mode the objective is the penalty itself and any positive value works.
        """
        return 1.0 if self.mode == "decision" else self.num_colors + 1.0

    def to_qubo(self, penalty: float | None = None) -> Qubo:
        a = self.default_penalty() if penalty is None else penalty
        builder = QuboBuilder(self.num_qubits)
        for v in range(self.n):
            builder.add_exactly_one([self._x(v, c) for c in range(self.num_colors)], a)
        for (u, v), c in itertools.product(self.edges, range(self.num_colors)):
            builder.add_quadratic(self._x(u, c), self._x(v, c), a)
        if self.mode == "min_colors":
            for c in range(self.num_colors):
                builder.add_linear(self._y(c), 1.0)
                for v in range(self.n):
                    builder.add_linear(self._x(v, c), a)
                    builder.add_quadratic(self._x(v, c), self._y(c), -a)
        return builder.build()

    def encode(self, solution: np.ndarray) -> np.ndarray:
        bits = np.zeros(self.num_qubits, dtype=np.int8)
        for v, c in enumerate(solution):
            bits[self._x(v, int(c))] = 1
            if self.mode == "min_colors":
                bits[self._y(int(c))] = 1
        return bits

    def evaluate_bits(self, bits: np.ndarray) -> Evaluation:
        b = np.asarray(bits)
        x = b[: self.n * self.num_colors].reshape(self.n, self.num_colors)
        bad = [f"vertex {v} has {int(k)} colors" for v, k in enumerate(x.sum(axis=1)) if k != 1]
        if bad:
            return Evaluation(None, float("nan"), False, tuple(bad))
        colors = x.argmax(axis=1)
        if self.mode == "min_colors":
            y = b[self.n * self.num_colors :]
            unlinked = [f"color {c} is used but y[{c}] = 0" for c in np.unique(colors) if not y[c]]
            if unlinked:
                return Evaluation(colors, float("nan"), False, tuple(unlinked))
        return self.evaluate(colors)

    # --- search space ---------------------------------------------------------------
    def random_state(self, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, self.num_colors, self.n)

    def neighbor_state(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        new = state.copy()
        if self.num_colors > 1:
            v = rng.integers(self.n)
            new[v] = (new[v] + rng.integers(1, self.num_colors)) % self.num_colors
        return new

    def crossover_states(
        self, a: np.ndarray, b: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        return np.where(rng.random(self.n) < 0.5, a, b)

    def state_cost(self, state: np.ndarray) -> float:
        conflicts = self.conflicts(state)
        if self.mode == "decision":
            return float(conflicts)
        return self.objective(state) + (self.num_colors + 1) * conflicts

    def state_solution(self, state: np.ndarray) -> np.ndarray:
        return state

    def state_count(self) -> int:
        return self.num_colors**self.n

    def iter_states(self) -> Iterator[np.ndarray]:
        for colors in itertools.product(range(self.num_colors), repeat=self.n):
            yield np.array(colors)

    # --- serialization --------------------------------------------------------------
    def payload(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "edges": [list(e) for e in self.edges],
            "num_colors": self.num_colors,
            "mode": self.mode,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any], metadata: dict[str, Any]) -> GraphColoring:
        edges = [(int(u), int(v)) for u, v in payload["edges"]]
        return cls(payload["n"], edges, payload["num_colors"], payload["mode"], metadata)


def dsatur(n: int, edges: list[tuple[int, int]]) -> np.ndarray:
    """Brelaz' DSATUR: always color the vertex seeing the most distinct colors."""
    adjacency: list[set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        adjacency[u].add(v)
        adjacency[v].add(u)
    colors = np.full(n, -1)
    for _ in range(n):
        seen = {v: {int(colors[u]) for u in adjacency[v]} - {-1} for v in range(n) if colors[v] < 0}
        vertex = max(seen, key=lambda v: (len(seen[v]), len(adjacency[v]), -v))
        colors[vertex] = next(c for c in itertools.count() if c not in seen[vertex])
    return colors


def random_coloring(
    n: int,
    family: GraphFamily = "erdos_renyi",
    density: float = 0.5,
    num_colors: int | None = None,
    mode: ColoringMode = "min_colors",
    seed: int = 0,
) -> GraphColoring:
    """Random instance. ``num_colors`` defaults to the DSATUR count, so it is feasible."""
    edges = [(int(u), int(v)) for u, v in generate_graph(n, family, density, seed).edges]
    k = num_colors if num_colors is not None else int(dsatur(n, edges).max()) + 1
    meta = {"family": family, "density_requested": density, "generator_seed": seed}
    return GraphColoring(n, edges, k, mode, meta)
