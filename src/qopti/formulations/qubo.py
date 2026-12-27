"""Quadratic unconstrained binary optimization (QUBO) model.

A QUBO is always a *minimization* over ``x`` in ``{0, 1}^n``::

    E(x) = offset + sum_i Q[i, i] x_i + sum_{i<j} Q[i, j] x_i x_j

``Q`` is stored upper-triangular. Bit ``i`` of a basis-state index is ``x_i``
(little-endian), which matches Qiskit's qubit ordering.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_ENUMERATION_VARIABLES = 24


@dataclass(frozen=True)
class Qubo:
    """Upper-triangular QUBO matrix plus a constant offset."""

    matrix: np.ndarray
    offset: float = 0.0

    def __post_init__(self) -> None:
        q = np.asarray(self.matrix, dtype=float)
        if q.ndim != 2 or q.shape[0] != q.shape[1]:
            raise ValueError(f"QUBO matrix must be square, got shape {q.shape}")
        if not np.all(np.isfinite(q)):
            raise ValueError("QUBO matrix contains non-finite entries")
        # Fold any lower-triangular part upwards: x_i x_j is symmetric.
        folded = np.triu(q) + np.tril(q, -1).T
        folded.setflags(write=False)
        object.__setattr__(self, "matrix", folded)

    @property
    def num_variables(self) -> int:
        return self.matrix.shape[0]

    def energy(self, bits: np.ndarray) -> float:
        """Energy of one assignment."""
        x = np.asarray(bits, dtype=float)
        if x.shape != (self.num_variables,):
            raise ValueError(f"expected {self.num_variables} bits, got shape {x.shape}")
        return float(x @ self.matrix @ x + self.offset)

    def energies(self, bits: np.ndarray) -> np.ndarray:
        """Energies of a batch of assignments with shape ``(batch, n)``."""
        x = np.asarray(bits, dtype=float)
        return np.einsum("bi,ij,bj->b", x, self.matrix, x, optimize=True) + self.offset

    def all_energies(self) -> np.ndarray:
        """Energies of all ``2^n`` assignments, indexed little-endian.

        Built by doubling: setting bit ``i`` adds ``Q_ii + sum_{j<i} Q_ji x_j``, and that
        linear form is itself built by doubling. Cost O(n 2^n), memory O(2^n).
        """
        n = self.num_variables
        if n > MAX_ENUMERATION_VARIABLES:
            raise ValueError(
                f"refusing to enumerate 2^{n} states (limit {MAX_ENUMERATION_VARIABLES})"
            )
        energy = np.full(1, self.offset)
        for i in range(n):
            delta = np.full(1, self.matrix[i, i])
            for j in range(i):
                delta = np.concatenate([delta, delta + self.matrix[j, i]])
            energy = np.concatenate([energy, energy + delta])
        return energy


def index_to_bits(index: int | np.ndarray, n: int) -> np.ndarray:
    """Little-endian bits of one index (shape ``(n,)``) or many (shape ``(m, n)``)."""
    idx = np.asarray(index, dtype=np.int64)
    return ((idx[..., None] >> np.arange(n)) & 1).astype(np.int8)


def bits_to_index(bits: np.ndarray) -> int:
    """Inverse of :func:`index_to_bits` for a single bit vector."""
    return int(sum(int(b) << i for i, b in enumerate(bits)))


class QuboBuilder:
    """Accumulates linear, quadratic and squared-penalty terms."""

    def __init__(self, num_variables: int) -> None:
        self._q = np.zeros((num_variables, num_variables))
        self._offset = 0.0

    def add_constant(self, value: float) -> None:
        self._offset += value

    def add_linear(self, i: int, value: float) -> None:
        self._q[i, i] += value

    def add_quadratic(self, i: int, j: int, value: float) -> None:
        """Add ``value * x_i * x_j``; for ``i == j`` this is linear because x^2 = x."""
        self._q[min(i, j), max(i, j)] += value

    def add_exactly_one(self, variables: list[int], penalty: float) -> None:
        """Add ``penalty * (1 - sum x)^2`` = penalty * (1 - sum x + 2 sum_{i<j} x_i x_j)."""
        self.add_constant(penalty)
        for a, i in enumerate(variables):
            self.add_linear(i, -penalty)
            for j in variables[a + 1 :]:
                self.add_quadratic(i, j, 2.0 * penalty)

    def build(self) -> Qubo:
        return Qubo(self._q, self._offset)
