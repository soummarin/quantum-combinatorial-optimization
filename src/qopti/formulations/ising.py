"""Ising model and its exact conversion to and from QUBO.

Convention: ``x_i = (1 - z_i) / 2`` with ``z_i`` in ``{+1, -1}``. The computational basis
state ``|0>`` has Pauli-Z eigenvalue +1 and therefore encodes ``x_i = 0``::

    E(z) = offset + sum_i h_i z_i + sum_{i<j} J_ij z_i z_j
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from qopti.formulations.qubo import Qubo

_ZERO = 1e-12


@dataclass(frozen=True)
class IsingModel:
    """Fields ``h``, strictly upper-triangular couplings ``J`` and a constant offset."""

    h: np.ndarray
    J: np.ndarray
    offset: float = 0.0

    @classmethod
    def from_qubo(cls, qubo: Qubo) -> IsingModel:
        q = qubo.matrix
        linear = np.diag(q)
        quad = np.triu(q, 1)
        coupling = quad / 4.0
        h = -linear / 2.0 - (quad.sum(axis=0) + quad.sum(axis=1)) / 4.0
        offset = qubo.offset + linear.sum() / 2.0 + quad.sum() / 4.0
        return cls(h=h, J=coupling, offset=float(offset))

    def to_qubo(self) -> Qubo:
        """Inverse map, using ``z_i = 1 - 2 x_i``."""
        q = 4.0 * self.J
        linear = -2.0 * self.h - 2.0 * (self.J.sum(axis=0) + self.J.sum(axis=1))
        offset = self.offset + self.h.sum() + self.J.sum()
        return Qubo(q + np.diag(linear), float(offset))

    @property
    def num_spins(self) -> int:
        return self.h.shape[0]

    def energy(self, spins: np.ndarray) -> float:
        z = np.asarray(spins, dtype=float)
        return float(self.offset + self.h @ z + z @ self.J @ z)

    def fields(self) -> list[tuple[int, float]]:
        """Non-zero local fields as ``(i, h_i)``."""
        return [(i, float(v)) for i, v in enumerate(self.h) if abs(v) > _ZERO]

    def couplings(self) -> list[tuple[int, int, float]]:
        """Non-zero couplings as ``(i, j, J_ij)``."""
        rows, cols = np.nonzero(np.abs(self.J) > _ZERO)
        return [(int(i), int(j), float(self.J[i, j])) for i, j in zip(rows, cols, strict=True)]

    def energy_scale(self) -> float:
        """Root-mean-square local field, ``sqrt(mean_i(h_i^2 + sum_j J_ij^2))``.

        QAOA phase angles are divided by this value so that one angle range suits
        instances with different degrees, weights and penalty magnitudes.
        """
        sym = self.J + self.J.T
        value = float(np.sqrt(np.mean(self.h**2 + (sym**2).sum(axis=1))))
        return value if value > _ZERO else 1.0

    def to_pauli_op(self) -> SparsePauliOp:
        """Cost Hamiltonian *including* the identity term, for Qiskit primitives."""
        terms: list[tuple[str, list[int], float]] = [("", [], self.offset)]
        terms += [("Z", [i], v) for i, v in self.fields()]
        terms += [("ZZ", [i, j], v) for i, j, v in self.couplings()]
        return SparsePauliOp.from_sparse_list(terms, num_qubits=self.num_spins)
