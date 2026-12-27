"""Exact statevector simulation of QAOA, exploiting that the cost operator is diagonal.

The cost layer is an elementwise phase and the mixer is a tensor product of 2x2 unitaries,
applied here as small dense matrices on blocks of qubits. This is mathematically the same
computation as simulating the gate circuit, but orders of magnitude faster, which is what
makes the many-seed studies affordable. ``tests/test_quantum.py`` checks it against
Qiskit's ``Statevector`` on the actual circuits.
"""

from __future__ import annotations

import numpy as np

_BLOCK = 6
MAX_SIMULATED_QUBITS = 22


class QaoaSimulator:
    """Prepares QAOA states for one diagonal cost function.

    Conventions, shared with :mod:`qopti.quantum.circuits`::

        |psi> = prod_l exp(-i beta_l B) exp(-i gamma_l C / scale) |psi_0>
        B     = -sum_i (sin(theta_i) X_i + cos(theta_i) Z_i)

    ``|psi_0> = prod_i RY(theta_i)|0>`` is the ground state of B. Standard QAOA is the case
    ``theta_i = pi / 2``: a uniform superposition and mixer ``-sum X_i``. With this sign, an
    annealing-like ramp has gamma increasing and beta decreasing, both positive.
    """

    def __init__(
        self, energies: np.ndarray, scale: float = 1.0, thetas: np.ndarray | None = None
    ) -> None:
        self.num_qubits = int(np.log2(energies.size))
        if 2**self.num_qubits != energies.size:
            raise ValueError("number of energies must be a power of two")
        if self.num_qubits > MAX_SIMULATED_QUBITS:
            raise ValueError(f"{self.num_qubits} qubits exceed the {MAX_SIMULATED_QUBITS} limit")
        self.energies = energies
        self._phase = (energies - energies.mean()) / scale
        self.thetas = np.full(self.num_qubits, np.pi / 2) if thetas is None else np.asarray(thetas)
        if self.thetas.shape != (self.num_qubits,):
            raise ValueError("one warm-start angle per qubit is required")

    def _blocks(self) -> list[range]:
        return [
            range(s, min(s + _BLOCK, self.num_qubits)) for s in range(0, self.num_qubits, _BLOCK)
        ]

    def initial_state(self) -> np.ndarray:
        state = np.ones(1)
        for theta in self.thetas:  # qubit 0 is the least significant index
            state = np.kron([np.cos(theta / 2), np.sin(theta / 2)], state)
        return state.astype(complex)

    def _apply_mixer(self, state: np.ndarray, beta: float) -> np.ndarray:
        # exp(-i beta B_q) = cos(beta) I + i sin(beta) (sin(theta) X + cos(theta) Z)
        c, s = np.cos(beta), 1j * np.sin(beta)
        gates = [
            np.array([[c + s * np.cos(t), s * np.sin(t)], [s * np.sin(t), c - s * np.cos(t)]])
            for t in self.thetas
        ]
        for block in self._blocks():
            unitary = np.ones((1, 1))
            for q in block:
                unitary = np.kron(gates[q], unitary)
            tensor = state.reshape(-1, 2 ** len(block), 2**block.start)
            state = np.matmul(unitary, tensor).reshape(-1)
        return state

    def state(self, parameters: np.ndarray) -> np.ndarray:
        """Statevector for ``parameters = [gamma_1..gamma_p, beta_1..beta_p]``."""
        gammas, betas = split_parameters(parameters)
        state = self.initial_state()
        for gamma, beta in zip(gammas, betas, strict=True):
            state = self._apply_mixer(state * np.exp(-1j * gamma * self._phase), beta)
        return state

    def probabilities(self, parameters: np.ndarray) -> np.ndarray:
        p = np.abs(self.state(parameters)) ** 2
        return p / p.sum()

    def expectation(self, parameters: np.ndarray) -> float:
        return float(self.probabilities(parameters) @ self.energies)


def split_parameters(parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a flat parameter vector into ``(gammas, betas)``."""
    p = np.asarray(parameters, dtype=float)
    if p.ndim != 1 or p.size % 2 or not p.size:
        raise ValueError("QAOA needs a flat vector [gammas..., betas...]")
    return p[: p.size // 2], p[p.size // 2 :]
