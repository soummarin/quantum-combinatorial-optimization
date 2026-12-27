"""Error mitigation: tensored readout inversion and zero-noise extrapolation (ZNE).

Both estimate *expectation values*. Neither produces cleaner samples, so neither improves
the best bitstring found, and both trade bias for variance and extra shots.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

ZNE_SCALES = (1, 3, 5)


def confusion_matrices(zeros: np.ndarray, ones: np.ndarray) -> np.ndarray:
    """Per-qubit matrices ``M[q][measured, prepared]`` from two calibration runs.

    ``zeros`` and ``ones`` are measured bit arrays ``(shots, n)`` after preparing all-0 and
    all-1. Assumes readout errors are uncorrelated between qubits.
    """
    p10, p01 = zeros.mean(axis=0), 1.0 - ones.mean(axis=0)
    return np.stack([np.array([[1 - a, b], [a, 1 - b]]) for a, b in zip(p10, p01, strict=True)])


def mitigate_readout(probabilities: np.ndarray, matrices: np.ndarray) -> np.ndarray:
    """Apply the inverse confusion matrices to a full ``2^n`` distribution.

    The result sums to one but may contain negative entries: it is a quasi-distribution,
    valid for linear functionals such as an expectation value and not for sampling.
    """
    quasi = np.asarray(probabilities, dtype=float)
    for q, matrix in enumerate(matrices):
        tensor = quasi.reshape(-1, 2, 2**q)
        quasi = np.einsum("ab,xby->xay", np.linalg.inv(matrix), tensor).reshape(-1)
    return quasi


def fold_two_qubit_gates(circuit: QuantumCircuit, scale: int) -> QuantumCircuit:
    """Replace every ``cx`` with ``scale`` copies (odd), amplifying two-qubit noise only."""
    if scale < 1 or scale % 2 == 0:
        raise ValueError("folding scale must be a positive odd integer")
    folded = circuit.copy_empty_like()
    for instruction in circuit.data:
        repeats = scale if instruction.operation.name == "cx" else 1
        for _ in range(repeats):
            folded.append(instruction)
    return folded


def extrapolate_to_zero(scales: np.ndarray, values: np.ndarray, order: int) -> float:
    """Least-squares polynomial fit evaluated at zero noise (order 1 = linear)."""
    return float(np.polyval(np.polyfit(scales, values, order), 0.0))
