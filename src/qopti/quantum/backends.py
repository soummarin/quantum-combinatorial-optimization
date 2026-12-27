"""Execution backends: exact statevector, finite-shot, and noisy Aer simulation.

Every backend maps QAOA parameters to a distribution over basis states, so objective
aggregation and metrics are written once.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer.primitives import SamplerV2

from qopti.noise.models import NoiseConfig
from qopti.quantum.simulator import QaoaSimulator
from qopti.results import Source


class Backend(Protocol):
    source: Source

    def distribution(
        self, parameters: np.ndarray, shots: int | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return basis-state indices and their weights (summing to one)."""


class StatevectorBackend:
    """Noiseless; ``shots=None`` returns exact probabilities, otherwise a sample."""

    source = Source.IDEAL_SIMULATION

    def __init__(self, simulator: QaoaSimulator, rng: np.random.Generator) -> None:
        self.simulator = simulator
        self._rng = rng
        self._indices = np.arange(simulator.energies.size)

    def distribution(
        self, parameters: np.ndarray, shots: int | None
    ) -> tuple[np.ndarray, np.ndarray]:
        probabilities = self.simulator.probabilities(parameters)
        if shots is None:
            return self._indices, probabilities
        counts = self._rng.multinomial(shots, probabilities)
        observed = np.flatnonzero(counts)
        return observed, counts[observed] / shots


class AerBackend:
    """Runs a compiled circuit through Aer's ``SamplerV2`` primitive with a noise model."""

    def __init__(
        self, circuit: QuantumCircuit, noise: NoiseConfig | None, seed: int, shots: int = 1024
    ) -> None:
        noisy = noise is not None and not noise.is_noiseless
        self.source = Source.NOISY_SIMULATION if noisy else Source.IDEAL_SIMULATION
        self.circuit = circuit
        self.default_shots = shots
        # Density-matrix evolution is exact for this noise and cheap up to about 10 qubits.
        method = "density_matrix" if noisy and circuit.num_qubits <= 10 else "automatic"
        options = {"method": method, "max_parallel_threads": 1}
        if noisy:
            options["noise_model"] = noise.build()
        self._sampler = SamplerV2(seed=seed, options={"backend_options": options})

    def distribution(
        self, parameters: np.ndarray, shots: int | None
    ) -> tuple[np.ndarray, np.ndarray]:
        bits = self.sample_bits(self.circuit, parameters, shots or self.default_shots)
        weights = 1 << np.arange(bits.shape[1], dtype=np.int64)
        indices, counts = np.unique(bits.astype(np.int64) @ weights, return_counts=True)
        return indices, counts / counts.sum()

    def sample_bits(
        self, circuit: QuantumCircuit, parameters: np.ndarray, shots: int
    ) -> np.ndarray:
        """Measured bits with shape ``(shots, n)``; column q is qubit q."""
        data = self._sampler.run([(circuit, parameters)], shots=shots).result()[0].data.meas
        # to_bool_array lists the most significant bit first.
        return data.to_bool_array()[:, ::-1]
