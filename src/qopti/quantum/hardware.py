"""Optional execution on IBM Quantum processors.

Nothing else in QOpti imports this module, and no recorded result used it. It needs the
``hardware`` extra and credentials saved by the user with
``QiskitRuntimeService.save_account``; QOpti never reads or stores a token itself.

Intended use: train angles in simulation, then sample the trained circuit once on a device.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from qiskit import generate_preset_pass_manager

from qopti.quantum.circuits import build_qaoa_circuit
from qopti.quantum.qaoa import QAOA
from qopti.results import Source

if TYPE_CHECKING:
    from qiskit.providers import BackendV2


def least_busy_backend(min_qubits: int) -> BackendV2:
    """Least busy operational processor of the user's saved account."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    return QiskitRuntimeService().least_busy(
        operational=True, simulator=False, min_num_qubits=min_qubits
    )


def execution_source(backend: BackendV2) -> Source:
    """``HARDWARE`` only for a genuine IBM device; fake backends are noisy simulations."""
    from qiskit_ibm_runtime import IBMBackend

    if isinstance(backend, IBMBackend) and not backend.configuration().simulator:
        return Source.HARDWARE
    return Source.NOISY_SIMULATION


def sample_on_backend(
    qaoa: QAOA, parameters: np.ndarray, backend: BackendV2, shots: int = 1024
) -> tuple[np.ndarray, np.ndarray, Source]:
    """Compile for ``backend`` and sample once.

    Returns basis-state indices, their frequencies, and the provenance label.
    """
    from qiskit_ibm_runtime import SamplerV2

    circuit = build_qaoa_circuit(qaoa.ising, parameters.size // 2, qaoa.scale, qaoa.thetas)
    compiled = generate_preset_pass_manager(
        optimization_level=3, backend=backend, seed_transpiler=qaoa.seed
    ).run(circuit)
    job = SamplerV2(mode=backend).run([(compiled, parameters)], shots=shots)
    bits = job.result()[0].data.meas.to_bool_array()[:, ::-1].astype(np.int64)
    indices, counts = np.unique(bits @ (1 << np.arange(bits.shape[1])), return_counts=True)
    return indices, counts / counts.sum(), execution_source(backend)
