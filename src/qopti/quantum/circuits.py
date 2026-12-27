"""QAOA gate circuits in Qiskit, and their cost after transpilation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from qiskit import QuantumCircuit, generate_preset_pass_manager
from qiskit.circuit import ParameterVector
from qiskit.transpiler import CouplingMap

from qopti.formulations.ising import IsingModel

BASIS_GATES = ("rz", "sx", "x", "cx")
Connectivity = Literal["full", "line", "heavy_hex"]


def build_qaoa_circuit(
    ising: IsingModel,
    depth: int,
    scale: float = 1.0,
    thetas: np.ndarray | None = None,
    measure: bool = True,
) -> QuantumCircuit:
    """Parameterized QAOA circuit; see :class:`QaoaSimulator` for the conventions.

    Parameters are declared as one vector ``[gamma_1..gamma_p, beta_1..beta_p]``, so a flat
    numpy array binds in the same order the simulator uses.
    """
    if depth < 1:
        raise ValueError("QAOA depth must be at least 1")
    n = ising.num_spins
    parameters = ParameterVector("t", 2 * depth)
    circuit = QuantumCircuit(n, name=f"QAOA(p={depth})")
    if thetas is None:
        circuit.h(range(n))
    else:
        for q, theta in enumerate(thetas):
            circuit.ry(float(theta), q)
    for layer in range(depth):
        gamma, beta = parameters[layer], parameters[depth + layer]
        for q, h in ising.fields():
            circuit.rz(2.0 * h / scale * gamma, q)
        for i, j, coupling in ising.couplings():
            circuit.rzz(2.0 * coupling / scale * gamma, i, j)
        for q in range(n):
            if thetas is None:
                circuit.rx(-2.0 * beta, q)
            else:
                circuit.ry(-float(thetas[q]), q)
                circuit.rz(-2.0 * beta, q)
                circuit.ry(float(thetas[q]), q)
    if measure:
        circuit.measure_all()
    return circuit


def coupling_map(connectivity: Connectivity, num_qubits: int) -> CouplingMap | None:
    """Device topology with at least ``num_qubits`` qubits; None means all-to-all."""
    if connectivity == "full":
        return None
    if connectivity == "line":
        return CouplingMap.from_line(num_qubits)
    if connectivity == "heavy_hex":
        distance = 3
        while (coupling := CouplingMap.from_heavy_hex(distance)).size() < num_qubits:
            distance += 2
        return coupling
    raise ValueError(f"unknown connectivity {connectivity!r}")


def transpile_circuit(
    circuit: QuantumCircuit, connectivity: Connectivity = "full", seed: int = 0
) -> QuantumCircuit:
    """Compile to ``{rz, sx, x, cx}`` at optimization level 2 with a fixed seed."""
    manager = generate_preset_pass_manager(
        optimization_level=2,
        basis_gates=list(BASIS_GATES),
        coupling_map=coupling_map(connectivity, circuit.num_qubits),
        seed_transpiler=seed,
    )
    return manager.run(circuit)


@dataclass(frozen=True)
class CircuitStats:
    """Size of a compiled circuit. Measurements are not counted as gates."""

    num_qubits: int
    depth: int
    two_qubit_gates: int
    two_qubit_depth: int
    one_qubit_gates: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def circuit_stats(circuit: QuantumCircuit, logical_qubits: int) -> CircuitStats:
    ops = circuit.count_ops()
    return CircuitStats(
        num_qubits=logical_qubits,
        depth=circuit.depth(lambda inst: inst.operation.name not in ("barrier", "measure")),
        two_qubit_gates=int(circuit.num_nonlocal_gates()),
        two_qubit_depth=circuit.depth(
            lambda inst: inst.operation.num_qubits == 2 and inst.operation.name != "barrier"
        ),
        one_qubit_gates=int(sum(ops.get(g, 0) for g in ("rz", "sx", "x"))),
    )
