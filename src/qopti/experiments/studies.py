"""Studies that do not fit a plain instance x algorithm grid."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit

from qopti.benchmarking.runner import generate_instances, parallel_map
from qopti.formulations.ising import IsingModel
from qopti.formulations.penalties import calibrate_penalty, check_penalty, feasibility_mask
from qopti.noise.mitigation import (
    ZNE_SCALES,
    confusion_matrices,
    extrapolate_to_zero,
    fold_two_qubit_gates,
    mitigate_readout,
)
from qopti.noise.models import NoiseConfig
from qopti.problems import Problem, problem_from_dict
from qopti.quantum import QAOA, QAOAConfig
from qopti.quantum.backends import AerBackend
from qopti.quantum.circuits import build_qaoa_circuit, circuit_stats, transpile_circuit
from qopti.quantum.initialization import initial_parameters
from qopti.quantum.simulator import QaoaSimulator


# --- error mitigation ---------------------------------------------------------------------
def _calibration_circuit(num_qubits: int, ones: bool) -> QuantumCircuit:
    circuit = QuantumCircuit(num_qubits)
    if ones:
        circuit.x(range(num_qubits))
    circuit.measure_all()
    return circuit


def _mitigate_one(job: tuple) -> list[dict[str, Any]]:
    name, data, depth, p2, seed, total_shots = job
    problem = problem_from_dict(data)
    noise = NoiseConfig.from_two_qubit_error(p2)
    qaoa = QAOA(problem, QAOAConfig(depth=depth, max_evaluations=150), seed)
    angles = qaoa.train().parameters
    exact = qaoa.simulator.expectation(angles)
    circuit = qaoa.compiled_circuit(depth)
    device = AerBackend(circuit, noise, seed)
    n, energies = problem.num_qubits, qaoa.energies
    powers = 1 << np.arange(n)

    def distribution(target: QuantumCircuit, shots: int) -> np.ndarray:
        bits = device.sample_bits(target, angles, shots).astype(np.int64)
        return np.bincount(bits @ powers, minlength=2**n) / shots

    def calibrate(shots: int) -> np.ndarray:
        runs = [
            device.sample_bits(_calibration_circuit(n, ones), np.array([]), shots)
            for ones in (False, True)
        ]
        return confusion_matrices(*runs)

    # Every method spends the same total number of shots, calibration included.
    raw = distribution(circuit, total_shots)
    eighth = total_shots // 8
    readout = mitigate_readout(distribution(circuit, 6 * eighth), calibrate(eighth))
    third = total_shots // 3
    folded = {s: fold_two_qubit_gates(circuit, s) for s in ZNE_SCALES}
    zne = [distribution(folded[s], third) @ energies for s in ZNE_SCALES]
    quarter = total_shots // 4
    matrices = calibrate(quarter // 2)
    both = [
        mitigate_readout(distribution(folded[s], quarter), matrices) @ energies for s in ZNE_SCALES
    ]
    scales = np.array(ZNE_SCALES)
    estimates = {
        "unmitigated": raw @ energies,
        "readout": readout @ energies,
        "zne_linear": extrapolate_to_zero(scales, np.array(zne), 1),
        "zne_quadratic": extrapolate_to_zero(scales, np.array(zne), 2),
        "readout+zne_linear": extrapolate_to_zero(scales, np.array(both), 1),
        "readout+zne_quadratic": extrapolate_to_zero(scales, np.array(both), 2),
    }
    return [
        {"experiment": name, "instance_id": problem.instance_id, "size": problem.size,
         "qaoa_depth": depth, "noise_p1": noise.p1, "noise_p2": noise.p2,
         "noise_readout": noise.readout, "seed": seed, "total_shots": total_shots,
         "method": method, "estimate": float(value), "exact": exact,
         "relative_error": abs(float(value) - exact) / abs(exact),
         "signed_error": (float(value) - exact) / abs(exact),
         "source": "noisy_quantum_simulation"}
        for method, value in estimates.items()
    ]  # fmt: skip


def mitigation_study(config: dict[str, Any], workers: int) -> tuple[pd.DataFrame, list[Problem]]:
    """Error of the estimated cut value, per mitigation method at equal shot cost."""
    problems = generate_instances(config["instances"])
    jobs = [
        (config["name"], p.to_dict(), depth, p2, seed, config["total_shots"])
        for p, depth, p2, seed in itertools.product(
            problems, config["depths"], config["two_qubit_errors"], config["seeds"]
        )
    ]
    rows = itertools.chain.from_iterable(parallel_map(_mitigate_one, jobs, workers))
    return pd.DataFrame(rows), problems


# --- penalties ----------------------------------------------------------------------------
def _penalty_one(job: tuple) -> list[dict[str, Any]]:
    name, data, factors = job
    problem = problem_from_dict(data)
    mask = feasibility_mask(problem)
    minimal = calibrate_penalty(problem).factor
    return [
        {"experiment": name, "instance_id": problem.instance_id, "problem": problem.kind,
         "size": problem.size, "num_qubits": problem.num_qubits,
         "feasible_state_fraction": float(mask.mean()), "minimal_factor": minimal,
         **check_penalty(problem, factor, mask).to_dict()}
        for factor in factors
    ]  # fmt: skip


def penalty_study(config: dict[str, Any], workers: int) -> tuple[pd.DataFrame, list[Problem]]:
    """Exact ground-state checks across penalty strengths, by full enumeration."""
    problems = generate_instances(config["instances"])
    jobs = [(config["name"], p.to_dict(), config["factors"]) for p in problems]
    rows = itertools.chain.from_iterable(parallel_map(_penalty_one, jobs, workers))
    return pd.DataFrame(rows), problems


# --- scaling ------------------------------------------------------------------------------
def _success_one(job: tuple) -> list[dict[str, Any]]:
    name, data, depths = job
    problem = problem_from_dict(data)
    qubo = problem.to_qubo()
    energies = qubo.all_energies()
    simulator = QaoaSimulator(energies, IsingModel.from_qubo(qubo).energy_scale())
    optimal = np.isclose(energies, energies.min(), atol=1e-9)
    rng = np.random.default_rng(0)
    rows = []
    for depth in depths:
        probabilities = simulator.probabilities(initial_parameters("transfer", depth, rng))
        rows.append(
            {"experiment": name, "instance_id": problem.instance_id, "size": problem.size,
             "family": problem.metadata["family"], "qaoa_depth": depth,
             "optimal_probability": float(probabilities[optimal].sum()),
             "uniform_optimal_probability": float(optimal.mean()),
             "expected_ratio": float(probabilities @ energies / energies.min()),
             "source": "ideal_quantum_simulation"}
        )  # fmt: skip
    return rows


def success_study(config: dict[str, Any], workers: int) -> tuple[pd.DataFrame, list[Problem]]:
    """Probability of sampling an optimal cut at fixed transferred angles, against size."""
    problems = generate_instances(config["instances"])
    jobs = [(config["name"], p.to_dict(), config["depths"]) for p in problems]
    rows = itertools.chain.from_iterable(parallel_map(_success_one, jobs, workers))
    return pd.DataFrame(rows), problems


def _resources_one(job: tuple) -> list[dict[str, Any]]:
    name, data, depth, connectivities = job
    problem = problem_from_dict(data)
    ising = IsingModel.from_qubo(problem.to_qubo())
    circuit = build_qaoa_circuit(ising, depth, ising.energy_scale())
    rows = []
    for connectivity in connectivities:
        stats = circuit_stats(transpile_circuit(circuit, connectivity), problem.num_qubits)
        rows.append(
            {"experiment": name, "instance_id": problem.instance_id, "problem": problem.kind,
             "size": problem.size, "family": problem.metadata.get("family"), "qaoa_depth": depth,
             "connectivity": connectivity, "couplings": len(ising.couplings()),
             **stats.to_dict()}
        )  # fmt: skip
    return rows


def resource_study(config: dict[str, Any], workers: int) -> tuple[pd.DataFrame, list[Problem]]:
    """Compiled circuit size per problem and topology. Nothing is simulated."""
    problems = generate_instances(config["instances"])
    jobs = [
        (config["name"], p.to_dict(), config["depth"], config["connectivities"]) for p in problems
    ]
    rows = itertools.chain.from_iterable(parallel_map(_resources_one, jobs, workers))
    return pd.DataFrame(rows), problems
