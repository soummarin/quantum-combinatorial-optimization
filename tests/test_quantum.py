import json

import numpy as np
import pytest
from qiskit.circuit.library import qaoa_ansatz
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import Statevector

from qopti.classical import solve_classical
from qopti.formulations import IsingModel
from qopti.noise import NoiseConfig
from qopti.problems import random_maxcut
from qopti.quantum import QAOA, QAOAConfig, solve_qaoa
from qopti.quantum.backends import AerBackend
from qopti.quantum.circuits import build_qaoa_circuit, circuit_stats, transpile_circuit
from qopti.quantum.initialization import initial_parameters, interpolate, transfer_angles
from qopti.quantum.optimizers import OPTIMIZERS, optimize
from qopti.quantum.qaoa import aggregate
from qopti.quantum.simulator import QaoaSimulator
from qopti.results import Source

ANGLES = np.array([0.3, 0.8, 0.6, 0.2])


@pytest.mark.parametrize("warm_start", [None, "sdp"])
def test_simulator_matches_qiskit_statevector(small_problem, warm_start):
    if warm_start and small_problem.kind != "maxcut":
        with pytest.raises(ValueError, match="Max-Cut only"):
            QAOA(small_problem, QAOAConfig(warm_start=warm_start))
        return
    qaoa = QAOA(small_problem, QAOAConfig(depth=2, warm_start=warm_start))
    circuit = build_qaoa_circuit(qaoa.ising, 2, qaoa.scale, qaoa.thetas, measure=False)
    reference = Statevector(circuit.assign_parameters(ANGLES))
    assert abs(np.vdot(reference.data, qaoa.simulator.state(ANGLES))) == pytest.approx(1)
    assert reference.expectation_value(qaoa.ising.to_pauli_op()).real == pytest.approx(
        qaoa.simulator.expectation(ANGLES)
    )


def test_circuit_agrees_with_qiskit_library_ansatz(small_maxcut):
    """Same circuit as qaoa_ansatz, whose mixer is +sum X (ours is -sum X)."""
    ising = IsingModel.from_qubo(small_maxcut.to_qubo())
    library = qaoa_ansatz(ising.to_pauli_op(), reps=2)
    values = {
        p: (-ANGLES[2 + p.index] if p.vector.name.startswith("β") else ANGLES[p.index])
        for p in library.parameters
    }
    ours = build_qaoa_circuit(ising, 2, measure=False).assign_parameters(ANGLES)
    assert Statevector(library.assign_parameters(values)).equiv(Statevector(ours))


def test_estimator_primitive_gives_the_same_energy(small_maxcut):
    qaoa = QAOA(small_maxcut, QAOAConfig(depth=2))
    circuit = build_qaoa_circuit(qaoa.ising, 2, qaoa.scale, measure=False)
    job = StatevectorEstimator().run([(circuit, qaoa.ising.to_pauli_op(), ANGLES)])
    assert float(job.result()[0].data.evs) == pytest.approx(qaoa.simulator.expectation(ANGLES))


def test_single_edge_matches_the_analytic_optimum():
    """On one edge, depth-1 QAOA reaches the maximum cut exactly."""
    result = solve_qaoa(random_maxcut(2, "complete"), QAOAConfig(depth=1))
    assert result.details["expected_ratio"] == pytest.approx(1, abs=1e-4)


def test_epsilon_one_half_recovers_standard_qaoa(small_maxcut):
    standard = QAOA(small_maxcut, QAOAConfig(depth=2)).simulator.probabilities(ANGLES)
    config = QAOAConfig(depth=2, warm_start="greedy", epsilon=0.5)
    np.testing.assert_allclose(
        QAOA(small_maxcut, config).simulator.probabilities(ANGLES), standard, atol=1e-12
    )


def test_compiled_circuit_is_equivalent_on_restricted_topology(small_maxcut):
    qaoa = QAOA(small_maxcut, QAOAConfig(depth=2, connectivity="line"))
    compiled = qaoa.compiled_circuit(2)
    full = circuit_stats(transpile_circuit(compiled, "full"), 9)
    assert circuit_stats(compiled, 9).two_qubit_gates >= full.two_qubit_gates
    indices, weights = AerBackend(compiled, None, seed=1).distribution(ANGLES, 40_000)
    sampled = float(qaoa.energies[indices] @ weights)
    assert sampled == pytest.approx(qaoa.simulator.expectation(ANGLES), rel=0.02)


def test_end_to_end_smoke(small_problem):
    """Every problem goes through QAOA; candidates are checked on the original problem."""
    result = solve_qaoa(small_problem, QAOAConfig(depth=2, final_shots=4096))
    assert result.source is Source.IDEAL_SIMULATION
    assert result.feasible, "4096 shots should hit a feasible state on these encodings"
    assert small_problem.is_feasible(result.solution)
    assert small_problem.objective(result.solution) == pytest.approx(result.objective)
    optimum = solve_classical(small_problem, "enumeration").objective
    if small_problem.sense == "max":
        assert result.objective <= optimum + 1e-9
    else:
        assert result.objective >= optimum - 1e-9
    assert result.details["optimal_probability"] > result.details["uniform_optimal_probability"]


def test_runs_are_reproducible_and_seed_dependent(small_maxcut):
    config = QAOAConfig(depth=2, initialization="random", shots=256, max_evaluations=40)
    a, b, c = (solve_qaoa(small_maxcut, config, seed) for seed in (1, 1, 2))
    assert a.details == b.details
    assert a.details["history"] != c.details["history"]


def test_noise_lowers_quality_and_is_labelled(small_maxcut):
    noise = NoiseConfig.from_two_qubit_error(0.05)
    config = QAOAConfig(depth=2, shots=256, max_evaluations=10, final_shots=4096, noise=noise)
    result = solve_qaoa(small_maxcut, config)
    assert result.source is Source.NOISY_SIMULATION
    assert result.details["expected_ratio"] < result.details["ideal_expected_ratio"] - 0.02


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_optimizers_respect_the_budget_and_improve(optimizer):
    calls = []

    def bowl(x):
        calls.append(1)
        return float(np.sum((x - 0.5) ** 2))

    trace = optimize(bowl, np.zeros(4), optimizer, 60, np.random.default_rng(0))
    assert len(calls) == trace.num_evaluations <= 60
    assert trace.value < 0.2
    assert trace.value == min(trace.values)


def test_cvar():
    energies, weights = np.array([3.0, 1.0, 2.0]), np.array([0.5, 0.25, 0.25])
    assert aggregate(energies, weights) == pytest.approx(2.25)
    assert aggregate(energies, weights, 0.25) == pytest.approx(1.0)
    assert aggregate(energies, weights, 0.4) == pytest.approx((0.25 * 1 + 0.15 * 2) / 0.4)


def test_interp_keeps_endpoints_and_doubles_as_ramp():
    np.testing.assert_allclose(interpolate(np.array([0.4, 0.2])), [0.4, 0.4, 0.2, 0.2])
    longer = interpolate(np.array([0.2, 0.6, 0.6, 0.2]))
    np.testing.assert_allclose(longer, [0.2, 0.4, 0.6, 0.6, 0.4, 0.2])


def test_transfer_angles_never_saw_a_benchmark_instance():
    from importlib import resources
    from pathlib import Path

    from qopti.benchmarking.runner import generate_instances, load_config

    text = resources.files("qopti.quantum").joinpath("transfer_angles.json").read_text()
    trained = set(json.loads(text)["training_instances"])
    assert set(transfer_angles()) == {1, 2, 3, 4, 5}
    for path in sorted((Path(__file__).parents[1] / "configs").glob("*.yaml")):
        config = load_config(path)
        specs = [s for b in config.get("blocks", []) for s in b["instances"]]
        for key in ("instances", "tuning_instances", "test_instances"):
            specs += config.get(key, [])
        assert not trained & {p.instance_id for p in generate_instances(specs)}, path.name


def test_invalid_configurations_are_rejected():
    for bad in (
        {"depth": 0},
        {"cvar_alpha": 0},
        {"shots": 0},
        {"noise": NoiseConfig(p2=0.1), "shots": None},
    ):
        with pytest.raises(ValueError):
            QAOAConfig(**bad)
    with pytest.raises(ValueError):
        initial_parameters("magic", 1, np.random.default_rng(0))
    with pytest.raises(ValueError):
        QaoaSimulator(np.zeros(3))


def test_random_starts_differ_between_instances():
    config = QAOAConfig(depth=1, initialization="random", max_evaluations=1)
    a, b = (solve_qaoa(random_maxcut(6, seed=s), config, seed=0) for s in (0, 1))
    assert a.details["angles"] != b.details["angles"]
