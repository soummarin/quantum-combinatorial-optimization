import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from qopti.noise import NoiseConfig
from qopti.noise.mitigation import (
    confusion_matrices,
    extrapolate_to_zero,
    fold_two_qubit_gates,
    mitigate_readout,
)  # fmt: skip
from qopti.quantum import QAOA, QAOAConfig
from qopti.quantum.circuits import build_qaoa_circuit, transpile_circuit


def test_readout_inversion_is_exact_for_uncorrelated_errors():
    rng = np.random.default_rng(0)
    truth = rng.dirichlet(np.ones(8))
    matrices = np.array([[[0.97, 0.08], [0.03, 0.92]], [[0.9, 0.05], [0.1, 0.95]],
                         [[0.99, 0.02], [0.01, 0.98]]])  # fmt: skip
    joint = np.kron(matrices[2], np.kron(matrices[1], matrices[0]))
    np.testing.assert_allclose(mitigate_readout(joint @ truth, matrices), truth, atol=1e-12)


def test_confusion_matrix_estimation():
    zeros, ones = np.zeros((10, 2)), np.ones((10, 2))
    zeros[0, 0] = 1
    ones[:2, 1] = 0
    matrices = confusion_matrices(zeros, ones)
    np.testing.assert_allclose(matrices[0], [[0.9, 0.0], [0.1, 1.0]])
    np.testing.assert_allclose(matrices[1], [[1.0, 0.2], [0.0, 0.8]])


def test_folding_keeps_the_unitary_and_scales_gates(small_maxcut):
    qaoa = QAOA(small_maxcut, QAOAConfig())
    circuit = transpile_circuit(build_qaoa_circuit(qaoa.ising, 1, qaoa.scale, measure=False))
    bound = circuit.assign_parameters([0.4, 0.3])
    folded = fold_two_qubit_gates(bound, 3)
    assert folded.count_ops()["cx"] == 3 * bound.count_ops()["cx"]
    assert Statevector(folded).equiv(Statevector(bound))
    with pytest.raises(ValueError):
        fold_two_qubit_gates(bound, 2)


def test_extrapolation_recovers_polynomials():
    scales = np.array([1, 3, 5])
    assert extrapolate_to_zero(scales, 4 - 0.5 * scales, 1) == pytest.approx(4)
    assert extrapolate_to_zero(scales, 4 - scales + 0.1 * scales**2, 2) == pytest.approx(4)


def test_noise_config_validation():
    assert NoiseConfig().is_noiseless
    with pytest.raises(ValueError):
        NoiseConfig(p2=1.5)
