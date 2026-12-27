"""Exercises the optional hardware layer against a *fake* device, offline."""

import numpy as np
import pytest

from qopti.problems import random_maxcut
from qopti.quantum import QAOA, QAOAConfig
from qopti.results import Source

pytest.importorskip("qiskit_ibm_runtime", reason="the optional 'hardware' extra is not installed")


def test_fake_backend_runs_and_is_never_labelled_hardware():
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2

    from qopti.quantum.hardware import sample_on_backend

    qaoa = QAOA(random_maxcut(4, seed=0), QAOAConfig(depth=1))
    angles = qaoa.train().parameters
    indices, weights, source = sample_on_backend(qaoa, angles, FakeManilaV2(), shots=4000)
    assert source is Source.NOISY_SIMULATION
    assert weights.sum() == pytest.approx(1)
    ratio = float(qaoa.energies[indices] @ weights / qaoa.energies.min())
    uniform = float(qaoa.energies.mean() / qaoa.energies.min())
    ideal = float(qaoa.simulator.expectation(angles) / qaoa.energies.min())
    assert uniform < ratio < ideal + 0.05
    assert np.all(indices < 16)
