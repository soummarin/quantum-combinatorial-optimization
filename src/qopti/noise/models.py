"""Configurable device-noise models for Qiskit Aer."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error


@dataclass(frozen=True)
class NoiseConfig:
    """Depolarizing gate noise plus symmetric readout flips.

    ``p1`` and ``p2`` are Aer's depolarizing *parameters* on {sx, x} and {cx}. ``rz`` is
    virtual on superconducting hardware and is left noiseless. This model has no
    relaxation, crosstalk or coherent error, so it is optimistic about real devices.
    """

    p1: float = 0.0
    p2: float = 0.0
    readout: float = 0.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a probability, got {value}")

    @classmethod
    def from_two_qubit_error(cls, p2: float) -> NoiseConfig:
        """One-knob family used by the sweeps: p1 = p2 / 10, readout = 2 p2."""
        return cls(p1=p2 / 10, p2=p2, readout=min(2 * p2, 0.5))

    @property
    def is_noiseless(self) -> bool:
        return self.p1 == self.p2 == self.readout == 0.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    def build(self) -> NoiseModel:
        model = NoiseModel(basis_gates=["rz", "sx", "x", "cx"])
        if self.p1:
            model.add_all_qubit_quantum_error(depolarizing_error(self.p1, 1), ["sx", "x"])
        if self.p2:
            model.add_all_qubit_quantum_error(depolarizing_error(self.p2, 2), ["cx"])
        if self.readout:
            r = self.readout
            model.add_all_qubit_readout_error(ReadoutError([[1 - r, r], [r, 1 - r]]))
        return model
