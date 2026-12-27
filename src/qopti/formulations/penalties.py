"""Empirical penalty calibration for constrained QUBOs.

The *safe* penalty used by default (``problem.default_penalty()``) is proven sufficient but
usually larger than needed, which widens the energy spectrum QAOA has to resolve. On
instances small enough to enumerate we can locate the smallest valid multiple of it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from qopti.formulations.qubo import index_to_bits
from qopti.problems.base import Problem


@dataclass(frozen=True)
class PenaltyCheck:
    """What the QUBO ground state looks like at one penalty value."""

    factor: float
    penalty: float
    ground_state_feasible: bool
    ground_state_optimal: bool
    spectral_range: float
    feasible_fraction_below_first_infeasible: float

    def to_dict(self) -> dict:
        return asdict(self)


def feasibility_mask(problem: Problem) -> np.ndarray:
    """Boolean mask over all ``2^n`` bitstrings; exponential, for small encodings only."""
    n = problem.num_qubits
    bits = index_to_bits(np.arange(2**n), n)
    return np.fromiter((problem.evaluate_bits(b).feasible for b in bits), bool, count=2**n)


def check_penalty(problem: Problem, factor: float, mask: np.ndarray | None = None) -> PenaltyCheck:
    """Enumerate the QUBO at ``factor * default_penalty`` and test every ground state."""
    mask = feasibility_mask(problem) if mask is None else mask
    if not mask.any():
        raise ValueError("instance has no feasible bitstring in this encoding")
    penalty = factor * problem.default_penalty()
    energies = problem.to_qubo(penalty).all_energies()
    ground = np.isclose(energies, energies.min(), atol=1e-9)
    ground_feasible = bool(mask[ground].all())
    best_feasible = energies[mask].min()
    infeasible_min = energies[~mask].min() if (~mask).any() else np.inf
    return PenaltyCheck(
        factor=factor,
        penalty=penalty,
        ground_state_feasible=ground_feasible,
        ground_state_optimal=ground_feasible and bool(np.isclose(energies.min(), best_feasible)),
        spectral_range=float(np.ptp(energies)),
        feasible_fraction_below_first_infeasible=float(np.mean(energies[mask] < infeasible_min)),
    )


def calibrate_penalty(problem: Problem, tolerance: float = 0.01) -> PenaltyCheck:
    """Bisect for the smallest penalty factor whose ground states are all feasible.

    Validity is monotone in the penalty: raising it leaves feasible energies unchanged and
    can only raise infeasible ones. Bisection is therefore exact up to ``tolerance``.
    """
    mask = feasibility_mask(problem)
    low, high = 0.0, 1.0
    best = check_penalty(problem, high, mask)
    if not best.ground_state_optimal:
        raise RuntimeError("default penalty does not yield a feasible ground state")
    while high - low > tolerance:
        mid = (low + high) / 2
        result = check_penalty(problem, mid, mask)
        if result.ground_state_optimal:
            high, best = mid, result
        else:
            low = mid
    return best
