"""Classical outer-loop optimizers under one hard evaluation budget."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

OPTIMIZERS = ("COBYLA", "NELDER_MEAD", "L_BFGS_B", "SPSA")


class _BudgetExhausted(Exception):
    pass


@dataclass
class OptimizationTrace:
    """Best parameters seen, and every objective value in evaluation order."""

    parameters: np.ndarray
    value: float = float("inf")
    values: list[float] = field(default_factory=list)

    @property
    def num_evaluations(self) -> int:
        return len(self.values)

    def best_so_far(self) -> list[float]:
        return np.minimum.accumulate(self.values).tolist()


def optimize(
    function: Callable[[np.ndarray], float],
    initial: np.ndarray,
    optimizer: str,
    max_evaluations: int,
    rng: np.random.Generator,
) -> OptimizationTrace:
    """Minimize within ``max_evaluations`` calls, counting *all* of them.

    L-BFGS-B uses finite differences and pays for each one. Returns the best observed
    point; under shot noise that value is optimistically biased, so callers re-evaluate it.
    """
    if max_evaluations < 1:
        raise ValueError("max_evaluations must be positive")
    trace = OptimizationTrace(np.array(initial, dtype=float))

    def counted(x: np.ndarray) -> float:
        if trace.num_evaluations >= max_evaluations:
            raise _BudgetExhausted
        value = float(function(x))
        trace.values.append(value)
        if value < trace.value:
            trace.value, trace.parameters = value, np.array(x, dtype=float)
        return value

    try:
        if optimizer == "COBYLA":
            minimize(
                counted,
                initial,
                method="COBYLA",
                tol=1e-4,
                options={"rhobeg": 0.2, "maxiter": max(max_evaluations, initial.size + 2)},
            )
        elif optimizer == "NELDER_MEAD":
            simplex = np.vstack([initial, initial + 0.2 * np.eye(initial.size)])
            minimize(
                counted,
                initial,
                method="Nelder-Mead",
                options={
                    "initial_simplex": simplex,
                    "xatol": 1e-4,
                    "fatol": 1e-6,
                    "maxfev": max_evaluations,
                    "maxiter": max_evaluations,
                },
            )
        elif optimizer == "L_BFGS_B":
            minimize(counted, initial, method="L-BFGS-B", options={"eps": 1e-6})
        elif optimizer == "SPSA":
            _spsa(counted, np.array(initial, dtype=float), max_evaluations, rng)
        else:
            raise ValueError(f"unknown optimizer {optimizer!r}; expected one of {OPTIMIZERS}")
    except _BudgetExhausted:
        pass
    return trace


def _spsa(function, x: np.ndarray, budget: int, rng: np.random.Generator) -> None:
    """Spall's SPSA with standard gain exponents and a step size calibrated on the fly."""
    c, first_step, calibration = 0.1, 0.15, min(5, max(1, budget // 10))
    function(x)
    slopes = []
    for _ in range(calibration):
        delta = rng.choice([-1.0, 1.0], x.size)
        slopes.append(abs(function(x + c * delta) - function(x - c * delta)) / (2 * c))
    iterations = max(1, (budget - 2 * calibration - 2) // 2)
    stability = 0.1 * iterations
    a = first_step * (stability + 1) ** 0.602 / max(float(np.mean(slopes)), 1e-9)
    for k in range(iterations):
        delta = rng.choice([-1.0, 1.0], x.size)
        ck = c / (k + 1) ** 0.101
        slope = (function(x + ck * delta) - function(x - ck * delta)) / (2 * ck)
        step = a / (stability + k + 1) ** 0.602 * slope * delta
        x = x - np.clip(step, -0.5, 0.5)
    function(x)
