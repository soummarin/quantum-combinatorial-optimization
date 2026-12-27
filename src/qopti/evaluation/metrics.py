"""Solution-quality metrics with one explicit convention.

Approximation ratio ``r`` is always in ``[0, 1]`` with 1 meaning optimal:

* maximization: ``r = value / optimum``
* minimization: ``r = optimum / value`` (some papers use the reciprocal, >= 1)

Infeasible results have no ratio (NaN); they are counted in the feasibility rate instead
of being dropped or scored as zero.
"""

from __future__ import annotations

import math

import numpy as np

from qopti.problems.base import Sense

_TOLERANCE = 1e-6


def approximation_ratio(value: float, optimum: float, sense: Sense) -> float:
    """Ratio in [0, 1]. NaN if undefined: value or optimum unknown, or a zero optimum missed."""
    if math.isnan(value) or math.isnan(optimum):
        return math.nan
    if optimum < 0 or value < 0:
        raise ValueError("approximation ratios need non-negative objectives")
    if abs(value - optimum) <= _TOLERANCE * max(1.0, optimum):
        return 1.0
    better = value > optimum if sense == "max" else value < optimum
    if better:
        raise ValueError(f"value {value} beats the claimed optimum {optimum}")
    if optimum == 0:
        return math.nan
    return value / optimum if sense == "max" else optimum / value


def optimality_gap(value: float, optimum: float) -> float:
    """Relative distance ``|value - optimum| / optimum``; NaN if undefined."""
    if math.isnan(value) or math.isnan(optimum):
        return math.nan
    if abs(value - optimum) <= _TOLERANCE * max(1.0, abs(optimum)):
        return 0.0
    return abs(value - optimum) / abs(optimum) if optimum else math.nan


def shots_to_solution(probability: float, confidence: float = 0.99) -> float:
    """Samples needed to see an optimum at least once with the given confidence."""
    if not 0 <= probability <= 1:
        raise ValueError("probability must be in [0, 1]")
    if probability == 0:
        return math.inf
    if probability >= confidence:
        return 1.0
    return float(math.ceil(math.log(1 - confidence) / math.log1p(-probability)))


def summarize(values: np.ndarray) -> dict[str, float]:
    """Best-effort descriptive statistics, ignoring NaN but reporting how many remain."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if not v.size:
        return {"count": 0, "mean": math.nan, "std": math.nan, "min": math.nan, "max": math.nan}
    return {
        "count": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "min": float(v.min()),
        "max": float(v.max()),
    }
