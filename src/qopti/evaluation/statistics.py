"""Interval estimates and paired tests.

The unit of replication is the problem *instance*. Seeds on one instance are not
independent samples of the population of instances, so callers average over seeds first
(see :func:`instance_means`) and test or resample instances.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def bootstrap_ci(
    values: np.ndarray, confidence: float = 0.95, resamples: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean."""
    v = np.asarray(values, dtype=float)
    if v.size < 2 or np.isnan(v).any():
        raise ValueError("bootstrap needs at least two non-NaN values")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(v.size, size=(resamples, v.size))].mean(axis=1)
    tail = 100 * (1 - confidence) / 2
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)


def instance_means(frame: pd.DataFrame, by: list[str], metric: str) -> pd.DataFrame:
    """Average ``metric`` over seeds, giving one row per instance and ``by`` group."""
    keys = [*by, "instance_id"]
    return frame.groupby(keys, observed=True, dropna=False)[metric].mean().reset_index()


def mean_with_ci(frame: pd.DataFrame, by: list[str], metric: str) -> pd.DataFrame:
    """Mean over instances with a 95% bootstrap interval, per group."""
    rows = []
    per_instance = instance_means(frame.dropna(subset=[metric]), by, metric)
    for key, group in per_instance.groupby(by, observed=True, dropna=False):
        values = group[metric].to_numpy()
        low, high = bootstrap_ci(values) if values.size > 1 else (values[0], values[0])
        key = key if isinstance(key, tuple) else (key,)
        rows.append(
            {**dict(zip(by, key, strict=True)), "mean": values.mean(), "ci_low": low,
             "ci_high": high, "instances": values.size}
        )  # fmt: skip
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class PairedComparison:
    """Paired comparison of A against B over the same instances (positive = A larger)."""

    label: str
    instances: int
    mean_difference: float
    ci_low: float
    ci_high: float
    wins: int
    losses: int
    ties: int
    p_value: float
    p_adjusted: float = float("nan")

    def to_dict(self) -> dict:
        return asdict(self)


def compare_paired(label: str, a: pd.Series, b: pd.Series) -> PairedComparison:
    """Two-sided Wilcoxon signed-rank test on instance-indexed series."""
    if not a.index.equals(b.index):
        raise ValueError("paired comparison needs identical instance indices")
    difference = (a - b).to_numpy()
    tied = np.abs(difference) < 1e-9
    low, high = bootstrap_ci(difference)
    return PairedComparison(
        label=label,
        instances=difference.size,
        mean_difference=float(difference.mean()),
        ci_low=low,
        ci_high=high,
        wins=int((difference[~tied] > 0).sum()),
        losses=int((difference[~tied] < 0).sum()),
        ties=int(tied.sum()),
        p_value=1.0 if tied.all() else float(wilcoxon(difference[~tied]).pvalue),
    )


def holm_correction(comparisons: list[PairedComparison]) -> list[PairedComparison]:
    """Holm step-down adjustment across one family of comparisons, order preserved."""
    order = np.argsort([c.p_value for c in comparisons])
    adjusted, running = [0.0] * len(comparisons), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(comparisons) - rank) * comparisons[index].p_value))
        adjusted[index] = running
    return [
        PairedComparison(**{**c.to_dict(), "p_adjusted": p})
        for c, p in zip(comparisons, adjusted, strict=True)
    ]
