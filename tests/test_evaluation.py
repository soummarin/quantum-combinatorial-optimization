import math

import numpy as np
import pandas as pd
import pytest

from qopti.evaluation import (
    approximation_ratio,
    bootstrap_ci,
    compare_paired,
    holm_correction,
    mean_with_ci,
    optimality_gap,
    shots_to_solution,
)  # fmt: skip
from qopti.evaluation.statistics import PairedComparison


def test_ratio_convention_is_at_most_one_in_both_senses():
    assert approximation_ratio(8, 10, "max") == pytest.approx(0.8)
    assert approximation_ratio(12.5, 10, "min") == pytest.approx(0.8)
    assert approximation_ratio(0, 0, "min") == 1
    assert math.isnan(approximation_ratio(2, 0, "min"))
    assert math.isnan(approximation_ratio(math.nan, 10, "max"))
    assert math.isnan(approximation_ratio(5, math.nan, "max"))


def test_beating_a_claimed_optimum_is_an_error():
    with pytest.raises(ValueError, match="beats"):
        approximation_ratio(11, 10, "max")
    with pytest.raises(ValueError, match="beats"):
        approximation_ratio(9, 10, "min")


def test_gap_and_shots():
    assert optimality_gap(12, 10) == pytest.approx(0.2)
    assert optimality_gap(10, 10) == 0
    assert shots_to_solution(0.5) == 7
    assert shots_to_solution(0) == math.inf
    assert shots_to_solution(1) == 1


def test_bootstrap_interval_covers_the_mean_and_is_deterministic():
    values = np.random.default_rng(0).normal(3, 1, 200)
    low, high = bootstrap_ci(values)
    assert low < values.mean() < high
    assert (low, high) == bootstrap_ci(values)


def test_seeds_are_averaged_before_intervals():
    frame = pd.DataFrame({"g": "a", "instance_id": ["x"] * 9 + ["y"], "m": [1.0] * 9 + [0.0]})
    row = mean_with_ci(frame, ["g"], "m").iloc[0]
    assert row["mean"] == 0.5 and row["instances"] == 2


def test_paired_comparison():
    index = [f"i{k}" for k in range(12)]
    b = pd.Series(np.linspace(0, 1, 12), index)
    better = compare_paired("a vs b", b + 0.1, b)
    assert better.wins == 12 and better.losses == 0
    assert better.mean_difference == pytest.approx(0.1) and better.p_value < 0.01
    assert compare_paired("same", b, b).p_value == 1
    with pytest.raises(ValueError):
        compare_paired("misaligned", b, b.iloc[::-1])


def test_holm_by_hand():
    make = lambda p: PairedComparison("", 5, 0, 0, 0, 0, 0, 0, p)  # noqa: E731
    adjusted = [c.p_adjusted for c in holm_correction([make(0.04), make(0.01), make(0.03)])]
    assert adjusted == pytest.approx([0.06, 0.03, 0.06])
