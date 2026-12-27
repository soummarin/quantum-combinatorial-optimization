"""Summaries of recorded results.

Single source for the notebooks, the report, the API and the dashboard, so that no number
is computed two different ways. Every function takes recorded rows and returns a frame.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from qopti.evaluation.statistics import (
    PairedComparison,
    compare_paired,
    holm_correction,
    mean_with_ci,
)
from qopti.experiments.adaptive import strategy_table

ALGORITHM_LABELS = {
    "cp_sat": "CP-SAT",
    "enumeration": "Enumeration",
    "held_karp": "Held-Karp",
    "greedy": "Greedy",
    "random_sampling": "Random sampling",
    "simulated_annealing": "Simulated annealing",
    "genetic_algorithm": "Genetic algorithm",
    "goemans_williamson": "Goemans-Williamson",
    "qaoa": "QAOA",
    "warm_start_qaoa": "Warm-start QAOA",
}


def method_label(row: pd.Series) -> str:
    """Display name that keeps QAOA depth and simulation type apart."""
    label = ALGORITHM_LABELS[row["algorithm"]]
    if pd.notna(row.get("qaoa_depth")):
        label += f" p={int(row['qaoa_depth'])}"
        if row["source"] == "noisy_quantum_simulation":
            label += " (noisy)"
    return label


def classical_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Quality, proof status and runtime per problem and algorithm."""
    groups = frame.groupby(["problem", "algorithm"])
    table = groups.agg(
        runs=("run_id", "size"),
        instances=("instance_id", "nunique"),
        feasibility_rate=("feasible", "mean"),
        mean_ratio=("approximation_ratio", "mean"),
        worst_ratio=("approximation_ratio", "min"),
        optimal_share=("approximation_ratio", lambda r: float((r == 1.0).mean())),
        proven_share=("status", lambda s: float((s == "optimal").mean())),
        median_runtime_s=("runtime_s", "median"),
    )
    return table.reset_index()


def depth_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Expected ratio by depth and optimizer, with sensitivity to the random start.

    ``start_sensitivity`` is the standard deviation over seeds, averaged over instances.
    """
    frame = frame.assign(objective_mode=np.where(frame.shots.isna(), "exact", "1024 shots"))
    by = ["objective_mode", "optimizer", "qaoa_depth"]
    table = mean_with_ci(frame, by, "expected_ratio")
    spread = (
        frame.groupby([*by, "instance_id"]).expected_ratio.std().groupby(by).mean()
    ).rename("start_sensitivity")  # fmt: skip
    evaluations = frame.groupby(by).num_evaluations.mean().rename("mean_evaluations")
    return table.merge(spread.reset_index(), on=by).merge(evaluations.reset_index(), on=by)


def initialization_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Standard QAOA only: expected ratio and spread per initialization and depth."""
    standard = frame[frame.algorithm == "qaoa"]
    by = ["initialization", "qaoa_depth"]
    spread = standard.groupby([*by, "instance_id"]).expected_ratio.std().groupby(by).mean()
    return mean_with_ci(standard, by, "expected_ratio").merge(
        spread.rename("start_sensitivity").reset_index(), on=by
    )


def warm_start_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Warm-start QAOA next to the ratio of the cut that seeded it."""
    warm = frame[frame.algorithm == "warm_start_qaoa"]
    by = ["warm_start", "epsilon", "qaoa_depth"]
    table = mean_with_ci(warm, by, "expected_ratio").rename(columns={"mean": "expected_ratio"})
    extra = warm.groupby(by).agg(
        warm_start_ratio=("warm_start_ratio", "mean"),
        best_sample_ratio=("approximation_ratio", "mean"),
    )
    return table.merge(extra.reset_index(), on=by)


def noise_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Expected ratio per simulation mode, noise level and depth."""

    def mode(row: pd.Series) -> str:
        if pd.isna(row.noise_p2):
            return "ideal" if pd.isna(row.shots) else "finite shots"
        return "noisy, trained on device" if row.noise_aware else "noisy, trained noiselessly"

    frame = frame.assign(mode=frame.apply(mode, axis=1), noise_p2=frame.noise_p2.fillna(0.0))
    return mean_with_ci(frame, ["mode", "noise_p2", "qaoa_depth"], "expected_ratio")


def mitigation_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean relative error of the estimated expected cut per method."""
    return mean_with_ci(frame, ["qaoa_depth", "noise_p2", "method"], "relative_error")


def constrained_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Feasible-sample share and optimum probability for constrained problems.

    For TSP, ``optimal_among_feasible`` against ``optimal_among_random_tours`` separates
    learning the constraints from learning the objective: equal values mean QAOA's valid
    samples are no better than uniformly random tours.
    """
    tours = (frame["size"] - 1).map(math.factorial).where(frame.problem == "tsp")
    frame = frame.assign(
        label=problem_labels(frame),
        random_tour_optimal=frame.uniform_optimal_probability * 2.0**frame.num_qubits / tours,
    )
    by = ["label", "num_qubits", "penalty_factor", "cvar_alpha", "qaoa_depth"]
    table = (
        frame.groupby(by)
        .agg(
            instances=("instance_id", "nunique"),
            run_feasibility=("feasible", "mean"),
            sample_feasible_rate=("sample_feasible_rate", "mean"),
            optimal_probability=("optimal_probability", "mean"),
            uniform_optimal_probability=("uniform_optimal_probability", "mean"),
            optimal_among_random_tours=("random_tour_optimal", "mean"),
            found_optimum=("approximation_ratio", lambda r: float((r == 1.0).mean())),
        )
        .reset_index()
    )
    share = table.optimal_probability / table.sample_feasible_rate
    table["optimal_among_feasible"] = share.where(table.optimal_among_random_tours.notna())
    return table


def problem_labels(frame: pd.DataFrame) -> pd.Series:
    names = {"tsp": "TSP", "jobshop": "Job shop", "coloring": "Coloring", "maxcut": "Max-Cut"}
    variants = {"decision": " (fixed k)", "min_colors": " (min colors)"}
    return frame.problem.map(names) + frame.variant.map(variants).fillna("")


def classical_scaling_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Ratio to the best cut found by *any* method; optima are not proven at large sizes."""
    best = frame.groupby("instance_id").objective.transform("max")
    frame = frame.assign(ratio_to_best_known=frame.objective / best)
    return (
        frame.groupby(["family", "size", "algorithm"])
        .agg(
            ratio_to_best_known=("ratio_to_best_known", "mean"),
            proven_share=("status", lambda s: float((s == "optimal").mean())),
            median_runtime_s=("runtime_s", "median"),
        )
        .reset_index()
    )


def success_scaling(frame: pd.DataFrame, resamples: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Fit ``log2 P(optimum) = -a n + b`` per depth, with bootstrap intervals over instances.

    ``a = 1`` is uniform sampling; smaller is better. ``uniform_exponent`` is fitted the same
    way on the uniform probability, which accounts for degenerate optima.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for depth, group in frame.groupby("qaoa_depth"):
        n = group["size"].to_numpy(float)
        y = np.log2(group.optimal_probability.to_numpy())
        uniform = np.log2(group.uniform_optimal_probability.to_numpy())
        by_size = [np.flatnonzero(n == size) for size in np.unique(n)]
        slopes = []
        for _ in range(resamples):
            pick = np.concatenate([rng.choice(ix, ix.size) for ix in by_size])
            slopes.append(-np.polyfit(n[pick], y[pick], 1)[0])
        low, high = np.percentile(slopes, [2.5, 97.5])
        rows.append(
            {
                "qaoa_depth": depth,
                "exponent": -np.polyfit(n, y, 1)[0],
                "ci_low": low,
                "ci_high": high,
                "uniform_exponent": -np.polyfit(n, uniform, 1)[0],
            }
        )
    return pd.DataFrame(rows)


def comparative_summary(frame: pd.DataFrame, by: tuple[str, ...] = ()) -> pd.DataFrame:
    """Two views of quality per method: best of all samples, and one draw in expectation.

    For deterministic or best-only methods the one-draw value *is* the returned value.
    """
    frame = _with_single_draw(frame)
    keys = ["size", "method", "source", *by]
    single = mean_with_ci(frame, keys, "single_draw_ratio").rename(
        columns={"mean": "single_draw_ratio"}
    )
    rest = frame.groupby(keys, dropna=False).agg(
        best_ratio=("approximation_ratio", "mean"),
        optimal_share=("approximation_ratio", lambda r: float((r == 1.0).mean())),
        median_runtime_s=("runtime_s", "median"),
    )
    return single.merge(rest.reset_index(), on=keys)


def _with_single_draw(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(
        method=frame.apply(method_label, axis=1),
        single_draw_ratio=frame.expected_ratio.fillna(frame.approximation_ratio),
    )


def comparative_tests(
    frame: pd.DataFrame, size: int = 12, method: str = "QAOA p=5"
) -> list[PairedComparison]:
    """Paired tests of one QAOA draw against one draw of each classical method."""
    frame = _with_single_draw(frame[frame["size"] == size])
    table = frame.pivot_table(index="instance_id", columns="method", values="single_draw_ratio")
    others = ["Random sampling", "Greedy", "Goemans-Williamson", "Simulated annealing"]
    return holm_correction(
        [compare_paired(f"{method} vs {o}", table[method], table[o]) for o in others]
    )


ADAPTIVE_COMPARATORS = ("fixed_default", "fixed_tuned", "fixed_average", "untrained_transfer")


def adaptive_summary(frame: pd.DataFrame, default: str) -> pd.DataFrame:
    """Mean test ratio per strategy and budget, with bootstrap intervals."""
    table = strategy_table(frame, default)
    long = table.melt(["instance_id", "budget"], var_name="strategy", value_name="expected_ratio")
    return mean_with_ci(long, ["budget", "strategy"], "expected_ratio")


def adaptive_tests(frame: pd.DataFrame, default: str) -> pd.DataFrame:
    """Paired tests per budget, Holm-corrected within each family.

    ``primary`` compares the adaptive strategy with each comparator fixed in advance.
    ``ablation`` repeats the tuned and default comparisons without transferred angles; it
    was added after seeing first results and is exploratory.
    """
    table = strategy_table(frame, default)
    families = {
        "primary": ("adaptive", ADAPTIVE_COMPARATORS),
        "ablation": ("adaptive_no_transfer", ("fixed_default", "fixed_tuned_no_transfer")),
    }
    rows = []
    for family, (strategy, comparators) in families.items():
        keys, comparisons = [], []
        for budget, group in table.groupby("budget"):
            scores = group.set_index("instance_id")
            for other in comparators:
                keys.append({"family": family, "budget": budget, "comparator": other})
                comparisons.append(
                    compare_paired(f"{strategy} vs {other}", scores[strategy], scores[other])
                )
        corrected = holm_correction(comparisons)
        rows += [{**key, **c.to_dict()} for key, c in zip(keys, corrected, strict=True)]
    return pd.DataFrame(rows)


def shot_accounting(frame: pd.DataFrame, size: int = 12) -> pd.DataFrame:
    """Chance of seeing an optimum: QAOA against uniform sampling, with training charged.

    ``uniform_same_final_shots`` ignores the shots spent on training and flatters QAOA.
    ``uniform_same_total_shots`` gives uniform sampling every shot the QAOA run consumed.
    Both are exact binomial probabilities computed from the recorded optimum probability.
    """
    runs = frame[
        (frame["size"] == size)
        & (frame.algorithm == "qaoa")
        & (frame.source == "ideal_quantum_simulation")
    ]
    training = runs.training_layer_shots / runs.qaoa_depth

    def success(probability: pd.Series, shots: pd.Series) -> pd.Series:
        return -np.expm1(shots * np.log1p(-probability))

    uniform = runs.uniform_optimal_probability
    table = pd.DataFrame(
        {
            "qaoa_depth": runs.qaoa_depth,
            "training_shots": training,
            "final_shots": runs.final_shots,
            "qaoa": success(runs.optimal_probability, runs.final_shots),
            "uniform_same_final_shots": success(uniform, runs.final_shots),
            "uniform_same_total_shots": success(uniform, runs.final_shots + training),
        }
    )
    return table.groupby("qaoa_depth").mean().reset_index()
