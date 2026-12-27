"""Rebuild ``reports/results.md`` and its figures from the recorded results.

Every number and figure is computed here from ``results/*.parquet``; nothing is typed in.
Interpretation lives in the README and in notebook 09.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from qopti.benchmarking import analysis, load_results
from qopti.visualization import plot_ladder, plot_lines, use_style
from qopti.visualization.plots import ORDERED, save_figure

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "reports" / "figures"


def markdown(table: pd.DataFrame, digits: int = 3) -> str:
    """Render a frame as a Markdown table, writing missing values as a dash."""

    def cell(value: object, column: str) -> str:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return "–"
        if column.startswith("p_") and value < 10**-digits:
            return f"< {10**-digits:.{digits}f}"
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    header = [str(c).replace("_", " ") for c in table.columns]
    rows = [
        [cell(v, c) for v, c in zip(row, table.columns, strict=True)]
        for row in table.itertuples(index=False)
    ]
    lines = ["| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows]]
    return "\n".join(lines)


def wide(table: pd.DataFrame, index: str | list[str], columns: str, values: str) -> pd.DataFrame:
    result = table.pivot_table(index=index, columns=columns, values=values).reset_index()
    result.columns = [str(c) for c in result.columns]
    return result


def figure_ladder(summary: pd.DataFrame, size: int) -> None:
    rows = summary[summary["size"] == size]
    title = f"Quality of one draw, {rows.instances.iloc[0]} graphs with {size} vertices"
    save_figure(plot_ladder(rows, title=title).figure, str(FIGURES / f"one_draw_{size}.png"))


def figure_noise(noisy: pd.DataFrame, ideal: pd.DataFrame) -> None:
    ax = plot_lines(
        noisy,
        "qaoa_depth",
        "noise_p2",
        colors=ORDERED,
        integer_x=True,
        xlabel="Depth p",
        ylabel="Expected ratio",
        title="Noise caps the useful depth",
        label=lambda p: f"{p:.1%} per cx",
    )
    ax.plot(ideal.qaoa_depth, ideal["mean"], "--", color="#56637a", label="ideal")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    save_figure(ax.figure, str(FIGURES / "noise_depth.png"))


def figure_adaptive(summary: pd.DataFrame) -> None:
    names = {
        "adaptive": "adaptive",
        "fixed_tuned": "fixed, tuned beforehand",
        "fixed_default": "fixed default",
        "fixed_average": "average fixed",
        "adaptive_no_transfer": "adaptive, no transfer",
        "fixed_tuned_no_transfer": "tuned, no transfer",
    }
    rows = pd.concat([summary[summary.strategy == key] for key in names])
    ax = plot_lines(
        rows,
        "budget",
        "strategy",
        log_x=True,
        label=names.get,
        xlabel="Budget [layer-shots]",
        ylabel="Expected ratio",
        title="Adaptive against fixed configurations",
    )
    ax.set_xticks([30_000, 100_000, 300_000], ["30k", "100k", "300k"])
    ax.minorticks_off()
    save_figure(ax.figure, str(FIGURES / "adaptive.png"))


def figure_success(success: pd.DataFrame) -> None:
    columns = ["optimal_probability", "uniform_optimal_probability"]
    mean = success.groupby(["qaoa_depth", "size"])[columns].mean().reset_index()
    ax = plot_lines(
        mean,
        "size",
        "qaoa_depth",
        "optimal_probability",
        colors=ORDERED,
        log_y=True,
        integer_x=True,
        xlabel="Vertices",
        ylabel="P(one sample is optimal)",
        title="Success probability decays with size",
        label=lambda p: f"p = {p}",
    )
    uniform = mean[mean.qaoa_depth == 1]
    ax.plot(
        uniform["size"],
        uniform.uniform_optimal_probability,
        "--",
        color="#56637a",
        label="uniform guess",
    )
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    save_figure(ax.figure, str(FIGURES / "success_probability.png"))


def main() -> None:
    use_style()
    plt.rcParams["figure.dpi"] = 130
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = {p.stem: load_results(p.stem, RESULTS) for p in sorted(RESULTS.glob("*.parquet"))}
    manifests = {name: json.loads((RESULTS / f"{name}.manifest.json").read_text()) for name in data}

    comparative = analysis.comparative_summary(data["comparative"])
    noise = analysis.noise_summary(data["noise"])
    default = manifests["adaptive"]["config"]["default"]
    adaptive = analysis.adaptive_summary(data["adaptive"], default)
    noisy = noise[noise["mode"] == "noisy, trained on device"]
    for size in (8, 12):
        figure_ladder(comparative, size)
    figure_noise(noisy, noise[noise["mode"] == "ideal"])
    figure_adaptive(adaptive)
    figure_success(data["success_probability"])

    compared = comparative.sort_values(["size", "single_draw_ratio"], ascending=[False, False])
    tests = pd.DataFrame([c.to_dict() for c in analysis.comparative_tests(data["comparative"])])
    depth = analysis.depth_summary(data["depth_optimizer"])
    warm = analysis.warm_start_summary(data["initialization"])
    constrained = analysis.constrained_summary(data["constrained_qaoa"])
    constrained = constrained[(constrained.penalty_factor == 1) & (constrained.cvar_alpha == 1)]
    scaling = analysis.classical_scaling_summary(data["scaling_classical"])
    adaptive_tests = analysis.adaptive_tests(data["adaptive"], default)
    environment = next(iter(manifests.values()))["environment"]
    versions = ", ".join(f"{k} {v}" for k, v in environment["packages"].items())
    overview = pd.DataFrame([
        {"experiment": name, "instances": m["instances"], "rows": m["rows"],
         "duration [s]": m["duration_s"], "source hash": m["environment"]["source_hash"]}
        for name, m in manifests.items()
    ])  # fmt: skip

    sections = [
        ("Recorded experiments", overview, 1),
        ("Classical baselines", analysis.classical_summary(data["classical_baselines"]).drop(
            columns=["runs", "median_runtime_s"]), 3),
        ("Comparison on Max-Cut", compared[["size", "method", "source", "single_draw_ratio",
            "ci_low", "ci_high", "best_ratio", "optimal_share", "instances"]], 3),
        ("Paired tests, 12 vertices", tests[["label", "instances", "mean_difference", "ci_low",
            "ci_high", "wins", "losses", "p_value", "p_adjusted"]], 5),
        ("Shot accounting, 12 vertices", analysis.shot_accounting(data["comparative"]), 3),
        ("Expected ratio by depth and optimizer, random starts", wide(
            depth, ["objective_mode", "optimizer"], "qaoa_depth", "mean"), 3),
        ("Expected ratio by initialization", wide(analysis.initialization_summary(
            data["initialization"]), "initialization", "qaoa_depth", "mean"), 3),
        ("Warm starts", warm[["warm_start", "epsilon", "qaoa_depth", "warm_start_ratio",
            "expected_ratio", "best_sample_ratio"]], 3),
        ("Noise: expected ratio by depth", wide(noise, ["mode", "noise_p2"], "qaoa_depth",
                                                "mean"), 3),
        ("Mitigation: relative error by cx error", wide(analysis.mitigation_summary(
            data["mitigation"]), ["qaoa_depth", "method"], "noise_p2", "mean"), 3),
        ("Constrained problems, penalty factor 1", constrained[["label", "num_qubits",
            "qaoa_depth", "sample_feasible_rate", "optimal_probability",
            "uniform_optimal_probability", "optimal_among_feasible",
            "optimal_among_random_tours"]], 4),
        ("Success probability exponents", analysis.success_scaling(
            data["success_probability"]), 3),
        ("Classical scaling, ratio to best known cut", wide(
            scaling, ["family", "algorithm"], "size", "ratio_to_best_known"), 3),
        ("CP-SAT optimality proofs", wide(scaling[scaling.algorithm == "cp_sat"], "family",
                                          "size", "proven_share"), 2),
        ("Adaptive strategy: expected ratio by budget", wide(
            adaptive, "strategy", "budget", "mean"), 4),
        ("Adaptive strategy: paired tests", adaptive_tests[["family", "budget", "comparator",
            "mean_difference", "ci_low", "ci_high", "wins", "losses", "ties", "p_adjusted"]], 4),
    ]  # fmt: skip
    text = [
        "# Recorded results",
        "Generated by `scripts/build_report.py` from `results/*.parquet`. Do not edit by hand.",
        "All quantum results are classical simulations. No quantum hardware was used.",
        f"Environment: Python {environment['python']}, {environment['platform']}, "
        f"{environment['cpu_count']} CPU cores, {environment['memory_gib']} GiB RAM; {versions}.",
    ]
    text += [f"## {title}\n\n{markdown(table, digits)}" for title, table, digits in sections]
    (ROOT / "reports" / "results.md").write_text("\n\n".join(text) + "\n")
    print(f"wrote reports/results.md and {len(list(FIGURES.glob('*.png')))} figures")


if __name__ == "__main__":
    main()
