"""Matplotlib figures for the notebooks and the report. Colors match the dashboard."""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from qopti.problems import MaxCut

INK, MUTED, GRID = "#10203a", "#56637a", "#e3e8ef"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
ORDERED = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e")
BLUES = LinearSegmentedColormap.from_list("qopti_blues", ["#e4effc", "#257de0", "#0e3d7e"])
SOURCE_STYLE = {
    "exact_classical": ("Exact classical", SERIES[0], "s"),
    "classical_heuristic": ("Classical heuristic", SERIES[1], "D"),
    "ideal_quantum_simulation": ("Ideal quantum simulation", SERIES[2], "o"),
    "noisy_quantum_simulation": ("Noisy quantum simulation", SERIES[3], "X"),
    "real_quantum_hardware": ("Real quantum hardware", SERIES[4], "^"),
}


def use_style() -> None:
    """Apply the shared look: recessive grid, no box, readable sizes."""
    plt.rcParams.update({
        "figure.figsize": (7.5, 4.4), "figure.dpi": 110, "savefig.dpi": 160,
        "savefig.bbox": "tight", "font.size": 10.5, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
        "axes.edgecolor": "#c2c9d4", "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": GRID,
        "xtick.color": MUTED, "ytick.color": MUTED, "ytick.left": False, "text.color": INK,
        "legend.frameon": False, "lines.linewidth": 2,
    })  # fmt: skip


def plot_lines(
    table: pd.DataFrame, x: str, by: str, y: str = "mean", *,
    colors: tuple[str, ...] = SERIES, label: Callable[[object], str] = str,
    xlabel: str = "", ylabel: str = "", title: str = "", log_y: bool = False,
    log_x: bool = False, ax: Axes | None = None, integer_x: bool = False,
) -> Axes:  # fmt: skip
    """One line per value of ``by``, with 95% intervals if the table has them."""
    ax = ax or plt.subplots()[1]
    for color, (name, group) in zip(colors, table.groupby(by, sort=False), strict=False):
        group = group.sort_values(x)
        style = {"color": color, "marker": "o", "ms": 6, "mec": "white", "mew": 1.2}
        if {"ci_low", "ci_high"} <= set(group):
            errors = np.abs(group[["ci_low", "ci_high"]].to_numpy().T - group[y].to_numpy())
            ax.errorbar(
                group[x],
                group[y],
                yerr=errors,
                capsize=3,
                elinewidth=1.2,
                label=label(name),
                **style,
            )
        else:
            ax.plot(group[x], group[y], label=label(name), **style)
    if log_y:
        ax.set_yscale("log")
    if log_x:
        ax.set_xscale("log")
    if integer_x:
        ax.set_xticks(sorted(table[x].unique()))
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    if table[by].nunique() > 1:
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return ax


def plot_ladder(
    table: pd.DataFrame, value: str = "single_draw_ratio", title: str = "",
    xlabel: str = "Approximation ratio (1 = optimal)", ax: Axes | None = None,
) -> Axes:  # fmt: skip
    """Methods ranked on one scale. Marker shape and color encode provenance."""
    table = table.sort_values(value).reset_index(drop=True)
    ax = ax or plt.subplots(figsize=(7.5, 0.42 * len(table) + 1.4))[1]
    for i, row in table.iterrows():
        _, color, marker = SOURCE_STYLE[row["source"]]
        ax.plot([row["ci_low"], row["ci_high"]], [i, i], color="#a9b4c4", lw=2.5, zorder=1)
        ax.scatter(row[value], i, color=color, marker=marker, s=62, zorder=2, ec="white")
        ax.annotate(
            f"{row[value]:.3f}",
            (1.02, i),
            xycoords=("axes fraction", "data"),
            va="center",
            fontsize=9.5,
        )
    ax.set_yticks(range(len(table)), table["method"])
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set(xlabel=xlabel, title=title)
    present = [s for s in SOURCE_STYLE if s in set(table["source"])]
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                ls="",
                marker=SOURCE_STYLE[s][2],
                color=SOURCE_STYLE[s][1],
                label=SOURCE_STYLE[s][0],
            )
            for s in present
        ],
        loc="upper center",
        bbox_to_anchor=(0.45, -0.7 / (0.42 * len(table) + 0.4)),
        ncols=2,
    )
    return ax


def plot_cut(problem: MaxCut, solution: np.ndarray | None = None, ax: Axes | None = None) -> Axes:
    """Graph drawing; with a solution, cut edges are solid and uncut ones dashed."""
    ax = ax or plt.subplots(figsize=(4.4, 4.2))[1]
    graph = nx.Graph()
    graph.add_nodes_from(range(problem.size))
    graph.add_weighted_edges_from(problem.edges)
    layout = nx.circular_layout(graph)
    heaviest = max(w for *_, w in problem.edges)
    for i, j, w in problem.edges:
        cut = solution is not None and solution[i] != solution[j]
        ax.plot(
            *zip(layout[i], layout[j], strict=True),
            color=INK if cut else "#b4bfce",
            lw=0.8 + 1.6 * w / heaviest,
            zorder=2 if cut else 1,
            ls="-" if cut or solution is None else (0, (3, 3)),
        )
    colors = INK if solution is None else [SERIES[int(s)] for s in solution]
    nx.draw_networkx_nodes(graph, layout, ax=ax, node_color=colors, node_size=330, edgecolors="w")
    nx.draw_networkx_labels(graph, layout, ax=ax, font_color="white", font_size=9)
    ax.set_axis_off()
    return ax


def plot_landscape(values: np.ndarray, title: str = "", ax: Axes | None = None) -> Axes:
    """Depth-1 expected ratio over gamma in [0, pi] and beta in [0, pi/2]."""
    ax = ax or plt.subplots(figsize=(5.6, 4.2))[1]
    image = ax.imshow(
        values, origin="lower", extent=(0, np.pi, 0, np.pi / 2), aspect="auto", cmap=BLUES
    )
    ax.figure.colorbar(image, ax=ax, label="Expected ratio")
    ax.grid(visible=False)
    ax.set(xlabel="gamma", ylabel="beta", title=title)
    return ax


def save_figure(figure: Figure, path: str) -> None:
    """Write a figure and close it."""
    figure.savefig(path)
    plt.close(figure)
