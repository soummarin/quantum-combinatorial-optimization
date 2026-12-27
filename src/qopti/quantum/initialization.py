"""Initial angles and warm-started initial states."""

from __future__ import annotations

import json
from functools import cache
from importlib import resources

import numpy as np

from qopti.classical.heuristics import goemans_williamson_vectors
from qopti.problems import MaxCut, Problem

INITIALIZATIONS = ("random", "ramp", "interp", "transfer")
WARM_STARTS = ("greedy", "sdp", "random_cut")
RAMP_STEP = 0.75


def initial_parameters(strategy: str, depth: int, rng: np.random.Generator) -> np.ndarray:
    """Dimensionless starting angles ``[gammas..., betas...]``.

    random    gamma in [0, pi), beta in [0, pi/2): uninformed
    ramp      linear annealing schedule: gamma rises, beta falls
    interp    ramp at depth 1; the driver then grows depth with :func:`interpolate`
    transfer  angles trained once on separate Max-Cut graphs and reused
    """
    if strategy == "random":
        return np.concatenate([rng.uniform(0, np.pi, depth), rng.uniform(0, np.pi / 2, depth)])
    if strategy in ("ramp", "interp"):
        time = (np.arange(depth) + 0.5) / depth
        return RAMP_STEP * np.concatenate([time, 1 - time])
    if strategy == "transfer":
        angles = transfer_angles()
        if depth not in angles:
            raise ValueError(f"no transfer angles for depth {depth}; have {sorted(angles)}")
        return angles[depth].copy()
    raise ValueError(f"unknown initialization {strategy!r}; expected one of {INITIALIZATIONS}")


@cache
def transfer_angles() -> dict[int, np.ndarray]:
    """Donor angles written by ``scripts/train_transfer_angles.py``."""
    text = resources.files("qopti.quantum").joinpath("transfer_angles.json").read_text()
    return {int(p): np.array(v) for p, v in json.loads(text)["angles"].items()}


def interpolate(parameters: np.ndarray) -> np.ndarray:
    """INTERP (Zhou et al., 2020): stretch optimal depth-p angles to depth p + 1."""

    def stretch(values: np.ndarray) -> np.ndarray:
        p = values.size
        padded = np.concatenate([[0.0], values, [0.0]])
        i = np.arange(1, p + 2)
        return (i - 1) / p * padded[i - 1] + (p - i + 1) / p * padded[i]

    half = parameters.size // 2
    return np.concatenate([stretch(parameters[:half]), stretch(parameters[half:])])


def warm_start_cut(problem: Problem, source: str, seed: int) -> np.ndarray:
    """Cut that seeds warm-start QAOA.

    ``sdp`` takes a *single* hyperplane rounding, following Egger et al. (2021).
    ``random_cut`` is a control: it isolates what the warm-start machinery does when the
    classical information in it is worthless.
    """
    if not isinstance(problem, MaxCut):
        raise ValueError("warm starts are implemented for Max-Cut only")
    rng = problem.rng(seed, 11)
    if source == "greedy":
        return problem.greedy_solution()
    if source == "sdp":
        vectors = goemans_williamson_vectors(problem, seed)
        return (vectors @ rng.normal(size=vectors.shape[1]) < 0).astype(np.int8)
    if source == "random_cut":
        return problem.random_state(rng)
    raise ValueError(f"unknown warm start {source!r}; expected one of {WARM_STARTS}")


def warm_start_angles(cut: np.ndarray, epsilon: float) -> np.ndarray:
    """RY angles such that P(x_i = 1) is the cut value clipped to [eps, 1 - eps]."""
    if not 0 < epsilon <= 0.5:
        raise ValueError("epsilon must be in (0, 0.5]; 0.5 recovers standard QAOA")
    return 2 * np.arcsin(np.sqrt(np.clip(cut.astype(float), epsilon, 1 - epsilon)))
