"""Adaptive QAOA benchmarking strategy: successive halving over configurations.

Question: under a fixed quantum budget, does choosing depth, initialization, optimizer and
shot count *during* the run beat committing to one configuration?

Budget unit: **layer-shots**, ``shots x depth`` summed over every circuit execution. One
unit is one QAOA layer executed once, so deep circuits cost proportionally more. Scoring
and re-evaluation shots are charged too.

Adaptive strategy (successive halving; Jamieson & Talwalkar 2016, applied here to QAOA):

1. Draw arms (depth, initialization, optimizer) without replacement, as many as leave each
   about ten evaluations in the first rung.
2. Rungs use 128, 512 and 2048 shots per evaluation, and one third of the budget each. An
   arm resumes from its best angles, then pays for a fresh score at them.
3. Keep the best third of arms after each rung and return the final winner.

This recombines known components. It is not a new quantum algorithm.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from qopti.benchmarking.runner import generate_instances, parallel_map
from qopti.formulations.ising import IsingModel
from qopti.problems import Problem, problem_from_dict
from qopti.quantum.backends import StatevectorBackend
from qopti.quantum.initialization import initial_parameters
from qopti.quantum.optimizers import optimize
from qopti.quantum.simulator import QaoaSimulator
from qopti.results import timed

RUNG_SHOTS = (128, 512, 2048)
SCORE_SHOTS = 1024
MIN_EVALUATIONS = 10


@dataclass(frozen=True, order=True)
class Arm:
    depth: int
    initialization: str
    optimizer: str

    @property
    def label(self) -> str:
        return f"p={self.depth} {self.initialization} {self.optimizer}"


def arm_grid(spec: dict[str, list]) -> list[Arm]:
    return [
        Arm(*combo)
        for combo in itertools.product(spec["depth"], spec["initialization"], spec["optimizer"])
    ]


@dataclass
class BudgetedQaoa:
    """Shot-based QAOA objective that charges every execution to a ledger."""

    problem: Problem
    seed: int
    budget: int
    spent: int = 0
    evaluations: int = 0
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        qubo = self.problem.to_qubo()
        self.energies = qubo.all_energies()
        self.simulator = QaoaSimulator(self.energies, IsingModel.from_qubo(qubo).energy_scale())
        self._backend = StatevectorBackend(self.simulator, self.problem.rng(self.seed, 7))
        self.rng = self.problem.rng(self.seed, 5)

    @property
    def remaining(self) -> int:
        return self.budget - self.spent

    def energy(self, parameters: np.ndarray, shots: int) -> float:
        cost = shots * (parameters.size // 2)
        if cost > self.remaining:
            raise RuntimeError("layer-shot budget exceeded")
        self.spent += cost
        self.evaluations += 1
        indices, weights = self._backend.distribution(parameters, shots)
        return float(self.energies[indices] @ weights)

    def expected_ratio(self, parameters: np.ndarray) -> float:
        """Exact ``<C>/C*``. An evaluation-only oracle: never shown to a strategy."""
        low, high = self.energies.min(), self.energies.max()
        return float((high - self.simulator.expectation(parameters)) / (high - low))


def run_fixed(run: BudgetedQaoa, arm: Arm, shots: int) -> np.ndarray:
    """Spend the whole budget on one configuration.

    Optimizers often converge early, so leftover budget goes to restarts from perturbed (or
    freshly drawn) angles. Restarts are ranked by a fresh, paid score. This makes the fixed
    baseline as strong as the budget allows.
    """
    best, best_score, first = None, np.inf, True
    while True:
        allowance = run.remaining - SCORE_SHOTS * arm.depth
        evaluations = allowance // (shots * arm.depth)
        if evaluations < (1 if first else 2 * arm.depth + 2):
            break
        start = initial_parameters(arm.initialization, arm.depth, run.rng)
        if not first and arm.initialization != "random":
            start = start + run.rng.normal(0, 0.2, start.size)
        trace = optimize(lambda x: run.energy(x, shots), start, arm.optimizer, evaluations, run.rng)
        score = run.energy(trace.parameters, SCORE_SHOTS)
        if score < best_score:
            best, best_score = trace.parameters, score
        first = False
    if best is None:
        # Budget too small for even one evaluation: fall back to the untrained angles.
        return initial_parameters(arm.initialization, arm.depth, run.rng)
    return best


def run_adaptive(run: BudgetedQaoa, arms: list[Arm]) -> tuple[np.ndarray, Arm, list[dict]]:
    """Successive halving over ``arms``. Returns angles, winning arm and the decision log."""
    rung_budget = run.budget // len(RUNG_SHOTS)
    typical_depth = float(np.mean([a.depth for a in arms]))
    first_rung_cost = (MIN_EVALUATIONS * RUNG_SHOTS[0] + SCORE_SHOTS) * typical_depth
    count = int(np.clip(rung_budget / first_rung_cost, 2, len(arms)))
    chosen = [arms[i] for i in run.rng.choice(len(arms), count, replace=False)]
    angles = {a: initial_parameters(a.initialization, a.depth, run.rng) for a in chosen}
    log: list[dict] = []
    for rung, shots in enumerate(RUNG_SHOTS):
        share = rung_budget // len(chosen)
        scores = {}
        for arm in chosen:
            allowance = min(share, run.remaining) - SCORE_SHOTS * arm.depth
            evaluations = allowance // (shots * arm.depth)
            if evaluations >= 1:
                trace = optimize(
                    lambda x, s=shots: run.energy(x, s),
                    angles[arm],
                    arm.optimizer,
                    evaluations,
                    run.rng,
                )
                angles[arm] = trace.parameters
            if run.remaining >= SCORE_SHOTS * arm.depth:
                scores[arm] = run.energy(angles[arm], SCORE_SHOTS)
        ranked = sorted(scores, key=scores.__getitem__)
        if not ranked:
            break
        log.append(
            {
                "rung": rung,
                "shots": shots,
                "arms": [{"arm": a.label, "score": scores[a]} for a in ranked],
            }
        )
        chosen = ranked[: max(1, round(len(ranked) / 3))]
    return angles[chosen[0]], chosen[0], log


def _run_one(job: tuple) -> dict[str, Any]:
    experiment, split, data, budget, seed, strategy, arms, shots = job
    problem = problem_from_dict(data)
    run = BudgetedQaoa(problem, seed, budget)
    log: list[dict] = []
    with timed() as clock:
        if strategy in ("adaptive", "adaptive_no_transfer"):
            angles, arm, log = run_adaptive(run, arms)
        elif strategy == "untrained_transfer":
            arm = arms[0]
            angles = initial_parameters(arm.initialization, arm.depth, run.rng)
        else:
            arm = arms[0]
            angles = run_fixed(run, arm, shots)
    return {
        "experiment": experiment, "split": split, "instance_id": problem.instance_id,
        "problem": problem.kind, "size": problem.size, "family": problem.metadata["family"],
        "weighted": problem.metadata["weighted"], "budget_layer_shots": budget, "seed": seed,
        "strategy": strategy, "configuration": arm.label, "qaoa_depth": arm.depth,
        "initialization": arm.initialization, "optimizer": arm.optimizer,
        "shots": None if strategy != "fixed" else shots,
        "expected_ratio": run.expected_ratio(angles), "layer_shots_spent": run.spent,
        "num_evaluations": run.evaluations, "runtime_s": clock.wall,
        "source": "ideal_quantum_simulation", "angles": json.dumps(angles.tolist()),
        "decision_log": json.dumps(log) if log else None,
    }  # fmt: skip


def adaptive_study(config: dict[str, Any], workers: int) -> tuple[pd.DataFrame, list[Problem]]:
    """Run every strategy on disjoint tuning and test instances."""
    arms = arm_grid(config["arms"])
    jobs, instances = [], []
    for split in ("tuning", "test"):
        problems = generate_instances(config[f"{split}_instances"])
        instances += problems
        for problem, budget, seed in itertools.product(
            problems, config["budgets"], config["seeds"]
        ):
            common = (config["name"], split, problem.to_dict(), budget, seed)
            jobs += [(*common, "fixed", [arm], config["fixed_shots"]) for arm in arms]
            if split == "test":
                jobs.append((*common, "adaptive", arms, None))
                without = [a for a in arms if a.initialization != "transfer"]
                if without:
                    jobs.append((*common, "adaptive_no_transfer", without, None))
                deepest = Arm(max(a.depth for a in arms), "transfer", "none")
                jobs.append((*common, "untrained_transfer", [deepest], None))
    ids = {
        split: {p.instance_id for p in generate_instances(config[f"{split}_instances"])}
        for split in ("tuning", "test")
    }
    if ids["tuning"] & ids["test"]:
        raise ValueError("tuning and test instances overlap")
    return pd.DataFrame(parallel_map(_run_one, jobs, workers)), instances


def tuned_configuration(frame: pd.DataFrame, budget: int, transfer: bool = True) -> str:
    """Fixed configuration with the best mean ratio on the *tuning* split.

    ``transfer=False`` excludes transferred angles, for the ablation without prior training.
    """
    mask = (
        (frame.split == "tuning")
        & (frame.strategy == "fixed")
        & (frame.budget_layer_shots == budget)
        & (transfer | (frame.initialization != "transfer"))
    )
    return str(frame[mask].groupby("configuration").expected_ratio.mean().idxmax())


def strategy_table(frame: pd.DataFrame, default: str) -> pd.DataFrame:
    """Per-instance test scores of the adaptive strategy and each comparator.

    ``fixed_average`` is what an arbitrary configuration yields in expectation.
    ``fixed_oracle`` picks the best configuration on the test set itself, so it is an
    unattainable upper reference for fixed choices, not a competitor. The ``no_transfer``
    columns repeat adaptive and tuned without transferred angles, the situation when no
    related problem has been solved before.
    """
    test = frame[frame.split == "test"]
    tables = []
    for budget, group in test.groupby("budget_layer_shots"):
        fixed = group[group.strategy == "fixed"]
        by_config = fixed.pivot_table(
            index="instance_id", columns="configuration", values="expected_ratio", aggfunc="mean"
        )
        others = group[group.strategy != "fixed"].pivot_table(
            index="instance_id", columns="strategy", values="expected_ratio", aggfunc="mean"
        )
        columns = {
            "budget": budget,
            "adaptive": others["adaptive"],
            "fixed_default": by_config[default],
            "fixed_tuned": by_config[tuned_configuration(frame, budget)],
            "fixed_average": by_config.mean(axis=1),
            "fixed_oracle": by_config[by_config.mean().idxmax()],
            "untrained_transfer": others["untrained_transfer"],
            "adaptive_no_transfer": others["adaptive_no_transfer"],
            "fixed_tuned_no_transfer": by_config[tuned_configuration(frame, budget, False)],
        }
        tables.append(pd.DataFrame(columns))
    return pd.concat(tables).reset_index()
