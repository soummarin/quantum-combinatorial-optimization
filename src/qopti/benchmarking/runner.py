"""Configuration-driven, parallel benchmark runner.

An experiment is a YAML file. ``type: grid`` expands instance and algorithm grids; other
types name a study in :mod:`qopti.experiments`. Each run is a pure function of
``(instance, algorithm, parameters, seed)``, so results do not depend on worker count.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from qopti.benchmarking.records import make_record
from qopti.classical import reference_optimum, solve_classical
from qopti.problems import Problem, generate, problem_from_dict
from qopti.quantum import QAOAConfig, solve_qaoa
from qopti.results import SolveResult, timed
from qopti.utils.environment import environment_info

logger = logging.getLogger(__name__)

DETERMINISTIC = {"enumeration", "held_karp", "cp_sat", "greedy"}
REQUIRED_KEYS = {"name", "type", "objective", "assumptions", "limitations"}
_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


@dataclass(frozen=True)
class Task:
    """One unit of work. Instances travel as dicts, which keeps workers stateless."""

    experiment: str
    instance: dict[str, Any]
    optimum: float
    algorithm: str
    parameters: dict[str, Any]
    seed: int
    store_history: bool = False


def load_config(path: str | Path) -> dict[str, Any]:
    """Read an experiment file, insisting that aims and limits are written down."""
    config = yaml.safe_load(Path(path).read_text())
    missing = REQUIRED_KEYS - set(config)
    if missing:
        raise ValueError(f"{path}: missing required keys {sorted(missing)}")
    return config


def expand_grid(grid: dict[str, Any]) -> list[dict[str, Any]]:
    """Cartesian product; scalars count as single-value axes."""
    axes = {k: v if isinstance(v, list) else [v] for k, v in grid.items()}
    return [dict(zip(axes, combo, strict=True)) for combo in itertools.product(*axes.values())]


def generate_instances(specs: list[dict[str, Any]]) -> list[Problem]:
    """Expand instance grids, dropping exact duplicates (equal content hash)."""
    unique: dict[str, Problem] = {}
    for spec in specs:
        grid = {k: v for k, v in spec.items() if k != "kind"}
        for parameters in expand_grid(grid):
            problem = generate(spec["kind"], **parameters)
            unique.setdefault(problem.instance_id, problem)
    return list(unique.values())


def run_algorithm(
    problem: Problem, algorithm: str, parameters: dict[str, Any], seed: int
) -> SolveResult:
    """Dispatch to QAOA or a classical solver."""
    if algorithm == "qaoa":
        return solve_qaoa(problem, QAOAConfig.from_dict(parameters), seed)
    return solve_classical(problem, algorithm, seed=seed, **parameters)


def execute_task(task: Task) -> dict[str, Any]:
    problem = problem_from_dict(task.instance)
    result = run_algorithm(problem, task.algorithm, task.parameters, task.seed)
    return make_record(task.experiment, problem, result, task.optimum, task.store_history)


def parallel_map(function: Callable, items: Iterable, workers: int) -> list:
    """Ordered process map with one BLAS thread per worker.

    A failing task raises: experiments never drop runs silently.
    """
    items = list(items)
    previous = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
    os.environ.update(dict.fromkeys(_THREAD_VARIABLES, "1"))
    try:
        if workers <= 1:
            return [function(item) for item in items]
        import multiprocessing

        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context) as pool:
            return list(pool.map(function, items, chunksize=max(1, len(items) // (workers * 50))))
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def grid_tasks(config: dict[str, Any]) -> tuple[list[Task], list[Problem]]:
    """Expand every block of a grid experiment into tasks."""
    tasks, instances = [], []
    for block in config["blocks"]:
        problems = generate_instances(block["instances"])
        instances += problems
        for problem in problems:
            optimum = _optimum(problem, block)
            data = problem.to_dict()
            for spec in block["algorithms"]:
                seeds = [0] if spec["algorithm"] in DETERMINISTIC else config["seeds"]
                for parameters, seed in itertools.product(expand_grid(spec.get("grid", {})), seeds):
                    tasks.append(
                        Task(config["name"], data, optimum, spec["algorithm"], parameters, seed,
                             config.get("store_history", False))
                    )  # fmt: skip
    return tasks, instances


def _optimum(problem: Problem, block: dict[str, Any]) -> float:
    if block.get("optimum", "proven") == "unknown":
        return float("nan")
    return reference_optimum(problem).objective


def run_experiment(
    config_path: str | Path, output_dir: str | Path = "results",
    dataset_dir: str | Path = "datasets", workers: int = 1,
) -> Path:  # fmt: skip
    """Run one experiment file and write Parquet results, instances and a manifest."""
    from qopti.experiments import STUDIES

    config = load_config(config_path)
    name = config["name"]
    started = datetime.now(UTC)
    logger.info("experiment started", extra={"experiment": name, "workers": workers})
    with timed() as clock:
        if config["type"] == "grid":
            tasks, instances = grid_tasks(config)
            frame = pd.DataFrame(parallel_map(execute_task, tasks, workers))
            if frame["run_id"].duplicated().any():
                raise RuntimeError("duplicate run IDs: the grid repeats a configuration")
        else:
            frame, instances = STUDIES[config["type"]](config, workers)
    output, datasets = Path(output_dir), Path(dataset_dir)
    output.mkdir(parents=True, exist_ok=True)
    datasets.mkdir(parents=True, exist_ok=True)
    path = output / f"{name}.parquet"
    frame.to_parquet(path, index=False)
    unique = {p.instance_id: p.to_dict() for p in instances}
    (datasets / f"{name}.json").write_text(json.dumps(list(unique.values())) + "\n")
    manifest = {
        "experiment": name,
        "config": config,
        "started_utc": started.isoformat(timespec="seconds"),
        "duration_s": round(clock.wall, 1),
        "workers": workers,
        "rows": len(frame),
        "instances": len(unique),
        "environment": environment_info(),
    }
    (output / f"{name}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info(
        "experiment finished",
        extra={"experiment": name, "rows": len(frame), "duration_s": manifest["duration_s"]},
    )
    return path


def load_results(name: str, results_dir: str | Path = "results") -> pd.DataFrame:
    """Read the recorded rows of one experiment."""
    return pd.read_parquet(Path(results_dir) / f"{name}.parquet")
