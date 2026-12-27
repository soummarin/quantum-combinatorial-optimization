"""Flat, storable record of one solver run."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from qopti.evaluation.metrics import approximation_ratio, optimality_gap
from qopti.problems import Problem
from qopti.results import SolveResult, to_jsonable


def _run_id(experiment: str, instance: str, algorithm: str, parameters: str, seed: Any) -> str:
    key = "|".join([experiment, instance, algorithm, parameters, str(seed)])
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def make_record(
    experiment: str, problem: Problem, result: SolveResult, optimum: float,
    store_history: bool = False,
) -> dict[str, Any]:  # fmt: skip
    """Combine instance, configuration, outcome and cost into one row.

    Fields that do not apply to a solver are None, never a made-up default.
    """
    p, d = result.parameters, result.details
    noise = p.get("noise") or {}
    circuit = d.get("circuit", {})
    parameters = json.dumps(to_jsonable(p), sort_keys=True)
    quantum = "circuit" in d
    return {
        "run_id": _run_id(
            experiment, problem.instance_id, result.algorithm, parameters, result.seed
        ),
        "experiment": experiment,
        "instance_id": problem.instance_id,
        "problem": problem.kind,
        "variant": getattr(problem, "mode", None),
        "size": problem.size,
        "family": problem.metadata.get("family"),
        "density": problem.metadata.get("density"),
        "weighted": problem.metadata.get("weighted"),
        "algorithm": result.algorithm,
        "source": result.source.value,
        "status": result.status.value,
        "seed": result.seed,
        "parameters": parameters,
        "objective": result.objective,
        "optimum": optimum,
        "feasible": result.feasible,
        "approximation_ratio": approximation_ratio(result.objective, optimum, problem.sense),
        "optimality_gap": optimality_gap(result.objective, optimum),
        "runtime_s": result.runtime_s,
        "cpu_time_s": result.cpu_time_s,
        "num_evaluations": result.num_evaluations,
        "num_qubits": problem.num_qubits if quantum else None,
        "circuit_depth": circuit.get("depth"),
        "two_qubit_gates": circuit.get("two_qubit_gates"),
        "shots": p.get("shots"),
        "final_shots": p.get("final_shots"),
        "noise_p1": noise.get("p1"),
        "noise_p2": noise.get("p2"),
        "noise_readout": noise.get("readout"),
        "qaoa_depth": p.get("depth"),
        "optimizer": p.get("optimizer"),
        "initialization": p.get("initialization"),
        "warm_start": p.get("warm_start"),
        "epsilon": p.get("epsilon") if p.get("warm_start") else None,
        "cvar_alpha": p.get("cvar_alpha"),
        "penalty_factor": p.get("penalty_factor"),
        "noise_aware": p.get("noise_aware") if noise else None,
        # Mean quality of one draw: a QAOA sample, a hyperplane rounding or a random cut.
        "expected_ratio": d["mean_cut"] / optimum if "mean_cut" in d else d.get("expected_ratio"),
        "ideal_expected_ratio": d.get("ideal_expected_ratio"),
        "optimal_probability": d.get("optimal_probability"),
        "uniform_optimal_probability": d.get("uniform_optimal_probability"),
        "sample_feasible_rate": d.get("sample_feasible_rate"),
        "warm_start_ratio": (
            d["warm_start_objective"] / optimum if "warm_start_objective" in d else None
        ),
        "training_layer_shots": d.get("training_layer_shots"),
        "angles": json.dumps(d["angles"]) if "angles" in d else None,
        "history": json.dumps(d["history"]) if store_history and "history" in d else None,
        "solution": None if result.solution is None else json.dumps(to_jsonable(result.solution)),
        "bound": d.get("bound"),
    }


def clean_nan(record: dict[str, Any]) -> dict[str, Any]:
    """Replace NaN and infinities by None, for strict JSON."""
    return {
        k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in record.items()
    }
