"""Command line: ``qopti run configs/*.yaml`` and ``qopti solve maxcut``."""

from __future__ import annotations

import argparse
import json
import os

from qopti.benchmarking import run_experiment
from qopti.benchmarking.runner import run_algorithm
from qopti.classical import reference_optimum
from qopti.evaluation import approximation_ratio
from qopti.problems import GENERATORS, generate
from qopti.results import to_jsonable
from qopti.utils.log import configure_logging


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="qopti", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run experiment files")
    run.add_argument("configs", nargs="+")
    run.add_argument("--output", default="results")
    run.add_argument("--datasets", default="datasets")
    run.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    solve = commands.add_parser("solve", help="solve one generated instance")
    solve.add_argument("problem", choices=sorted(GENERATORS))
    solve.add_argument("--instance", type=json.loads, default={}, help="generator JSON")
    solve.add_argument("--algorithm", default="qaoa")
    solve.add_argument("--parameters", type=json.loads, default={}, help="algorithm JSON")
    solve.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    configure_logging()
    if args.command == "run":
        for config in args.configs:
            print(run_experiment(config, args.output, args.datasets, args.workers))
        return
    defaults = {"jobshop": {"num_jobs": 2, "num_machines": 2}, "tsp": {"n": 4}}
    instance = defaults.get(args.problem, {"n": 6}) | args.instance
    if args.problem == "jobshop":
        instance.setdefault("max_duration", 2)
    problem = generate(args.problem, **instance)
    result = run_algorithm(problem, args.algorithm, args.parameters, args.seed)
    optimum = reference_optimum(problem).objective
    summary = {
        "instance_id": problem.instance_id, "num_qubits": problem.num_qubits,
        "algorithm": result.algorithm, "source": result.source, "status": result.status,
        "feasible": result.feasible, "objective": result.objective, "optimum": optimum,
        "approximation_ratio": approximation_ratio(result.objective, optimum, problem.sense),
        "solution": result.solution, "runtime_s": round(result.runtime_s, 4),
    }  # fmt: skip
    print(json.dumps(to_jsonable(summary), indent=2))


if __name__ == "__main__":
    main()
