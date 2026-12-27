"""Train the donor angles used by the ``transfer`` initialization.

Finds, for each depth, the single angle vector that maximizes the mean expected cut ratio
over a training set of small Max-Cut graphs. Generator seeds start at 9000, which no
experiment configuration uses, so benchmark instances are never trained on.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from qopti.formulations import IsingModel
from qopti.problems import random_maxcut
from qopti.quantum.initialization import RAMP_STEP, interpolate
from qopti.quantum.simulator import QaoaSimulator

MAX_DEPTH = 5
OUTPUT = Path(__file__).parents[1] / "src/qopti/quantum/transfer_angles.json"


def main() -> None:
    problems = [
        random_maxcut(n, family, density, weighted, seed=9000 + i)
        for i, (n, family, density, weighted) in enumerate(
            (n, f, d, w)
            for n in (8, 10)
            for f in ("erdos_renyi", "regular", "barabasi_albert", "watts_strogatz")
            for d in (0.4, 0.7)
            for w in (False, True)
        )
    ]
    simulators = []
    for problem in problems:
        qubo = problem.to_qubo()
        scale = IsingModel.from_qubo(qubo).energy_scale()
        simulators.append(QaoaSimulator(qubo.all_energies(), scale))

    def loss(angles: np.ndarray) -> float:
        return -float(np.mean([s.expectation(angles) / s.energies.min() for s in simulators]))

    angles, ratios = {}, {}
    current = RAMP_STEP * np.array([0.5, 0.5])
    for depth in range(1, MAX_DEPTH + 1):
        fit = minimize(loss, current, method="L-BFGS-B")
        angles[depth], ratios[depth] = fit.x.round(6).tolist(), round(-fit.fun, 6)
        print(depth, ratios[depth], angles[depth])
        current = interpolate(fit.x)
    OUTPUT.write_text(
        json.dumps(
            {
                "description": "Dimensionless [gammas, betas]",
                "training_instances": [p.instance_id for p in problems],
                "training_mean_expected_ratio": ratios,
                "angles": angles,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
