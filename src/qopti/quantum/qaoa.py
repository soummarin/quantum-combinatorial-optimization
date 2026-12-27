"""QAOA driver: configuration, objective aggregation, optimization, final sampling."""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from qopti.formulations.ising import IsingModel
from qopti.formulations.qubo import index_to_bits
from qopti.noise.models import NoiseConfig
from qopti.problems import MaxCut, Problem
from qopti.quantum.backends import AerBackend, Backend, StatevectorBackend
from qopti.quantum.circuits import (
    Connectivity,
    build_qaoa_circuit,
    circuit_stats,
    transpile_circuit,
)
from qopti.quantum.initialization import (
    initial_parameters,
    interpolate,
    warm_start_angles,
    warm_start_cut,
)
from qopti.quantum.optimizers import OptimizationTrace, optimize
from qopti.quantum.simulator import QaoaSimulator
from qopti.results import SolveResult, Status, timed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QAOAConfig:
    """Everything that defines a QAOA run except the instance and the seed.

    ``shots=None`` optimizes the exact expectation (ideal backend only). With ``noise`` set,
    ``noise_aware`` chooses whether the optimizer sees the noisy backend or trains
    noiselessly and only meets the noise in the final sampling.
    """

    depth: int = 1
    optimizer: str = "COBYLA"
    initialization: str = "ramp"
    max_evaluations: int = 200
    shots: int | None = None
    final_shots: int = 1024
    cvar_alpha: float = 1.0
    warm_start: str | None = None
    epsilon: float = 0.25
    penalty_factor: float = 1.0
    noise: NoiseConfig | None = None
    noise_aware: bool = True
    connectivity: Connectivity = "full"

    def __post_init__(self) -> None:
        if self.depth < 1:
            raise ValueError("depth must be at least 1")
        if not 0 < self.cvar_alpha <= 1:
            raise ValueError("cvar_alpha must be in (0, 1]")
        if self.final_shots < 1 or (self.shots is not None and self.shots < 1):
            raise ValueError("shot counts must be positive")
        if self.noise and self.noise_aware and self.shots is None:
            raise ValueError("noise-aware optimization needs a finite shot count")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QAOAConfig:
        data = dict(data)
        if isinstance(data.get("noise"), dict):
            data["noise"] = NoiseConfig(**data["noise"])
        return cls(**data)


def aggregate(energies: np.ndarray, weights: np.ndarray, alpha: float = 1.0) -> float:
    """CVaR: mean energy of the best ``alpha`` fraction of the distribution.

    ``alpha = 1`` is the ordinary expectation value.
    """
    if alpha >= 1.0:
        return float(energies @ weights)
    order = np.argsort(energies)
    e, w = energies[order], weights[order]
    included = np.clip(alpha - (np.cumsum(w) - w), 0.0, w)
    return float(e @ included / alpha)


class QAOA:
    """QAOA on one problem instance. Holds the pieces reused across evaluations."""

    def __init__(self, problem: Problem, config: QAOAConfig, seed: int = 0) -> None:
        self.problem, self.config, self.seed = problem, config, seed
        qubo = problem.to_qubo(config.penalty_factor * problem.default_penalty())
        self.ising = IsingModel.from_qubo(qubo)
        self.scale = self.ising.energy_scale()
        self.energies = qubo.all_energies()
        self.warm_cut: np.ndarray | None = None
        self.thetas: np.ndarray | None = None
        if config.warm_start:
            self.warm_cut = warm_start_cut(problem, config.warm_start, seed)
            self.thetas = warm_start_angles(self.warm_cut, config.epsilon)
        self.simulator = QaoaSimulator(self.energies, self.scale, self.thetas)
        self.ideal = StatevectorBackend(self.simulator, problem.rng(seed, 7))
        self._backends: dict[int, Backend] = {}
        self.circuit_evaluations: list[tuple[int, int]] = []  # (depth, shots) per call

    def compiled_circuit(self, depth: int):
        circuit = build_qaoa_circuit(self.ising, depth, self.scale, self.thetas)
        return transpile_circuit(circuit, self.config.connectivity)

    def device(self, depth: int) -> Backend:
        """The backend final samples come from: noisy if configured, else ideal."""
        if self.config.noise is None:
            return self.ideal
        if depth not in self._backends:
            self._backends[depth] = AerBackend(
                self.compiled_circuit(depth), self.config.noise, self.seed
            )
        return self._backends[depth]

    def objective(self, parameters: np.ndarray) -> float:
        """Aggregated energy as the optimizer sees it."""
        depth = parameters.size // 2
        backend = self.device(depth) if self.config.noise_aware else self.ideal
        indices, weights = backend.distribution(parameters, self.config.shots)
        self.circuit_evaluations.append((depth, self.config.shots or 0))
        return aggregate(self.energies[indices], weights, self.config.cvar_alpha)

    def train(self) -> OptimizationTrace:
        """Optimize the angles within ``max_evaluations`` objective calls."""
        c = self.config
        rng = self.problem.rng(self.seed, 3)
        if c.initialization != "interp":
            start = initial_parameters(c.initialization, c.depth, rng)
            return optimize(self.objective, start, c.optimizer, c.max_evaluations, rng)
        # INTERP: every intermediate depth is paid for out of the same budget.
        values: list[float] = []
        parameters = initial_parameters("interp", 1, rng)
        trace = OptimizationTrace(parameters)
        for level in range(1, c.depth + 1):
            remaining = c.max_evaluations - len(values)
            budget = max(1, remaining // (c.depth - level + 1))
            trace = optimize(self.objective, parameters, c.optimizer, budget, rng)
            values += trace.values
            if level < c.depth:
                parameters = interpolate(trace.parameters)
        return OptimizationTrace(trace.parameters, trace.value, values)

    def solve(self) -> SolveResult:
        with timed() as clock:
            trace = self.train()
            device = self.device(self.config.depth)
            indices, weights = device.distribution(trace.parameters, self.config.final_shots)
            solution, objective, feasible_rate = self._decode(indices, weights)
        details = self._metrics(trace, indices, weights, feasible_rate)
        logger.debug("qaoa %s p=%d done", self.problem.instance_id, self.config.depth)
        found = solution is not None
        return SolveResult(
            algorithm="qaoa" if self.thetas is None else "warm_start_qaoa",
            source=device.source,
            status=Status.HEURISTIC if found else Status.NO_SOLUTION,
            solution=solution,
            objective=objective,
            feasible=found,
            runtime_s=clock.wall,
            cpu_time_s=clock.cpu,
            num_evaluations=trace.num_evaluations,
            seed=self.seed,
            parameters=self.config.to_dict(),
            details=details,
        )

    def _decode(self, indices: np.ndarray, weights: np.ndarray) -> tuple[Any, float, float]:
        """Best *feasible* sample by the original objective, and the feasible sample share."""
        best, best_value, feasible = None, math.nan, 0.0
        sign = -1.0 if self.problem.sense == "max" else 1.0
        for index, weight in zip(indices, weights, strict=True):
            candidate = self.problem.evaluate_bits(index_to_bits(index, self.problem.num_qubits))
            if candidate.feasible:
                feasible += float(weight)
                if best is None or sign * candidate.objective < sign * best_value:
                    best, best_value = candidate.solution, candidate.objective
        return best, best_value, feasible

    def _metrics(self, trace, indices, weights, feasible_rate) -> dict[str, Any]:
        """Quality of the whole distribution, not only of its luckiest sample."""
        ground, top = self.energies.min(), self.energies.max()
        optimal = np.isclose(self.energies, ground, atol=1e-9)
        exact = self.simulator.probabilities(trace.parameters)
        noisy = self.config.noise is not None
        # Noiseless runs report the exact expectation; noisy ones the sampled estimate.
        mean = float(self.energies[indices] @ weights) if noisy else float(exact @ self.energies)
        hit = float(weights[optimal[indices]].sum()) if noisy else float(exact[optimal].sum())
        stats = circuit_stats(self.compiled_circuit(self.config.depth), self.ising.num_spins)
        details = {
            "angles": trace.parameters.tolist(),
            "expected_energy": mean,
            "expected_ratio": float((top - mean) / (top - ground)),
            "ideal_expected_ratio": float((top - exact @ self.energies) / (top - ground)),
            "optimal_probability": hit,
            "uniform_optimal_probability": float(optimal.mean()),
            "sample_feasible_rate": feasible_rate,
            "history": trace.values,
            "training_shots": sum(s for _, s in self.circuit_evaluations),
            "training_layer_shots": sum(p * s for p, s in self.circuit_evaluations),
            "circuit": stats.to_dict(),
        }
        if self.warm_cut is not None and isinstance(self.problem, MaxCut):
            details["warm_start_objective"] = self.problem.objective(self.warm_cut)
        return details


def solve_qaoa(problem: Problem, config: QAOAConfig, seed: int = 0) -> SolveResult:
    """Convenience wrapper: build, train, sample and decode."""
    return QAOA(problem, config, seed).solve()


__all__ = ["QAOA", "QAOAConfig", "aggregate", "solve_qaoa"]
