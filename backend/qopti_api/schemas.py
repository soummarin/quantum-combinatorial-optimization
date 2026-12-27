"""Request validation and response shapes.

Limits keep one interactive request to seconds of CPU. Larger studies belong in the
command-line runner.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_IDEAL_QUBITS = 14
MAX_NOISY_QUBITS = 8
MAX_NOISY_EVALUATIONS = 100


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


GraphFamily = Literal["erdos_renyi", "regular", "barabasi_albert", "watts_strogatz", "complete"]
Seed = Annotated[int, Field(ge=0, le=2**31 - 1)]


class MaxCutSpec(Strict):
    kind: Literal["maxcut"]
    n: int = Field(8, ge=3, le=24)
    family: GraphFamily = "erdos_renyi"
    density: float = Field(0.5, gt=0, le=1)
    weighted: bool = False
    seed: Seed = 0


class ColoringSpec(Strict):
    kind: Literal["coloring"]
    n: int = Field(4, ge=3, le=8)
    family: GraphFamily = "erdos_renyi"
    density: float = Field(0.5, gt=0, le=1)
    num_colors: int | None = Field(None, ge=2, le=5)
    mode: Literal["decision", "min_colors"] = "decision"
    seed: Seed = 0


class TspSpec(Strict):
    kind: Literal["tsp"]
    n: int = Field(4, ge=4, le=9)
    seed: Seed = 0


class JobShopSpec(Strict):
    kind: Literal["jobshop"]
    num_jobs: int = Field(2, ge=2, le=3)
    num_machines: int = Field(2, ge=2, le=3)
    max_duration: int = Field(2, ge=1, le=5)
    seed: Seed = 0


InstanceSpec = Annotated[
    MaxCutSpec | ColoringSpec | TspSpec | JobShopSpec, Field(discriminator="kind")
]


class NoiseSpec(Strict):
    p1: float = Field(0.001, ge=0, le=0.5)
    p2: float = Field(0.01, ge=0, le=0.5)
    readout: float = Field(0.02, ge=0, le=0.5)


class QaoaParameters(Strict):
    depth: int = Field(1, ge=1, le=5)
    optimizer: Literal["COBYLA", "NELDER_MEAD", "L_BFGS_B", "SPSA"] = "COBYLA"
    initialization: Literal["random", "ramp", "interp", "transfer"] = "ramp"
    max_evaluations: int = Field(100, ge=1, le=400)
    shots: int | None = Field(None, ge=16, le=8192)
    final_shots: int = Field(1024, ge=1, le=8192)
    cvar_alpha: float = Field(1.0, gt=0, le=1)
    warm_start: Literal["greedy", "sdp", "random_cut"] | None = None
    epsilon: float = Field(0.25, gt=0, le=0.5)
    penalty_factor: float = Field(1.0, gt=0, le=4)
    noise: NoiseSpec | None = None
    noise_aware: bool = True

    @model_validator(mode="after")
    def _noisy_runs_are_shot_based(self) -> QaoaParameters:
        if self.noise and self.noise_aware and self.shots is None:
            raise ValueError("training on a noisy device needs a shot count")
        if self.noise and self.max_evaluations > MAX_NOISY_EVALUATIONS:
            raise ValueError(f"noisy runs are limited to {MAX_NOISY_EVALUATIONS} evaluations")
        return self


class CpSatParameters(Strict):
    work_limit: float = Field(10.0, gt=0, le=20)


class RandomParameters(Strict):
    samples: int = Field(1024, ge=1, le=20_000)


class AnnealingParameters(Strict):
    steps: int = Field(4000, ge=10, le=20_000)
    restarts: int = Field(4, ge=1, le=16)


class GeneticParameters(Strict):
    population: int = Field(40, ge=4, le=200)
    generations: int = Field(100, ge=1, le=300)


class RoundingParameters(Strict):
    roundings: int = Field(100, ge=1, le=2000)


class NoParameters(Strict):
    pass


ALGORITHM_PARAMETERS: dict[str, type[Strict]] = {
    "qaoa": QaoaParameters,
    "enumeration": NoParameters,
    "held_karp": NoParameters,
    "cp_sat": CpSatParameters,
    "greedy": NoParameters,
    "random_sampling": RandomParameters,
    "simulated_annealing": AnnealingParameters,
    "genetic_algorithm": GeneticParameters,
    "goemans_williamson": RoundingParameters,
}


class RunRequest(Strict):
    instance_id: str
    algorithm: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    seed: Seed = 0


class InstanceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    kind: str
    size: int
    num_qubits: int
    payload: dict[str, Any]
    attributes: dict[str, Any]
    optimum: float | None
    origin: str


class RunSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    origin: str
    experiment: str | None
    state: Literal["queued", "running", "succeeded", "failed"]
    error: str | None
    instance_id: str
    problem: str
    size: int
    algorithm: str
    source: str | None
    status: str | None
    seed: int | None
    objective: float | None
    optimum: float | None
    feasible: bool | None
    approximation_ratio: float | None
    optimality_gap: float | None
    expected_ratio: float | None
    runtime_s: float | None
    num_evaluations: int | None
    num_qubits: int | None
    parameters: dict[str, Any]
    created_at: datetime


class RunDetail(RunSummary):
    optimal_probability: float | None
    sample_feasible_rate: float | None
    circuit_depth: int | None
    two_qubit_gates: int | None
    solution: list[Any] | None
    angles: list[Any] | None
    history: list[Any] | None
    instance: InstanceOut


class RunPage(BaseModel):
    total: int
    items: list[RunSummary]


class ExperimentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    name: str
    type: str
    rows: int
    manifest: dict[str, Any]


class Landscape(BaseModel):
    """Depth-1 expected ratio; ``values[i][j]`` belongs to ``betas[i]``, ``gammas[j]``."""

    gammas: list[float]
    betas: list[float]
    values: list[list[float]]
