"""Job-shop scheduling with makespan objective and a time-indexed QUBO.

Each job is an ordered list of ``(machine, duration)`` operations. ``x[o,t] = 1`` means
operation o starts at time t. Within a horizon T, operation o can only start in
``[head(o), T - tail(o)]`` (work before it, work from it onwards), so all other variables
are dropped before the QUBO is built.

Makespan is a maximum and hence not quadratic. The QUBO uses an order-preserving surrogate:
the last operation of a job finishing at C > LB costs ``(J + 1)^(C - LB - 1)``, where LB is
a makespan lower bound and J the number of jobs. A schedule of makespan M costs at least
``(J+1)^(M-LB-1)`` and any shorter one at most ``J (J+1)^(M-LB-2)``, which is smaller, so
minimizing the surrogate minimizes the makespan.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from typing import Any, ClassVar

import numpy as np

from qopti.formulations.qubo import Qubo, QuboBuilder
from qopti.problems.base import Evaluation, Problem, Sense

Schedule = list[list[int]]


class JobShop(Problem):
    """Job shop. Solutions are nested start times, ``solution[job][k]``."""

    kind: ClassVar[str] = "jobshop"
    sense: ClassVar[Sense] = "min"

    def __init__(
        self,
        jobs: list[list[tuple[int, int]]],
        horizon: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(metadata)
        self.jobs = [[(int(m), int(p)) for m, p in job] for job in jobs]
        if not self.jobs or any(not job for job in self.jobs):
            raise ValueError("every job needs at least one operation")
        if any(p < 1 or m < 0 for job in self.jobs for m, p in job):
            raise ValueError("durations must be positive integers and machines non-negative")
        self.operations = [(j, k) for j, job in enumerate(self.jobs) for k in range(len(job))]
        self.num_machines = 1 + max(m for job in self.jobs for m, _ in job)
        greedy_makespan = int(self.objective(self.greedy_solution()))
        self.horizon = greedy_makespan if horizon is None else int(horizon)
        if self.horizon < self.lower_bound():
            raise ValueError(f"horizon {self.horizon} is below the bound {self.lower_bound()}")
        self._variables = [
            (o, t)
            for o, (j, k) in enumerate(self.operations)
            for t in range(self._head(j, k), self.horizon - self._tail(j, k) + 1)
        ]
        self._index = {var: i for i, var in enumerate(self._variables)}

    def _head(self, j: int, k: int) -> int:
        return sum(p for _, p in self.jobs[j][:k])

    def _tail(self, j: int, k: int) -> int:
        return sum(p for _, p in self.jobs[j][k:])

    @property
    def size(self) -> int:
        return len(self.operations)

    def lower_bound(self) -> int:
        """Longest job or most loaded machine, whichever is larger."""
        loads = [0] * self.num_machines
        for job in self.jobs:
            for m, p in job:
                loads[m] += p
        return max(max(loads), max(self._tail(j, 0) for j in range(len(self.jobs))))

    def objective(self, solution: Schedule) -> float:
        return float(
            max(s + self.jobs[j][k][1] for j, row in enumerate(solution) for k, s in enumerate(row))
        )

    def violations(self, solution: Schedule) -> tuple[str, ...]:
        if [len(row) for row in solution] != [len(job) for job in self.jobs]:
            return ("schedule does not cover every operation",)
        bad = [
            f"operation {o} starts before 0" for o in self.operations if solution[o[0]][o[1]] < 0
        ]
        for j, job in enumerate(self.jobs):
            for k in range(1, len(job)):
                if solution[j][k] < solution[j][k - 1] + job[k - 1][1]:
                    bad.append(f"job {j}: operation {k} starts before operation {k - 1} ends")
        for (j1, k1), (j2, k2) in itertools.combinations(self.operations, 2):
            (m1, p1), (m2, p2) = self.jobs[j1][k1], self.jobs[j2][k2]
            s1, s2 = solution[j1][k1], solution[j2][k2]
            if m1 == m2 and s1 < s2 + p2 and s2 < s1 + p1:
                bad.append(f"machine {m1}: operations ({j1},{k1}) and ({j2},{k2}) overlap")
        return tuple(bad)

    def greedy_solution(self) -> Schedule:
        """Best of four dispatching rules (SPT, LPT, most/least work remaining)."""
        rules = [
            lambda j, k: (self.jobs[j][k][1], j),
            lambda j, k: (-self.jobs[j][k][1], j),
            lambda j, k: (-self._tail(j, k), j),
            lambda j, k: (self._tail(j, k), j),
        ]
        schedules = []
        for rule in rules:
            progress, sequence = [0] * len(self.jobs), []
            for _ in self.operations:
                ready = [j for j, k in enumerate(progress) if k < len(self.jobs[j])]
                chosen = min(ready, key=lambda j: rule(j, progress[j]))
                sequence.append(chosen)
                progress[chosen] += 1
            schedules.append(self.schedule_from_sequence(sequence))
        return min(schedules, key=self.objective)

    def schedule_from_sequence(self, sequence: list[int] | np.ndarray) -> Schedule:
        """Semi-active schedule: start each operation as early as the sequence allows.

        ``sequence`` repeats each job index once per operation. The set of all sequences
        contains an optimal schedule, because makespan is a regular objective.
        """
        job_free, machine_free = [0] * len(self.jobs), [0] * self.num_machines
        starts: Schedule = [[] for _ in self.jobs]
        for j in sequence:
            machine, duration = self.jobs[j][len(starts[j])]
            start = max(job_free[j], machine_free[machine])
            starts[j].append(start)
            job_free[j] = machine_free[machine] = start + duration
        return starts

    # --- encoding -------------------------------------------------------------------
    @property
    def num_qubits(self) -> int:
        return len(self._variables)

    def _completion_cost(self, completion: int) -> float:
        late = completion - self.lower_bound()
        return 0.0 if late <= 0 else float((len(self.jobs) + 1) ** (late - 1))

    def encoded_objective(self, solution: Schedule) -> float:
        return sum(
            self._completion_cost(row[-1] + self.jobs[j][-1][1]) for j, row in enumerate(solution)
        )

    def default_penalty(self) -> float:
        """One more than the surrogate cost of the worst schedule within the horizon."""
        return len(self.jobs) * self._completion_cost(self.horizon) + 1.0

    def to_qubo(self, penalty: float | None = None) -> Qubo:
        a = self.default_penalty() if penalty is None else penalty
        builder = QuboBuilder(self.num_qubits)
        for o in range(self.size):
            builder.add_exactly_one([i for i, (op, _) in enumerate(self._variables) if op == o], a)
        for i, (o, t) in enumerate(self._variables):
            j, k = self.operations[o]
            if k == len(self.jobs[j]) - 1:
                builder.add_linear(i, self._completion_cost(t + self.jobs[j][k][1]))
        for (i1, v1), (i2, v2) in itertools.combinations(enumerate(self._variables), 2):
            if self._incompatible(v1, v2):
                builder.add_quadratic(i1, i2, a)
        return builder.build()

    def _incompatible(self, v1: tuple[int, int], v2: tuple[int, int]) -> bool:
        """Whether two start decisions break precedence or share a machine."""
        (o1, t1), (o2, t2) = v1, v2
        if o1 == o2:
            return False
        (j1, k1), (j2, k2) = self.operations[o1], self.operations[o2]
        (m1, p1), (m2, p2) = self.jobs[j1][k1], self.jobs[j2][k2]
        if j1 == j2:
            return t2 < t1 + p1 if k1 < k2 else t1 < t2 + p2
        return m1 == m2 and t1 < t2 + p2 and t2 < t1 + p1

    def encode(self, solution: Schedule) -> np.ndarray:
        bits = np.zeros(self.num_qubits, dtype=np.int8)
        for o, (j, k) in enumerate(self.operations):
            var = (o, solution[j][k])
            if var not in self._index:
                raise ValueError(f"schedule does not fit in horizon {self.horizon}")
            bits[self._index[var]] = 1
        return bits

    def evaluate_bits(self, bits: np.ndarray) -> Evaluation:
        starts: list[list[int]] = [[] for _ in self.operations]
        for i in np.flatnonzero(bits):
            o, t = self._variables[i]
            starts[o].append(t)
        bad = [
            f"operation {self.operations[o]} started {len(s)} times"
            for o, s in enumerate(starts)
            if len(s) != 1
        ]
        if bad:
            return Evaluation(None, math.nan, False, tuple(bad))
        schedule: Schedule = [[] for _ in self.jobs]
        for (j, _), s in zip(self.operations, starts, strict=True):
            schedule[j].append(s[0])
        return self.evaluate(schedule)

    # --- search space ---------------------------------------------------------------
    def _base_sequence(self) -> np.ndarray:
        return np.array([j for j, _ in self.operations])

    def random_state(self, rng: np.random.Generator) -> np.ndarray:
        return rng.permutation(self._base_sequence())

    def neighbor_state(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        new = state.copy()
        i = rng.integers(self.size)
        different = np.flatnonzero(state != state[i])
        if different.size:
            j = rng.choice(different)
            new[i], new[j] = new[j], new[i]
        return new

    def crossover_states(
        self, a: np.ndarray, b: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Job-based crossover: keep some jobs' positions from a, fill the rest from b."""
        keep = np.isin(a, np.flatnonzero(rng.random(len(self.jobs)) < 0.5))
        child = a.copy()
        child[~keep] = b[~np.isin(b, a[keep])]
        return child

    def state_cost(self, state: np.ndarray) -> float:
        return self.objective(self.schedule_from_sequence(state))

    def state_solution(self, state: np.ndarray) -> Schedule:
        return self.schedule_from_sequence(state)

    def state_count(self) -> int:
        count = math.factorial(self.size)
        for job in self.jobs:
            count //= math.factorial(len(job))
        return count

    def iter_states(self) -> Iterator[list[int]]:
        remaining = [len(job) for job in self.jobs]

        def extend(prefix: list[int]) -> Iterator[list[int]]:
            if len(prefix) == self.size:
                yield list(prefix)
                return
            for j, left in enumerate(remaining):
                if left:
                    remaining[j] -= 1
                    yield from extend([*prefix, j])
                    remaining[j] += 1

        return extend([])

    # --- serialization --------------------------------------------------------------
    def payload(self) -> dict[str, Any]:
        return {"jobs": [[list(op) for op in job] for job in self.jobs], "horizon": self.horizon}

    @classmethod
    def from_payload(cls, payload: dict[str, Any], metadata: dict[str, Any]) -> JobShop:
        jobs = [[(int(m), int(p)) for m, p in job] for job in payload["jobs"]]
        return cls(jobs, payload.get("horizon"), metadata)


def random_jobshop(
    num_jobs: int, num_machines: int, max_duration: int = 3, seed: int = 0
) -> JobShop:
    """Every job visits every machine once, in random order, with durations 1..max."""
    rng = np.random.default_rng([seed, num_jobs, num_machines, 303])
    jobs = [
        [(int(m), int(rng.integers(1, max_duration + 1))) for m in rng.permutation(num_machines)]
        for _ in range(num_jobs)
    ]
    meta = {"family": f"{num_jobs}x{num_machines}", "generator_seed": seed}
    return JobShop(jobs, None, meta)
