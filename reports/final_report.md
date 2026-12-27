# Final delivery report

Date: 24 December 2026. Tables behind every number: [results.md](results.md).

## 1. Status at a glance

### Implemented and verified

* Four problems with exhaustive checks of every QUBO and Ising encoding on small instances
* Eight classical methods, cross-checked against each other
* QAOA, checked against Qiskit's `Statevector`, `StatevectorEstimator` and `qaoa_ansatz`, and against the known analytic depth-1 value for triangle-free cubic graphs
* Finite-shot and noisy simulation, readout inversion and zero-noise extrapolation
* 13 recorded experiments, run from a clean locked environment
* Ten notebooks executed from fresh kernels
* API on SQLite and PostgreSQL 16; dashboard checked in Chrome against the PostgreSQL-backed API

### Implemented but not fully verified

* **Docker.** The Compose file is valid and the Python install steps work outside Docker. The images were never built, because the development network blocked Docker Hub and the GitHub registry.
* **CI.** The GitHub Actions workflow is written but has never run.
* **IBM hardware layer.** Tested against a fake device in local mode, never on a processor.
* **Other platforms.** Only Linux x86-64 with Python 3.13 was tested.

### Not implemented

* Execution on real quantum hardware
* Constraint-preserving mixers and recursive QAOA
* Warm starts for constrained problems (no useful relaxation of a penalty QUBO)
* PennyLane (no concrete advantage found)
* Authentication and schema migrations in the API
* Automated browser tests in the repository. Component tests mock the API, and the browser check was done by hand-written script during development.

## 2. Repository structure

```
src/qopti/     problems, formulations, classical, quantum, noise, evaluation,
               benchmarking, experiments, visualization, utils
backend/       FastAPI service          frontend/   React dashboard
configs/       13 experiments           datasets/   every instance
results/       recorded runs            reports/    tables, figures, this report
notebooks/     10 executed notebooks    scripts/    report, notebooks, angle training
tests/  docs/  docker/  .github/workflows/
```

## 3. Problems

Max-Cut, graph coloring (fixed k, or minimizing colors), TSP and job-shop scheduling. Each has a QUBO, feasibility checks, a generator, exact solvers and heuristics.

## 4. Algorithms

* **Quantum:** QAOA, warm-start QAOA, CVaR objective, four optimizers, four initializations, noise-aware training
* **Classical:** enumeration, Held-Karp, CP-SAT, greedy, simulated annealing, genetic algorithm, Goemans-Williamson, random sampling

## 5. Notebooks

10 notebooks, 79 code cells, all executed in order without errors.

## 6. Tests

| Suite | Result |
|---|---|
| Python, with PostgreSQL and notebook execution | 195 passed, 1 skipped |
| Hardware layer, separate environment, fake device | 1 passed (the test skipped above) |
| Dashboard components | 9 passed |
| Repeat of 5 experiments (6,652 rows) | identical except runtimes |

## 7. Benchmark results

**Max-Cut, 12 vertices, 48 graphs, ideal simulation.** Quality of one draw:

| Method | Ratio | 95% interval |
|---|---|---|
| CP-SAT, simulated annealing | 1.000 | |
| Genetic algorithm | 0.997 | 0.995 to 0.998 |
| Greedy | 0.971 | 0.958 to 0.983 |
| Goemans-Williamson, one rounding | 0.964 | 0.960 to 0.968 |
| QAOA, depth 5 | 0.935 | 0.930 to 0.941 |
| QAOA, depth 3 | 0.898 | 0.891 to 0.905 |
| QAOA, depth 1 | 0.800 | 0.790 to 0.810 |
| Random cut | 0.651 | 0.631 to 0.671 |

**Noise, 8 vertices.** The best depth is 4 at 0.1% two-qubit error, 3 at 0.5% and 1%, 2 at 2%, and 1 at 5%.

**Constraints.** With penalty encodings, 9-qubit TSP samples at depth 5 are feasible 37% of the time. Among valid tours, 36% are optimal, against 33% for random valid tours.

**Scaling.** The chance of sampling an optimum falls as $2^{-0.61n}$ at depth 1 and $2^{-0.24n}$ at depth 5 on 6 to 18 vertices, against $2^{-1.00n}$ for guessing.

**Answer to the research question.** QAOA was not competitive with the strongest classical methods in any tested condition. It came closest on ideal, unconstrained Max-Cut.

## 8. Research contribution

**Hypothesis:** adaptive choice of depth, initialization, optimizer and shots improves quality under a fixed budget.

**Result: not supported.** On 24 held-out graphs with three seeds each:

| Layer-shots | Adaptive | Tuned beforehand | Default | Transferred angles, untrained |
|---|---|---|---|---|
| 30,000 | 0.854 | 0.917 | 0.868 | 0.918 |
| 100,000 | 0.889 | 0.917 | 0.874 | 0.918 |
| 300,000 | 0.918 | 0.919 | 0.882 | 0.918 |

The adaptive strategy beats the default from 100,000 layer-shots on. It loses to the tuned configuration at the two smaller budgets and ties at the largest. One configuration is best on almost every graph here, so exploring costs more than it returns.

**Correction made during the work.** An early version drew the same random arms for every instance. It appeared to show a significant advantage over the default at the smallest budget. After the random streams were fixed and all experiments were run again, that advantage disappeared.

## 9. Performance limits

* Simulated QAOA: 18 qubits at most in the study, about 4 s for 50 evaluations at depth 3
* Noisy simulation: 8 qubits at about 35 ms per evaluation, 10 qubits at about 0.8 s
* CP-SAT stops proving Max-Cut optima at 20 to 40 dense vertices within the work limit

## 10. Reproduction

```bash
uv sync --locked --extra api
uv run pytest
uv run qopti run configs/*.yaml            # about 40 minutes on 2 cores
uv run python scripts/execute_notebooks.py
uv run python scripts/build_report.py
```

## 11. Recommended next steps

1. Push to GitHub and let CI run. It builds the containers, which closes the main verification gap.
2. Run one trained depth-1 circuit on IBM hardware through the optional layer.
3. Replace TSP penalties with a constraint-preserving mixer and test whether QAOA then learns the objective.
4. Repeat the adaptive study on instance families whose best configuration varies.
