# QOpti

**Quantum Combinatorial Optimization & Benchmarking Framework**

QOpti benchmarks quantum and classical algorithms on combinatorial optimization problems, with reproducible experiments, noise analysis and scaling studies.

> **Research question.** Under which problem structures, instance sizes, and noise conditions can QAOA provide competitive solution quality compared with established classical optimization methods?

**Short answer.** In no condition tested here did QAOA match the strongest classical methods. On ideal 12-vertex Max-Cut it comes within a few percent of simple heuristics. Constraints and gate noise widen the gap. All quantum results are classical simulations; no quantum hardware was used.

![Quality of one draw on 48 Max-Cut graphs](reports/figures/one_draw_12.png)

## Demo

![Demo of the main pages](docs/demo/demo.gif)

Recorded from the local dashboard. The Lab step generates a graph and runs QAOA on a simulator. Waiting time is cut.

## Main findings

1. **One QAOA sample at depth 5 averages 0.935 of the optimum**, against 0.964 for one Goemans-Williamson rounding, 0.971 for greedy, 1.000 for simulated annealing and 0.651 for a random cut (48 graphs, all differences significant after Holm correction).
2. **"QAOA found the optimum" means little at this size.** Its best of 1024 samples was always optimal. So is uniform guessing once it gets the shots QAOA spent on training.
3. **Good starting angles matter more than the optimizer.** At depth 5, transferred angles reach 0.947 and random starts 0.717.
4. **Warm starts did not beat the cut they started from.** With informative seeds, the average sample was never better than the classical solution supplied.
5. **On TSP, QAOA learned the constraints but hardly the objective.** Its valid tours are optimal about as often as random valid tours.
6. **Noise sets the useful depth.** With 1% two-qubit error on 8 qubits, quality peaks at depth 3 and falls from 0.945 (ideal) to 0.825.
7. **The adaptive strategy is a negative result.** It never beat a configuration tuned beforehand, nor transferred angles without any training.

Every number is in [reports/results.md](reports/results.md), which a script builds from the recorded data. [Notebook 09](notebooks/09_final_comparative_research_study.ipynb) discusses them.

## Contributions

* **A benchmark with controls that are often missing:** proven optima, uniform sampling at equal *total* shots, warm starts compared with their own seed, and valid QAOA tours compared with random valid tours.
* **An experimental study of adaptive QAOA configuration** by successive halving under a fixed layer-shot budget, with disjoint tuning and test instances. It recombines known ideas and is not a new quantum algorithm.
* **Verified encodings** of four problems, checked on every bitstring of small instances.

## Problems and algorithms

| Problem | Qubits | Encoding |
|---|---|---|
| Max-Cut | $n$ | no constraints |
| Graph coloring | $nk$, or $(n+1)k$ when minimizing colors | one-hot |
| TSP | $(n-1)^2$ | position-based, first city fixed |
| Job shop | operations × start-time window | time-indexed, order-preserving makespan surrogate |

| Quantum | Classical |
|---|---|
| QAOA with expectation or CVaR objective | Enumeration, Held-Karp |
| Warm-start QAOA (Max-Cut) | CP-SAT integer programming |
| Optimizers: COBYLA, SPSA, Nelder-Mead, L-BFGS-B | Simulated annealing, genetic algorithm |
| Starting angles: random, ramp, INTERP, transferred | Goemans-Williamson (Max-Cut) |
| Ideal, finite-shot and noisy simulation; optional hardware layer | Greedy and random-sampling controls |

## Quick start

Requires Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked --extra api
uv run qopti solve maxcut --algorithm qaoa --parameters '{"depth": 3}'
uv run pytest -m "not notebook"
```

```python
from qopti.classical import solve_classical
from qopti.problems import generate
from qopti.quantum import QAOAConfig, solve_qaoa

problem = generate("maxcut", n=10, family="regular", density=0.33, weighted=True, seed=1)
exact = solve_classical(problem, "cp_sat")
quantum = solve_qaoa(problem, QAOAConfig(depth=3, initialization="transfer"), seed=0)

print(exact.objective, exact.status)
print(quantum.objective, quantum.source, quantum.details["expected_ratio"])
```

### Dashboard

```bash
PYTHONPATH=backend uv run uvicorn qopti_api.main:app --port 8000
cd frontend && npm ci && npm run dev      # http://localhost:5173
```

The dashboard reads the recorded results and runs new experiments. Every result carries a mark that says how it was produced: exact classical, classical heuristic, ideal simulation, noisy simulation or real hardware.

| Overview | Lab |
|---|---|
| ![Overview](docs/images/overview.png) | ![Lab](docs/images/lab.png) |

For PostgreSQL and Docker, see the [installation guide](docs/installation.md).

## Notebooks

| Notebook | Topic |
|---|---|
| 00 | Research overview and environment |
| 01 | The four problems |
| 02 | QUBO and Ising formulations, penalties |
| 03 | Classical baselines |
| 04 | QAOA implementation and validation |
| 05 | Depth and optimizers |
| 06 | Initialization and warm starts |
| 07 | Noise and error mitigation |
| 08 | Scaling |
| 09 | Final comparison and answer |

They are stored with their real outputs. Run them again with `uv run python scripts/execute_notebooks.py`.

## Reproducing the results

```bash
uv run qopti run configs/*.yaml           # about 40 minutes on 2 cores
uv run python scripts/execute_notebooks.py
uv run python scripts/build_report.py
```

See the [reproduction guide](docs/reproduction.md).

## Architecture

```
configs ──> runner ──> results (Parquet + manifests) ──> analysis ──> notebooks, report, API ──> dashboard
```

```
src/qopti/     problems, formulations, classical, quantum, noise, evaluation, benchmarking, experiments
backend/       FastAPI service
frontend/      React dashboard
configs/       one YAML file per experiment
datasets/      every instance used
results/       recorded runs and manifests
notebooks/     ten executed research notebooks
reports/       generated tables and figures, final report
tests/         unit, integration, API, notebook and end-to-end tests
```

## Documentation

[Methodology](docs/methodology.md) · [Formulations](docs/formulations.md) · [Algorithms](docs/algorithms.md) · [Architecture](docs/architecture.md) · [API](docs/api.md) · [Installation](docs/installation.md) · [Reproduction](docs/reproduction.md) · [Limitations](docs/limitations.md) · [Final report](reports/final_report.md)

## Limitations

Instances are small, synthetic and classically easy. Noise is an optimistic model. Fitted trends cover 6 to 18 qubits and are not asymptotic claims. The full list is in [docs/limitations.md](docs/limitations.md).

## Future work

* Constraint-preserving mixers for TSP and job shop, where penalties fail.
* A hardware run of trained depth-1 to depth-3 circuits through the optional layer.
* Tuned classical samplers over a wide size range, for a fair comparison of scaling exponents.
* Instance families whose best configuration varies, where adaptivity has a chance to pay off.

## License

MIT. Dependencies keep their own licenses; see [THIRD_PARTY.md](THIRD_PARTY.md).
