# Architecture

```
configs/*.yaml ──> runner ──> results/*.parquet + *.manifest.json ──> analysis ──┬─> notebooks
                     │        datasets/*.json (instances)                        ├─> report figures
                     │                                                           └─> API ──> dashboard
        problems ─ formulations ─ classical / quantum ─ noise                    PostgreSQL (runs, instances)
```

| Module | Responsibility |
|---|---|
| `problems/` | objective, feasibility, QUBO encoding, search moves and generators, one file per problem |
| `formulations/` | QUBO, Ising, conversion, penalty calibration |
| `classical/` | exact solvers and heuristics |
| `quantum/` | circuits, simulator, backends, optimizers, initialization, driver, optional hardware |
| `noise/` | noise model and mitigation |
| `evaluation/` | metrics and statistics |
| `benchmarking/` | runner, run records, analysis of recorded results |
| `experiments/` | studies that are not plain grids: adaptive, mitigation, penalty, resources, success probability |
| `visualization/` | Matplotlib figures |
| `backend/qopti_api/` | FastAPI, SQLAlchemy, job execution |
| `frontend/` | React dashboard |

## Decisions

**Two execution paths.** The numpy simulator makes thousands of ideal runs affordable. Qiskit circuits provide noise, compilation and hardware compatibility. Tests keep the two in agreement.

**One analysis module.** Notebooks, report and API call `benchmarking/analysis.py`, so no number is computed in two different ways.

**Parquet is the record, the database is an index.** Benchmarks need no database to run or reproduce. At startup the API imports grid experiments into the `runs` table, next to runs made in the lab. An experiment is imported again when its manifest timestamp changes.

**Lab jobs run one at a time in a separate process.** The API stays responsive, and size limits keep each request to seconds or a few minutes. Jobs interrupted by a restart are marked failed.

**Content-hashed instances.** An instance ID is a hash of its data. Loading an instance checks the hash, so edited files are rejected.

**No migrations.** Tables are created on startup. If the schema changes, delete the database: benchmark rows are imported again, but lab runs are lost.
