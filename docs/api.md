# API

Interactive documentation is served at `/docs` when the backend runs.

| Method and path | Purpose |
|---|---|
| `GET /api/health` | status, version and database type |
| `GET /api/catalog` | algorithms with parameter schemas, source labels, limits |
| `POST /api/instances` | generate an instance and prove its optimum |
| `GET /api/instances/{id}` | read an instance |
| `GET /api/instances/{id}/landscape` | depth-1 expected ratio on an angle grid, up to 12 qubits |
| `POST /api/runs` | queue a solver run, returns 202 |
| `GET /api/runs` | list runs; filter by `origin`, `problem`, `algorithm`, `source`, `experiment`; page with `limit` and `offset` |
| `GET /api/runs/{id}` | full run with solution, angles and history |
| `GET /api/runs/export?format=csv` | download matching runs as CSV or JSON |
| `GET /api/experiments` | recorded experiments and manifests |
| `GET /api/experiments/{name}/export` | raw rows as CSV or JSON |
| `GET /api/analysis/{name}` | aggregates behind each dashboard page |

## Example

```bash
curl -X POST localhost:8000/api/instances -H 'content-type: application/json' \
  -d '{"kind": "maxcut", "n": 8, "weighted": true, "seed": 1}'

curl -X POST localhost:8000/api/runs -H 'content-type: application/json' \
  -d '{"instance_id": "<id>", "algorithm": "qaoa", "parameters": {"depth": 2, "shots": 1024}}'
```

## Sources

Every finished run has one of these `source` values: `exact_classical`, `classical_heuristic`, `ideal_quantum_simulation`, `noisy_quantum_simulation`, `real_quantum_hardware`. The API has no route that runs on hardware, so it never produces the last one.

## Limits

| Limit | Value |
|---|---|
| Ideal simulation | 14 qubits |
| Noisy simulation | 8 qubits, 100 evaluations |
| QAOA depth | 5 |
| Shots | 8192 |

Unknown fields and out-of-range values return 422 with the reason. There is no authentication: run the service locally or behind your own access control.
