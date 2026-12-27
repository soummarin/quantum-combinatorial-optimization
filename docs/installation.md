# Installation

## Requirements

* Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/)
* Node.js 22.22 or newer, for the dashboard only
* About 2 GB of disk space. No GPU and no quantum account.

## Python

```bash
uv sync --locked --extra api      # exact versions from uv.lock
uv run pytest -m "not notebook"
```

Without uv: `pip install -e ".[api]"` works, but resolves versions itself instead of using the lock file.

## API and dashboard

```bash
PYTHONPATH=backend uv run uvicorn qopti_api.main:app --port 8000
cd frontend && npm ci && npm run dev      # http://localhost:5173
```

The API uses a local SQLite file by default. For PostgreSQL, set:

```bash
export QOPTI_DATABASE_URL=postgresql+psycopg://USER:PASSWORD@localhost:5432/qopti
```

## Docker

```bash
cp .env.example .env      # set your own password
docker compose up --build # http://localhost:8080
```

## IBM hardware (optional)

```bash
uv sync --extra hardware
```

Save your account once with `QiskitRuntimeService.save_account(...)`, then use `qopti.quantum.hardware`. QOpti never reads or stores your token.
