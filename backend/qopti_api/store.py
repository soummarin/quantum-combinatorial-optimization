"""Loading recorded experiments into the database, and executing lab runs."""

from __future__ import annotations

import json
import logging
import multiprocessing
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import delete, insert, select, update
from sqlalchemy.orm import Session, sessionmaker

from qopti.benchmarking.records import clean_nan, make_record
from qopti.benchmarking.runner import run_algorithm
from qopti.problems import problem_from_dict
from qopti_api.models import Experiment, Instance, Run

logger = logging.getLogger("qopti.api")

_COPIED = (
    "instance_id", "problem", "size", "algorithm", "source", "status", "seed", "objective",
    "optimum", "feasible", "approximation_ratio", "optimality_gap", "expected_ratio",
    "optimal_probability", "sample_feasible_rate", "runtime_s", "num_evaluations", "num_qubits",
    "circuit_depth", "two_qubit_gates",
)  # fmt: skip
_JSON_TEXT = ("parameters", "solution", "angles", "history")
_INTEGERS = ("size", "seed", "num_evaluations", "num_qubits", "circuit_depth", "two_qubit_gates")


def run_columns(record: dict[str, Any]) -> dict[str, Any]:
    """Map a benchmark record onto :class:`Run` columns."""
    record = clean_nan(record)
    row = {name: record.get(name) for name in _COPIED}
    row |= {name: int(row[name]) for name in _INTEGERS if row[name] is not None}
    row |= {name: json.loads(record[name]) if record.get(name) else None for name in _JSON_TEXT}
    return row


def sync_results(session: Session, results_dir: Path, datasets_dir: Path) -> int:
    """Import experiments that are new or were re-run. Returns how many were imported."""
    imported = 0
    for path in sorted(results_dir.glob("*.manifest.json")):
        manifest = json.loads(path.read_text())
        name = manifest["experiment"]
        known = session.get(Experiment, name)
        if known and known.manifest["started_utc"] == manifest["started_utc"]:
            continue
        frame = pd.read_parquet(results_dir / f"{name}.parquet")
        session.execute(delete(Run).where(Run.experiment == name, Run.origin == "benchmark"))
        if known:
            session.delete(known)
            session.flush()
        kind = manifest["config"]["type"]
        session.add(Experiment(name=name, type=kind, rows=len(frame), manifest=manifest))
        optima = {}
        if kind == "grid":
            optima = frame.dropna(subset=["optimum"]).groupby("instance_id").optimum.first()
        existing = set(session.scalars(select(Instance.id)))
        for data in json.loads((datasets_dir / f"{name}.json").read_text()):
            if data["instance_id"] not in existing:
                optimum = optima.get(data["instance_id"])
                session.add(
                    instance_row(data, None if optimum is None else float(optimum), "benchmark")
                )
        session.flush()
        if kind == "grid":  # other studies have their own row layout, read from Parquet
            records = frame.astype(object).where(frame.notna(), None).to_dict("records")
            session.execute(
                insert(Run),
                [
                    run_columns(r)
                    | {
                        "id": r["run_id"],
                        "origin": "benchmark",
                        "experiment": name,
                        "state": "succeeded",
                        "error": None,
                    }
                    for r in records
                ],
            )
        imported += 1
        logger.info("experiment imported", extra={"experiment": name, "rows": len(frame)})
    session.commit()
    return imported


def instance_row(data: dict[str, Any], optimum: float | None, origin: str) -> Instance:
    return Instance(
        id=data["instance_id"], kind=data["kind"], size=data["size"],
        num_qubits=data["num_qubits"], payload=data["payload"], attributes=data["metadata"],
        optimum=optimum, origin=origin,
    )  # fmt: skip


def instance_dict(row: Instance) -> dict[str, Any]:
    return {
        "kind": row.kind,
        "instance_id": row.id,
        "payload": row.payload,
        "metadata": row.attributes,
    }


def execute(data: dict[str, Any], optimum: float, algorithm: str, parameters: dict[str, Any],
            seed: int) -> dict[str, Any]:  # fmt: skip
    """Worker-process entry point: run one solver and return a storable record."""
    problem = problem_from_dict(data)
    result = run_algorithm(problem, algorithm, parameters, seed)
    return make_record("lab", problem, result, optimum, store_history=True)


class JobRunner:
    """Runs lab jobs one at a time in a separate process, so the API stays responsive."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions
        context = multiprocessing.get_context("spawn")
        self._pool = ProcessPoolExecutor(1, mp_context=context)

    def recover(self) -> None:
        """Fail jobs orphaned by a restart instead of leaving them 'running' forever."""
        with self._sessions.begin() as session:
            session.execute(
                update(Run)
                .where(Run.state.in_(("queued", "running")))
                .values(state="failed", error="The server restarted before this run finished.")
            )

    def submit(self, run_id: str, *job: Any) -> None:
        self._set(run_id, state="running")
        future = self._pool.submit(execute, *job)
        future.add_done_callback(lambda done: self._finish(run_id, done))

    def _finish(self, run_id: str, done: Future) -> None:
        if done.cancelled():
            self._set(run_id, state="failed", error="The run was cancelled at shutdown.")
        elif error := done.exception():
            logger.error("run failed", extra={"run_id": run_id, "error": repr(error)})
            self._set(run_id, state="failed", error=str(error))
        else:
            values = run_columns(done.result())
            self._set(run_id, state="succeeded", **values)

    def _set(self, run_id: str, **values: Any) -> None:
        with self._sessions.begin() as session:
            session.execute(update(Run).where(Run.id == run_id).values(**values))

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
