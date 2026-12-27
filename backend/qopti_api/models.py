"""Database tables."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON, datetime: DateTime(True)}


class Instance(Base):
    """A problem instance, keyed by its content hash."""

    __tablename__ = "instances"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    kind: Mapped[str] = mapped_column(index=True)
    size: Mapped[int]
    num_qubits: Mapped[int]
    payload: Mapped[dict[str, Any]]
    attributes: Mapped[dict[str, Any]]
    optimum: Mapped[float | None]
    origin: Mapped[str] = mapped_column(index=True)
    created_at: Mapped[datetime] = mapped_column(default=_now)


class Experiment(Base):
    """A recorded benchmark experiment and the manifest that documents it."""

    __tablename__ = "experiments"

    name: Mapped[str] = mapped_column(primary_key=True)
    type: Mapped[str]
    rows: Mapped[int]
    manifest: Mapped[dict[str, Any]]


class Run(Base):
    """One solver run, either imported from a benchmark or executed from the lab."""

    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    origin: Mapped[str] = mapped_column(index=True)
    experiment: Mapped[str | None] = mapped_column(index=True)
    state: Mapped[str] = mapped_column(index=True)
    error: Mapped[str | None]
    instance_id: Mapped[str] = mapped_column(ForeignKey("instances.id"), index=True)
    problem: Mapped[str] = mapped_column(index=True)
    size: Mapped[int]
    algorithm: Mapped[str] = mapped_column(index=True)
    source: Mapped[str | None] = mapped_column(index=True)
    status: Mapped[str | None]
    seed: Mapped[int | None]
    parameters: Mapped[dict[str, Any]]
    objective: Mapped[float | None]
    optimum: Mapped[float | None]
    feasible: Mapped[bool | None]
    approximation_ratio: Mapped[float | None]
    optimality_gap: Mapped[float | None]
    expected_ratio: Mapped[float | None]
    optimal_probability: Mapped[float | None]
    sample_feasible_rate: Mapped[float | None]
    runtime_s: Mapped[float | None]
    num_evaluations: Mapped[int | None]
    num_qubits: Mapped[int | None]
    circuit_depth: Mapped[int | None]
    two_qubit_gates: Mapped[int | None]
    solution: Mapped[list[Any] | None]
    angles: Mapped[list[Any] | None]
    history: Mapped[list[Any] | None]
    created_at: Mapped[datetime] = mapped_column(default=_now, index=True)
