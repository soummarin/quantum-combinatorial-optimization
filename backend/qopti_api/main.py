"""FastAPI application. Start it with ``uvicorn qopti_api.main:app``."""

from __future__ import annotations

import io
import json
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.orm import Session, sessionmaker

import qopti
from qopti.classical import applicable_algorithms, reference_optimum
from qopti.formulations import IsingModel
from qopti.problems import generate, problem_from_dict
from qopti.quantum.simulator import QaoaSimulator
from qopti.results import Source
from qopti.utils.log import configure_logging
from qopti_api import schemas
from qopti_api.analysis import ANALYSES, AnalysisStore
from qopti_api.models import Base, Experiment, Instance, Run
from qopti_api.settings import Settings
from qopti_api.store import JobRunner, instance_dict, instance_row, sync_results


def get_session(request: Request) -> Iterator[Session]:
    with request.app.state.sessions() as session:
        yield session


Database = Annotated[Session, Depends(get_session)]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging()
        engine = create_engine(settings.database_url, pool_pre_ping=True)
        Base.metadata.create_all(engine)
        app.state.sessions = sessionmaker(engine, expire_on_commit=False)
        app.state.analyses = AnalysisStore(settings.results_dir)
        app.state.jobs = JobRunner(app.state.sessions)
        app.state.jobs.recover()
        with app.state.sessions() as session:
            sync_results(session, settings.results_dir, settings.datasets_dir)
        yield
        app.state.jobs.close()
        engine.dispose()

    app = FastAPI(title="QOpti API", version=qopti.__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["content-type"],
    )
    _add_routes(app)
    return app


def _find_instance(session: Session, instance_id: str) -> Instance:
    row = session.get(Instance, instance_id)
    if row is None:
        raise HTTPException(404, f"No instance {instance_id}. Generate it first.")
    return row


def _tabular(frame: pd.DataFrame, name: str, fmt: str) -> Response:
    if fmt == "csv":
        buffer = io.StringIO()
        frame.to_csv(buffer, index=False)
        content, media = buffer.getvalue(), "text/csv"
    else:
        content, media = frame.to_json(orient="records", double_precision=12), "application/json"
    disposition = f'attachment; filename="{name}.{fmt}"'
    return Response(content, media_type=media, headers={"Content-Disposition": disposition})


Format = Annotated[Literal["csv", "json"], Query(alias="format")]


def _add_routes(app: FastAPI) -> None:
    @app.get("/api/health")
    def health(session: Database) -> dict[str, str]:
        session.execute(text("SELECT 1"))
        return {
            "status": "ok",
            "version": qopti.__version__,
            "database": session.get_bind().dialect.name,
        }

    @app.get("/api/catalog")
    def catalog() -> dict[str, Any]:
        """Algorithms with their parameter schemas, source labels and size limits."""
        return {
            "sources": [s.value for s in Source],
            "algorithms": {
                name: model.model_json_schema()
                for name, model in schemas.ALGORITHM_PARAMETERS.items()
            },
            "limits": {
                "ideal_qubits": schemas.MAX_IDEAL_QUBITS,
                "noisy_qubits": schemas.MAX_NOISY_QUBITS,
                "noisy_evaluations": schemas.MAX_NOISY_EVALUATIONS,
            },
            "analyses": sorted(ANALYSES),
        }

    @app.post("/api/instances", status_code=201)
    def create_instance(spec: schemas.InstanceSpec, session: Database) -> schemas.InstanceOut:
        """Generate an instance and solve it to proven optimality for reference."""
        parameters = spec.model_dump(exclude={"kind"}, exclude_none=True)
        problem = generate(spec.kind, **parameters)
        row = session.get(Instance, problem.instance_id)
        if row is None or row.optimum is None:
            try:
                optimum = reference_optimum(problem).objective
            except RuntimeError as error:
                raise HTTPException(
                    422, "This instance has no feasible solution. Allow more colors."
                ) from error
            if row is None:
                row = instance_row(problem.to_dict(), optimum, "lab")
                session.add(row)
            row.optimum = optimum
            session.commit()
        return schemas.InstanceOut.model_validate(row)

    @app.get("/api/instances/{instance_id}")
    def read_instance(instance_id: str, session: Database) -> schemas.InstanceOut:
        return schemas.InstanceOut.model_validate(_find_instance(session, instance_id))

    @app.get("/api/instances/{instance_id}/landscape")
    def landscape(
        instance_id: str, session: Database, points: Annotated[int, Query(ge=5, le=60)] = 36
    ) -> schemas.Landscape:
        """Exact depth-1 expected ratio on a grid of angles."""
        row = _find_instance(session, instance_id)
        if row.num_qubits > 12:
            raise HTTPException(422, "The parameter landscape is limited to 12 qubits.")
        qubo = problem_from_dict(instance_dict(row)).to_qubo()
        energies = qubo.all_energies()
        simulator = QaoaSimulator(energies, IsingModel.from_qubo(qubo).energy_scale())
        gammas, betas = np.linspace(0, np.pi, points), np.linspace(0, np.pi / 2, points)
        low, high = energies.min(), energies.max()
        values = [
            [(high - simulator.expectation(np.array([g, b]))) / (high - low) for g in gammas]
            for b in betas
        ]
        return schemas.Landscape(gammas=gammas.tolist(), betas=betas.tolist(), values=values)

    @app.post("/api/runs", status_code=202)
    def create_run(
        body: schemas.RunRequest, session: Database, request: Request
    ) -> schemas.RunSummary:
        """Queue one solver run; poll ``GET /api/runs/{id}`` until its state is final."""
        row = _find_instance(session, body.instance_id)
        model = schemas.ALGORITHM_PARAMETERS.get(body.algorithm)
        problem = problem_from_dict(instance_dict(row))
        if model is None or body.algorithm not in ("qaoa", *applicable_algorithms(problem)):
            raise HTTPException(422, f"{body.algorithm} is not available for {row.kind}.")
        try:
            parameters = model.model_validate(body.parameters)
        except ValidationError as error:
            details = json.loads(error.json(include_url=False, include_context=False))
            raise HTTPException(422, details) from error
        if isinstance(parameters, schemas.QaoaParameters):
            _check_qaoa(parameters, row)
        if row.optimum is None:
            raise HTTPException(422, "This benchmark instance has no proven optimum to score by.")
        values = parameters.model_dump()
        run = Run(
            id=uuid.uuid4().hex, origin="lab", experiment=None, state="queued",
            instance_id=row.id, problem=row.kind, size=row.size, algorithm=body.algorithm,
            seed=body.seed, parameters=values, optimum=row.optimum,
        )  # fmt: skip
        session.add(run)
        session.commit()
        request.app.state.jobs.submit(
            run.id, instance_dict(row), row.optimum, body.algorithm, values, body.seed
        )
        session.refresh(run)
        return schemas.RunSummary.model_validate(run)

    def _check_qaoa(parameters: schemas.QaoaParameters, row: Instance) -> None:
        limit = schemas.MAX_NOISY_QUBITS if parameters.noise else schemas.MAX_IDEAL_QUBITS
        if row.num_qubits > limit:
            kind = "noisy" if parameters.noise else "ideal"
            raise HTTPException(
                422,
                f"This instance needs {row.num_qubits} qubits; "
                f"{kind} simulation here is limited to {limit}.",
            )
        if parameters.warm_start and row.kind != "maxcut":
            raise HTTPException(422, "Warm starts are available for Max-Cut only.")

    def _filtered(origin, problem, algorithm, source, experiment):
        query = select(Run)
        filters = {
            Run.origin: origin,
            Run.problem: problem,
            Run.algorithm: algorithm,
            Run.source: source,
            Run.experiment: experiment,
        }
        for column, value in filters.items():
            if value is not None:
                query = query.where(column == value)
        return query

    @app.get("/api/runs")
    def list_runs(
        session: Database,
        origin: Literal["lab", "benchmark"] | None = None,
        problem: str | None = None,
        algorithm: str | None = None,
        source: Source | None = None,
        experiment: str | None = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> schemas.RunPage:
        query = _filtered(origin, problem, algorithm, source, experiment)
        total = session.scalar(select(func.count()).select_from(query.subquery()))
        ordered = query.order_by(Run.created_at.desc(), Run.id).limit(limit).offset(offset)
        items = [schemas.RunSummary.model_validate(r) for r in session.scalars(ordered)]
        return schemas.RunPage(total=total, items=items)

    @app.get("/api/runs/export")
    def export_runs(
        session: Database,
        fmt: Format = "csv",
        origin: Literal["lab", "benchmark"] | None = None,
        problem: str | None = None,
        algorithm: str | None = None,
        source: Source | None = None,
        experiment: str | None = None,
    ) -> Response:
        """Download every run matching the filters."""
        query = _filtered(origin, problem, algorithm, source, experiment)
        rows = [
            schemas.RunSummary.model_validate(r).model_dump(mode="json")
            for r in session.scalars(query.order_by(Run.created_at.desc(), Run.id))
        ]
        for row in rows:
            row["parameters"] = json.dumps(row["parameters"])
        return _tabular(
            pd.DataFrame(rows, columns=list(schemas.RunSummary.model_fields)), "qopti-runs", fmt
        )

    @app.get("/api/runs/{run_id}")
    def read_run(run_id: str, session: Database) -> schemas.RunDetail:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(404, f"No run {run_id}.")
        values = {c.key: getattr(run, c.key) for c in Run.__table__.columns}
        instance = schemas.InstanceOut.model_validate(session.get(Instance, run.instance_id))
        return schemas.RunDetail(**values, instance=instance)

    @app.get("/api/experiments")
    def list_experiments(session: Database) -> list[schemas.ExperimentOut]:
        rows = session.scalars(select(Experiment).order_by(Experiment.name))
        return [schemas.ExperimentOut.model_validate(r) for r in rows]

    @app.get("/api/experiments/{name}/export")
    def export_experiment(
        name: str, session: Database, request: Request, fmt: Format = "csv"
    ) -> Response:
        """Download the raw recorded rows of one experiment."""
        if session.get(Experiment, name) is None:
            raise HTTPException(404, f"No experiment {name}.")
        return _tabular(request.app.state.analyses.frame(name), name, fmt)

    @app.get("/api/analysis/{name}")
    def analysis(name: str, request: Request) -> dict[str, list[dict[str, Any]]]:
        """Aggregates of one recorded experiment, as used in the report."""
        if name not in ANALYSES:
            raise HTTPException(404, f"No analysis {name}.")
        try:
            return request.app.state.analyses.get(name)
        except FileNotFoundError as error:
            raise HTTPException(
                404, f"Experiment {error} has no recorded results. Run: qopti run configs/*.yaml"
            ) from error


app = create_app()
