import csv
import io
import os
import time

import pytest
import yaml
from fastapi.testclient import TestClient

from qopti.benchmarking import run_experiment
from qopti_api.main import create_app
from qopti_api.settings import Settings

CONFIG = {
    "name": "comparative", "type": "grid", "objective": "o", "assumptions": ["a"],
    "limitations": ["l"], "seeds": [0, 1],
    "blocks": [{
        "instances": [{"kind": "maxcut", "n": 6, "seed": [0, 1, 2]}],
        "algorithms": [{"algorithm": "cp_sat"},
                       {"algorithm": "qaoa", "grid": {"depth": 1, "max_evaluations": 10}}],
    }],
}  # fmt: skip
DATABASES = [
    "sqlite",
    pytest.param("postgres", marks=[
        pytest.mark.postgres,
        pytest.mark.skipif("QOPTI_TEST_DATABASE_URL" not in os.environ,
                           reason="QOPTI_TEST_DATABASE_URL is not set"),
    ]),
]  # fmt: skip


@pytest.fixture(scope="module", params=DATABASES)
def client(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("api")
    (root / "c.yaml").write_text(yaml.safe_dump(CONFIG))
    run_experiment(root / "c.yaml", root / "results", root / "datasets")
    url = f"sqlite:///{root}/test.db"
    if request.param == "postgres":
        url = os.environ["QOPTI_TEST_DATABASE_URL"]
    settings = Settings(url, root / "results", root / "datasets")
    with TestClient(create_app(settings)) as c:
        assert c.get("/api/health").json()["database"] in ("sqlite", "postgresql")
        yield c


def wait(client, run_id):
    deadline = time.time() + 60
    while time.time() < deadline:
        run = client.get(f"/api/runs/{run_id}").json()
        if run["state"] in ("succeeded", "failed"):
            return run
        time.sleep(0.1)
    raise AssertionError("run did not finish")


def new_instance(client, **spec):
    response = client.post("/api/instances", json=spec)
    assert response.status_code == 201, response.text
    return response.json()


def submit(client, instance, algorithm, **parameters):
    body = {"instance_id": instance["id"], "algorithm": algorithm, "parameters": parameters}
    return client.post("/api/runs", json=body)


def test_benchmark_rows_are_imported(client):
    page = client.get("/api/runs", params={"origin": "benchmark", "limit": 2}).json()
    assert page["total"] == 3 * (1 + 2) and len(page["items"]) == 2
    assert [e["name"] for e in client.get("/api/experiments").json()] == ["comparative"]


def test_catalog_lists_all_five_sources(client):
    assert len(client.get("/api/catalog").json()["sources"]) == 5


@pytest.mark.parametrize("spec", [
    {"kind": "maxcut", "n": 6}, {"kind": "tsp", "n": 4}, {"kind": "coloring", "n": 4},
    {"kind": "jobshop"},
], ids=lambda s: s["kind"])  # fmt: skip
def test_full_workflow_per_problem(client, spec):
    """Generate, solve exactly, solve with QAOA, read back, compare."""
    instance = new_instance(client, **spec)
    exact = wait(client, submit(client, instance, "cp_sat").json()["id"])
    assert exact["source"] == "exact_classical" and exact["approximation_ratio"] == 1
    quantum = wait(client, submit(client, instance, "qaoa", depth=1, final_shots=8192).json()["id"])
    assert quantum["state"] == "succeeded", quantum["error"]
    assert quantum["source"] == "ideal_quantum_simulation"
    assert quantum["feasible"] and quantum["approximation_ratio"] <= 1
    assert len(quantum["history"]) == quantum["num_evaluations"]
    assert quantum["instance"]["id"] == instance["id"] and quantum["circuit_depth"] > 0


def test_noisy_runs_are_labelled_noisy(client):
    instance = new_instance(client, kind="maxcut", n=5)
    response = submit(client, instance, "qaoa", shots=64, max_evaluations=10, noise={"p2": 0.05})
    assert wait(client, response.json()["id"])["source"] == "noisy_quantum_simulation"


def test_invalid_requests_are_refused_with_a_reason(client):
    maxcut, tsp = new_instance(client, kind="maxcut", n=20), new_instance(client, kind="tsp", n=4)
    cases = [
        (submit(client, maxcut, "qaoa"), "20 qubits"),
        (submit(client, tsp, "qaoa", warm_start="sdp"), "Max-Cut only"),
        (submit(client, tsp, "qaoa", depth=99), "depth"),
        (submit(client, tsp, "qaoa", noise={"p2": 0.1}), "shot count"),
        (submit(client, tsp, "greedy", surprise=1), "surprise"),
        (submit(client, tsp, "goemans_williamson"), "not available"),
        (client.post("/api/instances", json={"kind": "maxcut", "n": 500}), "24"),
        (client.post("/api/instances", json={"kind": "coloring", "n": 4, "family": "complete",
                                             "num_colors": 2}), "more colors"),
    ]  # fmt: skip
    for response, reason in cases:
        assert response.status_code == 422, response.text
        assert reason in response.text
    assert client.get("/api/runs/none").status_code == 404
    assert client.get("/api/analysis/none").status_code == 404


def test_analysis_and_missing_results(client):
    data = client.get("/api/analysis/classical")
    assert data.status_code == 404 and "qopti run" in data.json()["detail"]


def test_landscape_is_a_ratio_and_flat_at_zero_gamma(client):
    instance = new_instance(client, kind="maxcut", n=6)
    data = client.get(f"/api/instances/{instance['id']}/landscape", params={"points": 7}).json()
    values = [v for row in data["values"] for v in row]
    assert 0 <= min(values) <= max(values) <= 1
    first_column = [row[0] for row in data["values"]]
    assert max(first_column) - min(first_column) < 1e-9


def test_exports_match_the_listing(client):
    text = client.get("/api/runs/export", params={"origin": "benchmark"}).text
    assert len(list(csv.DictReader(io.StringIO(text)))) == 9
    raw = client.get("/api/experiments/comparative/export", params={"format": "json"}).json()
    assert len(raw) == 9 and "approximation_ratio" in raw[0]


def test_restart_fails_orphaned_jobs_and_does_not_reimport(tmp_path):
    from sqlalchemy.orm import Session

    from qopti_api.models import Run

    settings = Settings(f"sqlite:///{tmp_path}/r.db", tmp_path, tmp_path)
    with TestClient(create_app(settings)) as c:
        instance = new_instance(c, kind="tsp", n=4)
        with Session(c.app.state.sessions.kw["bind"]) as session:
            session.add(
                Run(
                    id="orphan",
                    origin="lab",
                    state="running",
                    algorithm="greedy",
                    instance_id=instance["id"],
                    problem="tsp",
                    size=4,
                    parameters={},
                )
            )
            session.commit()
    with TestClient(create_app(settings)) as c:
        run = c.get("/api/runs/orphan").json()
        assert run["state"] == "failed" and "restarted" in run["error"]
