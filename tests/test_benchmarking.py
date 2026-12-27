import json

import pandas as pd
import pytest
import yaml

from qopti.benchmarking import load_config, run_experiment
from qopti.experiments.adaptive import Arm, BudgetedQaoa, arm_grid, run_adaptive, run_fixed
from qopti.problems import random_maxcut

BASE = {"objective": "o", "assumptions": ["a"], "limitations": ["l"]}


def write(tmp_path, config):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(BASE | config))
    return path


@pytest.fixture
def grid_config(tmp_path):
    return write(tmp_path, {
        "name": "tiny", "type": "grid", "seeds": [0, 1],
        "blocks": [{
            "instances": [{"kind": "maxcut", "n": 6, "seed": [0, 1]}, {"kind": "tsp", "n": 4}],
            "algorithms": [
                {"algorithm": "cp_sat"},
                {"algorithm": "simulated_annealing", "grid": {"steps": 100}},
                {"algorithm": "qaoa",
                 "grid": {"depth": [1, 2], "shots": 128, "max_evaluations": 20}},
            ],
        }],
    })  # fmt: skip


def comparable(path):
    return pd.read_parquet(path).drop(columns=["runtime_s", "cpu_time_s"])


def test_grid_is_complete_and_independent_of_worker_count(tmp_path, grid_config):
    one = run_experiment(grid_config, tmp_path / "a", tmp_path / "da", workers=1)
    two = run_experiment(grid_config, tmp_path / "b", tmp_path / "db", workers=2)
    pd.testing.assert_frame_equal(comparable(one), comparable(two))
    frame = pd.read_parquet(one)
    assert len(frame) == 3 * (1 + 2 + 2 * 2)
    assert frame.run_id.is_unique
    required = [
        "instance_id",
        "problem",
        "size",
        "algorithm",
        "parameters",
        "seed",
        "objective",
        "feasible",
        "approximation_ratio",
        "runtime_s",
        "num_evaluations",
        "circuit_depth",
        "num_qubits",
        "shots",
        "noise_p2",
        "status",
    ]
    assert set(required) <= set(frame.columns)
    manifest = json.loads((tmp_path / "a/tiny.manifest.json").read_text())
    assert manifest["rows"] == len(frame) and manifest["environment"]["packages"]["qiskit"]
    assert len(json.loads((tmp_path / "da/tiny.json").read_text())) == 3


def test_config_must_state_its_limitations(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("name: x\ntype: grid\n")
    with pytest.raises(ValueError, match="limitations"):
        load_config(path)


@pytest.mark.parametrize("budget", [2_000, 30_000])
def test_strategies_never_exceed_the_budget(budget):
    problem = random_maxcut(8, seed=0)
    arms = arm_grid(
        {"depth": [1, 3], "initialization": ["random", "ramp"], "optimizer": ["COBYLA", "SPSA"]}
    )
    adaptive = BudgetedQaoa(problem, 0, budget)
    angles, arm, _ = run_adaptive(adaptive, arms)
    assert adaptive.spent <= budget and arm in arms and angles.size == 2 * arm.depth
    fixed = BudgetedQaoa(problem, 0, budget)
    run_fixed(fixed, Arm(3, "ramp", "COBYLA"), 512)
    assert fixed.spent <= budget
    if budget == 30_000:
        assert fixed.spent > 0.7 * budget, "leftover budget should be used for restarts"


@pytest.mark.parametrize("study", [
    {"type": "mitigation", "total_shots": 2400, "depths": [1], "two_qubit_errors": [0.02],
     "instances": [{"kind": "maxcut", "n": 4}]},
    {"type": "penalty", "factors": [0.1, 1.0], "instances": [{"kind": "tsp", "n": 4}]},
    {"type": "resources", "depth": 1, "connectivities": ["full", "line", "heavy_hex"],
     "instances": [{"kind": "maxcut", "n": 6}]},
    {"type": "success_probability", "depths": [1, 2], "instances": [{"kind": "maxcut", "n": 6}]},
    {"type": "adaptive", "budgets": [5000], "fixed_shots": 128,
     "arms": {"depth": [1, 2], "initialization": ["ramp", "transfer"], "optimizer": ["COBYLA"]},
     "tuning_instances": [{"kind": "maxcut", "n": 6, "seed": 1}],
     "test_instances": [{"kind": "maxcut", "n": 6, "seed": [2, 3]}]},
], ids=lambda s: s["type"])  # fmt: skip
def test_each_study_runs_end_to_end(tmp_path, study):
    path = run_experiment(
        write(tmp_path, {"name": "s", "seeds": [0]} | study), tmp_path / "r", tmp_path / "d"
    )
    assert len(pd.read_parquet(path)) > 0


def test_cli_solves_and_reports(capsys):
    from qopti.cli import main

    main(["solve", "tsp", "--algorithm", "held_karp"])
    out = json.loads(capsys.readouterr().out)
    assert out["approximation_ratio"] == 1 and out["source"] == "exact_classical"


def test_adaptive_analysis_uses_tuning_instances_only_for_selection(tmp_path):
    from qopti.benchmarking.analysis import adaptive_summary, adaptive_tests
    from qopti.experiments.adaptive import tuned_configuration

    config = write(tmp_path, {
        "name": "a", "type": "adaptive", "seeds": [0], "budgets": [6000], "fixed_shots": 128,
        "arms": {"depth": [1, 2], "initialization": ["ramp", "transfer"], "optimizer": ["SPSA"]},
        "tuning_instances": [{"kind": "maxcut", "n": 6, "seed": [1, 9]}],
        "test_instances": [{"kind": "maxcut", "n": 6, "seed": [2, 3, 4]}],
    })  # fmt: skip
    frame = pd.read_parquet(run_experiment(config, tmp_path / "r", tmp_path / "d"))
    chosen = tuned_configuration(frame, 6000)
    spoiled = frame.copy()
    spoiled.loc[spoiled.split == "test", "expected_ratio"] = 0.0
    assert tuned_configuration(spoiled, 6000) == chosen
    assert "transfer" not in tuned_configuration(frame, 6000, transfer=False)
    summary = adaptive_summary(frame, "p=1 ramp SPSA").set_index("strategy")["mean"]
    assert summary["fixed_oracle"] >= summary["fixed_tuned"] - 1e-12
    assert set(adaptive_tests(frame, "p=1 ramp SPSA").family) == {"primary", "ablation"}
