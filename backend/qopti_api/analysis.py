"""Named analyses for the dashboard, computed from the recorded Parquet files."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from qopti.benchmarking import analysis as summaries

Records = list[dict[str, Any]]


def _records(frame: pd.DataFrame) -> Records:
    """NaN-free, JSON-ready rows."""
    return json.loads(frame.to_json(orient="records", double_precision=10))


class AnalysisStore:
    """Computes each analysis once per version of its result file."""

    def __init__(self, results_dir: Path) -> None:
        self._dir = results_dir
        self._cache: dict[str, tuple[float, dict[str, Records]]] = {}

    def frame(self, experiment: str) -> pd.DataFrame:
        path = self._dir / f"{experiment}.parquet"
        if not path.exists():
            raise FileNotFoundError(experiment)
        return pd.read_parquet(path)

    def get(self, name: str) -> dict[str, Records]:
        experiment, function = ANALYSES[name]
        path = self._dir / f"{experiment}.parquet"
        if not path.exists():
            raise FileNotFoundError(experiment)
        modified = path.stat().st_mtime
        cached = self._cache.get(name)
        if cached is None or cached[0] != modified:
            cached = (modified, function(self.frame(experiment), self._config(experiment)))
            self._cache[name] = cached
        return cached[1]

    def _config(self, experiment: str) -> dict[str, Any]:
        return json.loads((self._dir / f"{experiment}.manifest.json").read_text())["config"]


def _comparative(frame: pd.DataFrame, _: dict) -> dict[str, Records]:
    twelve = frame[frame["size"] == 12]
    tests = pd.DataFrame([c.to_dict() for c in summaries.comparative_tests(frame)])
    return {
        "summary": _records(summaries.comparative_summary(frame)),
        "by_structure": _records(summaries.comparative_summary(twelve, ("family",))),
        "tests": _records(tests),
    }


def _adaptive(frame: pd.DataFrame, config: dict) -> dict[str, Records]:
    return {
        "summary": _records(summaries.adaptive_summary(frame, config["default"])),
        "tests": _records(summaries.adaptive_tests(frame, config["default"])),
    }


def _single(function: Callable[[pd.DataFrame], pd.DataFrame]) -> Callable:
    return lambda frame, _: {"summary": _records(function(frame))}


ANALYSES: dict[str, tuple[str, Callable[[pd.DataFrame, dict], dict[str, Records]]]] = {
    "classical": ("classical_baselines", _single(summaries.classical_summary)),
    "depth": ("depth_optimizer", _single(summaries.depth_summary)),
    "initialization": ("initialization", lambda f, _: {
        "summary": _records(summaries.initialization_summary(f)),
        "warm_start": _records(summaries.warm_start_summary(f)),
    }),
    "noise": ("noise", _single(summaries.noise_summary)),
    "mitigation": ("mitigation", _single(summaries.mitigation_summary)),
    "constrained": ("constrained_qaoa", _single(summaries.constrained_summary)),
    "scaling_classical": ("scaling_classical", _single(summaries.classical_scaling_summary)),
    "success": ("success_probability", lambda f, _: {
        "fit": _records(summaries.success_scaling(f)),
        "points": _records(f.groupby(["qaoa_depth", "size"])[
            ["optimal_probability", "uniform_optimal_probability"]].mean().reset_index()),
    }),
    "resources": ("resources", _single(lambda f: f)),
    "comparative": ("comparative", _comparative),
    "adaptive": ("adaptive", _adaptive),
}  # fmt: skip
