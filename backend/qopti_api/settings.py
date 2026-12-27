"""Settings from environment variables; see ``.env.example``."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """``database_url`` falls back to a local SQLite file for development without a server."""

    database_url: str = field(
        default_factory=lambda: os.getenv("QOPTI_DATABASE_URL", f"sqlite:///{_ROOT}/qopti.db")
    )
    results_dir: Path = field(
        default_factory=lambda: Path(os.getenv("QOPTI_RESULTS_DIR", _ROOT / "results"))
    )
    datasets_dir: Path = field(
        default_factory=lambda: Path(os.getenv("QOPTI_DATASETS_DIR", _ROOT / "datasets"))
    )
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o for o in os.getenv("QOPTI_CORS_ORIGINS", "http://localhost:5173").split(",") if o
        )
    )
