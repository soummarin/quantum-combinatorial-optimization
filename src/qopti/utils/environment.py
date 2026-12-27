"""Capture of the software and hardware an experiment ran on."""

from __future__ import annotations

import hashlib
import os
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

PACKAGES = ("qopti", "numpy", "scipy", "networkx", "pandas", "qiskit", "qiskit-aer", "ortools")


def source_hash() -> str:
    """SHA-256 over the package sources: ties results to code without needing git."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.suffix in (".py", ".json")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def environment_info() -> dict[str, Any]:
    memory = None
    if hasattr(os, "sysconf"):
        memory = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "cpu_count": os.cpu_count(),
        "memory_gib": memory,
        "packages": {name: version(name) for name in PACKAGES},
        "source_hash": source_hash(),
    }
