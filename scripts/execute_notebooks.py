"""Execute the research notebooks in order and store their real outputs.

    python scripts/execute_notebooks.py            # execute and save in place
    python scripts/execute_notebooks.py --check    # execute only, leave files untouched

The first failing cell aborts the run with its traceback.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def execute(path: Path) -> tuple[nbformat.NotebookNode, int]:
    """Run a notebook from a fresh kernel; returns it with the number of cells executed."""
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    client = NotebookClient(
        notebook,
        timeout=600,
        kernel_name="python3",
        record_timing=False,
        resources={"metadata": {"path": str(ROOT / "notebooks")}},
    )
    client.execute()
    counts = [c.execution_count for c in notebook.cells if c.cell_type == "code"]
    if counts != list(range(1, len(counts) + 1)):
        raise RuntimeError(f"{path.name}: cells were skipped or ran out of order: {counts}")
    return notebook, len(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    total = 0
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        start = time.perf_counter()
        notebook, cells = execute(path)
        total += cells
        if not args.check:
            nbformat.write(notebook, path)
        print(f"{path.name}: {cells} code cells in {time.perf_counter() - start:.1f} s", flush=True)
    print(f"total: {total} code cells executed")


if __name__ == "__main__":
    main()
