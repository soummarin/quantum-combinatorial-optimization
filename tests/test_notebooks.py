import importlib.util
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
SECTIONS = ("objective", "formulation", "instance generation", "implementation", "experiment",
            "visualization", "interpretation", "limitations", "conclusion")  # fmt: skip


def test_all_ten_notebooks_exist():
    assert [p.name[:2] for p in NOTEBOOKS] == [f"{i:02d}" for i in range(10)]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_has_every_required_section(path):
    cells = nbformat.read(path, as_version=4).cells
    text = "\n".join(c.source for c in cells if c.cell_type == "markdown")
    headings = "\n".join(line for line in text.splitlines() if line.startswith("#")).lower()
    assert [s for s in SECTIONS if s not in headings] == []


@pytest.mark.notebook
@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_executes_from_a_fresh_kernel(path):
    spec = importlib.util.spec_from_file_location("runner", ROOT / "scripts/execute_notebooks.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    _, cells = runner.execute(path)
    assert cells > 0
