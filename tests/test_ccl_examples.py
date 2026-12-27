"""CCL's example notebooks (tutorials/ccl_examples), run again: every difference from CCL that their tables report (in
%) stays at the value the notebook records, within half of it and 0.005 points, so that a change that loosens the
agreement with CCL is found."""

import re
from pathlib import Path

import nbformat
import pytest

EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "tutorials" / "ccl_examples").glob("*.ipynb"))
NUMBER = re.compile(r"\$?(-?\d+(?:\.\d+)?)(?:\s*\\times\s*10\^\{(-?\d+)\})?\$?")


def _value(cell):
    """The number in a table cell (0.014, or $2.4 \\times 10^{-5}$), or None."""
    match = NUMBER.fullmatch(cell.strip())
    if not match:
        return None
    return float(match.group(1)) * (10 ** int(match.group(2)) if match.group(2) else 1)


def percentages(notebook):
    """Every number of every table in % that the notebook prints, in order."""
    values = []
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            text = "".join(output.get("data", {}).get("text/markdown", ""))
            rows = [row for row in text.splitlines() if row.startswith("|")]
            if not rows or "%" not in rows[0]:
                continue
            for row in rows[2:]:
                values += [v for v in map(_value, row.strip("|").split("|")[1:]) if v is not None]
    return values


@pytest.mark.slow
@pytest.mark.parametrize("path", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_agreement_with_ccl_holds(path):
    pytest.importorskip("pyccl")
    pytest.importorskip("classy")
    from nbclient import NotebookClient  # noqa: PLC0415 (only for this test)

    notebook = nbformat.read(path, as_version=4)
    recorded = percentages(notebook)
    assert recorded, f"{path.name} prints no table in %"
    NotebookClient(notebook, timeout=3600, resources={"metadata": {"path": str(path.parent)}}).execute()
    now = percentages(notebook)
    assert len(now) == len(recorded)
    for before, after in zip(recorded, now):
        assert abs(after) <= 1.5 * abs(before) + 0.005, (path.name, before, after)
