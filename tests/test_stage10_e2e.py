"""Stage 10 end-to-end verification: notebook execution, README links, and .gitignore hygiene."""

from pathlib import Path
import re

import nbformat
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.local_data
def test_jupyter_notebook_valid_and_executable():
    """Verify notebooks/F1_Analysis.ipynb parses cleanly and all code cells execute without error."""
    nb_path = PROJECT_ROOT / "notebooks" / "F1_Analysis.ipynb"
    assert nb_path.is_file()

    nb = nbformat.read(str(nb_path), as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 4

    exec_globals: dict = {}
    for idx, cell in enumerate(code_cells):
        try:
            exec(compile(cell.source, f"F1_Analysis_cell_{idx}", "exec"), exec_globals)
        except Exception as exc:  # noqa: BLE001
            raise AssertionError(f"Notebook code cell {idx} failed: {exc}") from exc


def test_readme_documentation_and_image_links():
    """Verify README.md includes setup, citations, and valid relative figure links."""
    readme_path = PROJECT_ROOT / "README.md"
    assert readme_path.is_file()
    text = readme_path.read_text(encoding="utf-8")

    for required_term in ("FastF1", "OpenF1", "streamlit run dashboard/app.py", "pytest", "SQLite"):
        assert required_term in text, f"README missing expected term: {required_term}"

    img_paths = [
        p
        for p in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
        if not p.startswith(("http://", "https://"))
    ]
    assert len(img_paths) >= 1
    for rel in img_paths:
        assert (PROJECT_ROOT / rel).is_file(), f"README references missing figure: {rel}"


def test_gitignore_excludes_cache_db_and_secrets():
    """Verify .gitignore excludes cache, local DB binaries, raw data, and secrets."""
    gi_path = PROJECT_ROOT / ".gitignore"
    assert gi_path.is_file()
    text = gi_path.read_text(encoding="utf-8")
    for pattern in ("data/cache/", "database/*.db", "data/raw/*", "data/processed/*", ".env", ".venv/"):
        assert pattern in text, f".gitignore missing exclusion rule: {pattern}"
