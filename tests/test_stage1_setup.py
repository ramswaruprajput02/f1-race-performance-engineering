"""Stage 1 verification tests: project layout, dependencies, and SQLite availability."""

from pathlib import Path
import sqlite3
import importlib

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_DIRS = [
    "database",
    "data/raw",
    "data/processed",
    "src",
    "dashboard/pages",
    "notebooks",
    "reports",
    "tests",
]

REQUIRED_FILES = [
    "requirements.txt",
    "README.md",
    ".gitignore",
    "src/__init__.py",
]

REQUIRED_PACKAGES = [
    "fastf1",
    "pandas",
    "numpy",
    "scipy",
    "sqlalchemy",
    "streamlit",
    "plotly",
    "matplotlib",
    "seaborn",
    "reportlab",
    "nbformat",
    "pytest",
]


def test_project_directory_structure():
    """Verify all required Stage 1 directories and root configuration files exist."""
    for rel_dir in REQUIRED_DIRS:
        path = PROJECT_ROOT / rel_dir
        assert path.is_dir(), f"Missing required directory: {rel_dir}"

    for rel_file in REQUIRED_FILES:
        path = PROJECT_ROOT / rel_file
        assert path.is_file(), f"Missing required file: {rel_file}"


def test_required_packages_importable():
    """Verify all core data, database, visualization, and reporting packages import cleanly."""
    for pkg in REQUIRED_PACKAGES:
        module = importlib.import_module(pkg)
        assert module is not None, f"Failed to import {pkg}"


def test_sqlite_engine_available():
    """Verify Python's built-in SQLite driver supports in-memory DB creation and foreign keys."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        version = conn.execute("SELECT sqlite_version();").fetchone()[0]
        assert isinstance(version, str) and len(version) > 0
    finally:
        conn.close()
