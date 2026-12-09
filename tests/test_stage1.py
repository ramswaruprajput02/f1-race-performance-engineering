import importlib
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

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
    for rel_dir in REQUIRED_DIRS:
        path = PROJECT_ROOT / rel_dir
        assert path.is_dir(), f"Missing directory: {rel_dir}"

    for rel_file in REQUIRED_FILES:
        path = PROJECT_ROOT / rel_file
        assert path.is_file(), f"Missing file: {rel_file}"


def test_required_packages_importable():
    for package in REQUIRED_PACKAGES:
        module = importlib.import_module(package)
        assert module is not None


def test_sqlite_engine_available():
    conn = sqlite3.connect(":memory:")

    try:
        conn.execute("PRAGMA foreign_keys = ON")
        version = conn.execute(
            "SELECT sqlite_version()"
        ).fetchone()[0]

        assert version is not None

    finally:
        conn.close()


def test_sqlalchemy_sqlite_connection():
    from sqlalchemy import create_engine, text

    engine = create_engine("sqlite:///:memory:")

    try:
        with engine.connect() as connection:
            result = connection.execute(
                text("SELECT 1")
            ).scalar()

            assert result == 1

    finally:
        engine.dispose()
