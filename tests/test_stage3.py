"""Stage 3 verification tests for SQLite schema, constraints, NULL handling, and deduplication."""

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.database import (
    DEFAULT_DB_PATH,
    DuplicateRaceImportError,
    get_connection,
    init_db,
    insert_race_package,
    list_races,
    load_race_tables,
)


def _sample_package(season: int = 2024, gp: str = "Test Grand Prix") -> dict:
    return {
        "race_metadata": {
            "season": season,
            "grand_prix": gp,
            "circuit": "Test Circuit",
            "session_type": "Race",
            "session_date": "2024-03-02T15:00:00+00:00",
            "data_source": "UnitTest",
        },
        "drivers": pd.DataFrame(
            [
                {"driver_number": 1, "driver_code": "VER", "driver_name": "Max Verstappen", "team_name": "Red Bull Racing"},
                {"driver_number": 16, "driver_code": "LEC", "driver_name": "Charles Leclerc", "team_name": "Ferrari"},
            ]
        ),
        "laps": pd.DataFrame(
            [
                {
                    "driver_code": "VER",
                    "driver_number": 1,
                    "lap_number": 1,
                    "lap_time": 97.5,
                    "sector_1_time": 32.1,
                    "sector_2_time": 41.2,
                    "sector_3_time": 24.2,
                    "compound": "SOFT",
                    "tyre_life": 1,
                    "stint": 1,
                    "pit_in_time": np.nan,
                    "pit_out_time": np.nan,
                    "is_accurate": False,
                },
                {
                    "driver_code": "LEC",
                    "driver_number": 16,
                    "lap_number": 1,
                    "lap_time": np.nan,  # Explicitly missing timing -> must remain SQL NULL
                    "sector_1_time": np.nan,
                    "sector_2_time": 41.8,
                    "sector_3_time": 24.5,
                    "compound": None,
                    "tyre_life": pd.NA,
                    "stint": 1,
                    "pit_in_time": 100.0,
                    "pit_out_time": np.nan,
                    "is_accurate": False,
                },
            ]
        ),
        "telemetry": pd.DataFrame(
            [
                {
                    "driver_code": "VER",
                    "lap_number": 1,
                    "timestamp": "2024-03-02T15:03:42.500000+00:00",
                    "distance": 120.5,
                    "speed": 265.0,
                    "throttle": 100.0,
                    "brake": 0,
                    "rpm": 11200.0,
                    "gear": 7,
                }
            ]
        ),
        "weather": pd.DataFrame(
            [
                {
                    "timestamp": "2024-03-02T15:00:00+00:00",
                    "air_temperature": 19.0,
                    "track_temperature": 26.5,
                    "humidity": 46.0,
                    "rainfall": False,
                    "wind_speed": 1.2,
                }
            ]
        ),
        "pit_stops": pd.DataFrame(
            [
                {
                    "driver_code": "LEC",
                    "lap_number": 1,
                    "pit_in_time": 100.0,
                    "pit_out_time": np.nan,
                    "pit_duration": np.nan,
                }
            ]
        ),
    }


def test_default_database_tables_columns_and_indexes():
    """Verify database/f1_race_data.db contains all 7 tables, expected columns, and indexes."""
    init_db(DEFAULT_DB_PATH)
    assert DEFAULT_DB_PATH.is_file()

    expected_columns = {
        "RACES": {"race_id", "season", "grand_prix", "circuit", "session_type", "session_date", "data_source"},
        "DRIVERS": {"driver_id", "driver_number", "driver_code", "driver_name", "team_name"},
        "LAPS": {
            "race_id", "driver_id", "lap_number", "lap_time",
            "sector_1_time", "sector_2_time", "sector_3_time",
            "compound", "tyre_life", "stint", "pit_in_time", "pit_out_time", "is_accurate",
        },
        "TELEMETRY": {
            "telemetry_id", "race_id", "driver_id", "lap_number", "timestamp",
            "distance", "speed", "throttle", "brake", "rpm", "gear",
        },
        "WEATHER": {
            "weather_id", "race_id", "timestamp", "air_temperature",
            "track_temperature", "humidity", "rainfall", "wind_speed",
        },
        "PIT_STOPS": {"race_id", "driver_id", "lap_number", "pit_in_time", "pit_out_time", "pit_duration"},
        "DATA_IMPORT_LOG": {"log_id", "race_id", "import_date", "source", "records_imported", "import_status", "error_message"},
    }

    conn = get_connection(DEFAULT_DB_PATH)
    try:
        for table, required_cols in expected_columns.items():
            cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            assert required_cols.issubset(cols), f"Table {table} missing columns: {required_cols - cols}"

        indexes = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
        assert "idx_laps_race_driver" in indexes
        assert "idx_telemetry_race_driver_lap" in indexes
    finally:
        conn.close()


def test_null_preservation_and_foreign_keys(tmp_path: Path):
    """Ensure missing values stay SQL NULL and foreign keys reject orphan laps."""
    db_path = tmp_path / "test_nulls.db"
    pkg = _sample_package()
    res = insert_race_package(pkg, db_path=db_path)
    assert res["status"] == "SUCCESS"

    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT l.lap_time, l.sector_1_time, l.compound, l.tyre_life
            FROM LAPS l
            JOIN DRIVERS d ON l.driver_id = d.driver_id
            WHERE d.driver_code = 'LEC' AND l.lap_number = 1
            """
        ).fetchone()
        assert row["lap_time"] is None
        assert row["sector_1_time"] is None
        assert row["compound"] is None
        assert row["tyre_life"] is None

        # Foreign-key integrity: inserting a lap for non-existent race_id must fail
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO LAPS (race_id, driver_id, lap_number) VALUES (99999, 1, 1)"
            )
    finally:
        conn.close()


def test_duplicate_import_prevention_and_logging(tmp_path: Path):
    """Verify skip, raise, and replace duplicate policies + DATA_IMPORT_LOG audit trail."""
    db_path = tmp_path / "test_dups.db"
    pkg = _sample_package()

    first = insert_race_package(pkg, db_path=db_path, if_exists="skip")
    assert first["status"] == "SUCCESS"
    race_id = first["race_id"]

    # Default 'skip' must not duplicate rows and must log SKIPPED_DUPLICATE
    second = insert_race_package(pkg, db_path=db_path, if_exists="skip")
    assert second["status"] == "SKIPPED_DUPLICATE"
    assert second["race_id"] == race_id
    assert second["records_imported"] == 0

    # 'raise' must raise DuplicateRaceImportError and log FAILED
    with pytest.raises(DuplicateRaceImportError):
        insert_race_package(pkg, db_path=db_path, if_exists="raise")

    # 'replace' must cleanly replace without creating a second RACES row for same event
    third = insert_race_package(pkg, db_path=db_path, if_exists="replace")
    assert third["status"] == "SUCCESS"

    races_df = list_races(db_path)
    assert len(races_df) == 1

    tables = load_race_tables(third["race_id"], db_path=db_path)
    assert len(tables["laps"]) == 2
    assert set(tables["import_log"]["import_status"]) == {"SUCCESS"}


def test_supports_multiple_races_and_seasons(tmp_path: Path):
    """Verify multiple races/seasons store side by side without key collisions."""
    db_path = tmp_path / "test_multi.db"
    r1 = insert_race_package(_sample_package(2024, "Bahrain Grand Prix"), db_path=db_path)
    r2 = insert_race_package(_sample_package(2024, "Saudi Arabian Grand Prix"), db_path=db_path)
    r3 = insert_race_package(_sample_package(2025, "Bahrain Grand Prix"), db_path=db_path)

    assert len({r1["race_id"], r2["race_id"], r3["race_id"]}) == 3
    assert len(list_races(db_path)) == 3
