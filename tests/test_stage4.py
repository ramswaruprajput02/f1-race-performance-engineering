"""Stage 4 verification tests for data validation and 2024 Bahrain GP DB consistency."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.database import DEFAULT_DB_PATH, get_race_id, get_connection, insert_race_package
from src.fetch_data import DEFAULT_RAW_DIR
from src.validate_data import validate_race_data


def _base_package() -> dict:
    return {
        "race_metadata": {
            "season": 2024,
            "grand_prix": "Validation Test GP",
            "circuit": "Test Circuit",
            "session_type": "Race",
            "session_date": "2024-03-02T15:00:00+00:00",
            "data_source": "UnitTest",
        },
        "drivers": pd.DataFrame(
            [{"driver_number": 1, "driver_code": "VER", "driver_name": "Max Verstappen", "team_name": "Red Bull Racing"}]
        ),
        "laps": pd.DataFrame(
            [
                {
                    "driver_code": "VER", "driver_number": 1, "lap_number": 1,
                    "lap_time": 97.0, "sector_1_time": 32.0, "sector_2_time": 41.0, "sector_3_time": 24.0,
                    "compound": "SOFT", "tyre_life": 1, "stint": 1,
                    "pit_in_time": np.nan, "pit_out_time": np.nan, "is_accurate": False,
                },
                {
                    "driver_code": "VER", "driver_number": 1, "lap_number": 2,
                    "lap_time": 94.0, "sector_1_time": 31.0, "sector_2_time": 40.0, "sector_3_time": 23.0,
                    "compound": "SOFT", "tyre_life": 2, "stint": 1,
                    "pit_in_time": np.nan, "pit_out_time": np.nan, "is_accurate": True,
                },
            ]
        ),
        "telemetry": pd.DataFrame(
            [
                {
                    "driver_code": "VER", "lap_number": 2,
                    "timestamp": "2024-03-02T15:05:20+00:00",
                    "distance": 100.0, "speed": 280.0, "throttle": 100.0,
                    "brake": 0, "rpm": 11500.0, "gear": 7,
                }
            ]
        ),
        "weather": pd.DataFrame(
            [
                {
                    "timestamp": "2024-03-02T15:00:00+00:00",
                    "air_temperature": 20.0, "track_temperature": 27.0,
                    "humidity": 45.0, "rainfall": False, "wind_speed": 1.0,
                }
            ]
        ),
        "pit_stops": pd.DataFrame(
            columns=["driver_code", "lap_number", "pit_in_time", "pit_out_time", "pit_duration"]
        ),
    }


@pytest.mark.local_data
def test_real_bahrain_2024_db_and_raw_consistency():
    """Verify imported 2024 Bahrain GP in database/f1_race_data.db matches raw source."""
    conn = get_connection(DEFAULT_DB_PATH)
    try:
        race_id = get_race_id(conn, 2024, "Bahrain Grand Prix", "Race")
    finally:
        conn.close()

    assert race_id is not None, "2024 Bahrain Grand Prix Race must exist in database/f1_race_data.db"
    raw_dir = DEFAULT_RAW_DIR / "2024_bahrain_grand_prix_race"
    summary = validate_race_data(
        race_id=race_id,
        db_path=DEFAULT_DB_PATH,
        raw_dir=raw_dir,
        save_summary=False,
    )

    assert summary["overall_status"] == "PASS_COMPLETE"
    assert summary["dataset_fully_complete"] is True
    assert summary["checks"]["database_record_counts"]["drivers"] == 20
    assert summary["checks"]["database_record_counts"]["laps"] == 1129
    assert summary["checks"]["database_record_counts"]["telemetry"] == 41110
    assert summary["checks"]["database_record_counts"]["weather"] == 157
    assert summary["checks"]["database_record_counts"]["pit_stops"] == 43
    assert summary["checks"]["tyre_compound_info"]["compounds_present"] == ["HARD", "SOFT"]
    assert summary["checks"]["source_consistency"]["passed"] is True
    assert summary["checks"]["source_consistency"]["min_lap_diff_sec"] == 0.0


def test_missing_lap_time_never_claims_complete(tmp_path: Path):
    """Verify NULL lap times trigger PASS_WITH_MISSING_VALUES and dataset_fully_complete=False."""
    db_path = tmp_path / "missing.db"
    pkg = _base_package()
    pkg["laps"].loc[1, "lap_time"] = np.nan
    res = insert_race_package(pkg, db_path=db_path)

    summary = validate_race_data(
        race_id=res["race_id"],
        db_path=db_path,
        source_package=pkg,
        save_summary=False,
    )
    assert summary["overall_status"] == "PASS_WITH_MISSING_VALUES"
    assert summary["dataset_fully_complete"] is False
    assert summary["checks"]["missing_lap_times"]["count"] == 1


def test_invalid_telemetry_and_lap_gaps_fail_validation(tmp_path: Path):
    """Verify out-of-range telemetry values and gapped lap sequences fail validation."""
    db_path = tmp_path / "invalid.db"
    pkg = _base_package()
    pkg["laps"].loc[1, "lap_number"] = 3  # Gap: 1 -> 3 (missing lap 2)
    pkg["telemetry"].loc[0, "speed"] = 450.0
    pkg["telemetry"].loc[0, "throttle"] = 120.0
    pkg["telemetry"].loc[0, "brake"] = 5

    res = insert_race_package(pkg, db_path=db_path)
    summary = validate_race_data(
        race_id=res["race_id"],
        db_path=db_path,
        source_package=pkg,
        save_summary=False,
    )
    assert summary["overall_status"] == "FAIL"
    assert summary["checks"]["lap_numbering"]["passed"] is False
    assert summary["checks"]["telemetry_bounds"]["passed"] is False
    assert summary["checks"]["telemetry_bounds"]["invalid_speed_count"] == 1
    assert summary["checks"]["telemetry_bounds"]["invalid_throttle_count"] == 1
    assert summary["checks"]["telemetry_bounds"]["invalid_brake_count"] == 1
