"""Phase 4 unit tests: FastF1 mock-session extractors, incremental telemetry DB, & UI hygiene."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.database import insert_race_package, load_race_tables, append_telemetry_rows
from src.fetch_data import (
    extract_drivers,
    extract_laps,
    extract_race_metadata,
    extract_telemetry,
    extract_weather,
    save_raw_dataset,
)


class _MockCarData(pd.DataFrame):
    """DataFrame subclass supporting FastF1's ``.add_distance()`` chain."""

    def add_distance(self):
        out = self.copy()
        if "Distance" not in out.columns:
            out["Distance"] = np.arange(len(out), dtype=float) * 20.0
        return out


class _MockLaps(pd.DataFrame):
    """Minimal FastF1 Laps DataFrame supporting ``pick_drivers`` and ``iterlaps``."""

    def pick_drivers(self, driver_code: str):
        sub = self[self["Driver"] == driver_code].copy()
        return _MockLaps(sub)

    def iterlaps(self):
        for idx, row in self.iterrows():
            yield idx, _MockLapRow(row)


class _MockLapRow(pd.Series):
    def get_car_data(self):
        return _MockCarData(
            {
                "Date": [
                    pd.Timestamp("2024-03-02T15:05:00+00:00"),
                    pd.Timestamp("2024-03-02T15:05:00.250000+00:00"),
                    pd.Timestamp("2024-03-02T15:05:00.500000+00:00"),
                ],
                "Speed": [250.0, 260.0, 0.0],
                "Throttle": [100.0, 80.0, 104.0],  # 104 sentinel must map to NaN
                "Brake": [False, False, True],
                "RPM": [11000.0, 11400.0, 0.0],
                "nGear": [7, 7, 0],
            }
        )


def _build_mock_fastf1_session(include_results: bool = True):
    event = {
        "EventName": "Mock Grand Prix",
        "Location": "Mock Circuit",
        "EventDate": pd.Timestamp("2024-05-05"),
    }
    results = (
        pd.DataFrame(
            [
                {"Abbreviation": "VER", "DriverNumber": "1", "FullName": "Max Verstappen", "TeamName": "Red Bull Racing"},
                {"Abbreviation": "LEC", "DriverNumber": "16", "FullName": "Charles Leclerc", "TeamName": "Ferrari"},
            ]
        )
        if include_results
        else pd.DataFrame()
    )
    laps = _MockLaps(
        [
            {
                "Driver": "VER",
                "DriverNumber": "1",
                "Team": "Red Bull Racing",
                "LapNumber": 1.0,
                "LapTime": pd.Timedelta(seconds=95.5),
                "Sector1Time": pd.Timedelta(seconds=31.0),
                "Sector2Time": pd.Timedelta(seconds=40.5),
                "Sector3Time": pd.Timedelta(seconds=24.0),
                "Compound": "SOFT",
                "TyreLife": 1.0,
                "Stint": 1.0,
                "PitInTime": pd.NaT,
                "PitOutTime": pd.NaT,
                "IsAccurate": True,
            }
        ]
    )
    weather = pd.DataFrame(
        [
            {
                "Time": pd.Timedelta(seconds=60),
                "AirTemp": 22.5,
                "TrackTemp": 34.0,
                "Humidity": 40.0,
                "Rainfall": False,
                "WindSpeed": 1.8,
            }
        ]
    )
    return SimpleNamespace(
        name="Race",
        date=pd.Timestamp("2024-05-05T14:00:00+00:00"),
        t0_date=pd.Timestamp("2024-05-05T14:00:00+00:00"),
        event=event,
        results=results,
        laps=laps,
        weather_data=weather,
    )


def test_fastf1_mock_session_extractors_and_raw_save(tmp_path: Path):
    """Phase 4: Verify primary FastF1 extractors on a mock FastF1 Session object."""
    sess = _build_mock_fastf1_session(include_results=True)
    meta = extract_race_metadata(sess)
    assert meta["season"] == 2024
    assert meta["grand_prix"] == "Mock Grand Prix"
    assert meta["data_source"] == "FastF1"

    drivers = extract_drivers(sess)
    assert list(drivers["driver_code"]) == ["VER", "LEC"]

    # Also test fallback to session.laps when session.results is empty
    sess_no_res = _build_mock_fastf1_session(include_results=False)
    drivers_fb = extract_drivers(sess_no_res)
    assert list(drivers_fb["driver_code"]) == ["VER"]

    laps = extract_laps(sess)
    assert len(laps) == 1
    assert pytest.approx(laps.iloc[0]["lap_time"], abs=1e-6) == 95.5
    assert pd.isna(laps.iloc[0]["pit_in_time"])

    weather = extract_weather(sess)
    assert len(weather) == 1
    assert weather.iloc[0]["air_temperature"] == 22.5

    tel = extract_telemetry(sess, drivers=["VER", "LEC"])
    # LEC has no laps in mock -> skipped gracefully; VER has 3 samples with 104->NaN
    assert len(tel) == 3
    assert set(tel["driver_code"]) == {"VER"}
    assert tel["throttle"].iloc[0] == 100.0
    assert pd.isna(tel["throttle"].iloc[2])
    assert list(tel["brake"]) == [0, 0, 1]

    raw_dir = save_raw_dataset(
        {
            "race_metadata": meta,
            "drivers": drivers,
            "laps": laps,
            "tyre_stints": pd.DataFrame(),
            "pit_stops": pd.DataFrame(),
            "weather": weather,
            "telemetry": tel,
        },
        output_root=tmp_path,
    )
    assert (raw_dir / "race_metadata.json").is_file()
    assert (raw_dir / "telemetry.csv").is_file()


def test_append_telemetry_rows_incremental_db(tmp_path: Path):
    """Phase 4: Verify append_telemetry_rows adds missing driver telemetry without duplicating."""
    db_path = tmp_path / "inc.db"
    sess = _build_mock_fastf1_session(include_results=True)
    pkg = {
        "race_metadata": extract_race_metadata(sess),
        "drivers": extract_drivers(sess),
        "laps": extract_laps(sess),
        "tyre_stints": pd.DataFrame(),
        "pit_stops": pd.DataFrame(),
        "weather": extract_weather(sess),
        "telemetry": pd.DataFrame(),
    }
    res = insert_race_package(pkg, db_path=db_path)
    race_id = res["race_id"]

    tel_ver = extract_telemetry(sess, drivers=["VER"])
    added = append_telemetry_rows(race_id=race_id, telemetry_df=tel_ver, db_path=db_path)
    assert added == 3

    tables = load_race_tables(race_id, db_path=db_path)
    assert len(tables["telemetry"]) == 3
    assert "TELEMETRY_APPENDED" in set(tables["import_log"]["import_status"])
