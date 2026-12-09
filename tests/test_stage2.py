"""Stage 2 verification tests for src/fetch_data.py and 2024 Bahrain GP ingestion."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.fetch_data import (
    _integrate_lap_distance,
    extract_pit_stops,
    extract_tyre_stints,
    fetch_race_package,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BAHRAIN_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "2024_bahrain_grand_prix_race"


def test_integrate_lap_distance_trapezoidal():
    """Verify speed (km/h) integrates to exact distance (m) via trapezoidal rule."""
    # Constant 36 km/h = 10 m/s over 5 seconds -> 40 m across 4 intervals of 1s
    timestamps = pd.Series(
        [
            "2024-03-02T15:00:00+00:00",
            "2024-03-02T15:00:01+00:00",
            "2024-03-02T15:00:02+00:00",
            "2024-03-02T15:00:03+00:00",
            "2024-03-02T15:00:04+00:00",
        ]
    )
    speeds = pd.Series([36.0, 36.0, 36.0, 36.0, 36.0])
    dist = _integrate_lap_distance(timestamps, speeds)
    assert list(dist) == [0.0, 10.0, 20.0, 30.0, 40.0]


def test_extract_pit_stops_preserves_missing_out_lap():
    """Verify pit_duration is calculated only when both pit_in and pit_out exist."""
    laps_df = pd.DataFrame(
        [
            {"driver_code": "VER", "lap_number": 17, "pit_in_time": 1872.8, "pit_out_time": np.nan},
            {"driver_code": "VER", "lap_number": 18, "pit_in_time": np.nan, "pit_out_time": 1897.8},
            {"driver_code": "LEC", "lap_number": 57, "pit_in_time": 5400.0, "pit_out_time": np.nan},
        ]
    )
    pits = extract_pit_stops(laps_df)
    assert len(pits) == 2

    ver_pit = pits[pits["driver_code"] == "VER"].iloc[0]
    assert ver_pit["lap_number"] == 17
    assert pytest.approx(ver_pit["pit_duration"], abs=1e-6) == 25.0

    # Retired/end-of-race in-lap without out-lap must remain NaN/None, never fabricated
    lec_pit = pits[pits["driver_code"] == "LEC"].iloc[0]
    assert pd.isna(lec_pit["pit_out_time"])
    assert pd.isna(lec_pit["pit_duration"])


def test_extract_tyre_stints_aggregation():
    """Verify stint grouping computes start/end lap, stint length, and tyre life range."""
    laps_df = pd.DataFrame(
        [
            {"driver_code": "VER", "stint": 1, "compound": "SOFT", "lap_number": 1, "tyre_life": 4},
            {"driver_code": "VER", "stint": 1, "compound": "SOFT", "lap_number": 2, "tyre_life": 5},
            {"driver_code": "VER", "stint": 2, "compound": "HARD", "lap_number": 3, "tyre_life": 1},
        ]
    )
    stints = extract_tyre_stints(laps_df)
    assert len(stints) == 2
    assert stints.iloc[0]["compound"] == "SOFT"
    assert stints.iloc[0]["stint_laps"] == 2
    assert stints.iloc[0]["start_tyre_life"] == 4
    assert stints.iloc[0]["end_tyre_life"] == 5


@pytest.mark.local_data
def test_cached_fetch_2024_bahrain_gp_works_offline():
    """Verify fetch_race_package runs from local cache for 2024 Bahrain GP without fabricating."""
    pkg = fetch_race_package(
        season=2024,
        grand_prix="Bahrain",
        session_type="R",
        telemetry_drivers=("VER", "LEC"),
        save_raw=False,
    )
    meta = pkg["race_metadata"]
    assert meta["season"] == 2024
    assert "Bahrain" in str(meta["grand_prix"])
    assert len(pkg["drivers"]) == 20
    assert set(["VER", "LEC"]).issubset(set(pkg["drivers"]["driver_code"].dropna()))
    assert len(pkg["laps"]) == 1129
    assert len(pkg["weather"]) > 0
    assert set(pkg["telemetry"]["driver_code"].unique()) == {"VER", "LEC"}


@pytest.mark.local_data
def test_bahrain_raw_exports_integrity():
    """Verify Stage 2 raw exports exist and reflect real 2024 Bahrain GP race facts."""
    assert BAHRAIN_RAW_DIR.is_dir(), "Missing raw 2024 Bahrain GP export directory"
    meta = json.loads((BAHRAIN_RAW_DIR / "race_metadata.json").read_text(encoding="utf-8"))
    assert meta["season"] == 2024

    laps = pd.read_csv(BAHRAIN_RAW_DIR / "laps.csv")
    stints = pd.read_csv(BAHRAIN_RAW_DIR / "tyre_stints.csv")
    pits = pd.read_csv(BAHRAIN_RAW_DIR / "pit_stops.csv")
    tel = pd.read_csv(BAHRAIN_RAW_DIR / "telemetry.csv")

    ver_laps = laps[laps["driver_code"] == "VER"]
    lec_laps = laps[laps["driver_code"] == "LEC"]
    assert len(ver_laps) == 57
    assert len(lec_laps) == 57

    # Fastest lap check: Verstappen Lap 39 = 92.608 s
    ver_fastest = ver_laps.dropna(subset=["lap_time"]).sort_values("lap_time").iloc[0]
    assert int(ver_fastest["lap_number"]) == 39
    assert pytest.approx(float(ver_fastest["lap_time"]), abs=1e-3) == 92.608

    # Stint & pit stop counts for VER and LEC (both 2-stop races)
    assert len(stints[stints["driver_code"] == "VER"]) == 3
    assert len(stints[stints["driver_code"] == "LEC"]) == 3
    assert len(pits[pits["driver_code"] == "VER"]) == 2
    assert len(pits[pits["driver_code"] == "LEC"]) == 2

    # Telemetry sanity bounds
    assert set(tel["driver_code"].unique()) == {"VER", "LEC"}
    assert (tel["distance"].dropna() >= 0).all()
    assert (tel["speed"].dropna() >= 0).all()
    assert (tel["throttle"].dropna().between(0, 100)).all()
    assert set(tel["brake"].dropna().unique()).issubset({0, 1})
