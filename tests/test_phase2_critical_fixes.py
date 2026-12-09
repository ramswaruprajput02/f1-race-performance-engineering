"""Phase 2 critical-issue regression tests (DNF Strategy Simulator + FIA Throttle Sentinel)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.database import DEFAULT_DB_PATH, get_connection, get_race_id, load_race_tables
from src.fetch_data import DEFAULT_RAW_DIR, sanitize_throttle_series
from src.strategy import (
    extract_simulation_baseline,
    sweep_one_stop_window,
    sweep_two_stop_windows,
)
from src.telemetry import summarize_lap_telemetry
from src.validate_data import validate_race_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIM_PAGE = PROJECT_ROOT / "dashboard" / "pages" / "strategy_simulator.py"


@pytest.mark.local_data
def test_dnf_drivers_gas_and_tsu_saudi_2025_baseline_and_ui():
    """Critical 1: GAS (Lap 1 DNF) & TSU (Lap 2 DNF) use full race distance & clean fallback."""
    conn = get_connection(DEFAULT_DB_PATH)
    try:
        saudi_id = get_race_id(conn, 2025, "Saudi Arabian Grand Prix", "Race")
    finally:
        conn.close()
    assert saudi_id is not None

    tables = load_race_tables(saudi_id, DEFAULT_DB_PATH)
    for dnf_drv in ("GAS", "TSU"):
        b = extract_simulation_baseline(tables["laps"], tables["pit_stops"], dnf_drv)
        assert b["total_laps"] == 50, f"{dnf_drv} must simulate full 50-lap race distance"
        assert b["clean_laps_count"] == 0
        assert b["baseline_warning"] is not None
        assert "fallback" in b["baseline_source"]
        # Must NOT use Lap 1 crash/out-lap (>120s) as base pace
        assert 85.0 <= b["base_zero_fuel_soft_pace_sec"] <= 100.0

        # Verify Page 6 renders cleanly via AppTest when selecting DNF driver
        at = AppTest.from_file(str(SIM_PAGE), default_timeout=30)
        at.session_state["race_id"] = saudi_id
        at.session_state["driver_a"] = dnf_drv
        at.session_state["driver_b"] = "VER"
        at.session_state["fuel_effect_sec_per_lap"] = 0.055
        at.run()
        assert not at.exception, f"Simulator crashed for DNF driver {dnf_drv}: {at.exception}"
        assert len(at.warning) >= 1


def test_short_session_strategy_sweeps_do_not_crash():
    """Critical 1: Sessions shorter than 18 laps adapt pit windows without ValueError."""
    for total_laps in (5, 10, 15):
        s1 = sweep_one_stop_window(total_laps, ("SOFT", "HARD"), 90.0)
        s2 = sweep_two_stop_windows(total_laps, ("SOFT", "HARD", "SOFT"), 90.0, step=1)
        assert not s1.empty
        assert not s2.empty
        assert (s1["pit_lap_1"] < total_laps).all()
        assert (s2["pit_lap_2"] < total_laps).all()


def test_sanitize_throttle_sentinel_and_telemetry_metrics():
    """Critical 2: FIA sentinel >100 becomes NaN while 0..100 values remain intact."""
    raw = pd.Series([0.0, 4.0, 50.0, 99.0, 100.0, 104.0, -1.0, np.nan])
    cleaned, cnt = sanitize_throttle_series(raw)
    assert cnt == 2
    assert cleaned.iloc[:5].tolist() == [0.0, 4.0, 50.0, 99.0, 100.0]
    assert pd.isna(cleaned.iloc[5])
    assert pd.isna(cleaned.iloc[6])
    assert pd.isna(cleaned.iloc[7])

    # Verify telemetry summary excludes unavailable (104/NaN) from full_throttle_pct and coasting_pct
    df = pd.DataFrame(
        {
            "distance": [0.0, 10.0, 20.0, 30.0, 40.0],
            "speed": [200.0, 200.0, 0.0, 0.0, 150.0],
            "throttle": [100.0, 0.0, 104.0, np.nan, 50.0],
            "brake": [0, 0, 1, 1, 0],
            "rpm": [11000.0, 9000.0, 0.0, 0.0, 10000.0],
            "gear": [6, 5, 0, 0, 4],
            "longitudinal_g": [0.2, -0.1, 0.0, 0.0, 0.1],
        }
    )
    summary = summarize_lap_telemetry(df)
    # 3 valid throttle samples: [100.0, 0.0, 50.0] -> 1/3 = 33.33% full throttle, 1/3 = 33.33% coasting
    assert summary["unavailable_throttle_samples"] == 2
    assert pytest.approx(summary["full_throttle_pct"], abs=0.05) == 33.33
    assert pytest.approx(summary["coasting_pct"], abs=0.05) == 33.33


@pytest.mark.local_data
def test_saudi_2025_practice_1_db_and_raw_separation():
    """Critical 2: Practice 1 SQLite converts 713 sentinel readings to NULL while raw stays intact."""
    conn = get_connection(DEFAULT_DB_PATH)
    try:
        fp1_id = get_race_id(conn, 2025, "Saudi Arabian Grand Prix", "Practice 1")
    finally:
        conn.close()
    assert fp1_id is not None

    val = validate_race_data(race_id=fp1_id, db_path=DEFAULT_DB_PATH, save_summary=False)
    tel_check = val["checks"]["telemetry_bounds"]
    assert tel_check["passed"] is True
    assert tel_check["invalid_throttle_count"] == 0
    assert tel_check["null_counts"]["throttle"] == 713
    assert val["overall_status"] == "PASS_WITH_MISSING_VALUES"

    # Original raw CSV must remain preserved untouched
    raw_tel = DEFAULT_RAW_DIR / "2025_saudi_arabian_grand_prix_practice_1" / "telemetry.csv"
    assert raw_tel.is_file()
    raw_df = pd.read_csv(raw_tel)
    assert int((raw_df["throttle"] == 104).sum()) == 713
