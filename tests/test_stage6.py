"""Stage 6 verification tests for vehicle telemetry, driver performance, and pit-stop analysis."""

import numpy as np
import pandas as pd
import pytest

from src.database import DEFAULT_DB_PATH, get_connection, get_race_id
from src.strategy import (
    compare_strategy_patterns,
    compute_pit_stop_analysis,
    run_pit_stop_analysis,
)
from src.telemetry import (
    compute_lap_telemetry_kinematics,
    detect_corner_events,
    get_telemetry_engineering_notes,
    run_telemetry_analysis,
)


def test_kinematics_recovers_constant_acceleration():
    """Verify uniform resampling + Savitzky-Golay recovers exact constant dv/dt."""
    # Speed increases by 18 km/h (= 5.0 m/s) every 0.5 s -> exact acceleration = 10.0 m/s^2
    t0 = pd.Timestamp("2024-03-02T15:00:00+00:00")
    rows = []
    for k in range(25):
        ts = (t0 + pd.Timedelta(seconds=0.25 * k)).isoformat()
        v_kmh = 36.0 + 9.0 * k  # 2.5 m/s per 0.25s = 10.0 m/s^2
        rows.append(
            {
                "driver_code": "VER",
                "lap_number": 1,
                "timestamp": ts,
                "distance": 10.0 * k,
                "speed": v_kmh,
                "throttle": 100.0,
                "brake": 0,
                "rpm": 11000.0,
                "gear": 5,
            }
        )
    kin = compute_lap_telemetry_kinematics(pd.DataFrame(rows))
    # Interior points avoid edge boundary effects
    interior_acc = kin["accel_smooth_ms2"].iloc[4:-4]
    assert np.allclose(interior_acc, 10.0, atol=0.1)


def test_detect_corner_events_synthetic_braking_zone():
    """Verify corner detector captures entry, apex, and exit speeds around a speed dip."""
    t0 = pd.Timestamp("2024-03-02T15:00:00+00:00")
    # 300 km/h straight -> brake to 80 km/h apex -> exit to 260 km/h
    speeds = (
        [300] * 10
        + [260, 210, 160, 110, 80, 105, 145, 190, 230, 260]
        + [260] * 10
    )
    rows = []
    dist = 0.0
    for k, spd in enumerate(speeds):
        dist += (spd / 3.6) * 0.25
        rows.append(
            {
                "driver_code": "VER",
                "lap_number": 2,
                "timestamp": (t0 + pd.Timedelta(seconds=0.25 * k)).isoformat(),
                "distance": dist,
                "speed": float(spd),
                "throttle": 0.0 if 10 <= k <= 14 else 100.0,
                "brake": 1 if 10 <= k <= 13 else 0,
                "rpm": 10000.0,
                "gear": 3 if k == 14 else 7,
            }
        )
    kin = compute_lap_telemetry_kinematics(pd.DataFrame(rows))
    corners = detect_corner_events(kin, min_prominence_kmh=20.0, min_peak_distance_samples=5)
    assert len(corners) == 1
    assert corners.iloc[0]["entry_speed_kmh"] == 300.0
    assert corners.iloc[0]["apex_speed_kmh"] == 80.0
    assert corners.iloc[0]["exit_speed_kmh"] == 260.0
    assert corners.iloc[0]["peak_braking_g"] < -2.0


@pytest.mark.local_data
def test_real_bahrain_2024_telemetry_and_pit_analysis():
    """Verify Stage 6 Modules C, D, and E on real 2024 Bahrain GP SQLite data."""
    conn = get_connection(DEFAULT_DB_PATH)
    try:
        race_id = get_race_id(conn, 2024, "Bahrain Grand Prix", "Race")
    finally:
        conn.close()
    assert race_id is not None

    tel_res = run_telemetry_analysis(
        race_id=race_id,
        driver_a="VER",
        driver_b="LEC",
        save_outputs=False,
    )
    lc = tel_res["lap_comparison"]
    assert lc["available"] is True
    assert lc["lap_a"] == 39  # VER fastest lap
    assert lc["lap_b"] == 36  # LEC fastest lap
    assert len(lc["corners_a"]) >= 6
    assert not lc["distance_comparison"].empty

    profile = tel_res["driver_profile"].set_index("driver_code")
    assert set(profile.index) == {"VER", "LEC"}
    assert profile.loc["VER", "telemetry_laps_count"] == 52
    assert profile.loc["LEC", "telemetry_laps_count"] == 52
    assert -6.0 <= profile.loc["VER", "peak_braking_g"] <= -2.0
    assert 0.5 <= profile.loc["VER", "peak_accel_g"] <= 3.5

    notes = get_telemetry_engineering_notes()
    assert any("NOT prove a mechanical or setup cause" in n for n in notes)

    pit_res = run_pit_stop_analysis(
        race_id=race_id,
        drivers=("VER", "LEC"),
        save_outputs=False,
    )
    strat = pit_res["strategy_selected"].set_index("driver_code")
    assert strat.loc["VER", "num_stops"] == 2
    assert strat.loc["VER", "compound_sequence"] == "SOFT -> HARD -> SOFT"
    assert strat.loc["LEC", "num_stops"] == 2
    assert strat.loc["LEC", "compound_sequence"] == "SOFT -> HARD -> HARD"
    assert len(pit_res["field_strategies"]) == 20
    assert pit_res["strategy_patterns"]["drivers_count"].sum() == 20


def test_pit_stop_missing_out_lap_keeps_net_loss_none():
    """Verify pit net time loss remains None when out-lap data is missing."""
    laps = pd.DataFrame(
        [
            {"driver_code": "VER", "driver_name": "Max", "team_name": "RBR", "lap_number": 1, "lap_time": 97.0, "pit_in_time": np.nan, "pit_out_time": np.nan, "is_accurate": 0, "compound": "SOFT", "tyre_life": 1, "stint": 1},
            {"driver_code": "VER", "driver_name": "Max", "team_name": "RBR", "lap_number": 2, "lap_time": 95.0, "pit_in_time": np.nan, "pit_out_time": np.nan, "is_accurate": 1, "compound": "SOFT", "tyre_life": 2, "stint": 1},
            {"driver_code": "VER", "driver_name": "Max", "team_name": "RBR", "lap_number": 3, "lap_time": 100.0, "pit_in_time": 290.0, "pit_out_time": np.nan, "is_accurate": 0, "compound": "SOFT", "tyre_life": 3, "stint": 1},
        ]
    )
    pits = pd.DataFrame(
        [{"driver_code": "VER", "lap_number": 3, "pit_in_time": 290.0, "pit_out_time": np.nan, "pit_duration": np.nan}]
    )
    out = compute_pit_stop_analysis(laps, pits)
    assert len(out) == 1
    assert pd.isna(out.iloc[0]["approx_net_pit_loss_sec"])
