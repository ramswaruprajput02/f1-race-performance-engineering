"""Phase 3 high-priority engineering regression tests (Issues 3, 4, 5, and 6)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis import compute_compound_degradation, prepare_analysis_laps
from src.database import DEFAULT_DB_PATH, get_connection, get_race_id, load_race_tables
from src.strategy import extract_simulation_baseline
from src.telemetry import compute_lap_telemetry_kinematics, detect_corner_events

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_fixed_effects_ols_unbiased_across_stint_offsets_and_sc():
    """Issue 3: Fixed-effects demeaning recovers exact slope despite car & starting-age offsets."""
    rows = []
    # Stint A (Fast car, starts at tyre_life=1, true slope=0.10 s/lap)
    for age in range(1, 10):
        rows.append(
            {
                "driver_code": "VER", "driver_name": "Max", "team_name": "RBR",
                "lap_number": age + 1,
                "lap_time": 90.0 + 0.10 * age + 0.05 * (20 - (age + 1)),
                "sector_1_time": 30.0, "sector_2_time": 40.0, "sector_3_time": 20.0,
                "compound": "HARD", "tyre_life": age, "stint": 1,
                "pit_in_time": np.nan, "pit_out_time": np.nan, "is_accurate": 1,
            }
        )
    # Stint B (Slower car +2.5s, starts at tyre_life=4, true slope=0.10 s/lap)
    for idx, age in enumerate(range(4, 14)):
        rows.append(
            {
                "driver_code": "OCO", "driver_name": "Esteban", "team_name": "Haas",
                "lap_number": idx + 2,
                "lap_time": 92.5 + 0.10 * age + 0.05 * (20 - (idx + 2)),
                "sector_1_time": 30.0, "sector_2_time": 40.0, "sector_3_time": 20.0,
                "compound": "HARD", "tyre_life": age, "stint": 2,
                "pit_in_time": np.nan, "pit_out_time": np.nan, "is_accurate": 1,
            }
        )
    # Stint C (1-lap short stint — must not distort or crash)
    rows.append(
        {
            "driver_code": "SAR", "driver_name": "Logan", "team_name": "Williams",
            "lap_number": 2, "lap_time": 95.0,
            "sector_1_time": 31.0, "sector_2_time": 41.0, "sector_3_time": 23.0,
            "compound": "HARD", "tyre_life": 1, "stint": 1,
            "pit_in_time": np.nan, "pit_out_time": np.nan, "is_accurate": 1,
        }
    )

    prep = prepare_analysis_laps(pd.DataFrame(rows), fuel_effect_sec_per_lap=0.05)
    comp = compute_compound_degradation(prep, min_clean_laps=6).set_index("compound")
    assert pytest.approx(comp.loc["HARD", "pooled_fc_deg_sec_per_lap"], abs=1e-5) == 0.10
    assert pytest.approx(comp.loc["HARD", "pooled_fc_r2"], abs=1e-4) == 1.0

    # With an unflagged +1.2s SC-restart lap at Stint B start, slope stays positive
    sc_rows = [dict(r) for r in rows]
    for r in sc_rows:
        if r["driver_code"] == "OCO" and r["lap_number"] == 2:
            r["lap_time"] += 1.2
    prep_sc = prepare_analysis_laps(pd.DataFrame(sc_rows), fuel_effect_sec_per_lap=0.05)
    comp_sc = compute_compound_degradation(prep_sc, min_clean_laps=6).set_index("compound")
    assert comp_sc.loc["HARD", "pooled_fc_deg_sec_per_lap"] > 0.05


def test_fixed_effects_insufficient_data_returns_none():
    """Issue 3: Insufficient clean observations return None rather than fabricated slope."""
    df = pd.DataFrame(
        [
            {
                "driver_code": "VER", "driver_name": "Max", "team_name": "RBR",
                "lap_number": 2, "lap_time": 92.0,
                "sector_1_time": 30.0, "sector_2_time": 40.0, "sector_3_time": 22.0,
                "compound": "MEDIUM", "tyre_life": 1, "stint": 1,
                "pit_in_time": np.nan, "pit_out_time": np.nan, "is_accurate": 1,
            },
            {
                "driver_code": "VER", "driver_name": "Max", "team_name": "RBR",
                "lap_number": 3, "lap_time": 92.1,
                "sector_1_time": 30.0, "sector_2_time": 40.0, "sector_3_time": 22.1,
                "compound": "MEDIUM", "tyre_life": 2, "stint": 1,
                "pit_in_time": np.nan, "pit_out_time": np.nan, "is_accurate": 1,
            },
        ]
    )
    prep = prepare_analysis_laps(df)
    comp = compute_compound_degradation(prep, min_clean_laps=6).set_index("compound")
    assert comp.loc["MEDIUM", "status"] == "OBSERVED"
    assert pd.isna(comp.loc["MEDIUM", "pooled_fc_deg_sec_per_lap"])


@pytest.mark.local_data
def test_bahrain_and_saudi_fixed_effects_degradation():
    """Issue 3: Verify positive significant fixed-effects slopes on Bahrain 2024 and Saudi 2025."""
    conn = get_connection(DEFAULT_DB_PATH)
    try:
        bah_id = get_race_id(conn, 2024, "Bahrain Grand Prix", "Race")
        sau_id = get_race_id(conn, 2025, "Saudi Arabian Grand Prix", "Race")
    finally:
        conn.close()

    bah_comp = compute_compound_degradation(
        prepare_analysis_laps(load_race_tables(bah_id, DEFAULT_DB_PATH)["laps"])
    ).set_index("compound")
    assert bah_comp.loc["SOFT", "pooled_fc_deg_sec_per_lap"] > bah_comp.loc["HARD", "pooled_fc_deg_sec_per_lap"]
    assert bah_comp.loc["HARD", "pooled_fc_r2"] > 0.60

    sau_comp = compute_compound_degradation(
        prepare_analysis_laps(load_race_tables(sau_id, DEFAULT_DB_PATH)["laps"])
    ).set_index("compound")
    assert sau_comp.loc["MEDIUM", "pooled_fc_deg_sec_per_lap"] > sau_comp.loc["HARD", "pooled_fc_deg_sec_per_lap"] > 0
    assert sau_comp.loc["HARD", "pooled_fc_p_value"] < 0.001


@pytest.mark.local_data
def test_practice_1_lap1_pit_out_attribution_fixed():
    """Issue 4: Practice 1 Lap-1 pit-out belongs on Lap 1, NOT misattributed to Lap 2."""
    conn = get_connection(DEFAULT_DB_PATH)
    try:
        fp1_id = get_race_id(conn, 2025, "Saudi Arabian Grand Prix", "Practice 1")
    finally:
        conn.close()
    assert fp1_id is not None

    laps = load_race_tables(fp1_id, DEFAULT_DB_PATH)["laps"]
    ver_l1 = laps[(laps["driver_code"] == "VER") & (laps["lap_number"] == 1)].iloc[0]
    ver_l2 = laps[(laps["driver_code"] == "VER") & (laps["lap_number"] == 2)].iloc[0]
    assert pd.notna(ver_l1["pit_out_time"])
    assert pd.isna(ver_l2["pit_out_time"])


@pytest.mark.local_data
def test_strategy_simulator_uses_empirical_race_defaults_and_guards_practice():
    """Issue 5: Simulator adapts defaults to Bahrain vs Saudi and never uses Practice slopes."""
    conn = get_connection(DEFAULT_DB_PATH)
    try:
        bah_id = get_race_id(conn, 2024, "Bahrain Grand Prix", "Race")
        sau_id = get_race_id(conn, 2025, "Saudi Arabian Grand Prix", "Race")
        fp1_id = get_race_id(conn, 2025, "Saudi Arabian Grand Prix", "Practice 1")
    finally:
        conn.close()

    t_bah = load_race_tables(bah_id, DEFAULT_DB_PATH)
    b_bah = extract_simulation_baseline(t_bah["laps"], t_bah["pit_stops"], "VER", session_type="Race")
    assert "empirical_race_regression" in b_bah["deg_sources"]["SOFT"]
    assert "empirical_race_regression" in b_bah["deg_sources"]["HARD"]
    assert b_bah["deg_sources"]["MEDIUM"] == "fallback_reference_default"

    t_sau = load_race_tables(sau_id, DEFAULT_DB_PATH)
    b_sau = extract_simulation_baseline(t_sau["laps"], t_sau["pit_stops"], "VER", session_type="Race")
    assert "empirical_race_regression" in b_sau["deg_sources"]["MEDIUM"]
    assert "empirical_race_regression" in b_sau["deg_sources"]["HARD"]
    # Jeddah HARD degradation (~0.023) must be lower than Bahrain HARD (~0.094)
    assert b_sau["compound_deg_rates_sec_per_lap"]["HARD"] < b_bah["compound_deg_rates_sec_per_lap"]["HARD"]

    t_fp1 = load_race_tables(fp1_id, DEFAULT_DB_PATH)
    b_fp1 = extract_simulation_baseline(t_fp1["laps"], t_fp1["pit_stops"], "VER", session_type="Practice 1")
    assert b_fp1["is_race_session"] is False
    assert all(src == "non_race_session_fallback" for src in b_fp1["deg_sources"].values())


def test_bounded_corner_exit_window_stops_before_next_braking():
    """Issue 6: Corner exit speed stops before subsequent braking event and uses <=1.8s window."""
    t0 = pd.Timestamp("2024-03-02T15:00:00+00:00")
    # Brake to apex at index 10 (t=2.5s, 80 km/h), accelerate to 140 km/h at t=3.25s,
    # then brake again at index 14 (t=3.5s) -> exit window must truncate before index 14!
    speeds = [220, 200, 180, 150, 120, 100, 85, 80, 95, 115, 140, 160, 180, 150, 110, 80, 90, 110, 130, 150]
    brakes = [0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    rows = []
    dist = 0.0
    for k, (spd, brk) in enumerate(zip(speeds, brakes)):
        dist += (spd / 3.6) * 0.25
        rows.append(
            {
                "driver_code": "VER",
                "lap_number": 2,
                "timestamp": (t0 + pd.Timedelta(seconds=0.25 * k)).isoformat(),
                "distance": dist,
                "speed": float(spd),
                "throttle": 0.0 if brk else 100.0,
                "brake": brk,
                "rpm": 10000.0,
                "gear": 4,
            }
        )
    kin = compute_lap_telemetry_kinematics(pd.DataFrame(rows))
    corners = detect_corner_events(kin, min_prominence_kmh=20.0, min_peak_distance_samples=5, exit_window_sec=1.8)
    assert len(corners) >= 1
    first = corners.iloc[0]
    assert first["exit_window_sec"] <= 1.8
    assert first["exit_speed_kmh"] < 180.0  # Did not bleed into late-straight peak before next corner


@pytest.mark.local_data
def test_bahrain_ver_l39_turn1_exit_speed():
    """Issue 6: Verify real VER L39 Bahrain Turn 1 exit speed is realistic (< 120 km/h)."""
    tel = load_race_tables(1, DEFAULT_DB_PATH)["telemetry"]
    v39 = compute_lap_telemetry_kinematics(tel[(tel["driver_code"] == "VER") & (tel["lap_number"] == 39)])
    bah_corners = detect_corner_events(v39)
    assert bah_corners.iloc[0]["exit_speed_kmh"] <= 120.0
