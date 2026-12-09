"""Stage 5 verification tests for lap-time performance and tyre degradation analysis."""

import numpy as np
import pandas as pd
import pytest

from src.analysis import (
    compute_compound_degradation,
    compute_driver_lap_summary,
    compute_sector_comparison,
    compute_stint_degradation,
    get_tyre_degradation_engineering_notes,
    prepare_analysis_laps,
    run_race_analysis,
)
from src.database import DEFAULT_DB_PATH, get_connection, get_race_id


def test_fuel_correction_recovers_exact_synthetic_tyre_slope():
    """Verify fuel-load correction isolates true tyre degradation slope from fuel burn."""
    # Suppose total_laps = 10, fuel_effect = 0.05 s/lap, true tyre deg = 0.12 s/lap,
    # zero-fuel fresh-tyre baseline = 90.0 s.
    rows = []
    for lap in range(1, 11):
        tyre_life = lap
        true_tyre_loss = 0.12 * tyre_life
        fuel_penalty = 0.05 * (10 - lap)
        raw_time = 90.0 + true_tyre_loss + fuel_penalty
        rows.append(
            {
                "driver_code": "VER",
                "driver_name": "Max Verstappen",
                "team_name": "Red Bull Racing",
                "lap_number": lap,
                "lap_time": raw_time,
                "sector_1_time": raw_time * 0.32,
                "sector_2_time": raw_time * 0.43,
                "sector_3_time": raw_time * 0.25,
                "compound": "SOFT",
                "tyre_life": tyre_life,
                "stint": 1,
                "pit_in_time": np.nan,
                "pit_out_time": np.nan,
                "is_accurate": 1 if lap > 1 else 0,
            }
        )
    raw_df = pd.DataFrame(rows)
    prep = prepare_analysis_laps(raw_df, fuel_effect_sec_per_lap=0.05)
    stints = compute_stint_degradation(prep, drivers=["VER"], min_clean_laps=4)

    assert len(stints) == 1
    row = stints.iloc[0]
    # Raw slope = 0.12 - 0.05 = 0.07 s/lap; fuel-corrected slope = 0.12 s/lap
    assert pytest.approx(row["raw_deg_sec_per_lap"], abs=1e-5) == 0.07
    assert pytest.approx(row["fuel_corrected_deg_sec_per_lap"], abs=1e-5) == 0.12
    assert pytest.approx(row["fuel_corrected_r2"], abs=1e-5) == 1.0


def test_outlier_filter_excludes_sc_or_traffic_laps():
    """Verify slow SC/traffic outliers are flagged and excluded from clean pace."""
    laps = pd.DataFrame(
        [
            {
                "driver_code": "VER", "driver_name": "Max", "team_name": "RBR",
                "lap_number": i, "lap_time": 130.0 if i == 5 else 95.0,
                "sector_1_time": 30.0, "sector_2_time": 40.0, "sector_3_time": 25.0,
                "compound": "HARD", "tyre_life": i, "stint": 1,
                "pit_in_time": np.nan, "pit_out_time": np.nan, "is_accurate": 1,
            }
            for i in range(1, 8)
        ]
    )
    prep = prepare_analysis_laps(laps)
    lap5 = prep[prep["lap_number"] == 5].iloc[0]
    assert bool(lap5["is_clean_pace"]) is False
    assert lap5["exclusion_reason"] == "sc_vsc_or_traffic_outlier"


@pytest.mark.local_data
def test_real_bahrain_2024_analysis_ver_vs_lec():
    """Verify Stage 5 Module A and Module B metrics on real 2024 Bahrain GP DB."""
    conn = get_connection(DEFAULT_DB_PATH)
    try:
        race_id = get_race_id(conn, 2024, "Bahrain Grand Prix", "Race")
    finally:
        conn.close()
    assert race_id is not None

    res = run_race_analysis(race_id=race_id, drivers=("VER", "LEC"), save_outputs=False)
    summary = res["driver_summary"]
    assert list(summary["driver_code"]) == ["VER", "LEC"]

    ver = summary[summary["driver_code"] == "VER"].iloc[0]
    lec = summary[summary["driver_code"] == "LEC"].iloc[0]
    assert ver["clean_laps"] == 52
    assert lec["clean_laps"] == 52
    assert pytest.approx(ver["fastest_lap_time"], abs=1e-3) == 92.608
    assert ver["avg_lap_time_clean"] < lec["avg_lap_time_clean"]

    # Sector 2 had the largest gap between VER and LEC
    delta = res["sector_comparison"]["pairwise_delta"]
    assert delta["s2_mean_delta_sec"] > delta["s1_mean_delta_sec"]
    assert delta["s2_mean_delta_sec"] > delta["s3_mean_delta_sec"]

    # Compound summary: SOFT and HARD observed, MEDIUM explicitly NOT_USED_IN_SESSION
    comp = res["compound_degradation"].set_index("compound")
    assert comp.loc["SOFT", "status"] == "OBSERVED"
    assert comp.loc["HARD", "status"] == "OBSERVED"
    assert comp.loc["MEDIUM", "status"] == "NOT_USED_IN_SESSION"
    assert comp.loc["SOFT", "pooled_fc_deg_sec_per_lap"] > comp.loc["HARD", "pooled_fc_deg_sec_per_lap"]

    # Engineering disclaimer present
    notes = get_tyre_degradation_engineering_notes()
    assert any("NOT identical to physical rubber tread wear" in n for n in notes)
