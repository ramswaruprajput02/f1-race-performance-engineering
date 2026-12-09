"""Stage 8 verification tests for the Race Strategy Simulator and Page 6 UI."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.database import DEFAULT_DB_PATH, load_race_tables
from src.strategy import (
    compare_simulated_strategies,
    extract_simulation_baseline,
    simulate_race_strategy,
    sweep_one_stop_window,
    sweep_two_stop_windows,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIM_PAGE = PROJECT_ROOT / "dashboard" / "pages" / "strategy_simulator.py"


def test_simulate_race_strategy_exact_arithmetic():
    """Verify lap-by-lap simulator equation against hand-calculated closed-form sum."""
    # 4 laps, 1 pit stop on lap 2 (SOFT laps 1-2, HARD laps 3-4)
    # base=90, offsets={SOFT:0, HARD:1}, deg={SOFT:0.2, HARD:0.1}, fuel=0.5, start=1.0, pit=20.0
    # Lap 1 (SOFT, age 1): 90 + 0 + 0 + 0.5*(3) + 1.0 + 0    = 92.5
    # Lap 2 (SOFT, age 2): 90 + 0 + 0.2 + 0.5*(2) + 0 + 20.0 = 111.2
    # Lap 3 (HARD, age 1): 90 + 1 + 0 + 0.5*(1) + 0 + 0      = 91.5
    # Lap 4 (HARD, age 2): 90 + 1 + 0.1 + 0.5*(0) + 0 + 0    = 91.1
    # Total = 386.3
    sim = simulate_race_strategy(
        total_laps=4,
        stint_compounds=["SOFT", "HARD"],
        pit_laps=[2],
        base_zero_fuel_soft_pace_sec=90.0,
        compound_offsets_sec={"SOFT": 0.0, "HARD": 1.0},
        compound_deg_rates={"SOFT": 0.2, "HARD": 0.1},
        pit_loss_sec=20.0,
        fuel_effect_sec_per_lap=0.5,
        start_lap_penalty_sec=1.0,
        initial_tyre_age=1,
    )
    assert sim["is_simulated"] is True
    assert sim["num_stops"] == 1
    assert sim["stint_lengths"] == "2-2"
    assert pytest.approx(sim["simulated_total_time_sec"], abs=1e-6) == 386.3


@pytest.mark.local_data
def test_bahrain_2024_two_stop_beats_one_stop_under_observed_deg():
    """Verify 2-stop outperforms 1-stop on high-degradation Bahrain 2024 parameters."""
    tables = load_race_tables(1, DEFAULT_DB_PATH)
    baseline = extract_simulation_baseline(tables["laps"], tables["pit_stops"], "VER")

    sweep_1 = sweep_one_stop_window(
        total_laps=baseline["total_laps"],
        compounds=("SOFT", "HARD"),
        base_zero_fuel_soft_pace_sec=baseline["base_zero_fuel_soft_pace_sec"],
        pit_loss_sec=baseline["default_pit_loss_sec"],
        start_lap_penalty_sec=baseline["start_lap_penalty_sec"],
    )
    sweep_2 = sweep_two_stop_windows(
        total_laps=baseline["total_laps"],
        compounds=("SOFT", "HARD", "SOFT"),
        base_zero_fuel_soft_pace_sec=baseline["base_zero_fuel_soft_pace_sec"],
        pit_loss_sec=baseline["default_pit_loss_sec"],
        start_lap_penalty_sec=baseline["start_lap_penalty_sec"],
        step=2,
    )
    best_1 = float(sweep_1["simulated_total_time_sec"].min())
    best_2 = float(sweep_2["simulated_total_time_sec"].min())
    assert best_2 < best_1, "2-stop must beat 1-stop under Bahrain tyre degradation"

    sim_actual = simulate_race_strategy(
        total_laps=baseline["total_laps"],
        stint_compounds=["SOFT", "HARD", "SOFT"],
        pit_laps=[17, 37],
        base_zero_fuel_soft_pace_sec=baseline["base_zero_fuel_soft_pace_sec"],
        pit_loss_sec=baseline["default_pit_loss_sec"],
        start_lap_penalty_sec=baseline["start_lap_penalty_sec"],
        initial_tyre_age=4,
    )
    comp = compare_simulated_strategies(
        [sim_actual],
        historical_total_time_sec=baseline["historical_total_race_time_sec"],
        historical_strategy=baseline["historical_strategy"],
        historical_pit_laps=baseline["historical_pit_laps"],
    )
    assert list(comp["record_type"]) == ["HISTORICAL ACTUAL", "SIMULATED PREDICTION"]
    # Calibrated median baseline should align within ~15s of full 5505s race time
    assert abs(float(comp.iloc[1]["delta_vs_historical_sec"])) < 15.0


@pytest.mark.local_data
def test_strategy_simulator_page_renders_interactively():
    """Verify Page 6 Strategy Simulator renders with zero exceptions via AppTest."""
    at = AppTest.from_file(str(SIM_PAGE), default_timeout=30)
    at.session_state["race_id"] = 1
    at.session_state["driver_a"] = "VER"
    at.session_state["driver_b"] = "LEC"
    at.session_state["fuel_effect_sec_per_lap"] = 0.055
    at.run()
    assert not at.exception, f"Strategy simulator page raised exception: {at.exception}"
    metric_labels = [m.label for m in at.metric]
    assert "Custom 1-Stop (Sim)" in metric_labels
    assert "Custom 2-Stop (Sim)" in metric_labels
