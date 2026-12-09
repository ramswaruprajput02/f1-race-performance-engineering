"""Stage 7 verification tests for the Streamlit multi-page motorsport dashboard."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_APP = PROJECT_ROOT / "dashboard" / "app.py"
PAGES_DIR = PROJECT_ROOT / "dashboard" / "pages"

PAGE_FILES = [
    "race_overview.py",
    "lap_time_analysis.py",
    "tyre_degradation.py",
    "telemetry_page.py",
    "pit_stop_strategy.py",
    "strategy_simulator.py",
    "engineering_report.py",
]


def test_dashboard_files_exist():
    """Verify dashboard/app.py and all 7 page modules exist."""
    assert DASHBOARD_APP.is_file()
    for fname in PAGE_FILES:
        assert (PAGES_DIR / fname).is_file(), f"Missing page module: {fname}"


@pytest.mark.local_data
def test_app_entrypoint_renders_cleanly():
    """Verify dashboard/app.py runs cleanly via Streamlit AppTest on 2024 Bahrain GP."""
    at = AppTest.from_file(str(DASHBOARD_APP), default_timeout=30)
    at.run()
    assert not at.exception, f"AppTest raised exception: {at.exception}"
    # Verify key metrics from Race Overview appear
    metric_labels = [m.label for m in at.metric]
    assert "Dataset Status" in metric_labels
    assert "Participating Drivers" in metric_labels


@pytest.mark.local_data
@pytest.mark.parametrize("page_name", PAGE_FILES)
def test_individual_dashboard_pages_render_without_error(page_name: str):
    """Verify every dashboard page module runs cleanly with default Bahrain 2024 context."""
    at = AppTest.from_file(str(PAGES_DIR / page_name), default_timeout=30)
    at.session_state["race_id"] = 1
    at.session_state["driver_a"] = "VER"
    at.session_state["driver_b"] = "LEC"
    at.session_state["fuel_effect_sec_per_lap"] = 0.055
    at.run()
    assert not at.exception, f"Page {page_name} raised exception: {at.exception}"


@pytest.mark.parametrize("page_name", PAGE_FILES)
def test_individual_dashboard_pages_empty_state_ci_safe(page_name: str):
    """Verify every dashboard page handles empty/missing race_id cleanly without private DB."""
    at = AppTest.from_file(str(PAGES_DIR / page_name), default_timeout=30)
    at.session_state["race_id"] = 999999
    at.run()
    assert not at.exception, f"Empty-state crash on {page_name}: {at.exception}"
