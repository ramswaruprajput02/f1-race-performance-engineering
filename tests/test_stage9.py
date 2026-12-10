"""Stage 9 verification tests for technical report PDF and engineering figures."""

from pathlib import Path

import pytest

from src.report_generator import (
    DEFAULT_FIGURES_DIR,
    DEFAULT_REPORT_PATH,
    generate_technical_report,
)

EXPECTED_FIGURES = [
    "fig1_lap_time_progression.png",
    "fig2_sector_comparison.png",
    "fig3_tyre_degradation.png",
    "fig4_telemetry_trace.png",
    "fig5_pit_stint_gantt.png",
    "fig6_strategy_simulation.png",
]


@pytest.mark.local_data
def test_report_generation_produces_valid_pdf_and_figures(tmp_path: Path):
    """Verify report generator produces all 6 figures and a non-empty valid PDF."""
    out_pdf = tmp_path / "test_report.pdf"
    out_figs = tmp_path / "figs"
    generated = generate_technical_report(
        race_id=1,
        driver_a="VER",
        driver_b="LEC",
        output_pdf=out_pdf,
        figures_dir=out_figs,
    )
    assert generated.is_file()
    raw = generated.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert len(raw) > 200_000

    for fname in EXPECTED_FIGURES:
        fpath = out_figs / fname
        assert fpath.is_file(), f"Missing generated figure: {fname}"
        assert fpath.stat().st_size > 10_000


@pytest.mark.local_data
def test_default_technical_report_and_figures_exist():
    """Verify reports/F1_Technical_Report.pdf and reports/figures/* exist."""
    assert DEFAULT_REPORT_PATH.is_file()
    assert DEFAULT_REPORT_PATH.read_bytes().startswith(b"%PDF-")
    for fname in EXPECTED_FIGURES:
        assert (DEFAULT_FIGURES_DIR / fname).is_file()
