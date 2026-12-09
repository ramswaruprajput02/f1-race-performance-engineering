"""Shared styling, color palettes, and cached SQLite loaders for the Streamlit dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import (
    DEFAULT_FUEL_EFFECT_SEC_PER_LAP,
    prepare_analysis_laps,
)
from src.database import DEFAULT_DB_PATH, list_races, load_race_tables
from src.validate_data import validate_race_data

# Pirelli tyre compound colors
COMPOUND_COLORS = {
    "SOFT": "#FF3333",
    "MEDIUM": "#FFD12E",
    "HARD": "#F2F4F7",
    "INTERMEDIATE": "#39B54A",
    "WET": "#0090FF",
    "UNKNOWN": "#8A94A6",
}

# Distinct driver comparison palette (fallback when team color not mapped)
TEAM_COLORS = {
    "Red Bull Racing": "#3671C6",
    "Ferrari": "#E8002D",
    "Mercedes": "#27F4D2",
    "McLaren": "#FF8000",
    "Aston Martin": "#229971",
    "Alpine": "#0093CC",
    "Williams": "#64C4FF",
    "RB": "#6692FF",
    "Kick Sauber": "#52E252",
    "Haas F1 Team": "#B6BABD",
}

MOTORSPORT_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    .f1-header-bar {
        border-left: 4px solid #E10600;
        padding: 0.35rem 0.9rem;
        background: linear-gradient(90deg, rgba(225,6,0,0.14) 0%, rgba(20,25,35,0.6) 100%);
        border-radius: 0 6px 6px 0;
        margin-bottom: 1rem;
    }
    .f1-header-bar h1 {
        margin: 0;
        font-size: 1.65rem;
        letter-spacing: 0.02em;
        color: #F8FAFC;
    }
    .f1-header-bar p {
        margin: 0.2rem 0 0 0;
        font-size: 0.9rem;
        color: #94A3B8;
    }
    div[data-testid="stMetric"] {
        background-color: #141923;
        border: 1px solid #242C3D;
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
</style>
"""


def inject_motorsport_css() -> None:
    """Apply dark motorsport pit-wall styling to the current page."""
    st.markdown(MOTORSPORT_CSS, unsafe_allow_html=True)


def page_banner(title: str, subtitle: str) -> None:
    """Render a consistent F1 pit-wall styled header banner."""
    st.markdown(
        f"""
        <div class="f1-header-bar">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(fig: go.Figure, height: int = 440) -> go.Figure:
    """Apply unified dark motorsport layout, gridlines, and typography to Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B0E14",
        plot_bgcolor="#111622",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=55, r=25, t=55, b=45),
        legend=dict(
            bgcolor="rgba(20,25,35,0.8)",
            bordercolor="#242C3D",
            borderwidth=1,
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor="#1E2636", zerolinecolor="#2D3748")
    fig.update_yaxes(gridcolor="#1E2636", zerolinecolor="#2D3748")
    return fig


def get_driver_color(driver_code: str, drivers_df: pd.DataFrame, fallback: str = "#38BDF8") -> str:
    """Resolve team color for a driver code, with clean contrast fallback."""
    if drivers_df is not None and not drivers_df.empty:
        match = drivers_df[drivers_df["driver_code"] == driver_code]
        if not match.empty:
            team = match.iloc[0].get("team_name")
            if team in TEAM_COLORS:
                return TEAM_COLORS[team]
    return fallback


@st.cache_data(show_spinner=False)
def cached_list_races(db_path_str: str = str(DEFAULT_DB_PATH)) -> pd.DataFrame:
    """Return available races in SQLite."""
    return list_races(db_path_str)


@st.cache_data(show_spinner=False)
def cached_load_race(race_id: int, db_path_str: str = str(DEFAULT_DB_PATH)) -> dict:
    """Load all race tables from SQLite for the selected race_id."""
    return load_race_tables(race_id=race_id, db_path=db_path_str)


@st.cache_data(show_spinner=False)
def cached_validation_summary(race_id: int, db_path_str: str = str(DEFAULT_DB_PATH)) -> dict:
    """Compute Stage 4 validation summary for the selected race."""
    return validate_race_data(race_id=race_id, db_path=db_path_str, save_summary=False)


def get_active_context() -> dict:
    """Retrieve the active race_id, selected drivers, fuel parameter, and tables."""
    race_id = int(st.session_state.get("race_id", 1))
    tables = cached_load_race(race_id, str(DEFAULT_DB_PATH))
    fuel_eff = float(st.session_state.get("fuel_effect_sec_per_lap", DEFAULT_FUEL_EFFECT_SEC_PER_LAP))
    driver_a = str(st.session_state.get("driver_a", "VER"))
    driver_b = str(st.session_state.get("driver_b", "LEC"))

    prepared_laps = prepare_analysis_laps(tables["laps"], fuel_effect_sec_per_lap=fuel_eff)
    return {
        "race_id": race_id,
        "driver_a": driver_a,
        "driver_b": driver_b,
        "fuel_effect": fuel_eff,
        "tables": tables,
        "prepared_laps": prepared_laps,
    }
