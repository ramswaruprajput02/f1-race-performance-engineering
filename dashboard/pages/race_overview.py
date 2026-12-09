"""Page 1: Race Overview — Session Metadata, Drivers, Weather, and Validation Status."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.utils import (
    cached_validation_summary,
    get_active_context,
    page_banner,
    style_plotly_figure,
)
from src.analysis import summarize_weather_conditions
from src.database import DEFAULT_DB_PATH


def render() -> None:
    ctx = get_active_context()
    tables = ctx["tables"]
    race_df = tables["race"]
    drivers_df = tables["drivers"]
    laps_df = tables["laps"]
    weather_df = tables["weather"]
    import_log_df = tables["import_log"]

    if race_df.empty:
        st.warning("No race data found in the database. Use the sidebar importer to fetch a race.")
        return

    race = race_df.iloc[0]
    page_banner(
        f"{int(race['season'])} {race['grand_prix']} — {race['session_type']}",
        f"Circuit: {race['circuit']} | Source: {race['data_source']} | Session Date: {race['session_date']}",
    )

    val = cached_validation_summary(ctx["race_id"], str(DEFAULT_DB_PATH))
    counts = val["checks"]["database_record_counts"]
    weather_sum = summarize_weather_conditions(weather_df)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Dataset Status", val["overall_status"])
    c2.metric("Participating Drivers", counts["drivers"])
    c3.metric("Total Laps Stored", f"{counts['laps']:,}")
    c4.metric("Telemetry Samples", f"{counts['telemetry']:,}")
    c5.metric("Pit Stops Logged", counts["pit_stops"])

    st.subheader("Track & Weather Conditions")
    if weather_sum.get("available"):
        w1, w2, w3, w4, w5 = st.columns(5)
        w1.metric("Air Temp (Mean)", f"{weather_sum['air_temp_mean_c']} °C")
        w2.metric(
            "Track Temp (Start → End)",
            f"{weather_sum['track_temp_start_c']} → {weather_sum['track_temp_end_c']} °C",
            delta=f"{weather_sum['track_temp_delta_c']} °C",
        )
        w3.metric("Humidity (Mean)", f"{weather_sum['humidity_mean_pct']} %")
        w4.metric("Wind Speed (Mean)", f"{weather_sum['wind_speed_mean_ms']} m/s")
        w5.metric("Rainfall", "Wet" if weather_sum["rainfall_detected"] else "Dry (0.0)")

        w_plot = weather_df.copy()
        w_plot["ts"] = pd.to_datetime(w_plot["timestamp"], format="ISO8601", utc=True, errors="coerce")
        fig_w = go.Figure()
        fig_w.add_trace(
            go.Scatter(
                x=w_plot["ts"],
                y=w_plot["track_temperature"],
                mode="lines",
                name="Track Temp (°C)",
                line=dict(color="#FF6B35", width=2.5),
            )
        )
        fig_w.add_trace(
            go.Scatter(
                x=w_plot["ts"],
                y=w_plot["air_temperature"],
                mode="lines",
                name="Air Temp (°C)",
                line=dict(color="#38BDF8", width=2),
            )
        )
        fig_w.update_layout(
            title="Ambient & Track Surface Temperature Evolution",
            xaxis_title="UTC Timestamp",
            yaxis_title="Temperature (°C)",
        )
        st.plotly_chart(style_plotly_figure(fig_w, height=320), use_container_width=True)
    else:
        st.info("No weather telemetry available for this session.")

    col_left, col_right = st.columns([1.25, 1.0])
    with col_left:
        st.subheader("Entry List & Teams")
        tel_drivers = set(tables["telemetry"]["driver_code"].unique()) if not tables["telemetry"].empty else set()
        lap_counts = laps_df.groupby("driver_code")["lap_number"].count().to_dict()
        display_drivers = drivers_df[["driver_number", "driver_code", "driver_name", "team_name"]].copy()
        display_drivers["laps_recorded"] = display_drivers["driver_code"].map(lap_counts).fillna(0).astype(int)
        display_drivers["telemetry_stored"] = display_drivers["driver_code"].isin(tel_drivers)
        st.dataframe(display_drivers, use_container_width=True, hide_index=True)

    with col_right:
        st.subheader("Data Validation & Integrity Audit")
        checks = val["checks"]
        audit_rows = [
            {"Check": "Missing Lap Times", "Result": f"{checks['missing_lap_times']['count']} / {checks['missing_lap_times']['total_laps']}"},
            {"Check": "Duplicate Lap Records", "Result": "PASS (0)" if checks["duplicate_lap_records"]["passed"] else "FAIL"},
            {"Check": "Missing Driver IDs", "Result": "PASS (0)" if checks["missing_driver_identification"]["passed"] else "FAIL"},
            {"Check": "Tyre Compounds Present", "Result": ", ".join(checks["tyre_compound_info"]["compounds_present"])},
            {"Check": "Compound Coverage", "Result": f"{checks['tyre_compound_info']['coverage_pct']}%"},
            {"Check": "Lap Sequence Integrity", "Result": "PASS" if checks["lap_numbering"]["passed"] else "FAIL"},
            {"Check": "Telemetry Physics Bounds", "Result": "PASS" if checks["telemetry_bounds"]["passed"] else "FAIL"},
            {"Check": "Telemetry Drivers", "Result": ", ".join(checks["telemetry_bounds"].get("drivers_with_telemetry", [])) or "None"},
        ]
        st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)

        st.subheader("Database Import Audit Log")
        if not import_log_df.empty:
            st.dataframe(
                import_log_df[["log_id", "import_date", "source", "records_imported", "import_status"]],
                use_container_width=True,
                hide_index=True,
            )


render()
