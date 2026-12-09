"""Page 2: Lap-Time Analysis — Pace Progression, Sector Splits, and Driver Comparison."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard.utils import (
    COMPOUND_COLORS,
    get_active_context,
    get_driver_color,
    page_banner,
    style_plotly_figure,
)
from src.analysis import (
    compute_driver_lap_summary,
    compute_lap_progression,
    compute_sector_comparison,
)


def render() -> None:
    ctx = get_active_context()
    prep = ctx["prepared_laps"]
    drivers_df = ctx["tables"]["drivers"]
    drv_a, drv_b = ctx["driver_a"], ctx["driver_b"]

    page_banner(
        f"Lap-Time Analysis: {drv_a} vs. {drv_b}",
        "Representative race pace, fuel-load normalization, sector deltas, and lap-by-lap gap progression.",
    )

    if prep.empty:
        st.warning("No lap timing records available for this race.")
        return

    opt1, opt2, opt3 = st.columns(3)
    with opt1:
        clean_only = st.checkbox("Show clean representative laps only", value=True)
    with opt2:
        use_fuel_corrected = st.checkbox("Apply fuel-load correction", value=False)
    with opt3:
        show_rolling = st.checkbox("Overlay 5-lap rolling median", value=True)

    summary_df = compute_driver_lap_summary(prep, drivers=[drv_a, drv_b])
    if len(summary_df) >= 2:
        r_a = summary_df[summary_df["driver_code"] == drv_a].iloc[0]
        r_b = summary_df[summary_df["driver_code"] == drv_b].iloc[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            f"{drv_a} Clean Mean Lap",
            f"{r_a['avg_lap_time_clean']:.3f} s",
            delta=f"{r_a['avg_lap_time_clean'] - r_b['avg_lap_time_clean']:+.3f} s vs {drv_b}",
            delta_color="inverse",
        )
        k2.metric(
            f"{drv_b} Clean Mean Lap",
            f"{r_b['avg_lap_time_clean']:.3f} s",
            delta=f"{r_b['avg_lap_time_clean'] - r_a['avg_lap_time_clean']:+.3f} s vs {drv_a}",
            delta_color="inverse",
        )
        k3.metric(
            f"{drv_a} Fastest Lap",
            f"{r_a['fastest_lap_time']:.3f} s",
            delta=f"Lap {int(r_a['fastest_lap_number'])} ({r_a['fastest_lap_compound']})",
            delta_color="off",
        )
        k4.metric(
            f"{drv_b} Fastest Lap",
            f"{r_b['fastest_lap_time']:.3f} s",
            delta=f"Lap {int(r_b['fastest_lap_number'])} ({r_b['fastest_lap_compound']})",
            delta_color="off",
        )

    # Lap-time vs lap-number chart
    y_col = "fuel_corrected_lap_time" if use_fuel_corrected else "lap_time"
    y_label = "Fuel-Corrected Lap Time (s)" if use_fuel_corrected else "Lap Time (s)"

    fig_laps = go.Figure()
    for drv, fallback_col in [(drv_a, "#3671C6"), (drv_b, "#E8002D")]:
        sub = prep[prep["driver_code"] == drv].copy()
        if clean_only:
            sub = sub[sub["is_clean_pace"]]
        sub = sub.dropna(subset=[y_col])
        color = get_driver_color(drv, drivers_df, fallback_col)

        marker_colors = [COMPOUND_COLORS.get(str(c), "#94A3B8") for c in sub["compound"]]
        fig_laps.add_trace(
            go.Scatter(
                x=sub["lap_number"],
                y=sub[y_col],
                mode="lines+markers",
                name=f"{drv} ({'Clean' if clean_only else 'All'})",
                line=dict(color=color, width=2),
                marker=dict(color=marker_colors, size=7, line=dict(color=color, width=1.2)),
                customdata=sub[["compound", "tyre_life", "stint", "exclusion_reason"]],
                hovertemplate=(
                    f"<b>{drv}</b> Lap %{{x}}<br>"
                    f"{y_label}: %{{y:.3f}} s<br>"
                    "Compound: %{customdata[0]} (Age %{customdata[1]})<br>"
                    "Stint %{customdata[2]} | Flag: %{customdata[3]}<extra></extra>"
                ),
            )
        )

        if show_rolling and not use_fuel_corrected:
            roll_sub = prep[(prep["driver_code"] == drv) & prep["rolling_5_clean_median"].notna()]
            fig_laps.add_trace(
                go.Scatter(
                    x=roll_sub["lap_number"],
                    y=roll_sub["rolling_5_clean_median"],
                    mode="lines",
                    name=f"{drv} 5-Lap Median",
                    line=dict(color=color, width=1.6, dash="dot"),
                )
            )

    fig_laps.update_layout(
        title=f"{y_label} vs. Lap Number (Marker fill = Pirelli Compound)",
        xaxis_title="Lap Number",
        yaxis_title=y_label,
    )
    st.plotly_chart(style_plotly_figure(fig_laps, height=450), use_container_width=True)

    col_gap, col_sec = st.columns(2)
    with col_gap:
        prog = compute_lap_progression(prep, drv_a, drv_b)
        fig_gap = go.Figure()
        fig_gap.add_trace(
            go.Scatter(
                x=prog["lap_number"],
                y=prog["cumulative_gap_b_minus_a"],
                mode="lines",
                fill="tozeroy",
                name=f"Cumulative Gap ({drv_b} − {drv_a})",
                line=dict(color="#F59E0B", width=2.4),
            )
        )
        fig_gap.update_layout(
            title=f"Cumulative Race Time Gap ({drv_b} − {drv_a})",
            xaxis_title="Lap Number",
            yaxis_title="Cumulative Gap (seconds, + means A ahead)",
        )
        st.plotly_chart(style_plotly_figure(fig_gap, height=370), use_container_width=True)

    with col_sec:
        sec_res = compute_sector_comparison(prep, drivers=[drv_a, drv_b])
        sec_df = sec_res["per_driver"]
        fig_sec = go.Figure()
        if not sec_df.empty and drv_a in sec_df["driver_code"].values and drv_b in sec_df["driver_code"].values:
            ra = sec_df[sec_df["driver_code"] == drv_a].iloc[0]
            rb = sec_df[sec_df["driver_code"] == drv_b].iloc[0]
            sectors = ["Sector 1", "Sector 2", "Sector 3"]
            mean_deltas = [rb["s1_mean"] - ra["s1_mean"], rb["s2_mean"] - ra["s2_mean"], rb["s3_mean"] - ra["s3_mean"]]
            best_deltas = [rb["s1_best"] - ra["s1_best"], rb["s2_best"] - ra["s2_best"], rb["s3_best"] - ra["s3_best"]]
            fig_sec.add_trace(go.Bar(name="Mean Delta (clean)", x=sectors, y=mean_deltas, marker_color="#38BDF8"))
            fig_sec.add_trace(go.Bar(name="Best Sector Delta", x=sectors, y=best_deltas, marker_color="#E10600"))
        fig_sec.update_layout(
            barmode="group",
            title=f"Sector Time Delta ({drv_b} − {drv_a}, + = {drv_a} faster)",
            xaxis_title="Track Sector",
            yaxis_title="Time Delta (s)",
        )
        st.plotly_chart(style_plotly_figure(fig_sec, height=370), use_container_width=True)

    st.subheader("Driver Pace & Consistency Summary")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.subheader("Sector Comparison Table")
    st.dataframe(sec_res["per_driver"], use_container_width=True, hide_index=True)


render()
