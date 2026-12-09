"""Page 3: Tyre Degradation — Compound Behavior & Stint Linear Regressions."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard.utils import (
    COMPOUND_COLORS,
    get_active_context,
    page_banner,
    style_plotly_figure,
)
from src.analysis import (
    compute_compound_degradation,
    compute_stint_degradation,
    get_tyre_degradation_engineering_notes,
)


def render() -> None:
    ctx = get_active_context()
    prep = ctx["prepared_laps"]
    drv_a, drv_b = ctx["driver_a"], ctx["driver_b"]

    page_banner(
        f"Tyre Degradation Analysis: {drv_a} & {drv_b} + Full Field",
        f"Fuel-corrected degradation rates (fuel sensitivity = {ctx['fuel_effect']:.3f} s/lap), compound curves, and stint regressions.",
    )

    if prep.empty:
        st.warning("No lap data available.")
        return

    stint_deg = compute_stint_degradation(prep, drivers=[drv_a, drv_b])
    comp_deg = compute_compound_degradation(prep)

    use_fc = st.checkbox(
        "Use fuel-corrected lap times for stint regression plots (Recommended)",
        value=True,
    )
    y_col = "fuel_corrected_lap_time" if use_fc else "lap_time"
    slope_col = "fuel_corrected_deg_sec_per_lap" if use_fc else "raw_deg_sec_per_lap"

    # Plot 1: Tyre age vs lap time for selected drivers with linear regression lines
    clean_sel = prep[prep["is_clean_pace"] & prep["driver_code"].isin([drv_a, drv_b])].dropna(
        subset=["tyre_life", y_col, "stint"]
    )

    fig_stint = go.Figure()
    for (drv, stint_n), grp in clean_sel.groupby(["driver_code", "stint"]):
        comp = str(grp["compound"].iloc[0])
        color = COMPOUND_COLORS.get(comp, "#94A3B8")
        dash = "solid" if drv == drv_a else "dash"
        symbol = "circle" if drv == drv_a else "diamond"

        fig_stint.add_trace(
            go.Scatter(
                x=grp["tyre_life"],
                y=grp[y_col],
                mode="markers",
                name=f"{drv} S{int(stint_n)} ({comp})",
                marker=dict(color=color, size=8, symbol=symbol, line=dict(color="#0B0E14", width=1)),
            )
        )

        # Overlay linear fit from compute_stint_degradation
        fit_row = stint_deg[(stint_deg["driver_code"] == drv) & (stint_deg["stint"] == int(stint_n))]
        if not fit_row.empty and fit_row.iloc[0]["regression_status"] == "OK":
            x_vals = grp["tyre_life"].to_numpy(dtype=float)
            y_vals = grp[y_col].to_numpy(dtype=float)
            m, b = np.polyfit(x_vals, y_vals, 1)
            x_line = np.linspace(x_vals.min(), x_vals.max(), 20)
            fig_stint.add_trace(
                go.Scatter(
                    x=x_line,
                    y=m * x_line + b,
                    mode="lines",
                    name=f"{drv} S{int(stint_n)} fit ({m:+.3f} s/lap)",
                    line=dict(color=color, width=2, dash=dash),
                    showlegend=True,
                )
            )

    fig_stint.update_layout(
        title=f"{'Fuel-Corrected' if use_fc else 'Raw'} Lap Time vs. Tyre Age by Stint ({drv_a} vs. {drv_b})",
        xaxis_title="Tyre Age (Laps)",
        yaxis_title=f"{'Fuel-Corrected ' if use_fc else ''}Lap Time (s)",
    )
    st.plotly_chart(style_plotly_figure(fig_stint, height=460), use_container_width=True)

    # Plot 2: Pooled compound comparison across all drivers (within-stint centered)
    col_comp_chart, col_comp_tbl = st.columns([1.2, 1.0])
    with col_comp_chart:
        clean_all = prep[prep["is_clean_pace"]].dropna(
            subset=["compound", "stint", "tyre_life", "fuel_corrected_lap_time"]
        ).copy()
        clean_all = clean_all.sort_values(["driver_code", "stint", "tyre_life"])
        if not clean_all.empty:
            base_map = (
                clean_all.groupby(["driver_code", "stint"])["fuel_corrected_lap_time"]
                .apply(lambda s: s.iloc[:2].mean())
                .to_dict()
            )
            clean_all["stint_pace_delta"] = [
                r["fuel_corrected_lap_time"] - base_map[(r["driver_code"], r["stint"])]
                for _, r in clean_all.iterrows()
            ]

        fig_comp = go.Figure()
        for comp in clean_all["compound"].dropna().unique():
            sub_c = clean_all[clean_all["compound"] == comp]
            med_by_age = sub_c.groupby("tyre_life", as_index=False)["stint_pace_delta"].median()
            color = COMPOUND_COLORS.get(str(comp), "#94A3B8")
            fig_comp.add_trace(
                go.Scatter(
                    x=med_by_age["tyre_life"],
                    y=med_by_age["stint_pace_delta"],
                    mode="lines+markers",
                    name=f"{comp} (Field Median)",
                    line=dict(color=color, width=2.8),
                    marker=dict(size=6),
                )
            )

        fig_comp.update_layout(
            title="Full-Field Compound Degradation Curve (Within-Stint Centered, Fuel-Corrected)",
            xaxis_title="Tyre Age (Laps)",
            yaxis_title="Pace Loss vs. Fresh-Stint Baseline (s)",
        )
        st.plotly_chart(style_plotly_figure(fig_comp, height=380), use_container_width=True)

    with col_comp_tbl:
        st.subheader("Compound Summary Table")
        st.dataframe(comp_deg, use_container_width=True, hide_index=True)

    st.subheader(f"Stint-Level Linear Regression Table ({drv_a} & {drv_b})")
    st.dataframe(stint_deg, use_container_width=True, hide_index=True)

    with st.expander("Engineering Notes: Why Lap-Time Deterioration ≠ Physical Tyre Wear", expanded=True):
        for note in get_tyre_degradation_engineering_notes():
            st.markdown(f"- {note}")


render()
