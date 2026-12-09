"""Page 5: Pit-Stop Strategy — Tyre Stint Timelines, Pit Stops, and Field Patterns."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard.utils import (
    COMPOUND_COLORS,
    get_active_context,
    page_banner,
    style_plotly_figure,
)
from src.strategy import (
    compare_strategy_patterns,
    compute_pit_stop_analysis,
    compute_stint_schedule,
    summarize_driver_strategies,
)


def render() -> None:
    ctx = get_active_context()
    prep = ctx["prepared_laps"]
    pit_stops_df = ctx["tables"]["pit_stops"]
    drv_a, drv_b = ctx["driver_a"], ctx["driver_b"]

    page_banner(
        f"Pit-Stop Strategy & Tyre Stints: {drv_a} vs. {drv_b} + Full Grid",
        "Stint lengths, compound transitions, pit-lane durations, net pit loss estimates, and field strategy comparison.",
    )

    if prep.empty:
        st.warning("No lap or stint data available.")
        return

    stints_all = compute_stint_schedule(prep, drivers=None)
    field_strat = summarize_driver_strategies(prep, pit_stops_df, drivers=None)
    pits_sel = compute_pit_stop_analysis(prep, pit_stops_df, drivers=[drv_a, drv_b])
    strat_sel = summarize_driver_strategies(prep, pit_stops_df, drivers=[drv_a, drv_b])
    patterns = compare_strategy_patterns(field_strat)

    # Order drivers from race winner / most laps & lowest total race time at the top
    driver_order = list(field_strat["driver_code"])[::-1]

    fig_stints = go.Figure()
    seen_compounds: set[str] = set()
    for _, row in stints_all.iterrows():
        comp = str(row["compound"]) if row["compound"] else "UNKNOWN"
        color = COMPOUND_COLORS.get(comp, "#94A3B8")
        show_legend = comp not in seen_compounds
        seen_compounds.add(comp)

        fig_stints.add_trace(
            go.Bar(
                x=[int(row["stint_length"])],
                y=[row["driver_code"]],
                base=int(row["start_lap"]) - 1,
                orientation="h",
                name=comp,
                legendgroup=comp,
                showlegend=show_legend,
                marker=dict(color=color, line=dict(color="#0B0E14", width=1.4)),
                text=f"S{int(row['stint'])} {comp[0]} ({int(row['stint_length'])})",
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#0B0E14" if comp in {"HARD", "MEDIUM"} else "#FFFFFF", size=11),
                hovertemplate=(
                    f"<b>{row['driver_code']}</b> — Stint {int(row['stint'])} ({comp})<br>"
                    f"Laps {int(row['start_lap'])}–{int(row['end_lap'])} "
                    f"({int(row['stint_length'])} laps)<br>"
                    f"Tyre Life: {row['start_tyre_life']} → {row['end_tyre_life']}<extra></extra>"
                ),
            )
        )

    fig_stints.update_layout(
        barmode="stack",
        title="Full-Grid Tyre Stint Timeline (Ordered by Race Classification)",
        xaxis_title="Race Lap",
        yaxis_title="Driver",
        yaxis=dict(categoryorder="array", categoryarray=driver_order),
    )
    st.plotly_chart(style_plotly_figure(fig_stints, height=620), use_container_width=True)

    st.subheader(f"Selected Drivers Strategy Comparison ({drv_a} vs. {drv_b})")
    st.dataframe(strat_sel, use_container_width=True, hide_index=True)

    st.subheader(f"Pit-Stop Detail & Net Time Loss ({drv_a} & {drv_b})")
    st.dataframe(pits_sel, use_container_width=True, hide_index=True)

    col_pat, col_all = st.columns([1.0, 1.3])
    with col_pat:
        st.subheader("Strategy Families Across Grid")
        st.dataframe(patterns, use_container_width=True, hide_index=True)
    with col_all:
        st.subheader("All Drivers Strategy Summary")
        st.dataframe(field_strat, use_container_width=True, hide_index=True)


render()
