"""Page 6: Interactive Race Strategy Simulator (Stage 8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.utils import get_active_context, page_banner, style_plotly_figure
from src.strategy import (
    compare_simulated_strategies,
    extract_simulation_baseline,
    simulate_race_strategy,
    sweep_one_stop_window,
    sweep_two_stop_windows,
)

COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]


def render() -> None:
    ctx = get_active_context()
    prep = ctx["prepared_laps"]
    race_df = ctx["tables"]["race"]
    pit_stops_df = ctx["tables"]["pit_stops"]
    drivers_df = ctx["tables"]["drivers"]

    page_banner(
        "Race Strategy Simulator (1-Stop vs. 2-Stop)",
        "Deterministic lap-by-lap strategy model comparing simulated predictions against historical race results.",
    )

    if prep.empty:
        st.warning("No race data loaded in database.")
        return

    sess_type = str(race_df.iloc[0]["session_type"]) if not race_df.empty else "Race"
    if not race_df.empty and sess_type.lower() not in {"race", "sprint"}:
        st.warning(
            f"Active session is **{sess_type}**, not a Race. Strategy simulation assumes "
            "continuous race fuel burn and stint progression, which do not apply to Practice/Qualifying run plans. "
            "Using generic reference degradation defaults rather than Practice run slopes."
        )

    st.info(
        "**Model vs. Reality Notice:** All simulated times below are **deterministic predictions** "
        "based on constant fuel burn and linear tyre degradation per compound, without Safety Cars, "
        "traffic, or pit-exit undercut interactions. They are explicitly labeled `SIMULATED PREDICTION` "
        "to distinguish them from `HISTORICAL ACTUAL` race results."
    )

    codes = sorted(str(c) for c in drivers_df["driver_code"].dropna().unique())
    default_drv = ctx["driver_a"] if ctx["driver_a"] in codes else codes[0]
    sim_driver = st.selectbox("Select Driver to Simulate", codes, index=codes.index(default_drv))

    baseline = extract_simulation_baseline(
        prep,
        pit_stops_df,
        driver_code=sim_driver,
        fuel_effect_sec_per_lap=ctx["fuel_effect"],
        session_type=sess_type,
    )
    if baseline.get("baseline_warning"):
        st.warning(baseline["baseline_warning"])

    total_laps = baseline["total_laps"]
    if total_laps < 5:
        st.warning(
            f"Session distance ({total_laps} laps) is too short to simulate 1-stop and 2-stop pit windows "
            "(requires at least 5 laps)."
        )
        return

    race_key = f"{ctx['race_id']}_{sim_driver}"
    deg_defaults = baseline["compound_deg_rates_sec_per_lap"]
    off_defaults = baseline["compound_offsets_sec"]
    deg_sources = baseline["deg_sources"]

    with st.expander("Simulation Physics & Tyre Parameters", expanded=True):
        st.caption(
            f"Parameter Sources — SOFT: `{deg_sources['SOFT']}` | "
            f"MEDIUM: `{deg_sources['MEDIUM']}` | HARD: `{deg_sources['HARD']}`"
        )
        p1, p2, p3 = st.columns(3)
        with p1:
            base_pace = st.number_input(
                "Zero-Fuel Fresh SOFT Base Pace (s)",
                min_value=40.0,
                max_value=200.0,
                value=float(baseline["base_zero_fuel_soft_pace_sec"]),
                step=0.1,
                key=f"base_pace_{race_key}",
            )
            pit_loss = st.slider(
                "Pit-Stop Net Time Loss (s)",
                min_value=12.0,
                max_value=40.0,
                value=float(np.clip(baseline["default_pit_loss_sec"], 12.0, 40.0)),
                step=0.2,
                key=f"pit_loss_{race_key}",
            )
        with p2:
            deg_soft = st.slider(
                "SOFT Degradation (s/lap)", 0.01, 0.25,
                float(np.clip(deg_defaults["SOFT"], 0.01, 0.25)), 0.005,
                key=f"deg_soft_{ctx['race_id']}",
            )
            deg_med = st.slider(
                "MEDIUM Degradation (s/lap)", 0.01, 0.20,
                float(np.clip(deg_defaults["MEDIUM"], 0.01, 0.20)), 0.005,
                key=f"deg_med_{ctx['race_id']}",
            )
            deg_hard = st.slider(
                "HARD Degradation (s/lap)", 0.01, 0.18,
                float(np.clip(deg_defaults["HARD"], 0.01, 0.18)), 0.005,
                key=f"deg_hard_{ctx['race_id']}",
            )
        with p3:
            off_med = st.slider(
                "MEDIUM Pace Offset vs SOFT (s)", 0.0, 2.0,
                float(np.clip(off_defaults["MEDIUM"], 0.0, 2.0)), 0.05,
                key=f"off_med_{ctx['race_id']}",
            )
            off_hard = st.slider(
                "HARD Pace Offset vs SOFT (s)", 0.0, 2.5,
                float(np.clip(off_defaults["HARD"], 0.0, 2.5)), 0.05,
                key=f"off_hard_{ctx['race_id']}",
            )
            available_compounds = st.multiselect(
                "Available Tyre Compounds",
                COMPOUNDS,
                default=COMPOUNDS,
            )
            if not available_compounds:
                available_compounds = ["SOFT", "HARD"]

    deg_map = {"SOFT": deg_soft, "MEDIUM": deg_med, "HARD": deg_hard}
    off_map = {"SOFT": 0.0, "MEDIUM": off_med, "HARD": off_hard}

    st.subheader("Configure 1-Stop vs. 2-Stop Strategies")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**1-Stop Strategy**")
        one_c1 = st.selectbox("1-Stop Stint 1 Compound", available_compounds, index=0, key="1s_c1")
        default_one_c2 = available_compounds[-1]
        one_c2 = st.selectbox(
            "1-Stop Stint 2 Compound",
            available_compounds,
            index=available_compounds.index(default_one_c2),
            key="1s_c2",
        )
        min_stint_1s = min(8, max(1, total_laps // 3))
        one_max = max(min_stint_1s + 1, total_laps - min_stint_1s)
        one_default = min(max(min_stint_1s, total_laps // 2), one_max)
        one_pit = st.slider(
            "1-Stop Pit Lap",
            min_value=min_stint_1s,
            max_value=one_max,
            value=one_default,
            key="1s_pit",
        )

    with col2:
        st.markdown("**2-Stop Strategy**")
        two_c1 = st.selectbox("2-Stop Stint 1 Compound", available_compounds, index=0, key="2s_c1")
        two_c2 = st.selectbox(
            "2-Stop Stint 2 Compound",
            available_compounds,
            index=available_compounds.index(default_one_c2),
            key="2s_c2",
        )
        two_c3 = st.selectbox("2-Stop Stint 3 Compound", available_compounds, index=0, key="2s_c3")
        min_stint_2s = min(8, max(1, total_laps // 4))
        p1_max = max(min_stint_2s, total_laps - 2 * min_stint_2s)
        p1_default = min(max(min_stint_2s, total_laps // 3), p1_max)
        two_p1 = st.slider(
            "2-Stop Pit Lap 1",
            min_value=min_stint_2s,
            max_value=p1_max,
            value=p1_default,
            key="2s_p1",
        ) if p1_max > min_stint_2s else min_stint_2s

        p2_min = two_p1 + min_stint_2s
        p2_max = max(p2_min, total_laps - min_stint_2s)
        p2_default = min(max(p2_min, (2 * total_laps) // 3), p2_max)
        two_p2 = st.slider(
            "2-Stop Pit Lap 2",
            min_value=p2_min,
            max_value=p2_max,
            value=p2_default,
            key="2s_p2",
        ) if p2_max > p2_min else p2_min

    sim_1 = simulate_race_strategy(
        total_laps=total_laps,
        stint_compounds=[one_c1, one_c2],
        pit_laps=[one_pit],
        base_zero_fuel_soft_pace_sec=base_pace,
        compound_offsets_sec=off_map,
        compound_deg_rates=deg_map,
        pit_loss_sec=pit_loss,
        fuel_effect_sec_per_lap=ctx["fuel_effect"],
        start_lap_penalty_sec=baseline["start_lap_penalty_sec"],
        strategy_label=f"1-Stop Custom ({one_c1}->{one_c2} @ L{one_pit})",
    )
    sim_2 = simulate_race_strategy(
        total_laps=total_laps,
        stint_compounds=[two_c1, two_c2, two_c3],
        pit_laps=[two_p1, two_p2],
        base_zero_fuel_soft_pace_sec=base_pace,
        compound_offsets_sec=off_map,
        compound_deg_rates=deg_map,
        pit_loss_sec=pit_loss,
        fuel_effect_sec_per_lap=ctx["fuel_effect"],
        start_lap_penalty_sec=baseline["start_lap_penalty_sec"],
        strategy_label=f"2-Stop Custom ({two_c1}->{two_c2}->{two_c3} @ L{two_p1}, L{two_p2})",
    )

    sweep_1 = sweep_one_stop_window(
        total_laps=total_laps,
        compounds=(one_c1, one_c2),
        base_zero_fuel_soft_pace_sec=base_pace,
        compound_offsets_sec=off_map,
        compound_deg_rates=deg_map,
        pit_loss_sec=pit_loss,
        fuel_effect_sec_per_lap=ctx["fuel_effect"],
        start_lap_penalty_sec=baseline["start_lap_penalty_sec"],
    )
    sweep_2 = sweep_two_stop_windows(
        total_laps=total_laps,
        compounds=(two_c1, two_c2, two_c3),
        base_zero_fuel_soft_pace_sec=base_pace,
        compound_offsets_sec=off_map,
        compound_deg_rates=deg_map,
        pit_loss_sec=pit_loss,
        fuel_effect_sec_per_lap=ctx["fuel_effect"],
        start_lap_penalty_sec=baseline["start_lap_penalty_sec"],
        step=2,
    )

    opt_1_row = sweep_1.sort_values("simulated_total_time_sec").iloc[0]
    opt_2_row = sweep_2.sort_values("simulated_total_time_sec").iloc[0]

    sim_opt_1 = simulate_race_strategy(
        total_laps=total_laps,
        stint_compounds=[one_c1, one_c2],
        pit_laps=[int(opt_1_row["pit_lap_1"])],
        base_zero_fuel_soft_pace_sec=base_pace,
        compound_offsets_sec=off_map,
        compound_deg_rates=deg_map,
        pit_loss_sec=pit_loss,
        fuel_effect_sec_per_lap=ctx["fuel_effect"],
        start_lap_penalty_sec=baseline["start_lap_penalty_sec"],
        strategy_label=f"1-Stop Optimal ({one_c1}->{one_c2} @ L{int(opt_1_row['pit_lap_1'])})",
    )
    sim_opt_2 = simulate_race_strategy(
        total_laps=total_laps,
        stint_compounds=[two_c1, two_c2, two_c3],
        pit_laps=[int(opt_2_row["pit_lap_1"]), int(opt_2_row["pit_lap_2"])],
        base_zero_fuel_soft_pace_sec=base_pace,
        compound_offsets_sec=off_map,
        compound_deg_rates=deg_map,
        pit_loss_sec=pit_loss,
        fuel_effect_sec_per_lap=ctx["fuel_effect"],
        start_lap_penalty_sec=baseline["start_lap_penalty_sec"],
        strategy_label=f"2-Stop Optimal ({two_c1}->{two_c2}->{two_c3} @ L{int(opt_2_row['pit_lap_1'])}, L{int(opt_2_row['pit_lap_2'])})",
    )

    hist_time = baseline["historical_total_race_time_sec"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        f"{sim_driver} Historical Actual",
        f"{hist_time:.2f} s" if hist_time else "Incomplete",
        delta=f"{baseline['historical_strategy']} (L{baseline['historical_pit_laps']})",
        delta_color="off",
    )
    k2.metric(
        "Custom 1-Stop (Sim)",
        f"{sim_1['simulated_total_time_sec']:.2f} s",
        delta=f"{sim_1['simulated_total_time_sec'] - sim_2['simulated_total_time_sec']:+.2f} s vs 2-Stop",
        delta_color="inverse",
    )
    k3.metric(
        "Custom 2-Stop (Sim)",
        f"{sim_2['simulated_total_time_sec']:.2f} s",
        delta=f"{sim_2['simulated_total_time_sec'] - sim_1['simulated_total_time_sec']:+.2f} s vs 1-Stop",
        delta_color="inverse",
    )
    k4.metric(
        "Best Simulated Window",
        f"{min(sim_opt_1['simulated_total_time_sec'], sim_opt_2['simulated_total_time_sec']):.2f} s",
        delta="1-Stop Faster" if sim_opt_1["simulated_total_time_sec"] < sim_opt_2["simulated_total_time_sec"] else "2-Stop Faster",
        delta_color="off",
    )

    comp_table = compare_simulated_strategies(
        [sim_1, sim_opt_1, sim_2, sim_opt_2],
        historical_total_time_sec=hist_time,
        historical_strategy=baseline["historical_strategy"],
        historical_pit_laps=baseline["historical_pit_laps"],
    )
    st.subheader("Simulated Predictions vs. Historical Race Result")
    st.dataframe(comp_table, width="stretch", hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        fig_w1 = go.Figure()
        fig_w1.add_trace(
            go.Scatter(
                x=sweep_1["pit_lap_1"],
                y=sweep_1["simulated_total_time_sec"],
                mode="lines+markers",
                name="1-Stop Window (Simulated)",
                line=dict(color="#38BDF8", width=2.4),
            )
        )
        fig_w1.add_hline(
            y=sim_opt_2["simulated_total_time_sec"],
            line_dash="dash",
            line_color="#E10600",
            annotation_text="Best 2-Stop (Sim)",
        )
        fig_w1.update_layout(
            title=f"1-Stop Pit Window Sensitivity ({one_c1} → {one_c2})",
            xaxis_title="Pit-Stop Lap",
            yaxis_title="Simulated Total Race Time (s)",
        )
        st.plotly_chart(style_plotly_figure(fig_w1, height=380), width="stretch")

    with c_right:
        piv = sweep_2.pivot(index="pit_lap_1", columns="pit_lap_2", values="simulated_total_time_sec")
        fig_w2 = go.Figure(
            data=go.Heatmap(
                z=piv.values,
                x=piv.columns,
                y=piv.index,
                colorscale="Viridis_r",
                colorbar=dict(title="Total Time (s)"),
            )
        )
        fig_w2.update_layout(
            title=f"2-Stop Pit Window Map ({two_c1} → {two_c2} → {two_c3})",
            xaxis_title="Pit Stop 2 Lap",
            yaxis_title="Pit Stop 1 Lap",
        )
        st.plotly_chart(style_plotly_figure(fig_w2, height=380), width="stretch")

    # Lap-by-lap cumulative gap: Simulated vs Historical Actual
    drv_hist = prep[prep["driver_code"] == sim_driver].sort_values("lap_number").copy()
    if not drv_hist.empty and drv_hist["lap_time"].notna().all():
        drv_hist["cum_actual"] = drv_hist["lap_time"].cumsum()
        merged_sim = drv_hist[["lap_number", "cum_actual"]].merge(
            sim_1["laps_df"][["lap_number", "cum_sim_time_sec"]].rename(columns={"cum_sim_time_sec": "cum_sim_1"}),
            on="lap_number",
        ).merge(
            sim_2["laps_df"][["lap_number", "cum_sim_time_sec"]].rename(columns={"cum_sim_time_sec": "cum_sim_2"}),
            on="lap_number",
        )
        fig_cum = go.Figure()
        fig_cum.add_trace(
            go.Scatter(
                x=merged_sim["lap_number"],
                y=merged_sim["cum_sim_1"] - merged_sim["cum_actual"],
                mode="lines",
                name="1-Stop Sim − Historical Actual",
                line=dict(color="#38BDF8", width=2.2, dash="dash"),
            )
        )
        fig_cum.add_trace(
            go.Scatter(
                x=merged_sim["lap_number"],
                y=merged_sim["cum_sim_2"] - merged_sim["cum_actual"],
                mode="lines",
                name="2-Stop Sim − Historical Actual",
                line=dict(color="#E10600", width=2.2, dash="dot"),
            )
        )
        fig_cum.add_hline(y=0, line_color="#94A3B8", line_width=1.2, annotation_text="Historical Actual Baseline (0 s)")
        fig_cum.update_layout(
            title=f"Simulated Cumulative Race Gap vs. {sim_driver} Historical Actual (+ = slower than actual)",
            xaxis_title="Lap Number",
            yaxis_title="Cumulative Delta vs. Historical (s)",
        )
        st.plotly_chart(style_plotly_figure(fig_cum, height=380), width="stretch")


render()
