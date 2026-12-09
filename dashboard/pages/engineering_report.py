"""Page 7: Engineering Report — Synthesized Findings, Formulas, Assumptions, and Limitations."""

from __future__ import annotations

import streamlit as st

from dashboard.utils import get_active_context, page_banner
from src.analysis import (
    compute_compound_degradation,
    compute_driver_lap_summary,
    compute_sector_comparison,
    compute_stint_degradation,
    get_tyre_degradation_engineering_notes,
    summarize_weather_conditions,
)
from src.strategy import summarize_driver_strategies
from src.telemetry import compute_driver_telemetry_profile, get_telemetry_engineering_notes


def render() -> None:
    ctx = get_active_context()
    tables = ctx["tables"]
    prep = ctx["prepared_laps"]
    race_df = tables["race"]
    tel_df = tables["telemetry"]
    pit_df = tables["pit_stops"]
    drv_a, drv_b = ctx["driver_a"], ctx["driver_b"]

    if race_df.empty:
        st.warning("No race data available.")
        return

    race = race_df.iloc[0]
    page_banner(
        f"Engineering Summary Report — {int(race['season'])} {race['grand_prix']}",
        f"Data-driven engineering synthesis comparing {drv_a} vs. {drv_b}.",
    )

    drv_sum = compute_driver_lap_summary(prep, drivers=[drv_a, drv_b])
    sec_res = compute_sector_comparison(prep, drivers=[drv_a, drv_b])
    stint_deg = compute_stint_degradation(prep, drivers=[drv_a, drv_b])
    comp_deg = compute_compound_degradation(prep)
    strat_sel = summarize_driver_strategies(prep, pit_df, drivers=[drv_a, drv_b])
    weather_sum = summarize_weather_conditions(tables["weather"])
    tel_prof = (
        compute_driver_telemetry_profile(tel_df, laps_df=prep, drivers=[drv_a, drv_b])
        if not tel_df.empty
        else None
    )

    st.subheader("1. Key Performance Findings")
    if len(drv_sum) >= 2:
        ra = drv_sum[drv_sum["driver_code"] == drv_a].iloc[0]
        rb = drv_sum[drv_sum["driver_code"] == drv_b].iloc[0]
        delta_mean = rb["avg_lap_time_clean"] - ra["avg_lap_time_clean"]
        faster = drv_a if delta_mean > 0 else drv_b
        st.markdown(
            f"- **Clean Race Pace Advantage:** **{faster}** led on clean representative pace by "
            f"**{abs(delta_mean):.3f} s/lap** (`{drv_a}`: `{ra['avg_lap_time_clean']:.3f} s` vs. "
            f"`{drv_b}`: `{rb['avg_lap_time_clean']:.3f} s` across {int(ra['clean_laps'])}/{int(rb['clean_laps'])} clean laps)."
        )
        st.markdown(
            f"- **Fastest Race Laps:** `{drv_a}` set `{ra['fastest_lap_time']:.3f} s` on Lap `{int(ra['fastest_lap_number'])}` "
            f"(`{ra['fastest_lap_compound']}`); `{drv_b}` set `{rb['fastest_lap_time']:.3f} s` on Lap `{int(rb['fastest_lap_number'])}` "
            f"(`{rb['fastest_lap_compound']}`)."
        )

    pw = sec_res.get("pairwise_delta", {})
    if pw:
        st.markdown(
            f"- **Sector Breakdown ({drv_b} − {drv_a}):** "
            f"S1 `{pw.get('s1_mean_delta_sec'):+.3f} s`, "
            f"S2 `{pw.get('s2_mean_delta_sec'):+.3f} s`, "
            f"S3 `{pw.get('s3_mean_delta_sec'):+.3f} s`."
        )

    if weather_sum.get("available"):
        st.markdown(
            f"- **Track Evolution Context:** Air temp mean `{weather_sum['air_temp_mean_c']} °C`; "
            f"track temp shifted `{weather_sum['track_temp_start_c']} °C → {weather_sum['track_temp_end_c']} °C` "
            f"(`{weather_sum['track_temp_delta_c']:+.2f} °C`); rainfall detected: `{weather_sum['rainfall_detected']}`."
        )

    st.subheader("2. Engineering Equations & Assumptions")
    st.markdown(
        f"""
- **Fuel-Load Mass Correction:** $t_{{\\text{{fc}}}}(L) = t_{{\\text{{raw}}}}(L) - {ctx['fuel_effect']:.3f} \\cdot (N_{{\\text{{total}}}} - L)$, normalizing every lap to end-of-race low fuel mass.
- **Tyre Degradation Regression:** Ordinary least squares (`scipy.stats.linregress`) of fuel-corrected clean lap time vs. `tyre_life` per stint, and within-stint-centered pace delta vs. `tyre_life` for pooled compound comparison.
- **Longitudinal Acceleration ($a_x$):** Uniform $4\\text{{ Hz}}$ resampling followed by Savitzky-Golay smoothing and $dv/dt$ differentiation ($1\\text{{ m/s}} = v_{{\\text{{km/h}}}} / 3.6$, $g = 9.80665\\text{{ m/s}}^2$).
- **Net Pit-Stop Loss:** $\\Delta t_{{\\text{{pit, net}}}} \\approx (t_{{\\text{{in-lap}}}} - \\bar{{t}}_{{\\text{{pre}}}}) + (t_{{\\text{{out-lap}}}} - \\bar{{t}}_{{\\text{{post}}}})$ using adjacent clean racing laps.
        """
    )

    st.subheader("3. Calculated Summary Tables")
    st.markdown("**Compound Degradation (Full Field)**")
    st.dataframe(comp_deg, width="stretch", hide_index=True)

    st.markdown(f"**Stint-Level Degradation ({drv_a} & {drv_b})**")
    st.dataframe(stint_deg, width="stretch", hide_index=True)

    st.markdown(f"**Pit-Stop Strategy ({drv_a} & {drv_b})**")
    st.dataframe(strat_sel, width="stretch", hide_index=True)

    if tel_prof is not None and not tel_prof.empty:
        st.markdown(f"**Multi-Lap Telemetry Profile ({drv_a} & {drv_b})**")
        st.dataframe(tel_prof, width="stretch", hide_index=True)

    st.subheader("4. Engineering Interpretations & Data Limitations")
    for note in get_tyre_degradation_engineering_notes(fuel_effect_sec_per_lap=ctx["fuel_effect"]):
        st.markdown(f"- {note}")
    for note in get_telemetry_engineering_notes():
        st.markdown(f"- {note}")


render()
