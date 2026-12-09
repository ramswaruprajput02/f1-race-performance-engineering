"""Page 4: Vehicle Telemetry — Speed, Throttle, Brake, Gear, RPM, and Acceleration."""

from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.utils import (
    get_active_context,
    get_driver_color,
    page_banner,
    style_plotly_figure,
)
from src.database import DEFAULT_DB_PATH, append_telemetry_rows
from src.fetch_data import fetch_race_package
from src.telemetry import (
    compare_driver_telemetry_lap,
    compute_driver_telemetry_profile,
    get_telemetry_engineering_notes,
)


def _offer_missing_telemetry_fetch(race_df, missing_drivers: list[str], race_id: int) -> None:
    """Allow the user to fetch telemetry for selected drivers not yet in SQLite."""
    if race_df.empty or not missing_drivers:
        return
    race_row = race_df.iloc[0]
    missing_str = ", ".join(missing_drivers)
    st.info(
        f"Telemetry for **{missing_str}** is not yet stored in SQLite for "
        f"{int(race_row['season'])} {race_row['grand_prix']} ({race_row['session_type']})."
    )
    if st.button(f"Fetch Telemetry for {missing_str}", key=f"fetch_tel_{race_id}_{'_'.join(missing_drivers)}"):
        with st.spinner(f"Downloading/loading telemetry for {missing_str}..."):
            try:
                pkg = fetch_race_package(
                    season=int(race_row["season"]),
                    grand_prix=str(race_row["grand_prix"]),
                    session_type=str(race_row["session_type"]),
                    telemetry_drivers=missing_drivers,
                    save_raw=False,
                )
                inserted = append_telemetry_rows(
                    race_id=race_id,
                    telemetry_df=pkg["telemetry"],
                    source=str(pkg["race_metadata"].get("data_source", "FastF1/OpenF1")),
                    db_path=DEFAULT_DB_PATH,
                )
                st.cache_data.clear()
                st.success(f"Stored {inserted:,} telemetry rows for {missing_str}.")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not fetch telemetry for {missing_str}: {exc}")


def render() -> None:
    ctx = get_active_context()
    tables = ctx["tables"]
    race_df = tables["race"]
    laps_df = tables["laps"]
    tel_df = tables["telemetry"]
    drivers_df = tables["drivers"]
    drv_a, drv_b = ctx["driver_a"], ctx["driver_b"]

    page_banner(
        f"Vehicle Telemetry & Kinematics: {drv_a} vs. {drv_b}",
        "Speed, throttle, braking, gear shifts, engine RPM, longitudinal acceleration/deceleration, and bounded corner speeds.",
    )

    if tel_df.empty:
        st.warning("No telemetry rows stored for this race.")
        _offer_missing_telemetry_fetch(race_df, sorted({drv_a, drv_b}), ctx["race_id"])
        return

    tel_drivers = sorted(tel_df["driver_code"].dropna().unique())
    missing_selected = [d for d in dict.fromkeys([drv_a, drv_b]) if d not in tel_drivers]
    if missing_selected:
        _offer_missing_telemetry_fetch(race_df, missing_selected, ctx["race_id"])

    sel_a = drv_a if drv_a in tel_drivers else tel_drivers[0]
    sel_b = drv_b if drv_b in tel_drivers else (tel_drivers[1] if len(tel_drivers) > 1 else tel_drivers[0])

    if sel_a != drv_a or sel_b != drv_b:
        st.caption(f"Currently displaying stored telemetry for {sel_a} vs. {sel_b} (stored drivers: {tel_drivers}).")

    laps_a_avail = sorted(tel_df[tel_df["driver_code"] == sel_a]["lap_number"].unique())
    laps_b_avail = sorted(tel_df[tel_df["driver_code"] == sel_b]["lap_number"].unique())

    def _default_fastest(drv: str, avail: list[int]) -> int:
        sub = laps_df[(laps_df["driver_code"] == drv) & (laps_df["lap_number"].isin(avail)) & laps_df["lap_time"].notna()]
        if not sub.empty:
            return int(sub.sort_values("lap_time").iloc[0]["lap_number"])
        return int(avail[0])

    c_l1, c_l2 = st.columns(2)
    with c_l1:
        def_a = _default_fastest(sel_a, laps_a_avail)
        lap_a = st.selectbox(f"{sel_a} Telemetry Lap", laps_a_avail, index=laps_a_avail.index(def_a))
    with c_l2:
        def_b = _default_fastest(sel_b, laps_b_avail)
        lap_b = st.selectbox(f"{sel_b} Telemetry Lap", laps_b_avail, index=laps_b_avail.index(def_b))

    comp = compare_driver_telemetry_lap(tel_df, sel_a, lap_a, sel_b, lap_b)
    if not comp["available"]:
        st.warning("Selected telemetry laps could not be aligned.")
        return

    kin_a, kin_b = comp["kinematics_a"], comp["kinematics_b"]
    dist_df = comp["distance_comparison"]
    sum_a, sum_b = comp["summary_a"], comp["summary_b"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"{sel_a} L{lap_a} Top / Mean Speed", f"{sum_a['top_speed_kmh']} / {sum_a['mean_speed_kmh']} km/h")
    k2.metric(f"{sel_b} L{lap_b} Top / Mean Speed", f"{sum_b['top_speed_kmh']} / {sum_b['mean_speed_kmh']} km/h")
    k3.metric(f"{sel_a} Peak Accel / Brake", f"{sum_a['peak_accel_g']:+.2f}g / {sum_a['peak_decel_g']:+.2f}g")
    k4.metric(f"{sel_b} Peak Accel / Brake", f"{sum_b['peak_accel_g']:+.2f}g / {sum_b['peak_decel_g']:+.2f}g")

    color_a = get_driver_color(sel_a, drivers_df, "#3671C6")
    color_b = get_driver_color(sel_b, drivers_df, "#E8002D")

    # Stacked 6-channel engineering trace
    fig = make_subplots(
        rows=6,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=[0.28, 0.14, 0.15, 0.14, 0.14, 0.15],
        subplot_titles=(
            "Speed vs. Distance (km/h)",
            f"Cumulative Time Delta ({sel_b} − {sel_a}, s)",
            "Throttle (%) & Brake (0/1)",
            "Engine RPM",
            "Gear (1–8)",
            "Longitudinal Acceleration / Braking (g)",
        ),
    )

    # Row 1: Speed
    fig.add_trace(go.Scatter(x=kin_a["distance"], y=kin_a["speed"], name=f"{sel_a} L{lap_a}", line=dict(color=color_a, width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=kin_b["distance"], y=kin_b["speed"], name=f"{sel_b} L{lap_b}", line=dict(color=color_b, width=2)), row=1, col=1)

    # Row 2: Cumulative Time Delta
    fig.add_trace(
        go.Scatter(
            x=dist_df["distance_m"],
            y=dist_df["cum_time_delta_b_minus_a_sec"],
            name=f"Δt ({sel_b} − {sel_a})",
            line=dict(color="#F59E0B", width=2),
            fill="tozeroy",
        ),
        row=2,
        col=1,
    )

    # Row 3: Throttle & Brake
    fig.add_trace(go.Scatter(x=kin_a["distance"], y=kin_a["throttle"], name=f"{sel_a} Throttle %", line=dict(color=color_a, width=1.6)), row=3, col=1)
    fig.add_trace(go.Scatter(x=kin_b["distance"], y=kin_b["throttle"], name=f"{sel_b} Throttle %", line=dict(color=color_b, width=1.6)), row=3, col=1)
    fig.add_trace(go.Scatter(x=kin_a["distance"], y=kin_a["brake"] * 100, name=f"{sel_a} Brake (0/100)", line=dict(color=color_a, width=1, dash="dot")), row=3, col=1)
    fig.add_trace(go.Scatter(x=kin_b["distance"], y=kin_b["brake"] * 100, name=f"{sel_b} Brake (0/100)", line=dict(color=color_b, width=1, dash="dot")), row=3, col=1)

    # Row 4: RPM
    fig.add_trace(go.Scatter(x=kin_a["distance"], y=kin_a["rpm"], name=f"{sel_a} RPM", line=dict(color=color_a, width=1.6), showlegend=False), row=4, col=1)
    fig.add_trace(go.Scatter(x=kin_b["distance"], y=kin_b["rpm"], name=f"{sel_b} RPM", line=dict(color=color_b, width=1.6), showlegend=False), row=4, col=1)

    # Row 5: Gear
    fig.add_trace(go.Scatter(x=kin_a["distance"], y=kin_a["gear"], name=f"{sel_a} Gear", line=dict(color=color_a, width=1.6, shape="hv"), showlegend=False), row=5, col=1)
    fig.add_trace(go.Scatter(x=kin_b["distance"], y=kin_b["gear"], name=f"{sel_b} Gear", line=dict(color=color_b, width=1.6, shape="hv"), showlegend=False), row=5, col=1)

    # Row 6: Longitudinal G
    fig.add_trace(go.Scatter(x=kin_a["distance"], y=kin_a["longitudinal_g"], name=f"{sel_a} Long G", line=dict(color=color_a, width=1.6), showlegend=False), row=6, col=1)
    fig.add_trace(go.Scatter(x=kin_b["distance"], y=kin_b["longitudinal_g"], name=f"{sel_b} Long G", line=dict(color=color_b, width=1.6), showlegend=False), row=6, col=1)

    fig.update_xaxes(title_text="Track Distance (m)", row=6, col=1)
    st.plotly_chart(style_plotly_figure(fig, height=1020), width="stretch")

    c_cor_a, c_cor_b = st.columns(2)
    with c_cor_a:
        st.subheader(f"Detected Corners — {sel_a} (Lap {lap_a})")
        st.dataframe(comp["corners_a"], width="stretch", hide_index=True)
    with c_cor_b:
        st.subheader(f"Detected Corners — {sel_b} (Lap {lap_b})")
        st.dataframe(comp["corners_b"], width="stretch", hide_index=True)

    st.subheader("Module E: Multi-Lap Clean Telemetry Profile")
    profile_df = compute_driver_telemetry_profile(tel_df, laps_df=laps_df, drivers=[sel_a, sel_b])
    st.dataframe(profile_df, width="stretch", hide_index=True)

    with st.expander("Telemetry Calculation & Limitations Notes", expanded=False):
        for note in get_telemetry_engineering_notes():
            st.markdown(f"- {note}")


render()
