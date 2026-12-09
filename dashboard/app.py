"""Stage 7: Formula 1 Race Performance & Tyre Degradation Streamlit Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.utils import (
    cached_list_races,
    cached_load_race,
    inject_motorsport_css,
)
from src.analysis import DEFAULT_FUEL_EFFECT_SEC_PER_LAP
from src.database import DEFAULT_DB_PATH
from src.validate_data import import_and_validate_race


def _render_sidebar() -> None:
    st.sidebar.markdown("## 🏎️ Pit-Wall Controls")

    races_df = cached_list_races(str(DEFAULT_DB_PATH))
    if races_df.empty:
        st.sidebar.warning("No races in database yet.")
        st.session_state["race_id"] = 1
    else:
        race_options = {
            int(r["race_id"]): f"{int(r['season'])} {r['grand_prix']} ({r['session_type']})"
            for _, r in races_df.iterrows()
        }
        race_ids = list(race_options.keys())
        # Default to primary 2024 Bahrain Grand Prix Race case study when available
        default_idx = 0
        for idx, rid in enumerate(race_ids):
            label = race_options[rid].lower()
            if "2024" in label and "bahrain" in label and "race" in label:
                default_idx = idx
                break

        chosen_race_id = st.sidebar.selectbox(
            "Select Race Session",
            options=race_ids,
            index=default_idx,
            format_func=lambda rid: race_options[rid],
        )
        st.session_state["race_id"] = int(chosen_race_id)

        tables = cached_load_race(int(chosen_race_id), str(DEFAULT_DB_PATH))
        drivers_df = tables["drivers"]
        codes = sorted(str(c) for c in drivers_df["driver_code"].dropna().unique())
        if codes:
            idx_a = codes.index("VER") if "VER" in codes else 0
            idx_b = codes.index("LEC") if "LEC" in codes else (1 if len(codes) > 1 else 0)
            st.session_state["driver_a"] = st.sidebar.selectbox("Primary Driver (A)", codes, index=idx_a)
            st.session_state["driver_b"] = st.sidebar.selectbox("Comparison Driver (B)", codes, index=idx_b)

    st.session_state["fuel_effect_sec_per_lap"] = st.sidebar.slider(
        "Fuel-Load Sensitivity (s/lap)",
        min_value=0.020,
        max_value=0.090,
        value=DEFAULT_FUEL_EFFECT_SEC_PER_LAP,
        step=0.005,
        help="Estimated pace improvement per lap from burning ~1.8 kg of fuel.",
    )

    with st.sidebar.expander("Import Another Race / Season"):
        imp_season = st.number_input("Season", min_value=2018, max_value=2026, value=2024, step=1)
        imp_gp = st.text_input("Grand Prix", value="Saudi Arabia")
        imp_sess = st.selectbox("Session", ["R", "Q", "S", "FP1", "FP2", "FP3"], index=0)
        imp_drivers_raw = st.text_input("Telemetry Drivers (comma-separated)", value="VER, LEC")
        if st.button("Fetch & Import Session", width="stretch"):
            drv_list = [d.strip().upper() for d in imp_drivers_raw.split(",") if d.strip()]
            with st.spinner(f"Fetching {imp_season} {imp_gp} ({imp_sess})..."):
                try:
                    res = import_and_validate_race(
                        season=int(imp_season),
                        grand_prix=imp_gp,
                        session_type=imp_sess,
                        telemetry_drivers=drv_list or ["VER", "LEC"],
                        db_path=DEFAULT_DB_PATH,
                        if_exists="skip",
                    )
                    st.cache_data.clear()
                    st.success(
                        f"Imported race_id={res['import_result']['race_id']} "
                        f"({res['import_result']['status']}, "
                        f"validation: {res['validation']['overall_status']})"
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Import failed: {exc}")


def main() -> None:
    st.set_page_config(
        page_title="F1 Race Performance & Tyre Degradation",
        page_icon="🏎️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_motorsport_css()
    _render_sidebar()

    pages = [
        st.Page("pages/race_overview.py", title="Race Overview", icon="🏁", default=True),
        st.Page("pages/lap_time_analysis.py", title="Lap-Time Analysis", icon="⏱️"),
        st.Page("pages/tyre_degradation.py", title="Tyre Degradation", icon="🛞"),
        st.Page("pages/telemetry_page.py", title="Telemetry", icon="📈"),
        st.Page("pages/pit_stop_strategy.py", title="Pit-Stop Strategy", icon="🔧"),
        st.Page("pages/strategy_simulator.py", title="Strategy Simulator", icon="🧪"),
        st.Page("pages/engineering_report.py", title="Engineering Report", icon="📋"),
    ]
    nav = st.navigation(pages)
    nav.run()


if __name__ == "__main__":
    main()
