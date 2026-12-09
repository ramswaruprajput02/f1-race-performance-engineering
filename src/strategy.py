"""Stage 6 (Module C): Pit-Stop & Tyre Stint Strategy Analysis.

(Stage 8 will extend this module with the interactive Race Strategy Simulator.)

Implements Module C calculations from real race data stored in SQLite:
    - Stint lengths, start/end laps, compounds, and tyre-age ranges.
    - Pit-stop lap numbers, pit-in/pit-out timestamps, and pit-lane durations.
    - Number of pit stops and compound-change sequences per driver.
    - Approximate net pit-lane time loss compared to adjacent clean racing laps,
      computed only when supporting pre-pit and post-pit laps exist (never fabricated).
    - Field-wide strategy summary comparing one-stop vs. two-stop vs. three-stop approaches.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.analysis import prepare_analysis_laps
from src.database import DEFAULT_DB_PATH, load_race_tables

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def compute_stint_schedule(
    laps_df: pd.DataFrame,
    drivers: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Compute stint lengths, compounds, and lap ranges per driver."""
    columns = [
        "driver_code",
        "driver_name",
        "team_name",
        "stint",
        "compound",
        "start_lap",
        "end_lap",
        "stint_length",
        "start_tyre_life",
        "end_tyre_life",
        "avg_clean_lap_time",
    ]
    if laps_df is None or laps_df.empty:
        return pd.DataFrame(columns=columns)

    df = laps_df.copy()
    if drivers is not None:
        selected = [str(d).strip().upper() for d in drivers]
        df = df[df["driver_code"].isin(selected)]

    if "is_clean_pace" not in df.columns:
        df = prepare_analysis_laps(df)

    rows = []
    for (drv_code, stint_num), grp in df.dropna(subset=["stint"]).groupby(["driver_code", "stint"]):
        clean = grp[grp["is_clean_pace"]].dropna(subset=["lap_time"])
        rows.append(
            {
                "driver_code": drv_code,
                "driver_name": grp["driver_name"].dropna().iloc[0] if not grp["driver_name"].dropna().empty else None,
                "team_name": grp["team_name"].dropna().iloc[0] if not grp["team_name"].dropna().empty else None,
                "stint": int(stint_num),
                "compound": grp["compound"].dropna().iloc[0] if not grp["compound"].dropna().empty else None,
                "start_lap": int(grp["lap_number"].min()),
                "end_lap": int(grp["lap_number"].max()),
                "stint_length": int(len(grp)),
                "start_tyre_life": int(grp["tyre_life"].min()) if grp["tyre_life"].notna().any() else None,
                "end_tyre_life": int(grp["tyre_life"].max()) if grp["tyre_life"].notna().any() else None,
                "avg_clean_lap_time": round(float(clean["lap_time"].mean()), 4) if not clean.empty else None,
            }
        )

    out = pd.DataFrame(rows, columns=columns)
    if not out.empty:
        out = out.sort_values(["driver_code", "stint"]).reset_index(drop=True)
    return out


def compute_pit_stop_analysis(
    laps_df: pd.DataFrame,
    pit_stops_df: pd.DataFrame,
    drivers: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Analyze each pit stop: compound transition, pit-lane duration, and net time loss.

    Approximate Net Pit-Lane Time Loss:
        Compares the combined duration of the pit in-lap (N) and out-lap (N+1)
        against adjacent clean racing pace before (N-2, N-1) and after (N+2, N+3) the stop:
            net_loss ≈ (t_in - median_pre_clean) + (t_out - median_post_clean)
        Returns ``None`` whenever supporting in-lap, out-lap, or adjacent clean laps are missing.
    """
    columns = [
        "driver_code",
        "stop_number",
        "pit_lap",
        "compound_before",
        "compound_after",
        "pit_in_time",
        "pit_out_time",
        "pit_lane_duration_sec",
        "in_lap_time_sec",
        "out_lap_time_sec",
        "pre_pit_ref_pace_sec",
        "post_pit_ref_pace_sec",
        "approx_net_pit_loss_sec",
    ]
    if pit_stops_df is None or pit_stops_df.empty or laps_df is None or laps_df.empty:
        return pd.DataFrame(columns=columns)

    prep = laps_df if "is_clean_pace" in laps_df.columns else prepare_analysis_laps(laps_df)
    pits = pit_stops_df.copy()
    if drivers is not None:
        selected = [str(d).strip().upper() for d in drivers]
        pits = pits[pits["driver_code"].isin(selected)]

    pits = pits.sort_values(["driver_code", "lap_number"]).reset_index(drop=True)
    rows = []

    for drv_code, drv_pits in pits.groupby("driver_code", sort=True):
        drv_laps = prep[prep["driver_code"] == drv_code].set_index("lap_number")
        for stop_idx, (_, p_row) in enumerate(drv_pits.iterrows(), start=1):
            pit_lap = int(p_row["lap_number"])
            in_lap = drv_laps.loc[pit_lap] if pit_lap in drv_laps.index else None
            out_lap = drv_laps.loc[pit_lap + 1] if (pit_lap + 1) in drv_laps.index else None

            comp_before = in_lap["compound"] if in_lap is not None and pd.notna(in_lap["compound"]) else None
            comp_after = out_lap["compound"] if out_lap is not None and pd.notna(out_lap["compound"]) else None

            in_time_sec = float(in_lap["lap_time"]) if in_lap is not None and pd.notna(in_lap["lap_time"]) else None
            out_time_sec = float(out_lap["lap_time"]) if out_lap is not None and pd.notna(out_lap["lap_time"]) else None

            # Pre-pit clean reference (up to 3 laps prior to in-lap)
            pre_candidates = drv_laps.loc[
                (drv_laps.index < pit_lap) & (drv_laps.index >= pit_lap - 3) & (drv_laps["is_clean_pace"])
            ]["lap_time"].dropna()
            post_candidates = drv_laps.loc[
                (drv_laps.index > pit_lap + 1) & (drv_laps.index <= pit_lap + 4) & (drv_laps["is_clean_pace"])
            ]["lap_time"].dropna()

            pre_ref = float(pre_candidates.median()) if not pre_candidates.empty else None
            post_ref = float(post_candidates.median()) if not post_candidates.empty else None

            net_loss = None
            if (
                in_time_sec is not None
                and out_time_sec is not None
                and pre_ref is not None
                and post_ref is not None
            ):
                net_loss = round((in_time_sec - pre_ref) + (out_time_sec - post_ref), 3)

            pit_dur = float(p_row["pit_duration"]) if pd.notna(p_row["pit_duration"]) else None
            rows.append(
                {
                    "driver_code": drv_code,
                    "stop_number": stop_idx,
                    "pit_lap": pit_lap,
                    "compound_before": comp_before,
                    "compound_after": comp_after,
                    "pit_in_time": round(float(p_row["pit_in_time"]), 3) if pd.notna(p_row["pit_in_time"]) else None,
                    "pit_out_time": round(float(p_row["pit_out_time"]), 3) if pd.notna(p_row["pit_out_time"]) else None,
                    "pit_lane_duration_sec": round(pit_dur, 3) if pit_dur is not None else None,
                    "in_lap_time_sec": round(in_time_sec, 3) if in_time_sec is not None else None,
                    "out_lap_time_sec": round(out_time_sec, 3) if out_time_sec is not None else None,
                    "pre_pit_ref_pace_sec": round(pre_ref, 3) if pre_ref is not None else None,
                    "post_pit_ref_pace_sec": round(post_ref, 3) if post_ref is not None else None,
                    "approx_net_pit_loss_sec": net_loss,
                }
            )

    return pd.DataFrame(rows, columns=columns)


def summarize_driver_strategies(
    laps_df: pd.DataFrame,
    pit_stops_df: pd.DataFrame,
    drivers: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Summarize each driver's pit-stop count, compound sequence, and stint lengths."""
    columns = [
        "driver_code",
        "driver_name",
        "team_name",
        "total_laps",
        "num_stints",
        "num_stops",
        "compound_sequence",
        "stint_lengths",
        "pit_laps",
        "total_pit_lane_time_sec",
        "total_approx_net_pit_loss_sec",
        "total_race_time_sec",
    ]
    if laps_df is None or laps_df.empty:
        return pd.DataFrame(columns=columns)

    stints_df = compute_stint_schedule(laps_df, drivers=drivers)
    pits_df = compute_pit_stop_analysis(laps_df, pit_stops_df, drivers=drivers)

    df = laps_df.copy()
    if drivers is not None:
        selected = [str(d).strip().upper() for d in drivers]
        df = df[df["driver_code"].isin(selected)]

    rows = []
    for drv_code, drv_laps in df.groupby("driver_code", sort=True):
        drv_stints = stints_df[stints_df["driver_code"] == drv_code].sort_values("stint")
        drv_pits = pits_df[pits_df["driver_code"] == drv_code].sort_values("pit_lap")

        comp_seq = " -> ".join(
            str(c) if pd.notna(c) else "UNKNOWN" for c in drv_stints["compound"]
        )
        stint_lens = "-".join(str(int(x)) for x in drv_stints["stint_length"])
        pit_laps_str = ", ".join(str(int(x)) for x in drv_pits["pit_lap"]) if not drv_pits.empty else "None"

        total_pit_lane = (
            round(float(drv_pits["pit_lane_duration_sec"].dropna().sum()), 3)
            if not drv_pits["pit_lane_duration_sec"].dropna().empty
            else 0.0
        )
        total_net_loss = (
            round(float(drv_pits["approx_net_pit_loss_sec"].dropna().sum()), 3)
            if not drv_pits["approx_net_pit_loss_sec"].dropna().empty
            else None
        )
        total_race_time = (
            round(float(drv_laps["lap_time"].sum()), 3)
            if drv_laps["lap_time"].notna().all()
            else None
        )

        rows.append(
            {
                "driver_code": drv_code,
                "driver_name": drv_laps["driver_name"].dropna().iloc[0] if not drv_laps["driver_name"].dropna().empty else None,
                "team_name": drv_laps["team_name"].dropna().iloc[0] if not drv_laps["team_name"].dropna().empty else None,
                "total_laps": int(len(drv_laps)),
                "num_stints": int(len(drv_stints)),
                "num_stops": int(len(drv_pits)),
                "compound_sequence": comp_seq,
                "stint_lengths": stint_lens,
                "pit_laps": pit_laps_str,
                "total_pit_lane_time_sec": total_pit_lane,
                "total_approx_net_pit_loss_sec": total_net_loss,
                "total_race_time_sec": total_race_time,
            }
        )

    out = pd.DataFrame(rows, columns=columns)
    if not out.empty:
        out = out.sort_values(
            ["total_laps", "total_race_time_sec"],
            ascending=[False, True],
            na_position="last",
        ).reset_index(drop=True)
    return out


def compare_strategy_patterns(strategy_summary: pd.DataFrame) -> pd.DataFrame:
    """Group drivers by (num_stops, compound_sequence) to compare strategy families."""
    if strategy_summary is None or strategy_summary.empty:
        return pd.DataFrame()

    return (
        strategy_summary.groupby(["num_stops", "compound_sequence"], as_index=False)
        .agg(
            drivers_count=("driver_code", "count"),
            drivers=("driver_code", lambda s: ", ".join(s)),
            mean_pit_lane_time_sec=("total_pit_lane_time_sec", "mean"),
            mean_net_pit_loss_sec=("total_approx_net_pit_loss_sec", "mean"),
        )
        .sort_values(["drivers_count", "num_stops"], ascending=[False, True])
        .reset_index(drop=True)
    )


def run_pit_stop_analysis(
    race_id: int = 1,
    drivers: Iterable[str] = ("VER", "LEC"),
    db_path: Path | str = DEFAULT_DB_PATH,
    save_outputs: bool = True,
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
) -> dict[str, Any]:
    """Run Stage 6 Module C pit-stop & stint strategy analysis."""
    tables = load_race_tables(race_id=race_id, db_path=db_path)
    laps_df = prepare_analysis_laps(tables["laps"])
    pit_stops_df = tables["pit_stops"]

    selected = [str(d).strip().upper() for d in drivers]
    stints_selected = compute_stint_schedule(laps_df, drivers=selected)
    pits_selected = compute_pit_stop_analysis(laps_df, pit_stops_df, drivers=selected)
    strategy_selected = summarize_driver_strategies(laps_df, pit_stops_df, drivers=selected)

    field_strategies = summarize_driver_strategies(laps_df, pit_stops_df, drivers=None)
    strategy_patterns = compare_strategy_patterns(field_strategies)

    if save_outputs:
        out_dir = Path(processed_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pits_selected.to_csv(out_dir / f"pit_stops_selected_race_{race_id}.csv", index=False)
        field_strategies.to_csv(out_dir / f"field_strategies_race_{race_id}.csv", index=False)
        strategy_patterns.to_csv(out_dir / f"strategy_patterns_race_{race_id}.csv", index=False)

    return {
        "stints_selected": stints_selected,
        "pits_selected": pits_selected,
        "strategy_selected": strategy_selected,
        "field_strategies": field_strategies,
        "strategy_patterns": strategy_patterns,
    }


# ---------------------------------------------------------------------------
# Stage 8: Interactive Race Strategy Simulator
# ---------------------------------------------------------------------------

DEFAULT_COMPOUND_OFFSETS_SEC = {
    "SOFT": 0.00,
    "MEDIUM": 0.45,
    "HARD": 0.85,
    "INTERMEDIATE": 4.00,
    "WET": 8.00,
}

DEFAULT_COMPOUND_DEG_SEC_PER_LAP = {
    "SOFT": 0.105,
    "MEDIUM": 0.095,
    "HARD": 0.085,
    "INTERMEDIATE": 0.120,
    "WET": 0.140,
}


def extract_simulation_baseline(
    laps_df: pd.DataFrame,
    pit_stops_df: pd.DataFrame,
    driver_code: str,
    fuel_effect_sec_per_lap: float = 0.055,
) -> dict[str, Any]:
    """Extract empirical race baseline parameters for a driver from historical SQLite data.

    Returns zero-fuel fresh-tyre base pace, observed net pit loss, Lap 1 start
    penalty, observed compound degradation defaults, and historical total time.
    """
    drv = str(driver_code).strip().upper()
    prep = laps_df if "is_clean_pace" in laps_df.columns else prepare_analysis_laps(
        laps_df, fuel_effect_sec_per_lap=fuel_effect_sec_per_lap
    )
    drv_laps = prep[prep["driver_code"] == drv].sort_values("lap_number")
    if drv_laps.empty:
        raise ValueError(f"No laps found for driver {drv}.")

    total_laps = int(drv_laps["lap_number"].max())
    clean = drv_laps[drv_laps["is_clean_pace"]].dropna(
        subset=["fuel_corrected_lap_time", "compound", "tyre_life"]
    )

    # Estimate zero-fuel fresh-SOFT equivalent pace from driver's clean stints
    deg_rates = dict(DEFAULT_COMPOUND_DEG_SEC_PER_LAP)
    comp_offsets = dict(DEFAULT_COMPOUND_OFFSETS_SEC)

    if not clean.empty:
        # Back-project each clean lap to tyre_life = 1 using default or fitted deg rate
        fresh_estimates = []
        for _, r in clean.iterrows():
            c = str(r["compound"]).upper()
            d_rate = deg_rates.get(c, 0.095)
            offset = comp_offsets.get(c, 0.45)
            est_soft_fresh = float(r["fuel_corrected_lap_time"]) - d_rate * (float(r["tyre_life"]) - 1.0) - offset
            fresh_estimates.append(est_soft_fresh)
        base_zero_fuel_soft_pace = float(np.median(fresh_estimates))
    else:
        base_zero_fuel_soft_pace = float(drv_laps["lap_time"].dropna().median()) - fuel_effect_sec_per_lap * (total_laps / 2.0)

    # Observed Lap 1 start overhead relative to clean Lap 2 pace
    lap1 = drv_laps[drv_laps["lap_number"] == 1]["lap_time"].dropna()
    lap2 = drv_laps[drv_laps["lap_number"] == 2]["lap_time"].dropna()
    start_penalty = float(max(0.0, lap1.iloc[0] - lap2.iloc[0])) if (not lap1.empty and not lap2.empty) else 1.5

    # Observed net pit loss for this driver (fallback to field median or 24.5s)
    drv_pits = compute_pit_stop_analysis(prep, pit_stops_df, drivers=[drv])
    valid_net = drv_pits["approx_net_pit_loss_sec"].dropna() if not drv_pits.empty else pd.Series(dtype=float)
    if not valid_net.empty:
        default_pit_loss = float(valid_net.mean())
    else:
        all_pits = compute_pit_stop_analysis(prep, pit_stops_df, drivers=None)
        all_net = all_pits["approx_net_pit_loss_sec"].dropna() if not all_pits.empty else pd.Series(dtype=float)
        default_pit_loss = float(all_net.median()) if not all_net.empty else 24.5

    hist_strat = summarize_driver_strategies(prep, pit_stops_df, drivers=[drv])
    hist_row = hist_strat.iloc[0].to_dict() if not hist_strat.empty else {}

    return {
        "driver_code": drv,
        "total_laps": total_laps,
        "base_zero_fuel_soft_pace_sec": round(base_zero_fuel_soft_pace, 3),
        "fuel_effect_sec_per_lap": float(fuel_effect_sec_per_lap),
        "start_lap_penalty_sec": round(start_penalty, 3),
        "default_pit_loss_sec": round(default_pit_loss, 3),
        "compound_offsets_sec": comp_offsets,
        "compound_deg_rates_sec_per_lap": deg_rates,
        "historical_total_race_time_sec": hist_row.get("total_race_time_sec"),
        "historical_strategy": hist_row.get("compound_sequence"),
        "historical_pit_laps": hist_row.get("pit_laps"),
        "historical_num_stops": hist_row.get("num_stops"),
    }


def simulate_race_strategy(
    total_laps: int,
    stint_compounds: list[str],
    pit_laps: list[int],
    base_zero_fuel_soft_pace_sec: float,
    compound_offsets_sec: dict[str, float] | None = None,
    compound_deg_rates: dict[str, float] | None = None,
    pit_loss_sec: float = 24.5,
    fuel_effect_sec_per_lap: float = 0.055,
    start_lap_penalty_sec: float = 1.5,
    initial_tyre_age: int = 1,
    strategy_label: str | None = None,
) -> dict[str, Any]:
    """Simulate a full-race tyre strategy lap-by-lap and return predicted total race time.

    Model equation per lap L (1..total_laps):
        t_sim(L) = base_zero_fuel_soft_pace
                   + compound_offset(C_k)
                   + deg_rate(C_k) * (tyre_age - 1)
                   + fuel_effect * (total_laps - L)
                   + (start_lap_penalty if L == 1 else 0)
                   + (pit_loss_sec if L in pit_laps else 0)

    All outputs are explicitly tagged ``is_simulated = True`` to separate predictions
    from historical race records.
    """
    if len(stint_compounds) != len(pit_laps) + 1:
        raise ValueError("stint_compounds must have exactly len(pit_laps) + 1 entries.")
    if any(p < 1 or p >= total_laps for p in pit_laps):
        raise ValueError(f"All pit_laps must lie strictly between 1 and {total_laps - 1}.")
    if list(pit_laps) != sorted(pit_laps) or len(set(pit_laps)) != len(pit_laps):
        raise ValueError("pit_laps must be strictly increasing without duplicates.")

    offsets = {**DEFAULT_COMPOUND_OFFSETS_SEC, **(compound_offsets_sec or {})}
    degs = {**DEFAULT_COMPOUND_DEG_SEC_PER_LAP, **(compound_deg_rates or {})}

    # Build stint boundaries: [(start_lap, end_lap, compound), ...]
    boundaries = [1] + [p + 1 for p in pit_laps]
    ends = list(pit_laps) + [total_laps]
    stint_specs = list(zip(boundaries, ends, [c.upper() for c in stint_compounds]))

    pit_set = set(int(p) for p in pit_laps)
    lap_rows = []
    cum_time = 0.0

    for stint_idx, (s_start, s_end, comp) in enumerate(stint_specs, start=1):
        comp_offset = float(offsets.get(comp, 0.45))
        deg_rate = float(degs.get(comp, 0.095))
        start_age = int(initial_tyre_age) if stint_idx == 1 else 1

        for lap_num in range(s_start, s_end + 1):
            tyre_age = start_age + (lap_num - s_start)
            fuel_pen = float(fuel_effect_sec_per_lap) * (total_laps - lap_num)
            deg_pen = deg_rate * max(0, tyre_age - 1)
            start_pen = float(start_lap_penalty_sec) if lap_num == 1 else 0.0
            pit_pen = float(pit_loss_sec) if lap_num in pit_set else 0.0

            lap_time = (
                float(base_zero_fuel_soft_pace_sec)
                + comp_offset
                + deg_pen
                + fuel_pen
                + start_pen
                + pit_pen
            )
            cum_time += lap_time
            lap_rows.append(
                {
                    "lap_number": lap_num,
                    "stint": stint_idx,
                    "compound": comp,
                    "tyre_life": tyre_age,
                    "pit_stop_applied": lap_num in pit_set,
                    "sim_lap_time_sec": round(lap_time, 3),
                    "cum_sim_time_sec": round(cum_time, 3),
                    "is_simulated": True,
                }
            )

    stint_lengths = [end - start + 1 for start, end, _ in stint_specs]
    seq = " -> ".join(c for _, _, c in stint_specs)
    label = strategy_label or f"{len(pit_laps)}-Stop ({seq})"

    return {
        "is_simulated": True,
        "strategy_label": label,
        "num_stops": len(pit_laps),
        "compound_sequence": seq,
        "pit_laps": list(pit_laps),
        "stint_lengths": "-".join(str(x) for x in stint_lengths),
        "simulated_total_time_sec": round(cum_time, 3),
        "mean_sim_lap_time_sec": round(cum_time / total_laps, 3),
        "laps_df": pd.DataFrame(lap_rows),
    }


def sweep_one_stop_window(
    total_laps: int,
    compounds: tuple[str, str],
    base_zero_fuel_soft_pace_sec: float,
    compound_offsets_sec: dict[str, float] | None = None,
    compound_deg_rates: dict[str, float] | None = None,
    pit_loss_sec: float = 24.5,
    fuel_effect_sec_per_lap: float = 0.055,
    start_lap_penalty_sec: float = 1.5,
    min_stint_laps: int = 8,
) -> pd.DataFrame:
    """Evaluate all feasible 1-stop pit laps and return predicted total race times."""
    rows = []
    for p1 in range(min_stint_laps, total_laps - min_stint_laps + 1):
        sim = simulate_race_strategy(
            total_laps=total_laps,
            stint_compounds=list(compounds),
            pit_laps=[p1],
            base_zero_fuel_soft_pace_sec=base_zero_fuel_soft_pace_sec,
            compound_offsets_sec=compound_offsets_sec,
            compound_deg_rates=compound_deg_rates,
            pit_loss_sec=pit_loss_sec,
            fuel_effect_sec_per_lap=fuel_effect_sec_per_lap,
            start_lap_penalty_sec=start_lap_penalty_sec,
        )
        rows.append(
            {
                "pit_lap_1": p1,
                "stint_lengths": sim["stint_lengths"],
                "compound_sequence": sim["compound_sequence"],
                "simulated_total_time_sec": sim["simulated_total_time_sec"],
                "is_simulated": True,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        best_time = df["simulated_total_time_sec"].min()
        df["delta_to_optimal_sec"] = (df["simulated_total_time_sec"] - best_time).round(3)
    return df


def sweep_two_stop_windows(
    total_laps: int,
    compounds: tuple[str, str, str],
    base_zero_fuel_soft_pace_sec: float,
    compound_offsets_sec: dict[str, float] | None = None,
    compound_deg_rates: dict[str, float] | None = None,
    pit_loss_sec: float = 24.5,
    fuel_effect_sec_per_lap: float = 0.055,
    start_lap_penalty_sec: float = 1.5,
    min_stint_laps: int = 8,
    step: int = 2,
) -> pd.DataFrame:
    """Evaluate feasible 2-stop (pit_lap_1, pit_lap_2) combinations."""
    rows = []
    for p1 in range(min_stint_laps, total_laps - 2 * min_stint_laps + 1, step):
        for p2 in range(p1 + min_stint_laps, total_laps - min_stint_laps + 1, step):
            sim = simulate_race_strategy(
                total_laps=total_laps,
                stint_compounds=list(compounds),
                pit_laps=[p1, p2],
                base_zero_fuel_soft_pace_sec=base_zero_fuel_soft_pace_sec,
                compound_offsets_sec=compound_offsets_sec,
                compound_deg_rates=compound_deg_rates,
                pit_loss_sec=pit_loss_sec,
                fuel_effect_sec_per_lap=fuel_effect_sec_per_lap,
                start_lap_penalty_sec=start_lap_penalty_sec,
            )
            rows.append(
                {
                    "pit_lap_1": p1,
                    "pit_lap_2": p2,
                    "stint_lengths": sim["stint_lengths"],
                    "compound_sequence": sim["compound_sequence"],
                    "simulated_total_time_sec": sim["simulated_total_time_sec"],
                    "is_simulated": True,
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        best_time = df["simulated_total_time_sec"].min()
        df["delta_to_optimal_sec"] = (df["simulated_total_time_sec"] - best_time).round(3)
    return df


def compare_simulated_strategies(
    simulations: list[dict[str, Any]],
    historical_total_time_sec: float | None = None,
    historical_strategy: str | None = None,
    historical_pit_laps: str | None = None,
) -> pd.DataFrame:
    """Build a comparison table clearly separating [SIMULATED] vs [HISTORICAL ACTUAL]."""
    rows = []
    if historical_total_time_sec is not None:
        rows.append(
            {
                "record_type": "HISTORICAL ACTUAL",
                "strategy_label": f"Actual Race ({historical_strategy or 'N/A'})",
                "num_stops": None,
                "pit_laps": str(historical_pit_laps or ""),
                "stint_lengths": "Actual",
                "total_time_sec": round(float(historical_total_time_sec), 3),
                "delta_vs_historical_sec": 0.0,
            }
        )

    for sim in simulations:
        tot = float(sim["simulated_total_time_sec"])
        delta = (
            round(tot - float(historical_total_time_sec), 3)
            if historical_total_time_sec is not None
            else None
        )
        rows.append(
            {
                "record_type": "SIMULATED PREDICTION",
                "strategy_label": sim["strategy_label"],
                "num_stops": sim["num_stops"],
                "pit_laps": ", ".join(str(p) for p in sim["pit_laps"]),
                "stint_lengths": sim["stint_lengths"],
                "total_time_sec": round(tot, 3),
                "delta_vs_historical_sec": delta,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 6 Module C Pit-Stop Strategy analysis.")
    parser.add_argument("--race-id", type=int, default=1)
    parser.add_argument("--drivers", nargs="+", default=["VER", "LEC"])
    args = parser.parse_args()

    res = run_pit_stop_analysis(
        race_id=args.race_id,
        drivers=args.drivers,
        save_outputs=True,
    )
    print("=== MODULE C: SELECTED DRIVERS PIT STOPS ===")
    print(res["pits_selected"].to_string(index=False))
    print("\n=== MODULE C: SELECTED DRIVERS STRATEGY SUMMARY ===")
    print(res["strategy_selected"].to_string(index=False))
    print("\n=== MODULE C: FIELD STRATEGY PATTERNS ===")
    print(res["strategy_patterns"].to_string(index=False))


if __name__ == "__main__":
    main()
