"""Stage 5: Lap-Time Performance & Tyre Degradation Engineering Analysis.

Implements Module A (Lap-Time Analysis) and Module B (Tyre Degradation Analysis):
    - Representative clean-lap filtering (excluding Lap 1 standing start, pit
      in/out laps, inaccurate timing, and SC/VSC/traffic outliers).
    - Fuel-load mass correction (normalizing lap times to end-of-race low fuel).
    - Driver pace summary, consistency metrics (SD, IQR, CV%), sector deltas,
      theoretical best lap, and race-lap progression.
    - Linear regression tyre degradation rates (seconds per lap) at both
      stint level and within-stint-centered compound level (SOFT / MEDIUM / HARD).
    - Weather & track-temperature evolution context.

Engineering disclaimer:
    Lap-time deterioration is NOT identical to physical tyre wear. Observed pace
    loss mixes mechanical/thermal tyre degradation (abrasion, graining,
    blistering, thermal overheating) with fuel burn, track evolution, traffic,
    wind shifts, and driver management (lift-and-coast / tyre saving).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import linregress, t as student_t

from src.database import DEFAULT_DB_PATH, load_race_tables

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Standard dry/wet Pirelli compound order
STANDARD_DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")

# Approximate F1 fuel-mass lap-time sensitivity:
# ~1.8 kg/lap burn * ~0.030-0.032 s/kg ≈ 0.055 s/lap pace improvement from mass loss alone.
DEFAULT_FUEL_EFFECT_SEC_PER_LAP = 0.055


def get_tyre_degradation_engineering_notes(
    fuel_effect_sec_per_lap: float = DEFAULT_FUEL_EFFECT_SEC_PER_LAP,
) -> list[str]:
    """Return explicit engineering caveats for interpreting lap-time degradation."""
    return [
        (
            "Lap-time deterioration is NOT identical to physical rubber tread wear: "
            "surface graining, thermal overheating, blistering, and carcass stiffness "
            "changes can slow a car even when measurable tread depth remains."
        ),
        (
            f"Fuel-load burn (~1.7-1.9 kg/lap, configured sensitivity {fuel_effect_sec_per_lap:.3f} s/lap) "
            "masks raw tyre degradation. Without fuel correction, raw stint slopes understate true tyre loss."
        ),
        (
            "Traffic, dirty air, DRS trains, blue flags, and overtaking battles add "
            "stochastic lap-time noise; outlier filtering isolates representative free-air pace."
        ),
        (
            "Track evolution (rubber deposition increasing grip) and track cooling "
            "(e.g., twilight races like Bahrain where track temp drops 4-5 C) shift "
            "baseline grip and air density across the race."
        ),
        (
            "Safety Car (SC), Virtual Safety Car (VSC), and yellow-flag laps are "
            "excluded from regression via timing accuracy and robust median-ratio thresholds."
        ),
        (
            "Different stints experience different fuel loads, track temperatures, and "
            "strategic pace targets (pushing vs. tyre management), so stint-level slopes "
            "must be evaluated separately alongside fixed-effects pooled compound curves."
        ),
        (
            "Observational OLS slopes quantify statistical pace association with tyre age, "
            "not direct causal physical wear without controlled track/stint randomization."
        ),
    ]


def prepare_analysis_laps(
    laps_df: pd.DataFrame,
    fuel_effect_sec_per_lap: float = DEFAULT_FUEL_EFFECT_SEC_PER_LAP,
    outlier_threshold_pct: float = 0.07,
) -> pd.DataFrame:
    """Annotate laps with clean-pace flags, exclusion reasons, and fuel-corrected times.

    Fuel-load correction formula (referenced to end-of-race low fuel at N_total):
        t_fuel_corrected(L) = t_raw(L) - fuel_effect * (N_total - L)
    This subtracts the time penalty caused by carrying extra fuel on earlier laps,
    isolating tyre degradation and track evolution.
    """
    if laps_df is None or laps_df.empty:
        return pd.DataFrame()

    df = laps_df.copy()
    df["lap_time"] = pd.to_numeric(df["lap_time"], errors="coerce")
    df["lap_number"] = pd.to_numeric(df["lap_number"], errors="coerce")
    df["tyre_life"] = pd.to_numeric(df["tyre_life"], errors="coerce")
    df["stint"] = pd.to_numeric(df["stint"], errors="coerce")

    total_race_laps = int(df["lap_number"].max()) if df["lap_number"].notna().any() else 0

    # Identify clean vs excluded laps with transparent reasons
    is_missing = df["lap_time"].isna()
    is_lap_1 = df["lap_number"] <= 1
    is_pit = df["pit_in_time"].notna() | df["pit_out_time"].notna()
    is_inaccurate = df["is_accurate"].fillna(0).astype(int) == 0

    # Compute per-driver baseline median on non-pit, >Lap-1 accurate laps to catch SC/VSC/major outliers
    base_mask = (~is_missing) & (~is_lap_1) & (~is_pit) & (~is_inaccurate)
    driver_medians = df.loc[base_mask].groupby("driver_code")["lap_time"].median().to_dict()
    global_median = float(df.loc[base_mask, "lap_time"].median()) if base_mask.any() else np.nan

    is_outlier = pd.Series(False, index=df.index)
    for idx, row in df.loc[base_mask].iterrows():
        ref = driver_medians.get(row["driver_code"], global_median)
        if pd.notna(ref) and ref > 0 and row["lap_time"] > ref * (1.0 + outlier_threshold_pct):
            is_outlier.loc[idx] = True

    reasons = np.where(
        is_missing,
        "missing_lap_time",
        np.where(
            is_lap_1,
            "lap_1_standing_start",
            np.where(
                is_pit,
                "pit_in_or_out_lap",
                np.where(
                    is_inaccurate,
                    "inaccurate_timing_or_flag",
                    np.where(is_outlier, "sc_vsc_or_traffic_outlier", "clean"),
                ),
            ),
        ),
    )
    df["exclusion_reason"] = reasons
    df["is_clean_pace"] = df["exclusion_reason"] == "clean"

    # Fuel correction referenced to final race lap (zero remaining fuel baseline)
    df["fuel_correction_sec"] = np.where(
        df["lap_time"].notna() & (total_race_laps > 0),
        fuel_effect_sec_per_lap * (total_race_laps - df["lap_number"]),
        np.nan,
    )
    df["fuel_corrected_lap_time"] = df["lap_time"] - df["fuel_correction_sec"]

    # Rolling 5-lap median on clean laps for smooth race-pace visualization
    df = df.sort_values(["driver_code", "lap_number"]).reset_index(drop=True)
    df["rolling_5_clean_median"] = np.nan
    for drv, grp in df.groupby("driver_code"):
        clean_series = grp["lap_time"].where(grp["is_clean_pace"])
        rolled = clean_series.rolling(window=5, min_periods=1, center=True).median()
        df.loc[grp.index, "rolling_5_clean_median"] = rolled.where(grp["is_clean_pace"])

    return df


def compute_driver_lap_summary(
    prepared_laps: pd.DataFrame,
    drivers: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Module A: Compute lap-time summary & consistency metrics per driver."""
    columns = [
        "driver_code",
        "driver_name",
        "team_name",
        "total_laps",
        "clean_laps",
        "avg_lap_time_all",
        "avg_lap_time_clean",
        "median_lap_time_clean",
        "fastest_lap_time",
        "fastest_lap_number",
        "fastest_lap_compound",
        "theoretical_best_lap",
        "lap_time_std_clean",
        "lap_time_iqr_clean",
        "lap_time_cv_pct",
    ]
    if prepared_laps is None or prepared_laps.empty:
        return pd.DataFrame(columns=columns)

    df = prepared_laps
    if drivers is not None:
        selected = [str(d).strip().upper() for d in drivers]
        df = df[df["driver_code"].isin(selected)]

    rows = []
    for drv_code, grp in df.groupby("driver_code", sort=True):
        valid = grp.dropna(subset=["lap_time"])
        clean = grp[grp["is_clean_pace"]].dropna(subset=["lap_time"])

        if valid.empty:
            continue

        fastest_row = valid.sort_values("lap_time").iloc[0]
        clean_times = clean["lap_time"] if not clean.empty else valid["lap_time"]

        q75 = float(clean_times.quantile(0.75))
        q25 = float(clean_times.quantile(0.25))
        mean_clean = float(clean_times.mean())
        std_clean = float(clean_times.std(ddof=1)) if len(clean_times) > 1 else 0.0

        s1_min = valid["sector_1_time"].dropna().min()
        s2_min = valid["sector_2_time"].dropna().min()
        s3_min = valid["sector_3_time"].dropna().min()
        theo_best = (
            float(s1_min + s2_min + s3_min)
            if pd.notna(s1_min) and pd.notna(s2_min) and pd.notna(s3_min)
            else None
        )

        rows.append(
            {
                "driver_code": drv_code,
                "driver_name": grp["driver_name"].dropna().iloc[0] if not grp["driver_name"].dropna().empty else None,
                "team_name": grp["team_name"].dropna().iloc[0] if not grp["team_name"].dropna().empty else None,
                "total_laps": int(len(grp)),
                "clean_laps": int(len(clean)),
                "avg_lap_time_all": round(float(valid["lap_time"].mean()), 4),
                "avg_lap_time_clean": round(mean_clean, 4),
                "median_lap_time_clean": round(float(clean_times.median()), 4),
                "fastest_lap_time": round(float(fastest_row["lap_time"]), 4),
                "fastest_lap_number": int(fastest_row["lap_number"]),
                "fastest_lap_compound": fastest_row["compound"],
                "theoretical_best_lap": round(theo_best, 4) if theo_best is not None else None,
                "lap_time_std_clean": round(std_clean, 4),
                "lap_time_iqr_clean": round(q75 - q25, 4),
                "lap_time_cv_pct": round(100.0 * std_clean / mean_clean, 3) if mean_clean > 0 else 0.0,
            }
        )

    out = pd.DataFrame(rows, columns=columns)
    if not out.empty:
        out = out.sort_values("avg_lap_time_clean").reset_index(drop=True)
    return out


def compute_sector_comparison(
    prepared_laps: pd.DataFrame,
    drivers: Iterable[str] = ("VER", "LEC"),
) -> dict[str, Any]:
    """Module A: Compare sector 1, 2, 3 mean, median, and fastest splits across drivers."""
    selected = [str(d).strip().upper() for d in drivers]
    df = prepared_laps[prepared_laps["driver_code"].isin(selected)].copy()
    clean = df[df["is_clean_pace"]].copy()
    if clean.empty:
        clean = df.dropna(subset=["lap_time"]).copy()

    per_driver_rows = []
    for drv_code in selected:
        sub = clean[clean["driver_code"] == drv_code]
        all_sub = df[df["driver_code"] == drv_code]
        if sub.empty and all_sub.empty:
            continue
        ref = sub if not sub.empty else all_sub
        row = {"driver_code": drv_code, "clean_laps": int(len(sub))}
        for s_idx in (1, 2, 3):
            col = f"sector_{s_idx}_time"
            vals = ref[col].dropna()
            all_vals = all_sub[col].dropna()
            row[f"s{s_idx}_mean"] = round(float(vals.mean()), 4) if not vals.empty else None
            row[f"s{s_idx}_median"] = round(float(vals.median()), 4) if not vals.empty else None
            row[f"s{s_idx}_best"] = round(float(all_vals.min()), 4) if not all_vals.empty else None
        per_driver_rows.append(row)

    per_driver_df = pd.DataFrame(per_driver_rows)

    pairwise_delta: dict[str, Any] = {}
    if len(selected) >= 2 and len(per_driver_df) >= 2:
        d_a = per_driver_df[per_driver_df["driver_code"] == selected[0]]
        d_b = per_driver_df[per_driver_df["driver_code"] == selected[1]]
        if not d_a.empty and not d_b.empty:
            ra, rb = d_a.iloc[0], d_b.iloc[0]
            pairwise_delta = {
                "driver_a": selected[0],
                "driver_b": selected[1],
                "note": f"Positive delta means {selected[1]} is slower than {selected[0]} (seconds).",
            }
            for s_idx in (1, 2, 3):
                ma, mb = ra.get(f"s{s_idx}_mean"), rb.get(f"s{s_idx}_mean")
                ba, bb = ra.get(f"s{s_idx}_best"), rb.get(f"s{s_idx}_best")
                pairwise_delta[f"s{s_idx}_mean_delta_sec"] = (
                    round(float(mb - ma), 4) if ma is not None and mb is not None else None
                )
                pairwise_delta[f"s{s_idx}_best_delta_sec"] = (
                    round(float(bb - ba), 4) if ba is not None and bb is not None else None
                )

    return {
        "per_driver": per_driver_df,
        "pairwise_delta": pairwise_delta,
    }


def compute_lap_progression(
    prepared_laps: pd.DataFrame,
    driver_a: str = "VER",
    driver_b: str = "LEC",
) -> pd.DataFrame:
    """Compare two drivers lap-by-lap across the race, including cumulative gap."""
    a = prepared_laps[prepared_laps["driver_code"] == driver_a.upper()][
        [
            "lap_number", "lap_time", "fuel_corrected_lap_time",
            "rolling_5_clean_median", "compound", "tyre_life", "stint", "is_clean_pace",
        ]
    ].rename(
        columns={
            "lap_time": f"lap_time_{driver_a}",
            "fuel_corrected_lap_time": f"fuel_corrected_{driver_a}",
            "rolling_5_clean_median": f"rolling_5_{driver_a}",
            "compound": f"compound_{driver_a}",
            "tyre_life": f"tyre_life_{driver_a}",
            "stint": f"stint_{driver_a}",
            "is_clean_pace": f"is_clean_{driver_a}",
        }
    )
    b = prepared_laps[prepared_laps["driver_code"] == driver_b.upper()][
        [
            "lap_number", "lap_time", "fuel_corrected_lap_time",
            "rolling_5_clean_median", "compound", "tyre_life", "stint", "is_clean_pace",
        ]
    ].rename(
        columns={
            "lap_time": f"lap_time_{driver_b}",
            "fuel_corrected_lap_time": f"fuel_corrected_{driver_b}",
            "rolling_5_clean_median": f"rolling_5_{driver_b}",
            "compound": f"compound_{driver_b}",
            "tyre_life": f"tyre_life_{driver_b}",
            "stint": f"stint_{driver_b}",
            "is_clean_pace": f"is_clean_{driver_b}",
        }
    )

    merged = pd.merge(a, b, on="lap_number", how="outer").sort_values("lap_number").reset_index(drop=True)
    col_a = f"lap_time_{driver_a}"
    col_b = f"lap_time_{driver_b}"
    merged["lap_delta_b_minus_a"] = merged[col_b] - merged[col_a]
    merged["cumulative_gap_b_minus_a"] = merged["lap_delta_b_minus_a"].cumsum()
    return merged


def compute_stint_degradation(
    prepared_laps: pd.DataFrame,
    drivers: Iterable[str] | None = None,
    min_clean_laps: int = 4,
) -> pd.DataFrame:
    """Module B: Fit linear regression of lap time vs. tyre_life per driver stint.

    Fits both raw clean lap time and fuel-corrected clean lap time against ``tyre_life``
    so the user can observe how fuel burn masks tyre degradation.
    """
    columns = [
        "driver_code",
        "stint",
        "compound",
        "stint_start_lap",
        "stint_end_lap",
        "total_stint_laps",
        "clean_laps_used",
        "start_tyre_life",
        "end_tyre_life",
        "mean_raw_lap_time",
        "mean_fuel_corrected_lap_time",
        "raw_deg_sec_per_lap",
        "raw_r2",
        "raw_p_value",
        "fuel_corrected_deg_sec_per_lap",
        "fuel_corrected_intercept",
        "fuel_corrected_r2",
        "fuel_corrected_p_value",
        "regression_status",
    ]
    if prepared_laps is None or prepared_laps.empty:
        return pd.DataFrame(columns=columns)

    df = prepared_laps.copy()
    if drivers is not None:
        selected = [str(d).strip().upper() for d in drivers]
        df = df[df["driver_code"].isin(selected)]

    rows = []
    for (drv_code, stint_num), grp in df.dropna(subset=["stint"]).groupby(["driver_code", "stint"]):
        compound = grp["compound"].dropna().iloc[0] if not grp["compound"].dropna().empty else None
        clean = grp[grp["is_clean_pace"]].dropna(
            subset=["tyre_life", "lap_time", "fuel_corrected_lap_time"]
        )

        raw_slope = raw_r2 = raw_p = None
        fc_slope = fc_intercept = fc_r2 = fc_p = None
        status = "INSUFFICIENT_CLEAN_LAPS"

        if len(clean) >= min_clean_laps and clean["tyre_life"].nunique() >= 2:
            x = clean["tyre_life"].to_numpy(dtype=float)
            y_raw = clean["lap_time"].to_numpy(dtype=float)
            y_fc = clean["fuel_corrected_lap_time"].to_numpy(dtype=float)

            reg_raw = linregress(x, y_raw)
            reg_fc = linregress(x, y_fc)

            raw_slope = round(float(reg_raw.slope), 5)
            raw_r2 = round(float(reg_raw.rvalue ** 2), 4)
            raw_p = round(float(reg_raw.pvalue), 5)

            fc_slope = round(float(reg_fc.slope), 5)
            fc_intercept = round(float(reg_fc.intercept), 4)
            fc_r2 = round(float(reg_fc.rvalue ** 2), 4)
            fc_p = round(float(reg_fc.pvalue), 5)
            status = "OK"

        rows.append(
            {
                "driver_code": drv_code,
                "stint": int(stint_num),
                "compound": compound,
                "stint_start_lap": int(grp["lap_number"].min()),
                "stint_end_lap": int(grp["lap_number"].max()),
                "total_stint_laps": int(len(grp)),
                "clean_laps_used": int(len(clean)),
                "start_tyre_life": int(grp["tyre_life"].min()) if grp["tyre_life"].notna().any() else None,
                "end_tyre_life": int(grp["tyre_life"].max()) if grp["tyre_life"].notna().any() else None,
                "mean_raw_lap_time": round(float(clean["lap_time"].mean()), 4) if not clean.empty else None,
                "mean_fuel_corrected_lap_time": round(float(clean["fuel_corrected_lap_time"].mean()), 4)
                if not clean.empty
                else None,
                "raw_deg_sec_per_lap": raw_slope,
                "raw_r2": raw_r2,
                "raw_p_value": raw_p,
                "fuel_corrected_deg_sec_per_lap": fc_slope,
                "fuel_corrected_intercept": fc_intercept,
                "fuel_corrected_r2": fc_r2,
                "fuel_corrected_p_value": fc_p,
                "regression_status": status,
            }
        )

    out = pd.DataFrame(rows, columns=columns)
    if not out.empty:
        out = out.sort_values(["driver_code", "stint"]).reset_index(drop=True)
    return out


def compute_centered_compound_laps(
    prepared_laps: pd.DataFrame,
    min_stint_clean_laps: int = 2,
) -> pd.DataFrame:
    """Compute within-stint fixed-effects demeaned observations for each compound.

    For each stint i with >= ``min_stint_clean_laps`` and >= 2 distinct tyre ages:
        x_within = tyre_life - mean_stint(tyre_life)
        y_within = fuel_corrected_lap_time - mean_stint(fuel_corrected_lap_time)
    """
    if prepared_laps is None or prepared_laps.empty:
        return pd.DataFrame()

    clean = prepared_laps[prepared_laps["is_clean_pace"]].dropna(
        subset=["driver_code", "compound", "stint", "tyre_life", "fuel_corrected_lap_time"]
    ).copy()
    if clean.empty:
        return pd.DataFrame()

    # Keep only stints that contribute within-stint variation (>=2 laps and >=2 tyre ages)
    stint_stats = clean.groupby(["driver_code", "stint", "compound"]).agg(
        n=("tyre_life", "count"),
        u=("tyre_life", "nunique"),
    )
    valid_keys = set(stint_stats[(stint_stats["n"] >= min_stint_clean_laps) & (stint_stats["u"] >= 2)].index)
    if not valid_keys:
        return pd.DataFrame()

    mask = [
        (r["driver_code"], r["stint"], r["compound"]) in valid_keys
        for _, r in clean.iterrows()
    ]
    valid = clean.loc[mask].copy()
    grp_cols = ["driver_code", "stint", "compound"]
    valid["x_within"] = valid["tyre_life"] - valid.groupby(grp_cols)["tyre_life"].transform("mean")
    valid["y_within"] = valid["fuel_corrected_lap_time"] - valid.groupby(grp_cols)["fuel_corrected_lap_time"].transform("mean")
    return valid


def compute_compound_curve_points(
    prepared_laps: pd.DataFrame,
    compound_deg_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Align each stint to tyre_life=1 using fixed-effects slopes for clean plotting.

    For stint i on compound C with estimated fixed-effects slope beta:
        stint_fresh_anchor = mean_stint(y) - beta * (mean_stint(tyre_life) - 1)
        stint_pace_delta   = fuel_corrected_lap_time - stint_fresh_anchor
    """
    within_df = compute_centered_compound_laps(prepared_laps, min_stint_clean_laps=2)
    if within_df.empty:
        return pd.DataFrame()

    if compound_deg_df is None or compound_deg_df.empty:
        compound_deg_df = compute_compound_degradation(prepared_laps)

    slope_map = {
        str(r["compound"]): float(r["pooled_fc_deg_sec_per_lap"])
        for _, r in compound_deg_df.iterrows()
        if pd.notna(r.get("pooled_fc_deg_sec_per_lap"))
    }
    within_df["fe_slope"] = within_df["compound"].map(slope_map).fillna(0.0)
    grp_cols = ["driver_code", "stint", "compound"]
    stint_mean_y = within_df.groupby(grp_cols)["fuel_corrected_lap_time"].transform("mean")
    stint_mean_x = within_df.groupby(grp_cols)["tyre_life"].transform("mean")
    within_df["stint_pace_delta"] = within_df["fuel_corrected_lap_time"] - (
        stint_mean_y - within_df["fe_slope"] * (stint_mean_x - 1.0)
    )
    return within_df


def compute_compound_degradation(
    prepared_laps: pd.DataFrame,
    min_clean_laps: int = 6,
) -> pd.DataFrame:
    """Module B: Compare SOFT, MEDIUM, and HARD performance using fixed-effects OLS.

    Methodology (Within-Stint Fixed-Effects Demeaning):
        Each stint i is demeaned around its own clean-lap mean:
            x_within = tyre_life - mean_stint(tyre_life)
            y_within = fuel_corrected_lap_time - mean_stint(fuel_corrected_lap_time)
        Regressing y_within on x_within absorbs car-speed differences, starting
        tyre-age offsets, and Safety-Car restart level shifts without initial-lap bias.
        P-values use fixed-effects residual degrees of freedom (N - K_stints - 1).
        Compounds absent from the session are reported as ``NOT_USED_IN_SESSION``.
    """
    columns = [
        "compound",
        "status",
        "total_laps",
        "clean_laps",
        "stints_count",
        "mean_raw_lap_time",
        "mean_fuel_corrected_lap_time",
        "fastest_lap_time",
        "max_tyre_life_observed",
        "pooled_fc_deg_sec_per_lap",
        "pooled_fc_r2",
        "pooled_fc_p_value",
    ]
    if prepared_laps is None or prepared_laps.empty:
        return pd.DataFrame(columns=columns)

    clean_all = prepared_laps[prepared_laps["is_clean_pace"]].dropna(
        subset=["compound", "stint", "tyre_life", "fuel_corrected_lap_time"]
    ).copy()
    within_df = compute_centered_compound_laps(prepared_laps, min_stint_clean_laps=2)

    observed_compounds = [str(c) for c in prepared_laps["compound"].dropna().unique()]
    ordered_compounds = list(STANDARD_DRY_COMPOUNDS) + [
        c for c in sorted(observed_compounds) if c not in STANDARD_DRY_COMPOUNDS
    ]

    rows = []
    for comp in ordered_compounds:
        all_comp = prepared_laps[prepared_laps["compound"] == comp]
        if all_comp.empty:
            rows.append(
                {
                    "compound": comp,
                    "status": "NOT_USED_IN_SESSION",
                    "total_laps": 0,
                    "clean_laps": 0,
                    "stints_count": 0,
                    "mean_raw_lap_time": None,
                    "mean_fuel_corrected_lap_time": None,
                    "fastest_lap_time": None,
                    "max_tyre_life_observed": None,
                    "pooled_fc_deg_sec_per_lap": None,
                    "pooled_fc_r2": None,
                    "pooled_fc_p_value": None,
                }
            )
            continue

        clean_comp = clean_all[clean_all["compound"] == comp] if not clean_all.empty else pd.DataFrame()
        fe_comp = within_df[within_df["compound"] == comp] if not within_df.empty else pd.DataFrame()

        slope = r2 = p_val = None
        if len(fe_comp) >= min_clean_laps and fe_comp["x_within"].nunique() >= 2:
            x_w = fe_comp["x_within"].to_numpy(dtype=float)
            y_w = fe_comp["y_within"].to_numpy(dtype=float)
            reg = linregress(x_w, y_w)
            slope = round(float(reg.slope), 5)
            r_sq = float(reg.rvalue ** 2)
            r2 = round(r_sq, 4)

            # Fixed-effects degrees of freedom: N - K_stints - 1
            k_stints = int(fe_comp[["driver_code", "stint"]].drop_duplicates().shape[0])
            df_resid = len(fe_comp) - k_stints - 1
            if df_resid > 0 and r_sq < 1.0:
                t_stat = abs(float(reg.rvalue)) * np.sqrt(df_resid / (1.0 - r_sq))
                p_val = round(float(2.0 * student_t.sf(t_stat, df=df_resid)), 6)
            else:
                p_val = round(float(reg.pvalue), 6)

        valid_times = all_comp["lap_time"].dropna()
        rows.append(
            {
                "compound": comp,
                "status": "OBSERVED",
                "total_laps": int(len(all_comp)),
                "clean_laps": int(len(clean_comp)),
                "stints_count": int(all_comp.dropna(subset=["stint"])[["driver_code", "stint"]].drop_duplicates().shape[0]),
                "mean_raw_lap_time": round(float(clean_comp["lap_time"].mean()), 4)
                if not clean_comp.empty
                else None,
                "mean_fuel_corrected_lap_time": round(float(clean_comp["fuel_corrected_lap_time"].mean()), 4)
                if not clean_comp.empty
                else None,
                "fastest_lap_time": round(float(valid_times.min()), 4) if not valid_times.empty else None,
                "max_tyre_life_observed": int(all_comp["tyre_life"].max())
                if all_comp["tyre_life"].notna().any()
                else None,
                "pooled_fc_deg_sec_per_lap": slope,
                "pooled_fc_r2": r2,
                "pooled_fc_p_value": p_val,
            }
        )

    return pd.DataFrame(rows, columns=columns)


def summarize_weather_conditions(weather_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize session weather and track-temperature evolution."""
    if weather_df is None or weather_df.empty:
        return {"available": False}

    air = pd.to_numeric(weather_df["air_temperature"], errors="coerce").dropna()
    track = pd.to_numeric(weather_df["track_temperature"], errors="coerce").dropna()
    hum = pd.to_numeric(weather_df["humidity"], errors="coerce").dropna()
    wind = pd.to_numeric(weather_df["wind_speed"], errors="coerce").dropna()
    rain = pd.to_numeric(weather_df["rainfall"], errors="coerce").dropna()

    return {
        "available": True,
        "samples": int(len(weather_df)),
        "air_temp_start_c": round(float(air.iloc[0]), 2) if not air.empty else None,
        "air_temp_end_c": round(float(air.iloc[-1]), 2) if not air.empty else None,
        "air_temp_mean_c": round(float(air.mean()), 2) if not air.empty else None,
        "track_temp_start_c": round(float(track.iloc[0]), 2) if not track.empty else None,
        "track_temp_end_c": round(float(track.iloc[-1]), 2) if not track.empty else None,
        "track_temp_delta_c": round(float(track.iloc[-1] - track.iloc[0]), 2) if len(track) >= 2 else None,
        "track_temp_mean_c": round(float(track.mean()), 2) if not track.empty else None,
        "humidity_mean_pct": round(float(hum.mean()), 2) if not hum.empty else None,
        "wind_speed_mean_ms": round(float(wind.mean()), 2) if not wind.empty else None,
        "wind_speed_max_ms": round(float(wind.max()), 2) if not wind.empty else None,
        "rainfall_detected": bool((rain > 0).any()) if not rain.empty else False,
    }


def run_race_analysis(
    race_id: int = 1,
    drivers: Iterable[str] = ("VER", "LEC"),
    db_path: Path | str = DEFAULT_DB_PATH,
    fuel_effect_sec_per_lap: float = DEFAULT_FUEL_EFFECT_SEC_PER_LAP,
    save_outputs: bool = True,
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
) -> dict[str, Any]:
    """Run complete Module A & Module B analysis from SQLite and optionally save outputs."""
    selected = [str(d).strip().upper() for d in drivers]
    tables = load_race_tables(race_id=race_id, db_path=db_path)
    if tables["race"].empty:
        raise ValueError(f"Race ID {race_id} not found in {db_path}.")

    race_info = tables["race"].iloc[0].to_dict()
    prepared_laps = prepare_analysis_laps(
        tables["laps"],
        fuel_effect_sec_per_lap=fuel_effect_sec_per_lap,
    )

    driver_summary = compute_driver_lap_summary(prepared_laps, drivers=selected)
    full_field_summary = compute_driver_lap_summary(prepared_laps, drivers=None)
    sector_comparison = compute_sector_comparison(prepared_laps, drivers=selected)
    lap_progression = (
        compute_lap_progression(prepared_laps, selected[0], selected[1])
        if len(selected) >= 2
        else pd.DataFrame()
    )
    stint_degradation = compute_stint_degradation(prepared_laps, drivers=selected)
    all_stint_degradation = compute_stint_degradation(prepared_laps, drivers=None)
    compound_degradation = compute_compound_degradation(prepared_laps)
    weather_summary = summarize_weather_conditions(tables["weather"])
    notes = get_tyre_degradation_engineering_notes(fuel_effect_sec_per_lap=fuel_effect_sec_per_lap)

    if save_outputs:
        out_dir = Path(processed_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        prepared_laps.to_csv(out_dir / f"prepared_laps_race_{race_id}.csv", index=False)
        stint_degradation.to_csv(out_dir / f"stint_degradation_race_{race_id}.csv", index=False)
        compound_degradation.to_csv(out_dir / f"compound_degradation_race_{race_id}.csv", index=False)

        json_payload = {
            "race": race_info,
            "drivers_compared": selected,
            "fuel_effect_sec_per_lap": fuel_effect_sec_per_lap,
            "weather_summary": weather_summary,
            "driver_lap_summary": driver_summary.to_dict(orient="records"),
            "sector_comparison": {
                "per_driver": sector_comparison["per_driver"].to_dict(orient="records"),
                "pairwise_delta": sector_comparison["pairwise_delta"],
            },
            "stint_degradation": stint_degradation.to_dict(orient="records"),
            "compound_degradation": compound_degradation.to_dict(orient="records"),
            "engineering_notes": notes,
        }
        (out_dir / f"analysis_summary_race_{race_id}.json").write_text(
            json.dumps(json_payload, indent=2),
            encoding="utf-8",
        )

    return {
        "race": race_info,
        "prepared_laps": prepared_laps,
        "driver_summary": driver_summary,
        "full_field_summary": full_field_summary,
        "sector_comparison": sector_comparison,
        "lap_progression": lap_progression,
        "stint_degradation": stint_degradation,
        "all_stint_degradation": all_stint_degradation,
        "compound_degradation": compound_degradation,
        "weather_summary": weather_summary,
        "engineering_notes": notes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Stage 5 Lap-Time & Tyre Degradation Analysis on a stored race."
    )
    parser.add_argument("--race-id", type=int, default=1, help="SQLite race_id (default: 1)")
    parser.add_argument("--drivers", nargs="+", default=["VER", "LEC"], help="Drivers to compare")
    parser.add_argument(
        "--fuel-effect",
        type=float,
        default=DEFAULT_FUEL_EFFECT_SEC_PER_LAP,
        help="Fuel mass lap-time sensitivity in seconds/lap (default: 0.055)",
    )
    args = parser.parse_args()

    res = run_race_analysis(
        race_id=args.race_id,
        drivers=args.drivers,
        fuel_effect_sec_per_lap=args.fuel_effect,
        save_outputs=True,
    )
    print("=== WEATHER SUMMARY ===")
    print(json.dumps(res["weather_summary"], indent=2))
    print("\n=== MODULE A: DRIVER LAP-TIME SUMMARY ===")
    print(res["driver_summary"].to_string(index=False))
    print("\n=== MODULE A: SECTOR COMPARISON ===")
    print(res["sector_comparison"]["per_driver"].to_string(index=False))
    print("Pairwise delta:", res["sector_comparison"]["pairwise_delta"])
    print("\n=== MODULE B: STINT DEGRADATION (SELECTED DRIVERS) ===")
    print(res["stint_degradation"].to_string(index=False))
    print("\n=== MODULE B: COMPOUND DEGRADATION (FULL FIELD) ===")
    print(res["compound_degradation"].to_string(index=False))


if __name__ == "__main__":
    main()
