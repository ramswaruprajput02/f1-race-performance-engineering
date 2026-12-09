"""Stage 6 (Modules D & E): Vehicle Telemetry & Driver Performance Analysis.

Implements:
    - Speed, throttle, brake, RPM, and gear telemetry extraction per driver & lap.
    - Longitudinal acceleration and deceleration (m/s^2 and g) with explicit
      sampling-rate (~3.7-4.2 Hz) and quantization-noise documentation.
    - Objective corner / braking-zone detection (corner entry, apex min speed, exit speed).
    - Driver telemetry comparison on a common distance grid (speed delta & cumulative
      time delta across the lap).
    - Module E driver performance summary across laps (speed traps, braking share,
      full-throttle share, gear-shift count, and cornering profile).

Engineering guardrail:
    Telemetry differences describe *observed car-driver behavior* on track. They do
    NOT prove a specific underlying mechanical cause (e.g., brake overheating, diff
    locking, or suspension stiffness) without direct hardware/setup telemetry.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

from src.database import DEFAULT_DB_PATH, load_race_tables

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
GRAVITY_MS2 = 9.80665


def get_telemetry_engineering_notes() -> list[str]:
    """Return explicit methodological notes & physical limitations for telemetry analysis."""
    return [
        (
            "Longitudinal acceleration a_x = dv/dt is computed from discrete ~3.7-4.2 Hz "
            "speed samples (dt ≈ 0.24-0.27 s) quantized to integer km/h. A single 1 km/h "
            "quantization step over 0.24 s introduces ~1.16 m/s^2 (~0.12 g) of derivative noise, "
            "so Savitzky-Golay smoothing is applied before differentiation alongside raw dv/dt."
        ),
        (
            "Public telemetry omits road slope/banking, headwind/tailwind, tyre slip ratio, "
            "brake pressure (bar), and steering angle; therefore braking is analyzed via the "
            "binary brake switch (0/1) and speed deceleration profile."
        ),
        (
            "Telemetry differences (e.g., earlier braking, lower apex speed, or lower top speed) "
            "quantify on-track behavior but do NOT prove a mechanical or setup cause without "
            "dedicated sensor confirmation (brake temps, aero load, ride height, etc.)."
        ),
        (
            "Corner exit speed is evaluated over a bounded post-apex traction window "
            "(default 1.8 s after apex, truncated before any subsequent braking event or next apex). "
            "Because corner geometry varies across circuits, a fixed time window is a heuristic "
            "rather than a universal corner-exit boundary."
        ),
    ]


def compute_lap_telemetry_kinematics(lap_tel: pd.DataFrame) -> pd.DataFrame:
    """Compute elapsed time, smoothed speed, and longitudinal acceleration/deceleration.

    Returns a copy of ``lap_tel`` enriched with:
        - ``elapsed_sec``: seconds since first telemetry sample of the lap
        - ``speed_ms``: raw speed in m/s (speed / 3.6)
        - ``speed_smooth_kmh``: Savitzky-Golay smoothed speed (window=5, polyorder=2)
        - ``accel_raw_ms2``: unsmoothed dv/dt (m/s^2)
        - ``accel_smooth_ms2``: smoothed dv/dt (m/s^2)
        - ``longitudinal_g``: accel_smooth_ms2 / 9.80665
    """
    if lap_tel is None or lap_tel.empty:
        return pd.DataFrame()

    df = lap_tel.copy()
    df["ts_dt"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True, errors="coerce")
    df = df.sort_values("ts_dt").reset_index(drop=True)

    t_sec = (df["ts_dt"] - df["ts_dt"].iloc[0]).dt.total_seconds().to_numpy(dtype=float)
    df["elapsed_sec"] = np.round(t_sec, 4)

    speed_kmh = pd.to_numeric(df["speed"], errors="coerce").interpolate(limit_direction="both").to_numpy(dtype=float)
    speed_ms = speed_kmh / 3.6
    df["speed_ms"] = np.round(speed_ms, 4)

    if len(speed_kmh) >= 5:
        speed_smooth_kmh = savgol_filter(speed_kmh, window_length=5, polyorder=2)
    else:
        speed_smooth_kmh = speed_kmh.copy()
    speed_smooth_ms = speed_smooth_kmh / 3.6
    df["speed_smooth_kmh"] = np.round(speed_smooth_kmh, 3)

    # Guard against duplicate timestamps (dt == 0) when computing gradients
    dt_positive = np.diff(t_sec, prepend=t_sec[0] - 0.25)
    valid_time = np.all(np.diff(t_sec) > 0.01) if len(t_sec) > 1 else False

    if len(t_sec) >= 2 and valid_time:
        raw_acc = np.gradient(speed_ms, t_sec)
        # Resample onto a uniform 4 Hz (dt = 0.25 s) grid so Savitzky-Golay
        # operates on constant spacing without amplifying short-dt jitter.
        if t_sec[-1] > t_sec[0] + 0.5:
            uniform_dt = 0.25
            t_uniform = np.arange(t_sec[0], t_sec[-1] + 1e-6, uniform_dt)
            v_uniform = np.interp(t_uniform, t_sec, speed_ms)
            if len(v_uniform) >= 5:
                v_uniform_smooth = savgol_filter(v_uniform, window_length=5, polyorder=2)
            else:
                v_uniform_smooth = v_uniform
            a_uniform = np.gradient(v_uniform_smooth, uniform_dt)
            smooth_acc = np.interp(t_sec, t_uniform, a_uniform)
        else:
            smooth_acc = raw_acc
    elif len(t_sec) >= 2:
        # Clean strictly increasing surrogate time grid if duplicate timestamps occur
        safe_t = np.cumsum(np.where(dt_positive > 0.01, dt_positive, 0.25))
        raw_acc = np.gradient(speed_ms, safe_t)
        smooth_acc = np.gradient(speed_smooth_ms, safe_t)
    else:
        raw_acc = np.zeros_like(speed_ms)
        smooth_acc = np.zeros_like(speed_ms)

    # Clip only unphysical extreme spikes caused by telemetry dropouts
    df["accel_raw_ms2"] = np.round(np.clip(raw_acc, -80.0, 50.0), 3)
    df["accel_smooth_ms2"] = np.round(np.clip(smooth_acc, -65.0, 40.0), 3)
    df["longitudinal_g"] = np.round(df["accel_smooth_ms2"] / GRAVITY_MS2, 3)
    return df.drop(columns=["ts_dt"])


def detect_corner_events(
    kin_df: pd.DataFrame,
    min_prominence_kmh: float = 20.0,
    min_peak_distance_samples: int = 8,
    exit_window_sec: float = 1.8,
) -> pd.DataFrame:
    """Detect distinct corner apexes and measure entry, apex, and bounded exit speeds.

    Methodology:
        1. Identify local minima in ``speed_smooth_kmh`` with prominence >= 20 km/h.
        2. Entry speed: maximum speed in the braking approach window (up to 4.0 s before apex).
        3. Exit speed: maximum speed in a bounded post-apex traction window
           (up to ``exit_window_sec`` = 1.8 s after apex), truncated strictly before
           any subsequent braking initiation (``brake > 0`` after ``t_apex + 0.5 s``)
           or the next corner apex approach so exit speed never bleeds into the next corner.
        4. Peak deceleration: minimum ``longitudinal_g`` during the braking approach.
    """
    columns = [
        "corner_seq",
        "apex_distance_m",
        "entry_speed_kmh",
        "apex_speed_kmh",
        "exit_speed_kmh",
        "exit_window_sec",
        "speed_drop_kmh",
        "peak_braking_g",
        "apex_gear",
    ]
    if kin_df is None or len(kin_df) < 10:
        return pd.DataFrame(columns=columns)

    spd = pd.to_numeric(kin_df["speed_smooth_kmh"], errors="coerce").to_numpy(dtype=float)
    raw_spd = pd.to_numeric(kin_df["speed"], errors="coerce").to_numpy(dtype=float)
    dist = pd.to_numeric(kin_df["distance"], errors="coerce").to_numpy(dtype=float)
    t_sec = pd.to_numeric(kin_df["elapsed_sec"], errors="coerce").to_numpy(dtype=float)
    long_g = pd.to_numeric(kin_df["longitudinal_g"], errors="coerce").to_numpy(dtype=float)
    gears = pd.to_numeric(kin_df["gear"], errors="coerce").to_numpy(dtype=float)
    brk = pd.to_numeric(kin_df["brake"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    apex_indices, _ = find_peaks(
        -spd,
        prominence=min_prominence_kmh,
        distance=min_peak_distance_samples,
    )
    if len(apex_indices) == 0:
        return pd.DataFrame(columns=columns)

    rows = []
    for seq, idx in enumerate(apex_indices, start=1):
        t_apex = t_sec[idx]
        entry_mask = (t_sec >= t_apex - 4.0) & (t_sec <= t_apex)

        # Bound exit window before next braking onset or next apex approach
        next_apex_bound = (
            float(t_sec[apex_indices[seq]] - 0.8) if seq < len(apex_indices) else float(t_apex + exit_window_sec)
        )
        post_brake_times = t_sec[(t_sec > t_apex + 0.5) & (brk > 0)]
        next_brake_bound = float(post_brake_times[0]) if len(post_brake_times) > 0 else float(t_apex + exit_window_sec)
        t_exit_end = max(t_apex, min(t_apex + exit_window_sec, next_apex_bound, next_brake_bound))

        exit_mask = (t_sec >= t_apex) & (t_sec <= t_exit_end)

        entry_spd = float(np.nanmax(raw_spd[entry_mask])) if entry_mask.any() else float(raw_spd[idx])
        apex_spd = float(raw_spd[idx])
        exit_spd = float(np.nanmax(raw_spd[exit_mask])) if exit_mask.any() else float(raw_spd[idx])
        peak_decel_g = float(np.nanmin(long_g[entry_mask])) if entry_mask.any() else 0.0
        apex_gear = int(gears[idx]) if not np.isnan(gears[idx]) else None

        rows.append(
            {
                "corner_seq": seq,
                "apex_distance_m": round(float(dist[idx]), 1),
                "entry_speed_kmh": round(entry_spd, 1),
                "apex_speed_kmh": round(apex_spd, 1),
                "exit_speed_kmh": round(exit_spd, 1),
                "exit_window_sec": round(float(t_exit_end - t_apex), 2),
                "speed_drop_kmh": round(entry_spd - apex_spd, 1),
                "peak_braking_g": round(peak_decel_g, 3),
                "apex_gear": apex_gear,
            }
        )

    return pd.DataFrame(rows, columns=columns)


def summarize_lap_telemetry(kin_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize speed, throttle, braking, gear shifts, and longitudinal G for one lap."""
    if kin_df is None or kin_df.empty:
        return {}

    spd = pd.to_numeric(kin_df["speed"], errors="coerce").dropna()
    thr_raw = pd.to_numeric(kin_df["throttle"], errors="coerce")
    # Exclude NULL and FIA out-of-range sentinel readings (>100 or <0) so
    # unavailable telemetry is never counted as full throttle or zero throttle.
    thr_valid_mask = thr_raw.notna() & (thr_raw >= 0.0) & (thr_raw <= 100.0)
    thr = thr_raw[thr_valid_mask]
    unavailable_thr_samples = int((thr_raw.isna() | ((thr_raw < 0.0) | (thr_raw > 100.0))).sum())

    brk = pd.to_numeric(kin_df["brake"], errors="coerce").dropna()
    rpm = pd.to_numeric(kin_df["rpm"], errors="coerce").dropna()
    gear = pd.to_numeric(kin_df["gear"], errors="coerce").dropna()
    acc = pd.to_numeric(kin_df["longitudinal_g"], errors="coerce").dropna()

    gear_changes = int((gear.diff().fillna(0) != 0).sum()) if len(gear) > 1 else 0
    corners_df = detect_corner_events(kin_df)

    # Full throttle >= 98% (valid readings only); coasting = valid throttle < 5% and brake == 0
    brk_raw = pd.to_numeric(kin_df["brake"], errors="coerce")
    coasting_mask = thr_valid_mask & (thr_raw < 5.0) & (brk_raw == 0)
    coasting_denom = int((thr_valid_mask & brk_raw.notna()).sum())

    return {
        "samples": int(len(kin_df)),
        "max_distance_m": round(float(kin_df["distance"].max()), 2) if kin_df["distance"].notna().any() else None,
        "top_speed_kmh": round(float(spd.max()), 1) if not spd.empty else None,
        "mean_speed_kmh": round(float(spd.mean()), 2) if not spd.empty else None,
        "min_speed_kmh": round(float(spd.min()), 1) if not spd.empty else None,
        "full_throttle_pct": round(100.0 * float((thr >= 98).mean()), 2) if not thr.empty else None,
        "braking_pct": round(100.0 * float((brk > 0).mean()), 2) if not brk.empty else None,
        "coasting_pct": round(100.0 * float(coasting_mask.sum()) / coasting_denom, 2) if coasting_denom > 0 else None,
        "unavailable_throttle_samples": unavailable_thr_samples,
        "max_rpm": round(float(rpm.max()), 0) if not rpm.empty else None,
        "mean_rpm": round(float(rpm.mean()), 0) if not rpm.empty else None,
        "gear_changes": gear_changes,
        "peak_accel_g": round(float(acc.max()), 3) if not acc.empty else None,
        "peak_decel_g": round(float(acc.min()), 3) if not acc.empty else None,
        "corners_detected": int(len(corners_df)),
        "mean_corner_apex_speed_kmh": round(float(corners_df["apex_speed_kmh"].mean()), 2)
        if not corners_df.empty
        else None,
    }


def compare_driver_telemetry_lap(
    telemetry_df: pd.DataFrame,
    driver_a: str,
    lap_a: int,
    driver_b: str,
    lap_b: int,
    grid_step_m: float = 10.0,
) -> dict[str, Any]:
    """Compare two drivers' telemetry on a common uniform distance grid (every ``grid_step_m`` m)."""
    tel_a_raw = telemetry_df[
        (telemetry_df["driver_code"] == driver_a.upper()) & (telemetry_df["lap_number"] == int(lap_a))
    ]
    tel_b_raw = telemetry_df[
        (telemetry_df["driver_code"] == driver_b.upper()) & (telemetry_df["lap_number"] == int(lap_b))
    ]

    kin_a = compute_lap_telemetry_kinematics(tel_a_raw)
    kin_b = compute_lap_telemetry_kinematics(tel_b_raw)

    if kin_a.empty or kin_b.empty:
        return {
            "available": False,
            "driver_a": driver_a.upper(),
            "lap_a": int(lap_a),
            "driver_b": driver_b.upper(),
            "lap_b": int(lap_b),
            "kinematics_a": kin_a,
            "kinematics_b": kin_b,
            "distance_comparison": pd.DataFrame(),
        }

    max_common_dist = min(float(kin_a["distance"].max()), float(kin_b["distance"].max()))
    grid = np.arange(0.0, max_common_dist + 1e-6, grid_step_m)

    # Ensure strictly increasing distance for np.interp
    a_dist = kin_a["distance"].to_numpy(dtype=float)
    b_dist = kin_b["distance"].to_numpy(dtype=float)

    spd_a = np.interp(grid, a_dist, kin_a["speed"].to_numpy(dtype=float))
    spd_b = np.interp(grid, b_dist, kin_b["speed"].to_numpy(dtype=float))
    thr_a_raw = pd.to_numeric(kin_a["throttle"], errors="coerce")
    thr_b_raw = pd.to_numeric(kin_b["throttle"], errors="coerce")
    thr_a_clean = thr_a_raw.where((thr_a_raw >= 0) & (thr_a_raw <= 100)).ffill().bfill().fillna(0.0).to_numpy(dtype=float)
    thr_b_clean = thr_b_raw.where((thr_b_raw >= 0) & (thr_b_raw <= 100)).ffill().bfill().fillna(0.0).to_numpy(dtype=float)
    thr_a = np.interp(grid, a_dist, thr_a_clean)
    thr_b = np.interp(grid, b_dist, thr_b_clean)
    brk_a = np.interp(grid, a_dist, kin_a["brake"].fillna(0).to_numpy(dtype=float))
    brk_b = np.interp(grid, b_dist, kin_b["brake"].fillna(0).to_numpy(dtype=float))

    # Cumulative time delta: dt(s) = integral((1/v_B - 1/v_A) ds), positive = B slower than A
    v_a_ms = np.maximum(spd_a / 3.6, 5.0)
    v_b_ms = np.maximum(spd_b / 3.6, 5.0)
    ds = np.diff(grid, prepend=grid[0])
    dt_step = (1.0 / v_b_ms - 1.0 / v_a_ms) * ds
    cum_time_delta = np.cumsum(dt_step)

    comp_df = pd.DataFrame(
        {
            "distance_m": np.round(grid, 1),
            f"speed_{driver_a.upper()}_kmh": np.round(spd_a, 2),
            f"speed_{driver_b.upper()}_kmh": np.round(spd_b, 2),
            "speed_delta_a_minus_b_kmh": np.round(spd_a - spd_b, 2),
            f"throttle_{driver_a.upper()}_pct": np.round(thr_a, 1),
            f"throttle_{driver_b.upper()}_pct": np.round(thr_b, 1),
            f"brake_{driver_a.upper()}": np.round(brk_a, 2),
            f"brake_{driver_b.upper()}": np.round(brk_b, 2),
            "cum_time_delta_b_minus_a_sec": np.round(cum_time_delta, 4),
        }
    )

    return {
        "available": True,
        "driver_a": driver_a.upper(),
        "lap_a": int(lap_a),
        "driver_b": driver_b.upper(),
        "lap_b": int(lap_b),
        "summary_a": summarize_lap_telemetry(kin_a),
        "summary_b": summarize_lap_telemetry(kin_b),
        "corners_a": detect_corner_events(kin_a),
        "corners_b": detect_corner_events(kin_b),
        "kinematics_a": kin_a,
        "kinematics_b": kin_b,
        "distance_comparison": comp_df,
    }


def compute_driver_telemetry_profile(
    telemetry_df: pd.DataFrame,
    laps_df: pd.DataFrame | None = None,
    drivers: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Module E: Aggregate telemetry-based performance across all stored laps per driver."""
    columns = [
        "driver_code",
        "telemetry_laps_count",
        "max_speed_trap_kmh",
        "mean_top_speed_kmh",
        "mean_lap_speed_kmh",
        "mean_full_throttle_pct",
        "mean_braking_pct",
        "mean_coasting_pct",
        "mean_gear_changes_per_lap",
        "peak_accel_g",
        "peak_braking_g",
        "mean_apex_speed_kmh",
    ]
    if telemetry_df is None or telemetry_df.empty:
        return pd.DataFrame(columns=columns)

    df = telemetry_df.copy()
    if drivers is not None:
        selected = [str(d).strip().upper() for d in drivers]
        df = df[df["driver_code"].isin(selected)]

    # Exclude Lap 1 standing start & pit laps when summarizing clean telemetry behavior if laps_df given
    valid_lap_keys: set[tuple[str, int]] | None = None
    if laps_df is not None and not laps_df.empty:
        clean_mask = (
            (pd.to_numeric(laps_df["lap_number"], errors="coerce") > 1)
            & laps_df["pit_in_time"].isna()
            & laps_df["pit_out_time"].isna()
        )
        valid_lap_keys = {
            (str(r["driver_code"]), int(r["lap_number"]))
            for _, r in laps_df.loc[clean_mask].iterrows()
        }

    driver_rows = []
    for drv_code, drv_tel in df.groupby("driver_code"):
        lap_summaries = []
        for lap_num, lap_grp in drv_tel.groupby("lap_number"):
            if valid_lap_keys is not None and (str(drv_code), int(lap_num)) not in valid_lap_keys:
                continue
            if len(lap_grp) < 20:
                continue
            kin = compute_lap_telemetry_kinematics(lap_grp)
            lap_summaries.append(summarize_lap_telemetry(kin))

        if not lap_summaries:
            continue
        ls_df = pd.DataFrame(lap_summaries)
        driver_rows.append(
            {
                "driver_code": str(drv_code),
                "telemetry_laps_count": int(len(ls_df)),
                "max_speed_trap_kmh": round(float(ls_df["top_speed_kmh"].max()), 1),
                "mean_top_speed_kmh": round(float(ls_df["top_speed_kmh"].mean()), 2),
                "mean_lap_speed_kmh": round(float(ls_df["mean_speed_kmh"].mean()), 2),
                "mean_full_throttle_pct": round(float(ls_df["full_throttle_pct"].mean()), 2),
                "mean_braking_pct": round(float(ls_df["braking_pct"].mean()), 2),
                "mean_coasting_pct": round(float(ls_df["coasting_pct"].mean()), 2),
                "mean_gear_changes_per_lap": round(float(ls_df["gear_changes"].mean()), 1),
                "peak_accel_g": round(float(ls_df["peak_accel_g"].max()), 3),
                "peak_braking_g": round(float(ls_df["peak_decel_g"].min()), 3),
                "mean_apex_speed_kmh": round(float(ls_df["mean_corner_apex_speed_kmh"].dropna().mean()), 2)
                if not ls_df["mean_corner_apex_speed_kmh"].dropna().empty
                else None,
            }
        )

    return pd.DataFrame(driver_rows, columns=columns)


def run_telemetry_analysis(
    race_id: int = 1,
    driver_a: str = "VER",
    driver_b: str = "LEC",
    lap_a: int | None = None,
    lap_b: int | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
    save_outputs: bool = True,
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
) -> dict[str, Any]:
    """Run Stage 6 telemetry & driver performance analysis using fastest laps by default."""
    tables = load_race_tables(race_id=race_id, db_path=db_path)
    laps_df = tables["laps"]
    tel_df = tables["telemetry"]

    def _fastest_lap_with_tel(drv: str) -> int:
        sub = laps_df[(laps_df["driver_code"] == drv.upper()) & laps_df["lap_time"].notna()]
        tel_laps = set(int(x) for x in tel_df[tel_df["driver_code"] == drv.upper()]["lap_number"].unique())
        sub = sub[sub["lap_number"].isin(tel_laps)]
        if sub.empty:
            raise ValueError(f"No telemetry laps available for driver {drv} in race_id={race_id}.")
        return int(sub.sort_values("lap_time").iloc[0]["lap_number"])

    chosen_lap_a = int(lap_a) if lap_a is not None else _fastest_lap_with_tel(driver_a)
    chosen_lap_b = int(lap_b) if lap_b is not None else _fastest_lap_with_tel(driver_b)

    lap_comparison = compare_driver_telemetry_lap(
        tel_df,
        driver_a=driver_a,
        lap_a=chosen_lap_a,
        driver_b=driver_b,
        lap_b=chosen_lap_b,
    )
    driver_profile = compute_driver_telemetry_profile(
        tel_df, laps_df=laps_df, drivers=[driver_a, driver_b]
    )
    notes = get_telemetry_engineering_notes()

    if save_outputs:
        out_dir = Path(processed_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        driver_profile.to_csv(out_dir / f"telemetry_profile_race_{race_id}.csv", index=False)
        if not lap_comparison["distance_comparison"].empty:
            lap_comparison["distance_comparison"].to_csv(
                out_dir / f"telemetry_compare_{driver_a}_L{chosen_lap_a}_vs_{driver_b}_L{chosen_lap_b}.csv",
                index=False,
            )
        summary_json = {
            "race_id": race_id,
            "compared_laps": {
                driver_a.upper(): chosen_lap_a,
                driver_b.upper(): chosen_lap_b,
            },
            "summary_a": lap_comparison.get("summary_a", {}),
            "summary_b": lap_comparison.get("summary_b", {}),
            "driver_profile": driver_profile.to_dict(orient="records"),
            "engineering_notes": notes,
        }
        (out_dir / f"telemetry_summary_race_{race_id}.json").write_text(
            json.dumps(summary_json, indent=2),
            encoding="utf-8",
        )

    return {
        "lap_comparison": lap_comparison,
        "driver_profile": driver_profile,
        "engineering_notes": notes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 6 Vehicle Telemetry & Driver Performance analysis.")
    parser.add_argument("--race-id", type=int, default=1)
    parser.add_argument("--driver-a", type=str, default="VER")
    parser.add_argument("--driver-b", type=str, default="LEC")
    parser.add_argument("--lap-a", type=int, default=None)
    parser.add_argument("--lap-b", type=int, default=None)
    args = parser.parse_args()

    res = run_telemetry_analysis(
        race_id=args.race_id,
        driver_a=args.driver_a,
        driver_b=args.driver_b,
        lap_a=args.lap_a,
        lap_b=args.lap_b,
        save_outputs=True,
    )
    lc = res["lap_comparison"]
    print(f"=== LAP TELEMETRY COMPARISON: {lc['driver_a']} L{lc['lap_a']} vs {lc['driver_b']} L{lc['lap_b']} ===")
    print(f"{lc['driver_a']} summary:", json.dumps(lc.get("summary_a", {}), indent=2))
    print(f"{lc['driver_b']} summary:", json.dumps(lc.get("summary_b", {}), indent=2))
    print("\n=== DETECTED CORNERS (DRIVER A) ===")
    print(lc["corners_a"].to_string(index=False))
    print("\n=== MODULE E: MULTI-LAP DRIVER TELEMETRY PROFILE ===")
    print(res["driver_profile"].to_string(index=False))


if __name__ == "__main__":
    main()
