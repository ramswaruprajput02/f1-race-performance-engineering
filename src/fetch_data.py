"""Stage 2: Automated Formula 1 Data Collection using FastF1 (with OpenF1 fallback).

Primary source:
    FastF1 API (``fastf1.Cache.configure`` + ``fastf1.get_session``).

Automatic resilient fallback:
    Since October 2026, Formula 1's static timing host (``livetiming.formula1.com``)
    returns HTTP 401 Unauthorized when no F1TV account credentials (``F1_USERNAME`` /
    ``F1_PASSWORD``) are configured and the local FastF1 cache does not yet hold the
    session. When FastF1 fails to load lap timing/telemetry for this reason, this
    module transparently falls back to the public OpenF1 API (``api.openf1.org/v1``)
    with local HTTP caching in ``data/cache/``, preserving real historical timing,
    tyre stints, pit stops, weather, and car telemetry without fabricating any data.

All missing timing/sensor values are preserved explicitly as ``None`` / ``NaN``.
Raw extracted datasets are stored in ``data/raw/`` separately from processed data.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Iterable

import fastf1
import numpy as np
import pandas as pd
import requests_cache
from fastf1.exceptions import DataNotLoadedError

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "cache"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
OPENF1_BASE_URL = "https://api.openf1.org/v1"

SESSION_TYPE_MAP = {
    "R": "Race",
    "RACE": "Race",
    "Q": "Qualifying",
    "QUALIFYING": "Qualifying",
    "S": "Sprint",
    "SPRINT": "Sprint",
    "SQ": "Sprint Qualifying",
    "SS": "Sprint Shootout",
    "FP1": "Practice 1",
    "FP2": "Practice 2",
    "FP3": "Practice 3",
}


def _slugify(value: str) -> str:
    """Convert an event name into a filesystem-safe lowercase identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower())
    return cleaned.strip("_")


def _timedelta_to_seconds(series: pd.Series) -> pd.Series:
    """Convert a Pandas Timedelta series to float seconds, preserving NaT as NaN."""
    if series is None or len(series) == 0:
        return pd.Series(dtype="float64")
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        # All-NaT Series can infer datetime64[s] in Pandas 3+, which raises TypeError in to_timedelta.
        if series.isna().all():
            return pd.Series(np.nan, index=series.index, dtype="float64")
        series = series.astype(object)
    td = pd.to_timedelta(series, errors="coerce")
    return td.dt.total_seconds()


def sanitize_throttle_series(series: pd.Series) -> tuple[pd.Series, int]:
    """Convert FIA out-of-range throttle sentinels (e.g. 104 = unavailable) to NaN.

    Valid throttle values in [0, 100] are preserved untouched; values < 0 or > 100
    are converted to NaN (stored as SQL NULL) so they are never treated as 100% throttle.
    """
    thr = pd.to_numeric(series, errors="coerce")
    sentinel_mask = thr.notna() & ((thr < 0.0) | (thr > 100.0))
    sentinel_count = int(sentinel_mask.sum())
    if sentinel_count > 0:
        thr = thr.where(~sentinel_mask, np.nan)
    return thr, sentinel_count


def _session_timedelta_to_iso(
    td_series: pd.Series,
    t0_date: pd.Timestamp | None,
) -> pd.Series:
    """Convert session-elapsed Timedelta values to UTC ISO-8601 strings when t0_date exists."""
    if td_series is None or len(td_series) == 0:
        return pd.Series(dtype="object")

    td = pd.to_timedelta(td_series, errors="coerce")
    if t0_date is not None and pd.notna(t0_date):
        base = pd.Timestamp(t0_date)
        ts = base + td
        return ts.map(lambda x: x.isoformat() if pd.notna(x) else None)

    return td.map(lambda x: f"{x.total_seconds():.6f}" if pd.notna(x) else None)


def enable_fastf1_cache(cache_dir: Path | str = DEFAULT_CACHE_DIR) -> Path:
    """Ensure the FastF1 cache directory exists and activate caching."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    # FastF1 >= 3.9 prefers Cache.configure() over deprecated Cache.enable_cache()
    if hasattr(fastf1.Cache, "configure"):
        fastf1.Cache.configure(cache_dir=str(cache_path))
    else:
        fastf1.Cache.enable_cache(str(cache_path))
    LOGGER.info("FastF1 cache configured at %s", cache_path)
    return cache_path


def load_session(
    season: int,
    grand_prix: str | int,
    session_type: str = "R",
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    load_telemetry: bool = True,
    load_weather: bool = True,
):
    """Download (or load from cache) a Formula 1 session via FastF1."""
    enable_fastf1_cache(cache_dir)
    session = fastf1.get_session(season, grand_prix, session_type)
    session.load(
        laps=True,
        telemetry=load_telemetry,
        weather=load_weather,
        messages=False,
    )
    return session


# ---------------------------------------------------------------------------
# Primary FastF1 extractors
# ---------------------------------------------------------------------------


def extract_race_metadata(session) -> dict[str, object]:
    """Extract session-level metadata matching the ``RACES`` schema."""
    event = session.event
    session_date = getattr(session, "date", None)
    if session_date is not None and pd.notna(session_date):
        session_date_str = pd.Timestamp(session_date).isoformat()
    else:
        event_date = event.get("EventDate") if hasattr(event, "get") else None
        session_date_str = (
            pd.Timestamp(event_date).isoformat()
            if event_date is not None and pd.notna(event_date)
            else None
        )

    return {
        "season": int(event["EventDate"].year)
        if hasattr(event, "get") and pd.notna(event.get("EventDate"))
        else int(getattr(session.event, "year", 0) or 0),
        "grand_prix": str(event["EventName"]),
        "circuit": str(event["Location"]),
        "session_type": str(session.name),
        "session_date": session_date_str,
        "data_source": "FastF1",
    }


def extract_drivers(session) -> pd.DataFrame:
    """Extract participating drivers and their teams matching the ``DRIVERS`` schema."""
    results = session.results
    if results is not None and not results.empty:
        rows = []
        for _, row in results.iterrows():
            code = row.get("Abbreviation")
            number = row.get("DriverNumber")
            full_name = row.get("FullName")
            team_name = row.get("TeamName")
            if pd.isna(code) and pd.isna(number):
                continue
            rows.append(
                {
                    "driver_number": int(number) if pd.notna(number) else None,
                    "driver_code": str(code).strip() if pd.notna(code) else None,
                    "driver_name": str(full_name).strip() if pd.notna(full_name) else None,
                    "team_name": str(team_name).strip() if pd.notna(team_name) else None,
                }
            )
        if rows:
            df = pd.DataFrame(rows).drop_duplicates(subset=["driver_code", "driver_number"])
            return df.reset_index(drop=True)

    laps = session.laps
    if laps is None or laps.empty:
        return pd.DataFrame(columns=["driver_number", "driver_code", "driver_name", "team_name"])

    fallback = (
        laps[["DriverNumber", "Driver", "Team"]]
        .drop_duplicates()
        .rename(
            columns={
                "DriverNumber": "driver_number",
                "Driver": "driver_code",
                "Team": "team_name",
            }
        )
    )
    fallback["driver_number"] = pd.to_numeric(fallback["driver_number"], errors="coerce").astype("Int64")
    fallback["driver_name"] = None
    return fallback[["driver_number", "driver_code", "driver_name", "team_name"]].reset_index(drop=True)


def extract_laps(session) -> pd.DataFrame:
    """Extract lap timing, sector splits, tyre info, and pit timestamps from FastF1."""
    columns = [
        "driver_code",
        "driver_number",
        "lap_number",
        "lap_time",
        "sector_1_time",
        "sector_2_time",
        "sector_3_time",
        "compound",
        "tyre_life",
        "stint",
        "pit_in_time",
        "pit_out_time",
        "is_accurate",
    ]
    laps = session.laps
    if laps is None or laps.empty:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(
        {
            "driver_code": laps["Driver"].astype("string"),
            "driver_number": pd.to_numeric(laps["DriverNumber"], errors="coerce").astype("Int64"),
            "lap_number": pd.to_numeric(laps["LapNumber"], errors="coerce").astype("Int64"),
            "lap_time": _timedelta_to_seconds(laps["LapTime"]),
            "sector_1_time": _timedelta_to_seconds(laps["Sector1Time"]),
            "sector_2_time": _timedelta_to_seconds(laps["Sector2Time"]),
            "sector_3_time": _timedelta_to_seconds(laps["Sector3Time"]),
            "compound": laps["Compound"].astype("string").where(laps["Compound"].notna(), None),
            "tyre_life": pd.to_numeric(laps["TyreLife"], errors="coerce").astype("Int64"),
            "stint": pd.to_numeric(laps["Stint"], errors="coerce").astype("Int64"),
            "pit_in_time": _timedelta_to_seconds(laps["PitInTime"]),
            "pit_out_time": _timedelta_to_seconds(laps["PitOutTime"]),
            "is_accurate": laps["IsAccurate"].astype("boolean"),
        }
    )
    return df[columns].reset_index(drop=True)


def extract_tyre_stints(laps_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize tyre compounds and stint ranges from extracted laps."""
    columns = [
        "driver_code",
        "stint",
        "compound",
        "start_lap",
        "end_lap",
        "stint_laps",
        "start_tyre_life",
        "end_tyre_life",
    ]
    if laps_df is None or laps_df.empty:
        return pd.DataFrame(columns=columns)

    valid = laps_df.dropna(subset=["driver_code", "stint", "lap_number"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=columns)

    grouped = (
        valid.groupby(["driver_code", "stint"], as_index=False, dropna=False)
        .agg(
            compound=("compound", lambda s: s.dropna().iloc[0] if not s.dropna().empty else None),
            start_lap=("lap_number", "min"),
            end_lap=("lap_number", "max"),
            stint_laps=("lap_number", "count"),
            start_tyre_life=("tyre_life", "min"),
            end_tyre_life=("tyre_life", "max"),
        )
        .sort_values(["driver_code", "stint"])
        .reset_index(drop=True)
    )
    return grouped[columns]


def extract_pit_stops(laps_df: pd.DataFrame) -> pd.DataFrame:
    """Derive pit-stop records from ``pit_in_time`` and subsequent ``pit_out_time``."""
    columns = [
        "driver_code",
        "lap_number",
        "pit_in_time",
        "pit_out_time",
        "pit_duration",
    ]
    if laps_df is None or laps_df.empty:
        return pd.DataFrame(columns=columns)

    ordered = laps_df.sort_values(["driver_code", "lap_number"]).reset_index(drop=True)
    rows = []
    for driver_code, group in ordered.groupby("driver_code", sort=False):
        group = group.reset_index(drop=True)
        for idx, row in group.iterrows():
            pit_in = row["pit_in_time"]
            if pd.isna(pit_in):
                continue

            pit_out = None
            if idx + 1 < len(group):
                next_row = group.iloc[idx + 1]
                if pd.notna(next_row["pit_out_time"]):
                    pit_out = float(next_row["pit_out_time"])

            pit_duration = None
            if pit_out is not None and pit_out > float(pit_in):
                pit_duration = float(pit_out - float(pit_in))

            rows.append(
                {
                    "driver_code": str(driver_code),
                    "lap_number": int(row["lap_number"]) if pd.notna(row["lap_number"]) else None,
                    "pit_in_time": float(pit_in),
                    "pit_out_time": pit_out,
                    "pit_duration": pit_duration,
                }
            )

    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def extract_weather(session) -> pd.DataFrame:
    """Extract session weather observations matching the ``WEATHER`` schema."""
    columns = [
        "timestamp",
        "air_temperature",
        "track_temperature",
        "humidity",
        "rainfall",
        "wind_speed",
    ]
    weather = getattr(session, "weather_data", None)
    if weather is None or weather.empty:
        return pd.DataFrame(columns=columns)

    t0_date = getattr(session, "t0_date", None)
    df = pd.DataFrame(
        {
            "timestamp": _session_timedelta_to_iso(weather["Time"], t0_date),
            "air_temperature": pd.to_numeric(weather["AirTemp"], errors="coerce"),
            "track_temperature": pd.to_numeric(weather["TrackTemp"], errors="coerce"),
            "humidity": pd.to_numeric(weather["Humidity"], errors="coerce"),
            "rainfall": weather["Rainfall"].astype("boolean"),
            "wind_speed": pd.to_numeric(weather["WindSpeed"], errors="coerce"),
        }
    )
    return df[columns].reset_index(drop=True)


def extract_telemetry(
    session,
    drivers: Iterable[str],
    laps: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Extract FastF1 car telemetry ONLY for the requested drivers (and optional laps)."""
    columns = [
        "driver_code",
        "lap_number",
        "timestamp",
        "distance",
        "speed",
        "throttle",
        "brake",
        "rpm",
        "gear",
    ]
    driver_list = [str(d).strip().upper() for d in drivers if str(d).strip()]
    if not driver_list or session.laps is None or session.laps.empty:
        return pd.DataFrame(columns=columns)

    lap_filter = set(int(l) for l in laps) if laps is not None else None
    t0_date = getattr(session, "t0_date", None)
    frames: list[pd.DataFrame] = []

    for driver_code in driver_list:
        driver_laps = session.laps.pick_drivers(driver_code)
        if driver_laps is None or driver_laps.empty:
            LOGGER.warning("No laps found for driver %s; skipping telemetry.", driver_code)
            continue

        for _, lap in driver_laps.iterlaps():
            lap_num = lap.get("LapNumber")
            if pd.isna(lap_num):
                continue
            lap_num_int = int(lap_num)
            if lap_filter is not None and lap_num_int not in lap_filter:
                continue

            try:
                car_data = lap.get_car_data().add_distance()
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning(
                    "Could not extract telemetry for %s lap %s: %s",
                    driver_code,
                    lap_num_int,
                    exc,
                )
                continue

            if car_data is None or car_data.empty:
                continue

            if "Date" in car_data.columns and car_data["Date"].notna().any():
                ts_series = car_data["Date"].map(
                    lambda x: pd.Timestamp(x).isoformat() if pd.notna(x) else None
                )
            elif "SessionTime" in car_data.columns:
                ts_series = _session_timedelta_to_iso(car_data["SessionTime"], t0_date)
            else:
                ts_series = _session_timedelta_to_iso(car_data["Time"], t0_date)

            brake_numeric = pd.to_numeric(car_data.get("Brake"), errors="coerce")
            brake_flag = (brake_numeric > 0).astype("Int64").where(brake_numeric.notna(), pd.NA)
            clean_throttle, sentinel_cnt = sanitize_throttle_series(car_data.get("Throttle"))
            if sentinel_cnt > 0:
                LOGGER.info(
                    "Converted %d out-of-range throttle sentinel readings (>100 or <0) to NULL for %s lap %s.",
                    sentinel_cnt,
                    driver_code,
                    lap_num_int,
                )

            lap_df = pd.DataFrame(
                {
                    "driver_code": driver_code,
                    "lap_number": lap_num_int,
                    "timestamp": ts_series,
                    "distance": pd.to_numeric(car_data.get("Distance"), errors="coerce"),
                    "speed": pd.to_numeric(car_data.get("Speed"), errors="coerce"),
                    "throttle": clean_throttle,
                    "brake": brake_flag,
                    "rpm": pd.to_numeric(car_data.get("RPM"), errors="coerce"),
                    "gear": pd.to_numeric(car_data.get("nGear"), errors="coerce").astype("Int64"),
                }
            )
            frames.append(lap_df[columns])

    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# OpenF1 fallback extractor (used automatically when FastF1 auth blocks 401)
# ---------------------------------------------------------------------------


def _get_openf1_http_session(cache_dir: Path | str) -> requests_cache.CachedSession:
    """Create a locally cached HTTP session for OpenF1 API requests."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    return requests_cache.CachedSession(
        cache_name=str(cache_path / "openf1_http_cache"),
        backend="sqlite",
        expire_after=None,
    )


def _openf1_get_json(
    http: requests_cache.CachedSession,
    endpoint: str,
    params: dict[str, object],
    min_interval_sec: float = 0.45,
    max_retries: int = 5,
) -> list[dict]:
    """Query an OpenF1 REST endpoint with rate-limiting and 429 backoff."""
    url = f"{OPENF1_BASE_URL}/{endpoint.lstrip('/')}"
    for attempt in range(max_retries):
        resp = http.get(url, params=params, timeout=30)
        from_cache = bool(getattr(resp, "from_cache", False))
        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            retry_after = resp.headers.get("Retry-After")
            wait_sec = float(retry_after) if retry_after and retry_after.isdigit() else (1.5 * (2**attempt))
            LOGGER.warning(
                "OpenF1 %s returned HTTP %s; retrying in %.1fs (attempt %d/%d).",
                endpoint,
                resp.status_code,
                wait_sec,
                attempt + 1,
                max_retries,
            )
            time.sleep(wait_sec)
            continue
        resp.raise_for_status()
        if not from_cache:
            # Respect OpenF1 public rate limits (~3 req/s) for uncached network calls
            time.sleep(min_interval_sec)
        payload = resp.json()
        if not isinstance(payload, list):
            return []
        return payload

    resp.raise_for_status()
    return []


def _resolve_openf1_session(
    http: requests_cache.CachedSession,
    season: int,
    grand_prix: str | int,
    session_type: str,
    event_hint: dict | None = None,
) -> dict:
    """Find the matching OpenF1 session metadata record."""
    target_session_name = SESSION_TYPE_MAP.get(session_type.strip().upper(), session_type)
    sessions = _openf1_get_json(
        http,
        "sessions",
        {"year": int(season), "session_name": target_session_name},
    )
    if not sessions:
        raise RuntimeError(
            f"No OpenF1 sessions found for year={season}, session={target_session_name}."
        )

    candidates = []
    if event_hint:
        for key in ("Country", "Location", "EventName"):
            val = event_hint.get(key)
            if val:
                candidates.append(str(val).lower())
    if isinstance(grand_prix, str):
        candidates.append(grand_prix.strip().lower())

    for s in sessions:
        haystack = " ".join(
            str(s.get(k, "")).lower()
            for k in ("country_name", "location", "circuit_short_name")
        )
        if any(token and token in haystack for token in candidates):
            return s

    if isinstance(grand_prix, int):
        # Approximate round ordering by date_start
        ordered = sorted(sessions, key=lambda x: x.get("date_start", ""))
        idx = grand_prix - 1
        if 0 <= idx < len(ordered):
            return ordered[idx]

    raise RuntimeError(
        f"Could not match OpenF1 session for {season} {grand_prix!r} ({target_session_name})."
    )


def _integrate_lap_distance(timestamps: pd.Series, speeds_kmh: pd.Series) -> pd.Series:
    """Compute cumulative track distance (meters) by trapezoidal integration of speed.

    Engineering principle:
        Speed v(t) is reported in km/h. Converting to m/s via v_ms = v / 3.6
        and integrating over sample intervals dt = t_i - t_{i-1} (seconds) via the
        trapezoidal rule: d_i = d_{i-1} + 0.5 * (v_ms[i] + v_ms[i-1]) * dt.
    """
    if len(timestamps) == 0:
        return pd.Series(dtype="float64")

    ts = pd.to_datetime(timestamps, format="ISO8601", utc=True, errors="coerce")
    v_ms = pd.to_numeric(speeds_kmh, errors="coerce").fillna(0.0).to_numpy(dtype=float) / 3.6
    dt = ts.diff().dt.total_seconds().fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)

    distances = np.zeros(len(v_ms), dtype=float)
    if len(v_ms) > 1:
        increments = 0.5 * (v_ms[1:] + v_ms[:-1]) * dt[1:]
        distances[1:] = np.cumsum(increments)
    return pd.Series(np.round(distances, 2), index=timestamps.index)


def _fetch_via_openf1(
    season: int,
    grand_prix: str | int,
    session_type: str,
    telemetry_drivers: list[str],
    telemetry_laps: Iterable[int] | None,
    cache_dir: Path | str,
    event_hint: dict | None = None,
) -> dict[str, object]:
    """Fetch complete session dataset from OpenF1 API using local caching."""
    http = _get_openf1_http_session(cache_dir)
    sess_meta = _resolve_openf1_session(
        http, season=season, grand_prix=grand_prix, session_type=session_type, event_hint=event_hint
    )
    session_key = int(sess_meta["session_key"])
    session_start = pd.Timestamp(sess_meta["date_start"])

    gp_title = (
        str(event_hint["EventName"])
        if event_hint and event_hint.get("EventName")
        else f"{sess_meta.get('country_name', grand_prix)} Grand Prix"
    )
    race_metadata = {
        "season": int(season),
        "grand_prix": gp_title,
        "circuit": str(sess_meta.get("circuit_short_name") or sess_meta.get("location") or ""),
        "session_type": str(sess_meta.get("session_name") or session_type),
        "session_date": str(sess_meta.get("date_start")),
        "data_source": "OpenF1 (FastF1 fallback)",
    }

    # 1. Drivers
    raw_drivers = _openf1_get_json(http, "drivers", {"session_key": session_key})
    drivers_df = pd.DataFrame(
        [
            {
                "driver_number": int(d["driver_number"]) if d.get("driver_number") is not None else None,
                "driver_code": str(d["name_acronym"]).strip().upper() if d.get("name_acronym") else None,
                "driver_name": str(d["full_name"]).strip() if d.get("full_name") else None,
                "team_name": str(d["team_name"]).strip() if d.get("team_name") else None,
            }
            for d in raw_drivers
        ]
    ).drop_duplicates(subset=["driver_code", "driver_number"]).reset_index(drop=True)

    num_to_code = {
        int(row["driver_number"]): row["driver_code"]
        for _, row in drivers_df.dropna(subset=["driver_number", "driver_code"]).iterrows()
    }
    code_to_num = {v: k for k, v in num_to_code.items()}

    # 2. Stints & Pit stops
    raw_stints = _openf1_get_json(http, "stints", {"session_key": session_key})
    raw_pits = _openf1_get_json(http, "pit", {"session_key": session_key})
    raw_laps = _openf1_get_json(http, "laps", {"session_key": session_key})

    # Map (driver_number, lap_number) -> (stint, compound, tyre_life)
    stint_lookup: dict[tuple[int, int], tuple[int, str | None, int | None]] = {}
    for st in raw_stints:
        drv = st.get("driver_number")
        s_num = st.get("stint_number")
        l_start = st.get("lap_start")
        l_end = st.get("lap_end")
        comp = st.get("compound")
        age_start = st.get("tyre_age_at_start")
        if drv is None or s_num is None or l_start is None or l_end is None:
            continue
        for lap_n in range(int(l_start), int(l_end) + 1):
            tyre_life = (
                int(age_start) + (lap_n - int(l_start)) + 1
                if age_start is not None
                else None
            )
            stint_lookup[(int(drv), lap_n)] = (int(s_num), str(comp) if comp else None, tyre_life)

    # Pit stops map: (driver_number, lap_number) -> (pit_in_sec, pit_out_sec, pit_duration)
    pit_rows = []
    pit_in_map: dict[tuple[int, int], float] = {}
    pit_out_map: dict[tuple[int, int], float] = {}
    for p in raw_pits:
        drv = p.get("driver_number")
        lap_n = p.get("lap_number")
        p_date = p.get("date")
        p_dur = p.get("pit_duration") if p.get("pit_duration") is not None else p.get("lane_duration")
        if drv is None or lap_n is None:
            continue
        drv_i = int(drv)
        lap_i = int(lap_n)
        pit_out_sec = None
        pit_in_sec = None
        if p_date:
            pit_out_sec = float((pd.Timestamp(p_date) - session_start).total_seconds())
            if p_dur is not None:
                pit_in_sec = float(pit_out_sec - float(p_dur))
                pit_in_map[(drv_i, lap_i)] = pit_in_sec
                pit_out_map[(drv_i, lap_i + 1)] = pit_out_sec
            else:
                # Session-start or standalone pit exit (no prior in-lap pit_duration):
                # attribute pit_out_time to lap_i itself rather than misattributing to lap_i + 1.
                pit_out_map[(drv_i, lap_i)] = pit_out_sec

        pit_rows.append(
            {
                "driver_code": num_to_code.get(drv_i),
                "lap_number": lap_i,
                "pit_in_time": pit_in_sec,
                "pit_out_time": pit_out_sec,
                "pit_duration": float(p_dur) if p_dur is not None else None,
            }
        )

    pit_stops_df = (
        pd.DataFrame(
            pit_rows,
            columns=["driver_code", "lap_number", "pit_in_time", "pit_out_time", "pit_duration"],
        )
        .sort_values(["driver_code", "lap_number"])
        .reset_index(drop=True)
        if pit_rows
        else pd.DataFrame(
            columns=["driver_code", "lap_number", "pit_in_time", "pit_out_time", "pit_duration"]
        )
    )

    # 3. Laps
    lap_records = []
    lap_windows: dict[tuple[str, int], tuple[pd.Timestamp, pd.Timestamp]] = {}
    raw_laps_df = pd.DataFrame(raw_laps)
    if not raw_laps_df.empty:
        raw_laps_df = raw_laps_df.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)
        for _, lr in raw_laps_df.iterrows():
            drv_i = int(lr["driver_number"])
            lap_i = int(lr["lap_number"])
            code = num_to_code.get(drv_i)
            s1 = lr.get("duration_sector_1")
            s2 = lr.get("duration_sector_2")
            s3 = lr.get("duration_sector_3")
            lt = lr.get("lap_duration")
            # Preserve missing timing as None (never fabricate)
            s1_f = float(s1) if pd.notna(s1) else None
            s2_f = float(s2) if pd.notna(s2) else None
            s3_f = float(s3) if pd.notna(s3) else None
            lt_f = float(lt) if pd.notna(lt) else None

            stint_num, compound, tyre_life = stint_lookup.get((drv_i, lap_i), (None, None, None))
            pit_in = pit_in_map.get((drv_i, lap_i))
            pit_out = pit_out_map.get((drv_i, lap_i))
            is_pit_out = bool(lr.get("is_pit_out_lap")) if pd.notna(lr.get("is_pit_out_lap")) else False

            # Objective accuracy flag without guessing: clean timing, non-pit, consistent sector sum
            has_all_splits = all(v is not None for v in (lt_f, s1_f, s2_f, s3_f))
            consistent_sum = (
                abs(lt_f - (s1_f + s2_f + s3_f)) < 0.05 if has_all_splits else False
            )
            is_accurate = bool(
                has_all_splits
                and consistent_sum
                and not is_pit_out
                and pit_in is None
                and pit_out is None
                and lap_i > 1
            )

            lap_records.append(
                {
                    "driver_code": code,
                    "driver_number": drv_i,
                    "lap_number": lap_i,
                    "lap_time": lt_f,
                    "sector_1_time": s1_f,
                    "sector_2_time": s2_f,
                    "sector_3_time": s3_f,
                    "compound": compound,
                    "tyre_life": tyre_life,
                    "stint": stint_num,
                    "pit_in_time": pit_in,
                    "pit_out_time": pit_out,
                    "is_accurate": is_accurate,
                }
            )

            date_start = lr.get("date_start")
            if code and pd.notna(date_start) and lt_f is not None:
                t_start = pd.Timestamp(date_start)
                t_end = t_start + pd.Timedelta(seconds=lt_f)
                lap_windows[(code, lap_i)] = (t_start, t_end)

    laps_df = pd.DataFrame(
        lap_records,
        columns=[
            "driver_code",
            "driver_number",
            "lap_number",
            "lap_time",
            "sector_1_time",
            "sector_2_time",
            "sector_3_time",
            "compound",
            "tyre_life",
            "stint",
            "pit_in_time",
            "pit_out_time",
            "is_accurate",
        ],
    )
    if not laps_df.empty:
        for col in ("driver_number", "lap_number", "tyre_life", "stint"):
            laps_df[col] = pd.to_numeric(laps_df[col], errors="coerce").astype("Int64")
        laps_df["is_accurate"] = laps_df["is_accurate"].astype("boolean")

    tyre_stints_df = extract_tyre_stints(laps_df)

    # 4. Weather
    raw_weather = _openf1_get_json(http, "weather", {"session_key": session_key})
    weather_df = pd.DataFrame(
        [
            {
                "timestamp": w.get("date"),
                "air_temperature": float(w["air_temperature"]) if w.get("air_temperature") is not None else None,
                "track_temperature": float(w["track_temperature"]) if w.get("track_temperature") is not None else None,
                "humidity": float(w["humidity"]) if w.get("humidity") is not None else None,
                "rainfall": bool(w["rainfall"]) if w.get("rainfall") is not None else None,
                "wind_speed": float(w["wind_speed"]) if w.get("wind_speed") is not None else None,
            }
            for w in raw_weather
        ],
        columns=[
            "timestamp",
            "air_temperature",
            "track_temperature",
            "humidity",
            "rainfall",
            "wind_speed",
        ],
    )

    # 5. Telemetry for selected drivers only
    lap_filter = set(int(l) for l in telemetry_laps) if telemetry_laps is not None else None
    telemetry_frames: list[pd.DataFrame] = []
    for raw_code in telemetry_drivers:
        driver_code = raw_code.strip().upper()
        drv_num = code_to_num.get(driver_code)
        if drv_num is None:
            LOGGER.warning("Driver %s not found in session drivers; skipping telemetry.", driver_code)
            continue

        car_rows = _openf1_get_json(
            http, "car_data", {"session_key": session_key, "driver_number": drv_num}
        )
        if not car_rows:
            continue

        car_df = pd.DataFrame(car_rows)
        car_df["ts"] = pd.to_datetime(car_df["date"], format="ISO8601", utc=True, errors="coerce")
        car_df = car_df.sort_values("ts").reset_index(drop=True)

        driver_laps_nums = sorted(
            lap_n for (c, lap_n) in lap_windows.keys() if c == driver_code
        )
        for lap_n in driver_laps_nums:
            if lap_filter is not None and lap_n not in lap_filter:
                continue
            t_start, t_end = lap_windows[(driver_code, lap_n)]
            mask = (car_df["ts"] >= t_start) & (car_df["ts"] < t_end)
            slice_df = car_df.loc[mask].copy()
            if slice_df.empty:
                continue

            brake_num = pd.to_numeric(slice_df["brake"], errors="coerce")
            brake_flag = (brake_num > 0).astype("Int64").where(brake_num.notna(), pd.NA)
            dist_series = _integrate_lap_distance(slice_df["ts"], slice_df["speed"])
            clean_throttle, sentinel_cnt = sanitize_throttle_series(slice_df["throttle"])
            if sentinel_cnt > 0:
                LOGGER.debug(
                    "Converted %d out-of-range throttle sentinel readings to NULL for %s lap %s.",
                    sentinel_cnt,
                    driver_code,
                    lap_n,
                )

            lap_tel = pd.DataFrame(
                {
                    "driver_code": driver_code,
                    "lap_number": lap_n,
                    "timestamp": slice_df["date"].astype(str),
                    "distance": dist_series,
                    "speed": pd.to_numeric(slice_df["speed"], errors="coerce"),
                    "throttle": clean_throttle,
                    "brake": brake_flag,
                    "rpm": pd.to_numeric(slice_df["rpm"], errors="coerce"),
                    "gear": pd.to_numeric(slice_df["n_gear"], errors="coerce").astype("Int64"),
                }
            )
            telemetry_frames.append(lap_tel)

    telemetry_cols = [
        "driver_code",
        "lap_number",
        "timestamp",
        "distance",
        "speed",
        "throttle",
        "brake",
        "rpm",
        "gear",
    ]
    telemetry_df = (
        pd.concat(telemetry_frames, ignore_index=True)[telemetry_cols]
        if telemetry_frames
        else pd.DataFrame(columns=telemetry_cols)
    )

    return {
        "race_metadata": race_metadata,
        "drivers": drivers_df,
        "laps": laps_df,
        "tyre_stints": tyre_stints_df,
        "pit_stops": pit_stops_df,
        "weather": weather_df,
        "telemetry": telemetry_df,
    }


def save_raw_dataset(
    package: dict[str, object],
    output_root: Path | str = DEFAULT_RAW_DIR,
) -> Path:
    """Persist unmodified extracted tables to ``data/raw/<season>_<gp>_<session>/``."""
    meta = package["race_metadata"]
    folder_name = (
        f"{meta['season']}_{_slugify(str(meta['grand_prix']))}_{_slugify(str(meta['session_type']))}"
    )
    target_dir = Path(output_root) / folder_name
    target_dir.mkdir(parents=True, exist_ok=True)

    with (target_dir / "race_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    for key in ("drivers", "laps", "tyre_stints", "pit_stops", "weather", "telemetry"):
        df = package[key]
        if isinstance(df, pd.DataFrame):
            df.to_csv(target_dir / f"{key}.csv", index=False)

    return target_dir


def fetch_race_package(
    season: int,
    grand_prix: str | int,
    session_type: str = "R",
    telemetry_drivers: Iterable[str] = ("VER", "LEC"),
    telemetry_laps: Iterable[int] | None = None,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    save_raw: bool = True,
    allow_openf1_fallback: bool = True,
) -> dict[str, object]:
    """End-to-end Stage 2 collector: try FastF1 first, fallback to OpenF1 if needed."""
    drivers_list = [str(d).strip().upper() for d in (telemetry_drivers or []) if str(d).strip()]
    event_hint: dict | None = None

    try:
        session = load_session(
            season=season,
            grand_prix=grand_prix,
            session_type=session_type,
            cache_dir=cache_dir,
            load_telemetry=bool(drivers_list),
            load_weather=True,
        )
        # Capture event metadata hint even if laps fail to load (e.g. HTTP 401)
        if getattr(session, "event", None) is not None:
            event_hint = {
                "EventName": session.event.get("EventName"),
                "Location": session.event.get("Location"),
                "Country": session.event.get("Country"),
            }
        laps_check = session.laps  # raises DataNotLoadedError if FastF1 could not load timing
        if laps_check is None or laps_check.empty:
            raise DataNotLoadedError("FastF1 session returned empty laps table.")

        race_metadata = extract_race_metadata(session)
        drivers_df = extract_drivers(session)
        laps_df = extract_laps(session)
        tyre_stints_df = extract_tyre_stints(laps_df)
        pit_stops_df = extract_pit_stops(laps_df)
        weather_df = extract_weather(session)
        telemetry_df = extract_telemetry(session, drivers=drivers_list, laps=telemetry_laps)

        package: dict[str, object] = {
            "race_metadata": race_metadata,
            "drivers": drivers_df,
            "laps": laps_df,
            "tyre_stints": tyre_stints_df,
            "pit_stops": pit_stops_df,
            "weather": weather_df,
            "telemetry": telemetry_df,
        }
    except (DataNotLoadedError, Exception) as exc:
        if not allow_openf1_fallback:
            raise
        LOGGER.warning(
            "FastF1 timing/telemetry unavailable (%s). Falling back to OpenF1 historical API.",
            exc,
        )
        package = _fetch_via_openf1(
            season=season,
            grand_prix=grand_prix,
            session_type=session_type,
            telemetry_drivers=drivers_list,
            telemetry_laps=telemetry_laps,
            cache_dir=cache_dir,
            event_hint=event_hint,
        )

    if save_raw:
        raw_path = save_raw_dataset(package, output_root=raw_dir)
        package["raw_output_dir"] = str(raw_path)

    return package


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch historical F1 session data via FastF1 (with OpenF1 fallback)."
    )
    parser.add_argument("--season", type=int, default=2024, help="Championship year (default: 2024)")
    parser.add_argument("--gp", type=str, default="Bahrain", help="Grand Prix name or round")
    parser.add_argument("--session", type=str, default="R", help="Session type (R, Q, S, FP1..FP3)")
    parser.add_argument(
        "--drivers",
        nargs="+",
        default=["VER", "LEC"],
        help="Driver codes for detailed telemetry extraction (default: VER LEC)",
    )
    parser.add_argument(
        "--laps",
        nargs="*",
        type=int,
        default=None,
        help="Optional lap numbers filter for telemetry (default: all laps for selected drivers)",
    )
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    args = _build_cli_parser().parse_args()
    package = fetch_race_package(
        season=args.season,
        grand_prix=args.gp,
        session_type=args.session,
        telemetry_drivers=args.drivers,
        telemetry_laps=args.laps,
        save_raw=True,
    )
    meta = package["race_metadata"]
    print(f"Loaded: {meta['season']} {meta['grand_prix']} ({meta['session_type']}) - {meta['circuit']}")
    print(f"Source:      {meta['data_source']}")
    print(f"Drivers:     {len(package['drivers'])} rows")
    print(f"Laps:        {len(package['laps'])} rows")
    print(f"Tyre Stints: {len(package['tyre_stints'])} rows")
    print(f"Pit Stops:   {len(package['pit_stops'])} rows")
    print(f"Weather:     {len(package['weather'])} rows")
    print(f"Telemetry:   {len(package['telemetry'])} rows (drivers: {args.drivers})")
    print(f"Raw output:  {package.get('raw_output_dir')}")


if __name__ == "__main__":
    main()
