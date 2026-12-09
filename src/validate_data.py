"""Stage 4: Data Validation & Source-to-Database Consistency Verification.

Validates imported Formula 1 race datasets across eight engineering checks:
    1. Missing lap times (NULL lap_time audit).
    2. Duplicate lap records.
    3. Missing driver identification.
    4. Tyre compound information coverage.
    5. Lap numbering sequence integrity (1..N with no gaps/duplicates/<=0).
    6. Physical telemetry bounds (speed, throttle, brake, rpm, gear, distance).
    7. Database record counts across all tables.
    8. Source-vs-database consistency (counts, driver sets, and timing metrics).

Never claims a dataset is complete unless every completeness check is verified.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.database import (
    DEFAULT_DB_PATH,
    get_connection,
    get_race_id,
    insert_race_package,
    load_race_tables,
)
from src.fetch_data import DEFAULT_RAW_DIR, fetch_race_package

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

VALID_COMPOUNDS = {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}


def _load_source_from_raw_dir(raw_dir: Path | str) -> dict[str, Any]:
    """Load raw CSV/JSON exports from ``data/raw/<race>/`` for source validation."""
    raw_path = Path(raw_dir)
    meta = json.loads((raw_path / "race_metadata.json").read_text(encoding="utf-8"))
    return {
        "race_metadata": meta,
        "drivers": pd.read_csv(raw_path / "drivers.csv"),
        "laps": pd.read_csv(raw_path / "laps.csv"),
        "pit_stops": pd.read_csv(raw_path / "pit_stops.csv"),
        "weather": pd.read_csv(raw_path / "weather.csv"),
        "telemetry": pd.read_csv(raw_path / "telemetry.csv"),
    }


def validate_race_data(
    race_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
    source_package: dict[str, Any] | None = None,
    raw_dir: Path | str | None = None,
    save_summary: bool = True,
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
) -> dict[str, Any]:
    """Run all 8 validation checks on a stored race and return a structured summary."""
    tables = load_race_tables(race_id=race_id, db_path=db_path)
    race_df = tables["race"]
    if race_df.empty:
        raise ValueError(f"No RACES row found for race_id={race_id}.")

    race_info = race_df.iloc[0].to_dict()
    laps_df = tables["laps"]
    drivers_df = tables["drivers"]
    pit_df = tables["pit_stops"]
    weather_df = tables["weather"]
    tel_df = tables["telemetry"]
    log_df = tables["import_log"]

    # 1. Missing lap times
    missing_laps = laps_df[laps_df["lap_time"].isna()][["driver_code", "lap_number"]]
    missing_lap_examples = [
        {"driver_code": r["driver_code"], "lap_number": int(r["lap_number"])}
        for _, r in missing_laps.head(20).iterrows()
    ]

    # 2. Duplicate lap records (DB SQL check + DataFrame check)
    conn = get_connection(db_path)
    try:
        dup_rows = conn.execute(
            """
            SELECT driver_id, lap_number, COUNT(*) AS cnt
            FROM LAPS
            WHERE race_id = ?
            GROUP BY driver_id, lap_number
            HAVING COUNT(*) > 1
            """,
            (int(race_id),),
        ).fetchall()
    finally:
        conn.close()
    duplicate_lap_count = len(dup_rows)

    # 3. Missing driver identification
    missing_driver_id_in_drivers = int(
        drivers_df["driver_code"].isna().sum() + drivers_df["driver_number"].isna().sum()
    )
    missing_driver_id_in_laps = int(laps_df["driver_code"].isna().sum())
    missing_driver_id_in_tel = int(tel_df["driver_code"].isna().sum()) if not tel_df.empty else 0

    # 4. Tyre compound information
    compounds_present = sorted(
        str(c) for c in laps_df["compound"].dropna().unique()
    )
    missing_compound_count = int(laps_df["compound"].isna().sum())
    unknown_compounds = [c for c in compounds_present if c.upper() not in VALID_COMPOUNDS]

    # 5. Incorrect lap numbering (<=0 or gaps in 1..max_lap per driver)
    invalid_lap_numbers = int((laps_df["lap_number"] <= 0).sum())
    lap_sequence_gaps: list[dict[str, Any]] = []
    for drv_code, grp in laps_df.groupby("driver_code"):
        nums = sorted(int(x) for x in grp["lap_number"].dropna())
        if not nums:
            continue
        expected = list(range(1, nums[-1] + 1))
        if nums != expected:
            missing_nums = sorted(set(expected) - set(nums))
            lap_sequence_gaps.append(
                {
                    "driver_code": str(drv_code),
                    "min_lap": nums[0],
                    "max_lap": nums[-1],
                    "missing_laps": missing_nums,
                }
            )

    # 6. Invalid telemetry values (physical bounds + NULL counts)
    if tel_df.empty:
        telemetry_check = {
            "total_rows": 0,
            "drivers_with_telemetry": [],
            "invalid_speed_count": 0,
            "invalid_throttle_count": 0,
            "invalid_brake_count": 0,
            "invalid_gear_count": 0,
            "invalid_rpm_count": 0,
            "negative_distance_count": 0,
            "null_counts": {},
            "passed": False,
            "note": "No telemetry rows present for this race.",
        }
    else:
        speed = pd.to_numeric(tel_df["speed"], errors="coerce")
        throttle = pd.to_numeric(tel_df["throttle"], errors="coerce")
        brake = pd.to_numeric(tel_df["brake"], errors="coerce")
        gear = pd.to_numeric(tel_df["gear"], errors="coerce")
        rpm = pd.to_numeric(tel_df["rpm"], errors="coerce")
        dist = pd.to_numeric(tel_df["distance"], errors="coerce")

        inv_speed = int(((speed < 0) | (speed > 400)).fillna(False).sum())
        sentinel_throttle_104 = int((throttle == 104).fillna(False).sum())
        inv_throttle = int(((throttle < 0) | (throttle > 100)).fillna(False).sum())
        inv_brake = int((~brake.dropna().isin([0, 1])).sum())
        inv_gear = int(((gear < 0) | (gear > 8)).fillna(False).sum())
        inv_rpm = int(((rpm < 0) | (rpm > 16000)).fillna(False).sum())
        neg_dist = int((dist < 0).fillna(False).sum())

        tel_bounds_ok = all(
            c == 0
            for c in (inv_speed, inv_throttle, inv_brake, inv_gear, inv_rpm, neg_dist)
        )
        telemetry_check = {
            "total_rows": int(len(tel_df)),
            "drivers_with_telemetry": sorted(str(d) for d in tel_df["driver_code"].dropna().unique()),
            "invalid_speed_count": inv_speed,
            "invalid_throttle_count": inv_throttle,
            "sentinel_throttle_104_count": sentinel_throttle_104,
            "invalid_brake_count": inv_brake,
            "invalid_gear_count": inv_gear,
            "invalid_rpm_count": inv_rpm,
            "negative_distance_count": neg_dist,
            "null_counts": {
                col: int(tel_df[col].isna().sum())
                for col in ("distance", "speed", "throttle", "brake", "rpm", "gear")
            },
            "passed": tel_bounds_ok,
        }

    # 7. Database record counts
    db_counts = {
        "races": int(len(race_df)),
        "drivers": int(len(drivers_df)),
        "laps": int(len(laps_df)),
        "telemetry": int(len(tel_df)),
        "weather": int(len(weather_df)),
        "pit_stops": int(len(pit_df)),
        "import_logs": int(len(log_df)),
    }

    # 8. Source-vs-database consistency
    if source_package is None and raw_dir is not None:
        source_package = _load_source_from_raw_dir(raw_dir)

    source_consistency: dict[str, Any] = {"checked": False}
    if source_package is not None:
        src_drivers = source_package["drivers"]
        src_laps = source_package["laps"]
        src_pits = source_package["pit_stops"]
        src_weather = source_package["weather"]
        src_tel = source_package["telemetry"]

        src_driver_codes = sorted(str(c) for c in src_drivers["driver_code"].dropna().unique())
        db_driver_codes = sorted(str(c) for c in drivers_df["driver_code"].dropna().unique())

        src_min_lap = float(src_laps["lap_time"].dropna().min()) if not src_laps["lap_time"].dropna().empty else None
        db_min_lap = float(laps_df["lap_time"].dropna().min()) if not laps_df["lap_time"].dropna().empty else None
        min_lap_diff = (
            abs(src_min_lap - db_min_lap)
            if (src_min_lap is not None and db_min_lap is not None)
            else None
        )

        src_mean_lap = float(src_laps["lap_time"].dropna().mean()) if not src_laps["lap_time"].dropna().empty else None
        db_mean_lap = float(laps_df["lap_time"].dropna().mean()) if not laps_df["lap_time"].dropna().empty else None
        mean_lap_diff = (
            abs(src_mean_lap - db_mean_lap)
            if (src_mean_lap is not None and db_mean_lap is not None)
            else None
        )

        counts_match = (
            len(src_drivers) == len(drivers_df)
            and len(src_laps) == len(laps_df)
            and len(src_pits) == len(pit_df)
            and len(src_weather) == len(weather_df)
            and len(src_tel) == len(tel_df)
        )
        drivers_match = src_driver_codes == db_driver_codes
        metrics_match = (
            (min_lap_diff is None or min_lap_diff < 1e-6)
            and (mean_lap_diff is None or mean_lap_diff < 1e-6)
        )

        source_consistency = {
            "checked": True,
            "source_counts": {
                "drivers": int(len(src_drivers)),
                "laps": int(len(src_laps)),
                "pit_stops": int(len(src_pits)),
                "weather": int(len(src_weather)),
                "telemetry": int(len(src_tel)),
            },
            "db_counts": {
                "drivers": int(len(drivers_df)),
                "laps": int(len(laps_df)),
                "pit_stops": int(len(pit_df)),
                "weather": int(len(weather_df)),
                "telemetry": int(len(tel_df)),
            },
            "counts_match": counts_match,
            "drivers_match": drivers_match,
            "min_lap_diff_sec": min_lap_diff,
            "mean_lap_diff_sec": mean_lap_diff,
            "metrics_match": metrics_match,
            "passed": bool(counts_match and drivers_match and metrics_match),
        }

    # Overall integrity & completeness determination (never overclaim completeness)
    structural_ok = (
        duplicate_lap_count == 0
        and missing_driver_id_in_drivers == 0
        and missing_driver_id_in_laps == 0
        and missing_driver_id_in_tel == 0
        and invalid_lap_numbers == 0
        and len(lap_sequence_gaps) == 0
        and telemetry_check["passed"]
        and (not source_consistency["checked"] or source_consistency["passed"])
    )

    missing_lap_count = int(len(missing_laps))
    has_missing_fields = (
        missing_lap_count > 0
        or missing_compound_count > 0
        or len(unknown_compounds) > 0
        or any(v > 0 for v in telemetry_check.get("null_counts", {}).values())
    )

    if not structural_ok:
        overall_status = "FAIL"
    elif has_missing_fields:
        overall_status = "PASS_WITH_MISSING_VALUES"
    else:
        overall_status = "PASS_COMPLETE"

    summary: dict[str, Any] = {
        "race": {
            "race_id": int(race_info["race_id"]),
            "season": int(race_info["season"]),
            "grand_prix": race_info["grand_prix"],
            "circuit": race_info["circuit"],
            "session_type": race_info["session_type"],
            "data_source": race_info["data_source"],
        },
        "overall_status": overall_status,
        "dataset_fully_complete": bool(structural_ok and not has_missing_fields),
        "checks": {
            "missing_lap_times": {
                "count": missing_lap_count,
                "total_laps": int(len(laps_df)),
                "examples": missing_lap_examples,
            },
            "duplicate_lap_records": {
                "count": duplicate_lap_count,
                "passed": duplicate_lap_count == 0,
            },
            "missing_driver_identification": {
                "drivers_table_missing": missing_driver_id_in_drivers,
                "laps_table_missing": missing_driver_id_in_laps,
                "telemetry_table_missing": missing_driver_id_in_tel,
                "passed": (
                    missing_driver_id_in_drivers == 0
                    and missing_driver_id_in_laps == 0
                    and missing_driver_id_in_tel == 0
                ),
            },
            "tyre_compound_info": {
                "compounds_present": compounds_present,
                "missing_compound_laps": missing_compound_count,
                "unknown_compounds": unknown_compounds,
                "coverage_pct": round(
                    100.0 * (len(laps_df) - missing_compound_count) / len(laps_df), 2
                )
                if len(laps_df) > 0
                else 0.0,
            },
            "lap_numbering": {
                "invalid_non_positive_count": invalid_lap_numbers,
                "sequence_gaps": lap_sequence_gaps,
                "passed": invalid_lap_numbers == 0 and len(lap_sequence_gaps) == 0,
            },
            "telemetry_bounds": telemetry_check,
            "database_record_counts": db_counts,
            "source_consistency": source_consistency,
        },
    }

    if save_summary:
        out_dir = Path(processed_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"validation_race_{race_id}.json"
        out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["summary_file"] = str(out_file)

    return summary


def import_and_validate_race(
    season: int = 2024,
    grand_prix: str | int = "Bahrain",
    session_type: str = "R",
    telemetry_drivers: tuple[str, ...] | list[str] = ("VER", "LEC"),
    db_path: Path | str = DEFAULT_DB_PATH,
    if_exists: str = "skip",
) -> dict[str, Any]:
    """Fetch a race session (or load from cache), store in SQLite, and validate it."""
    package = fetch_race_package(
        season=season,
        grand_prix=grand_prix,
        session_type=session_type,
        telemetry_drivers=telemetry_drivers,
        save_raw=True,
    )
    import_result = insert_race_package(package, db_path=db_path, if_exists=if_exists)
    race_id = int(import_result["race_id"])
    validation = validate_race_data(
        race_id=race_id,
        db_path=db_path,
        source_package=package,
        save_summary=True,
    )
    return {
        "import_result": import_result,
        "validation": validation,
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import a race into SQLite and run Stage 4 validation checks."
    )
    parser.add_argument("--season", type=int, default=2024, help="Season year (default: 2024)")
    parser.add_argument("--gp", type=str, default="Bahrain", help="Grand Prix name (default: Bahrain)")
    parser.add_argument("--session", type=str, default="R", help="Session type (default: R)")
    parser.add_argument(
        "--drivers",
        nargs="+",
        default=["VER", "LEC"],
        help="Drivers to import telemetry for (default: VER LEC)",
    )
    parser.add_argument(
        "--if-exists",
        choices=["skip", "replace", "raise"],
        default="skip",
        help="Duplicate import policy (default: skip)",
    )
    parser.add_argument(
        "--validate-only-race-id",
        type=int,
        default=None,
        help="Skip import and validate an existing race_id in SQLite",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help="Optional raw directory path for source consistency check when using --validate-only-race-id",
    )
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    args = _build_cli_parser().parse_args()

    if args.validate_only_race_id is not None:
        summary = validate_race_data(
            race_id=args.validate_only_race_id,
            db_path=DEFAULT_DB_PATH,
            raw_dir=args.raw_dir,
            save_summary=True,
        )
        print(json.dumps(summary, indent=2))
        return

    result = import_and_validate_race(
        season=args.season,
        grand_prix=args.gp,
        session_type=args.session,
        telemetry_drivers=args.drivers,
        db_path=DEFAULT_DB_PATH,
        if_exists=args.if_exists,
    )
    print("=== IMPORT RESULT ===")
    print(json.dumps(result["import_result"], indent=2))
    print("\n=== VALIDATION SUMMARY ===")
    print(json.dumps(result["validation"], indent=2))


if __name__ == "__main__":
    main()
