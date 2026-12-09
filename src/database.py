"""Stage 3: SQLite Database Architecture and Idempotent Persistence Layer.

Creates and manages ``database/f1_race_data.db`` with seven normalized tables:
    - RACES
    - DRIVERS
    - LAPS
    - TELEMETRY
    - WEATHER
    - PIT_STOPS
    - DATA_IMPORT_LOG

Key engineering & database guarantees:
    1. Tables and indexes are created automatically via ``init_db()``.
    2. Foreign keys are enforced (``PRAGMA foreign_keys = ON``).
    3. Duplicate race imports are prevented via unique constraints and import checks.
    4. Missing timing/sensor values (NaN, pd.NA, NaT) are stored strictly as SQL NULL.
    5. Import successes, skipped duplicates, and failures are recorded in DATA_IMPORT_LOG.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "database" / "f1_race_data.db"


class DuplicateRaceImportError(RuntimeError):
    """Raised when attempting to re-import an already stored race with if_exists='raise'."""


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS RACES (
    race_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    season        INTEGER NOT NULL,
    grand_prix    TEXT NOT NULL,
    circuit       TEXT,
    session_type  TEXT NOT NULL,
    session_date  TEXT,
    data_source   TEXT,
    UNIQUE (season, grand_prix, session_type)
);

CREATE TABLE IF NOT EXISTS DRIVERS (
    driver_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    driver_number INTEGER,
    driver_code   TEXT NOT NULL,
    driver_name   TEXT,
    team_name     TEXT,
    UNIQUE (driver_code, driver_number, team_name)
);

CREATE TABLE IF NOT EXISTS LAPS (
    race_id       INTEGER NOT NULL,
    driver_id     INTEGER NOT NULL,
    lap_number    INTEGER NOT NULL,
    lap_time      REAL,
    sector_1_time REAL,
    sector_2_time REAL,
    sector_3_time REAL,
    compound      TEXT,
    tyre_life     INTEGER,
    stint         INTEGER,
    pit_in_time   REAL,
    pit_out_time  REAL,
    is_accurate   INTEGER,
    PRIMARY KEY (race_id, driver_id, lap_number),
    FOREIGN KEY (race_id) REFERENCES RACES(race_id) ON DELETE CASCADE,
    FOREIGN KEY (driver_id) REFERENCES DRIVERS(driver_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS TELEMETRY (
    telemetry_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    race_id       INTEGER NOT NULL,
    driver_id     INTEGER NOT NULL,
    lap_number    INTEGER NOT NULL,
    timestamp     TEXT NOT NULL,
    distance      REAL,
    speed         REAL,
    throttle      REAL,
    brake         INTEGER,
    rpm           REAL,
    gear          INTEGER,
    UNIQUE (race_id, driver_id, lap_number, timestamp),
    FOREIGN KEY (race_id) REFERENCES RACES(race_id) ON DELETE CASCADE,
    FOREIGN KEY (driver_id) REFERENCES DRIVERS(driver_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS WEATHER (
    weather_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    race_id           INTEGER NOT NULL,
    timestamp         TEXT NOT NULL,
    air_temperature   REAL,
    track_temperature REAL,
    humidity          REAL,
    rainfall          INTEGER,
    wind_speed        REAL,
    UNIQUE (race_id, timestamp),
    FOREIGN KEY (race_id) REFERENCES RACES(race_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS PIT_STOPS (
    race_id       INTEGER NOT NULL,
    driver_id     INTEGER NOT NULL,
    lap_number    INTEGER NOT NULL,
    pit_in_time   REAL,
    pit_out_time  REAL,
    pit_duration  REAL,
    PRIMARY KEY (race_id, driver_id, lap_number),
    FOREIGN KEY (race_id) REFERENCES RACES(race_id) ON DELETE CASCADE,
    FOREIGN KEY (driver_id) REFERENCES DRIVERS(driver_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS DATA_IMPORT_LOG (
    log_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    race_id           INTEGER,
    import_date       TEXT NOT NULL,
    source            TEXT NOT NULL,
    records_imported  INTEGER NOT NULL DEFAULT 0,
    import_status     TEXT NOT NULL,
    error_message     TEXT,
    FOREIGN KEY (race_id) REFERENCES RACES(race_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_races_season_gp
    ON RACES (season, grand_prix, session_type);

CREATE INDEX IF NOT EXISTS idx_drivers_code
    ON DRIVERS (driver_code);

CREATE INDEX IF NOT EXISTS idx_laps_race_driver
    ON LAPS (race_id, driver_id);

CREATE INDEX IF NOT EXISTS idx_laps_race_compound
    ON LAPS (race_id, compound);

CREATE INDEX IF NOT EXISTS idx_telemetry_race_driver_lap
    ON TELEMETRY (race_id, driver_id, lap_number);

CREATE INDEX IF NOT EXISTS idx_weather_race_time
    ON WEATHER (race_id, timestamp);

CREATE INDEX IF NOT EXISTS idx_pit_stops_race_driver
    ON PIT_STOPS (race_id, driver_id);

CREATE INDEX IF NOT EXISTS idx_import_log_race
    ON DATA_IMPORT_LOG (race_id, import_status);
"""


def _to_sql_value(value: Any) -> Any:
    """Convert Pandas/NumPy scalars and missing markers (NaN/pd.NA/NaT) to Python/SQLite types."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return str(value)


def _to_sql_int(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _to_sql_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _to_sql_bool_int(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    return 1 if bool(value) else 0


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and row factory attached."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    """Create the SQLite database file and all required tables/indexes if missing."""
    path = Path(db_path)
    conn = get_connection(path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()
    LOGGER.info("Initialized SQLite database at %s", path)
    return path


def get_race_id(
    conn: sqlite3.Connection,
    season: int,
    grand_prix: str,
    session_type: str,
) -> int | None:
    """Look up ``race_id`` for a given (season, grand_prix, session_type)."""
    row = conn.execute(
        """
        SELECT race_id
        FROM RACES
        WHERE season = ? AND grand_prix = ? AND session_type = ?
        """,
        (int(season), str(grand_prix), str(session_type)),
    ).fetchone()
    return int(row["race_id"]) if row else None


def _upsert_driver(
    conn: sqlite3.Connection,
    driver_number: int | None,
    driver_code: str,
    driver_name: str | None,
    team_name: str | None,
) -> int:
    """Return existing ``driver_id`` or insert a new driver record."""
    row = conn.execute(
        """
        SELECT driver_id
        FROM DRIVERS
        WHERE driver_code = ?
          AND (driver_number IS ? OR driver_number = ?)
          AND (team_name IS ? OR team_name = ?)
        """,
        (driver_code, driver_number, driver_number, team_name, team_name),
    ).fetchone()
    if row:
        existing_id = int(row["driver_id"])
        if driver_name:
            conn.execute(
                """
                UPDATE DRIVERS
                SET driver_name = COALESCE(driver_name, ?)
                WHERE driver_id = ?
                """,
                (driver_name, existing_id),
            )
        return existing_id

    cur = conn.execute(
        """
        INSERT INTO DRIVERS (driver_number, driver_code, driver_name, team_name)
        VALUES (?, ?, ?, ?)
        """,
        (driver_number, driver_code, driver_name, team_name),
    )
    return int(cur.lastrowid)


def log_import_event(
    conn: sqlite3.Connection,
    race_id: int | None,
    source: str,
    records_imported: int,
    import_status: str,
    error_message: str | None = None,
) -> int:
    """Append an audit row to ``DATA_IMPORT_LOG``."""
    cur = conn.execute(
        """
        INSERT INTO DATA_IMPORT_LOG (
            race_id, import_date, source, records_imported, import_status, error_message
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            race_id,
            _utc_now_iso(),
            str(source),
            int(records_imported),
            str(import_status),
            error_message,
        ),
    )
    return int(cur.lastrowid)


def insert_race_package(
    package: dict[str, Any],
    db_path: Path | str = DEFAULT_DB_PATH,
    if_exists: str = "skip",
) -> dict[str, Any]:
    """Persist a Stage 2 race package atomically into SQLite.

    Parameters
    ----------
    package:
        Dictionary returned by ``src.fetch_data.fetch_race_package()``.
    db_path:
        Target SQLite file path.
    if_exists:
        Duplicate policy:
        - ``"skip"`` (default): prevent duplicate import, log ``SKIPPED_DUPLICATE``.
        - ``"replace"``: delete previous race data and re-import cleanly.
        - ``"raise"``: raise ``DuplicateRaceImportError`` and log ``FAILED``.
    """
    if if_exists not in {"skip", "replace", "raise"}:
        raise ValueError("if_exists must be one of 'skip', 'replace', or 'raise'.")

    init_db(db_path)
    meta = package["race_metadata"]
    season = int(meta["season"])
    grand_prix = str(meta["grand_prix"])
    circuit = _to_sql_value(meta.get("circuit"))
    session_type = str(meta["session_type"])
    session_date = _to_sql_value(meta.get("session_date"))
    data_source = str(meta.get("data_source") or "FastF1")

    conn = get_connection(db_path)
    race_id: int | None = None
    try:
        existing_id = get_race_id(conn, season, grand_prix, session_type)
        if existing_id is not None:
            if if_exists == "skip":
                log_import_event(
                    conn,
                    race_id=existing_id,
                    source=data_source,
                    records_imported=0,
                    import_status="SKIPPED_DUPLICATE",
                    error_message=None,
                )
                conn.commit()
                return {
                    "race_id": existing_id,
                    "status": "SKIPPED_DUPLICATE",
                    "records_imported": 0,
                }
            if if_exists == "raise":
                msg = f"Duplicate import blocked for {season} {grand_prix} ({session_type})."
                log_import_event(
                    conn,
                    race_id=existing_id,
                    source=data_source,
                    records_imported=0,
                    import_status="FAILED",
                    error_message=msg,
                )
                conn.commit()
                raise DuplicateRaceImportError(msg)
            # if_exists == "replace"
            conn.execute("DELETE FROM RACES WHERE race_id = ?", (existing_id,))

        with conn:
            cur = conn.execute(
                """
                INSERT INTO RACES (
                    season, grand_prix, circuit, session_type, session_date, data_source
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (season, grand_prix, circuit, session_type, session_date, data_source),
            )
            race_id = int(cur.lastrowid)

            # 1. Insert / resolve drivers
            driver_map: dict[str, int] = {}
            drivers_df = package.get("drivers")
            if isinstance(drivers_df, pd.DataFrame) and not drivers_df.empty:
                for _, row in drivers_df.iterrows():
                    code = _to_sql_value(row.get("driver_code"))
                    if not code:
                        continue
                    d_id = _upsert_driver(
                        conn,
                        driver_number=_to_sql_int(row.get("driver_number")),
                        driver_code=code,
                        driver_name=_to_sql_value(row.get("driver_name")),
                        team_name=_to_sql_value(row.get("team_name")),
                    )
                    driver_map[code] = d_id

            # 2. Insert laps (preserving NULLs)
            laps_df = package.get("laps")
            laps_count = 0
            if isinstance(laps_df, pd.DataFrame) and not laps_df.empty:
                lap_rows = []
                for _, row in laps_df.iterrows():
                    code = _to_sql_value(row.get("driver_code"))
                    lap_num = _to_sql_int(row.get("lap_number"))
                    if not code or lap_num is None:
                        continue
                    if code not in driver_map:
                        driver_map[code] = _upsert_driver(
                            conn,
                            driver_number=_to_sql_int(row.get("driver_number")),
                            driver_code=code,
                            driver_name=None,
                            team_name=None,
                        )
                    lap_rows.append(
                        (
                            race_id,
                            driver_map[code],
                            lap_num,
                            _to_sql_float(row.get("lap_time")),
                            _to_sql_float(row.get("sector_1_time")),
                            _to_sql_float(row.get("sector_2_time")),
                            _to_sql_float(row.get("sector_3_time")),
                            _to_sql_value(row.get("compound")),
                            _to_sql_int(row.get("tyre_life")),
                            _to_sql_int(row.get("stint")),
                            _to_sql_float(row.get("pit_in_time")),
                            _to_sql_float(row.get("pit_out_time")),
                            _to_sql_bool_int(row.get("is_accurate")),
                        )
                    )
                conn.executemany(
                    """
                    INSERT INTO LAPS (
                        race_id, driver_id, lap_number, lap_time,
                        sector_1_time, sector_2_time, sector_3_time,
                        compound, tyre_life, stint,
                        pit_in_time, pit_out_time, is_accurate
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    lap_rows,
                )
                laps_count = len(lap_rows)

            # 3. Insert telemetry
            telemetry_df = package.get("telemetry")
            telemetry_count = 0
            if isinstance(telemetry_df, pd.DataFrame) and not telemetry_df.empty:
                tel_rows = []
                for _, row in telemetry_df.iterrows():
                    code = _to_sql_value(row.get("driver_code"))
                    lap_num = _to_sql_int(row.get("lap_number"))
                    ts = _to_sql_value(row.get("timestamp"))
                    if not code or lap_num is None or not ts:
                        continue
                    if code not in driver_map:
                        driver_map[code] = _upsert_driver(
                            conn,
                            driver_number=None,
                            driver_code=code,
                            driver_name=None,
                            team_name=None,
                        )
                    tel_rows.append(
                        (
                            race_id,
                            driver_map[code],
                            lap_num,
                            ts,
                            _to_sql_float(row.get("distance")),
                            _to_sql_float(row.get("speed")),
                            _to_sql_float(row.get("throttle")),
                            _to_sql_int(row.get("brake")),
                            _to_sql_float(row.get("rpm")),
                            _to_sql_int(row.get("gear")),
                        )
                    )
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO TELEMETRY (
                        race_id, driver_id, lap_number, timestamp,
                        distance, speed, throttle, brake, rpm, gear
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    tel_rows,
                )
                telemetry_count = len(tel_rows)

            # 4. Insert weather
            weather_df = package.get("weather")
            weather_count = 0
            if isinstance(weather_df, pd.DataFrame) and not weather_df.empty:
                w_rows = []
                for _, row in weather_df.iterrows():
                    ts = _to_sql_value(row.get("timestamp"))
                    if not ts:
                        continue
                    w_rows.append(
                        (
                            race_id,
                            ts,
                            _to_sql_float(row.get("air_temperature")),
                            _to_sql_float(row.get("track_temperature")),
                            _to_sql_float(row.get("humidity")),
                            _to_sql_bool_int(row.get("rainfall")),
                            _to_sql_float(row.get("wind_speed")),
                        )
                    )
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO WEATHER (
                        race_id, timestamp, air_temperature, track_temperature,
                        humidity, rainfall, wind_speed
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    w_rows,
                )
                weather_count = len(w_rows)

            # 5. Insert pit stops
            pit_df = package.get("pit_stops")
            pit_count = 0
            if isinstance(pit_df, pd.DataFrame) and not pit_df.empty:
                pit_rows = []
                for _, row in pit_df.iterrows():
                    code = _to_sql_value(row.get("driver_code"))
                    lap_num = _to_sql_int(row.get("lap_number"))
                    if not code or lap_num is None or code not in driver_map:
                        continue
                    pit_rows.append(
                        (
                            race_id,
                            driver_map[code],
                            lap_num,
                            _to_sql_float(row.get("pit_in_time")),
                            _to_sql_float(row.get("pit_out_time")),
                            _to_sql_float(row.get("pit_duration")),
                        )
                    )
                conn.executemany(
                    """
                    INSERT INTO PIT_STOPS (
                        race_id, driver_id, lap_number,
                        pit_in_time, pit_out_time, pit_duration
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    pit_rows,
                )
                pit_count = len(pit_rows)

            total_records = 1 + len(driver_map) + laps_count + telemetry_count + weather_count + pit_count
            log_import_event(
                conn,
                race_id=race_id,
                source=data_source,
                records_imported=total_records,
                import_status="SUCCESS",
                error_message=None,
            )

        return {
            "race_id": race_id,
            "status": "SUCCESS",
            "records_imported": total_records,
            "counts": {
                "drivers": len(driver_map),
                "laps": laps_count,
                "telemetry": telemetry_count,
                "weather": weather_count,
                "pit_stops": pit_count,
            },
        }

    except DuplicateRaceImportError:
        raise
    except Exception as exc:
        LOGGER.exception("Database import failed for %s %s (%s)", season, grand_prix, session_type)
        # Log failed import separately after rollback
        try:
            with conn:
                log_import_event(
                    conn,
                    race_id=None,
                    source=data_source,
                    records_imported=0,
                    import_status="FAILED",
                    error_message=str(exc),
                )
        except Exception:  # noqa: BLE001
            pass
        raise
    finally:
        conn.close()


def append_telemetry_rows(
    race_id: int,
    telemetry_df: pd.DataFrame,
    source: str = "FastF1/OpenF1",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Incrementally insert telemetry rows for additional drivers into an existing race."""
    if telemetry_df is None or telemetry_df.empty:
        return 0

    conn = get_connection(db_path)
    try:
        race_row = conn.execute("SELECT race_id FROM RACES WHERE race_id = ?", (int(race_id),)).fetchone()
        if not race_row:
            raise ValueError(f"Race ID {race_id} not found.")

        existing_drivers = {
            row["driver_code"]: int(row["driver_id"])
            for row in conn.execute(
                """
                SELECT DISTINCT d.driver_code, d.driver_id
                FROM DRIVERS d
                JOIN LAPS l ON l.driver_id = d.driver_id
                WHERE l.race_id = ?
                """,
                (int(race_id),),
            ).fetchall()
        }

        tel_rows = []
        with conn:
            for _, row in telemetry_df.iterrows():
                code = _to_sql_value(row.get("driver_code"))
                lap_num = _to_sql_int(row.get("lap_number"))
                ts = _to_sql_value(row.get("timestamp"))
                if not code or lap_num is None or not ts:
                    continue
                if code not in existing_drivers:
                    existing_drivers[code] = _upsert_driver(
                        conn, driver_number=None, driver_code=code, driver_name=None, team_name=None
                    )
                tel_rows.append(
                    (
                        int(race_id),
                        existing_drivers[code],
                        lap_num,
                        ts,
                        _to_sql_float(row.get("distance")),
                        _to_sql_float(row.get("speed")),
                        _to_sql_float(row.get("throttle")),
                        _to_sql_int(row.get("brake")),
                        _to_sql_float(row.get("rpm")),
                        _to_sql_int(row.get("gear")),
                    )
                )
            conn.executemany(
                """
                INSERT OR IGNORE INTO TELEMETRY (
                    race_id, driver_id, lap_number, timestamp,
                    distance, speed, throttle, brake, rpm, gear
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                tel_rows,
            )
            log_import_event(
                conn,
                race_id=int(race_id),
                source=source,
                records_imported=len(tel_rows),
                import_status="TELEMETRY_APPENDED",
                error_message=None,
            )
        return len(tel_rows)
    finally:
        conn.close()


def list_races(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return all stored races sorted by season descending."""
    if not Path(db_path).exists():
        return pd.DataFrame(
            columns=["race_id", "season", "grand_prix", "circuit", "session_type", "session_date", "data_source"]
        )
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(
            """
            SELECT race_id, season, grand_prix, circuit, session_type, session_date, data_source
            FROM RACES
            ORDER BY season DESC, session_date ASC, race_id ASC
            """,
            conn,
        )
    finally:
        conn.close()


def load_race_tables(
    race_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, pd.DataFrame]:
    """Load laps, drivers, pit_stops, weather, telemetry, and import logs for a race."""
    conn = get_connection(db_path)
    try:
        race_df = pd.read_sql_query(
            "SELECT * FROM RACES WHERE race_id = ?",
            conn,
            params=(int(race_id),),
        )
        laps_df = pd.read_sql_query(
            """
            SELECT l.*, d.driver_code, d.driver_number, d.driver_name, d.team_name
            FROM LAPS l
            JOIN DRIVERS d ON l.driver_id = d.driver_id
            WHERE l.race_id = ?
            ORDER BY d.driver_code, l.lap_number
            """,
            conn,
            params=(int(race_id),),
        )
        drivers_df = pd.read_sql_query(
            """
            SELECT DISTINCT d.*
            FROM DRIVERS d
            JOIN LAPS l ON l.driver_id = d.driver_id
            WHERE l.race_id = ?
            ORDER BY d.driver_number, d.driver_code
            """,
            conn,
            params=(int(race_id),),
        )
        pit_stops_df = pd.read_sql_query(
            """
            SELECT p.*, d.driver_code, d.driver_number, d.driver_name, d.team_name
            FROM PIT_STOPS p
            JOIN DRIVERS d ON p.driver_id = d.driver_id
            WHERE p.race_id = ?
            ORDER BY d.driver_code, p.lap_number
            """,
            conn,
            params=(int(race_id),),
        )
        weather_df = pd.read_sql_query(
            "SELECT * FROM WEATHER WHERE race_id = ? ORDER BY timestamp",
            conn,
            params=(int(race_id),),
        )
        telemetry_df = pd.read_sql_query(
            """
            SELECT t.*, d.driver_code
            FROM TELEMETRY t
            JOIN DRIVERS d ON t.driver_id = d.driver_id
            WHERE t.race_id = ?
            ORDER BY d.driver_code, t.lap_number, t.timestamp
            """,
            conn,
            params=(int(race_id),),
        )
        import_log_df = pd.read_sql_query(
            "SELECT * FROM DATA_IMPORT_LOG WHERE race_id = ? ORDER BY log_id DESC",
            conn,
            params=(int(race_id),),
        )
        return {
            "race": race_df,
            "drivers": drivers_df,
            "laps": laps_df,
            "pit_stops": pit_stops_df,
            "weather": weather_df,
            "telemetry": telemetry_df,
            "import_log": import_log_df,
        }
    finally:
        conn.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    db_path = init_db()
    conn = get_connection(db_path)
    try:
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        indexes = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_%' ORDER BY name"
            ).fetchall()
        ]
    finally:
        conn.close()
    print(f"Database initialized: {db_path}")
    print(f"Tables ({len(tables)}): {tables}")
    print(f"Indexes ({len(indexes)}): {indexes}")


if __name__ == "__main__":
    main()
