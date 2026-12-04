"""
models.py — Database helpers for SHMS (SQLite locally/demo, optional PostgreSQL via DATABASE_URL).

Keeps all SQL in one place so beginners can follow the data flow:
Flask routes -> functions here -> shms.db (local SQLite), /tmp/shms.db (Vercel fallback),
or PostgreSQL when DATABASE_URL / POSTGRES_URL is set.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import ssl
from datetime import datetime
from urllib.parse import parse_qs, unquote, urlparse

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_IS_VERCEL = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))
_BUNDLED_DB = os.path.join(_BASE_DIR, "shms.db")


def _database_url() -> str:
    return (os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL") or "").strip()


def _is_postgres() -> bool:
    url = _database_url().lower()
    return url.startswith("postgres://") or url.startswith("postgresql://")


def _sqlite_path() -> str:
    custom = os.environ.get("SHMS_DB_PATH", "").strip()
    if custom:
        return custom
    if _IS_VERCEL:
        tmp_db = "/tmp/shms.db"
        if not os.path.exists(tmp_db) and os.path.isfile(_BUNDLED_DB):
            try:
                shutil.copy2(_BUNDLED_DB, tmp_db)
            except OSError:
                pass
        return tmp_db
    return _BUNDLED_DB


# Kept for backwards compatibility if any script imports DB_NAME directly.
DB_NAME = _sqlite_path()


def _connect_postgres():
    import pg8000.dbapi

    parsed = urlparse(_database_url())
    query = parse_qs(parsed.query)
    sslmode = (query.get("sslmode") or [""])[0].lower()
    host = parsed.hostname or "localhost"
    use_ssl = sslmode in ("require", "verify-ca", "verify-full") or host not in (
        "localhost",
        "127.0.0.1",
    )
    ssl_ctx = ssl.create_default_context() if use_ssl else None

    return pg8000.dbapi.connect(
        user=unquote(parsed.username or ""),
        password=unquote(parsed.password or ""),
        host=host,
        port=int(parsed.port or 5432),
        database=(parsed.path or "/").lstrip("/") or "postgres",
        ssl_context=ssl_ctx,
    )


def get_connection():
    """Return a database connection (PostgreSQL if DATABASE_URL is set, else SQLite)."""
    if _is_postgres():
        return _connect_postgres()
    conn = sqlite3.connect(_sqlite_path())
    conn.row_factory = sqlite3.Row
    return conn


def _sql(query: str) -> str:
    """Translate SQLite '?' placeholders to '%s' when running on PostgreSQL."""
    if _is_postgres():
        return query.replace("?", "%s")
    return query


def _row_to_dict(cur, row):
    if row is None:
        return None
    if _is_postgres():
        cols = [d[0] for d in cur.description]
        return dict(zip(cols, row))
    return row


def _rows_to_dicts(cur, rows):
    if not rows:
        return []
    if _is_postgres():
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in rows]
    return rows


def _ensure_users_is_admin_column(cur):
    """Add is_admin flag for role-based access (SQLite ALTER if missing)."""
    cur.execute("PRAGMA table_info(users)")
    cols = [row[1] for row in cur.fetchall()]
    if cols and "is_admin" not in cols:
        cur.execute("ALTER TABLE users ADD COLUMN is_admin INTEGER NOT NULL DEFAULT 0")


def _table_columns(cur, table_name: str) -> list[str]:
    cur.execute(f"PRAGMA table_info({table_name})")
    return [row[1] for row in cur.fetchall()]


def _ensure_health_records_new_columns(cur) -> None:
    """
    Migration helper (SQLite only):
    - Adds bp_systolic / bp_diastolic / height_m if missing
    - Backfills values from legacy blood_pressure when possible
    Keeps old blood_pressure for compatibility with older DB files.
    """
    cols = _table_columns(cur, "health_records")
    if not cols:
        return
    if "bp_systolic" not in cols:
        cur.execute("ALTER TABLE health_records ADD COLUMN bp_systolic REAL")
    if "bp_diastolic" not in cols:
        cur.execute("ALTER TABLE health_records ADD COLUMN bp_diastolic REAL")
    if "height_m" not in cols:
        cur.execute("ALTER TABLE health_records ADD COLUMN height_m REAL")

    cols = _table_columns(cur, "health_records")
    has_old_bp = "blood_pressure" in cols
    if has_old_bp:
        cur.execute(
            """
            UPDATE health_records
            SET bp_systolic = COALESCE(bp_systolic, blood_pressure)
            WHERE bp_systolic IS NULL
            """
        )
    cur.execute(
        """
        UPDATE health_records
        SET bp_diastolic = COALESCE(bp_diastolic, 80)
        WHERE bp_diastolic IS NULL
        """
    )
    cur.execute(
        """
        UPDATE health_records
        SET height_m = COALESCE(height_m, 1.70)
        WHERE height_m IS NULL
        """
    )


def init_db():
    """
    Create tables if they do not exist.
    Safe to call every time the app starts (uses IF NOT EXISTS).
    """
    conn = get_connection()
    cur = conn.cursor()

    if _is_postgres():
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                email TEXT,
                password_hash TEXT NOT NULL,
                is_admin INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS health_records (
                id SERIAL PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id),
                weight DOUBLE PRECISION NOT NULL,
                blood_pressure DOUBLE PRECISION NOT NULL,
                bp_systolic DOUBLE PRECISION,
                bp_diastolic DOUBLE PRECISION,
                height_m DOUBLE PRECISION,
                sugar_level DOUBLE PRECISION NOT NULL,
                sleep_hours DOUBLE PRECISION NOT NULL,
                exercise_minutes DOUBLE PRECISION NOT NULL,
                stress_level INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
    else:
        # Users: simple demo auth (passwords hashed with Werkzeug in app.py).
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT,
                password_hash TEXT NOT NULL,
                is_admin INTEGER NOT NULL DEFAULT 0
            );
            """
        )

        # Older shms.db files created before roles: add column if needed.
        _ensure_users_is_admin_column(cur)

        # One row per manual health log; timestamp for trends and charts.
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS health_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                weight REAL NOT NULL,
                blood_pressure REAL NOT NULL,
                bp_systolic REAL,
                bp_diastolic REAL,
                height_m REAL,
                sugar_level REAL NOT NULL,
                sleep_hours REAL NOT NULL,
                exercise_minutes REAL NOT NULL,
                stress_level INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            );
            """
        )
        _ensure_health_records_new_columns(cur)

    conn.commit()
    conn.close()


def create_user(username, email, password_hash, is_admin: int = 0):
    """Insert a new user (username must be unique). is_admin: 1 = administrator, 0 = normal user."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        _sql("INSERT INTO users (username, email, password_hash, is_admin) VALUES (?, ?, ?, ?)"),
        (username, email, password_hash, 1 if is_admin else 0),
    )
    conn.commit()
    conn.close()


def ensure_default_admin(admin_password_hash: str) -> None:
    """
    Create built-in admin account if missing (demo only — change password in production).

    Default username: admin
    Default password: set in app.py from env SHMS_ADMIN_PASSWORD or 'admin123'.
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(_sql("SELECT id FROM users WHERE username = ?"), ("admin",))
    if cur.fetchone() is None:
        cur.execute(
            _sql(
                """
                INSERT INTO users (username, email, password_hash, is_admin)
                VALUES (?, ?, ?, 1)
                """
            ),
            ("admin", "admin@shms.local", admin_password_hash),
        )
        conn.commit()
    conn.close()


def user_is_admin(user_row) -> bool:
    """Return True if row represents an admin (missing column treated as False)."""
    try:
        return int(user_row["is_admin"]) == 1
    except (KeyError, TypeError, ValueError):
        return False


def list_users_summary():
    """Admin: id, username, email, is_admin for each account."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT u.id, u.username, u.email, u.is_admin,
               COUNT(h.id) AS record_count
        FROM users u
        LEFT JOIN health_records h ON h.user_id = u.id
        GROUP BY u.id, u.username, u.email, u.is_admin
        ORDER BY u.username
        """
    )
    rows = _rows_to_dicts(cur, cur.fetchall())
    conn.close()
    return rows


def count_all_health_records():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM health_records")
    n = cur.fetchone()[0]
    conn.close()
    return int(n)


def get_user_by_username(username):
    """Fetch one user row by username, or None."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(_sql("SELECT * FROM users WHERE username = ?"), (username,))
    user = _row_to_dict(cur, cur.fetchone())
    conn.close()
    return user


def add_health_record(
    user_id,
    weight,
    bp_systolic,
    bp_diastolic,
    height_m,
    sugar,
    sleep,
    exercise,
    stress,
    created_at: str | None = None,
):
    """Insert a new health log for a user, preserving an explicit created_at timestamp if provided."""
    timestamp = (
        created_at.strip()
        if isinstance(created_at, str) and created_at.strip()
        else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            _sql(
                """
                INSERT INTO health_records
                (user_id, weight, blood_pressure, bp_systolic, bp_diastolic, height_m, sugar_level, sleep_hours,
                 exercise_minutes, stress_level, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """
            ),
            (
                user_id,
                weight,
                bp_systolic,
                bp_systolic,
                bp_diastolic,
                height_m,
                sugar,
                sleep,
                exercise,
                stress,
                timestamp,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def get_health_records(user_id):
    """All records for a user, newest first."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        _sql(
            """
            SELECT
                id,
                user_id,
                weight,
                COALESCE(bp_systolic, blood_pressure) AS bp_systolic,
                COALESCE(bp_diastolic, 80) AS bp_diastolic,
                COALESCE(height_m, 1.70) AS height_m,
                COALESCE(bp_systolic, blood_pressure) AS blood_pressure,
                sugar_level,
                sleep_hours,
                exercise_minutes,
                stress_level,
                created_at
            FROM health_records
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            """
        ),
        (user_id,),
    )
    rows = _rows_to_dicts(cur, cur.fetchall())
    conn.close()
    return rows


def get_record_by_id(record_id, user_id):
    """Single record if it belongs to the user."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        _sql(
            """
            SELECT
                id,
                user_id,
                weight,
                COALESCE(bp_systolic, blood_pressure) AS bp_systolic,
                COALESCE(bp_diastolic, 80) AS bp_diastolic,
                COALESCE(height_m, 1.70) AS height_m,
                COALESCE(bp_systolic, blood_pressure) AS blood_pressure,
                sugar_level,
                sleep_hours,
                exercise_minutes,
                stress_level,
                created_at
            FROM health_records
            WHERE id = ? AND user_id = ?
            """
        ),
        (record_id, user_id),
    )
    row = _row_to_dict(cur, cur.fetchone())
    conn.close()
    return row


def update_health_record(record_id, user_id, weight, bp_systolic, bp_diastolic, height_m, sugar, sleep, exercise, stress):
    """Update an existing row (only if owned by user_id)."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        _sql(
            """
            UPDATE health_records
            SET weight = ?, blood_pressure = ?, bp_systolic = ?, bp_diastolic = ?, height_m = ?, sugar_level = ?, sleep_hours = ?,
                exercise_minutes = ?, stress_level = ?
            WHERE id = ? AND user_id = ?
            """
        ),
        (weight, bp_systolic, bp_systolic, bp_diastolic, height_m, sugar, sleep, exercise, stress, record_id, user_id),
    )
    conn.commit()
    conn.close()


def delete_health_record(record_id, user_id):
    """Delete one row if it belongs to the user."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        _sql(
            """
            DELETE FROM health_records
            WHERE id = ? AND user_id = ?
            """
        ),
        (record_id, user_id),
    )
    conn.commit()
    conn.close()
