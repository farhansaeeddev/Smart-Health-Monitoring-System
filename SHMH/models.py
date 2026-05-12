"""
models.py — SQLite database helpers for SHMS.

Keeps all SQL in one place so beginners can follow the data flow:
Flask routes → functions here → shms.db (SQLite file on disk).
"""

import sqlite3
from datetime import datetime

# SQLite file is created automatically in the project folder on first run.
DB_NAME = "shms.db"


def get_connection():
    """Return a SQLite connection with dict-like rows (sqlite3.Row)."""
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn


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
    Migration helper:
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
        "INSERT INTO users (username, email, password_hash, is_admin) VALUES (?, ?, ?, ?)",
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
    cur.execute("SELECT id FROM users WHERE username = ?", ("admin",))
    if cur.fetchone() is None:
        cur.execute(
            """
            INSERT INTO users (username, email, password_hash, is_admin)
            VALUES (?, ?, ?, 1)
            """,
            ("admin", "admin@shms.local", admin_password_hash),
        )
        conn.commit()
    conn.close()


def user_is_admin(user_row) -> bool:
    """Return True if sqlite Row represents an admin (missing column treated as False)."""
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
        GROUP BY u.id
        ORDER BY u.username
        """
    )
    rows = cur.fetchall()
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
    cur.execute("SELECT * FROM users WHERE username = ?", (username,))
    user = cur.fetchone()
    conn.close()
    return user


def add_health_record(user_id, weight, bp_systolic, bp_diastolic, height_m, sugar, sleep, exercise, stress):
    """Insert a new health log for a user."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO health_records
        (user_id, weight, blood_pressure, bp_systolic, bp_diastolic, height_m, sugar_level, sleep_hours,
         exercise_minutes, stress_level, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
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
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )
    conn.commit()
    conn.close()


def get_health_records(user_id):
    """All records for a user, newest first."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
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
        ORDER BY datetime(created_at) DESC
        """,
        (user_id,),
    )
    rows = cur.fetchall()
    conn.close()
    return rows


def get_record_by_id(record_id, user_id):
    """Single record if it belongs to the user."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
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
        """,
        (record_id, user_id),
    )
    row = cur.fetchone()
    conn.close()
    return row


def update_health_record(record_id, user_id, weight, bp_systolic, bp_diastolic, height_m, sugar, sleep, exercise, stress):
    """Update an existing row (only if owned by user_id)."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE health_records
        SET weight = ?, blood_pressure = ?, bp_systolic = ?, bp_diastolic = ?, height_m = ?, sugar_level = ?, sleep_hours = ?,
            exercise_minutes = ?, stress_level = ?
        WHERE id = ? AND user_id = ?
        """,
        (weight, bp_systolic, bp_systolic, bp_diastolic, height_m, sugar, sleep, exercise, stress, record_id, user_id),
    )
    conn.commit()
    conn.close()


def delete_health_record(record_id, user_id):
    """Delete one row if it belongs to the user."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        DELETE FROM health_records
        WHERE id = ? AND user_id = ?
        """,
        (record_id, user_id),
    )
    conn.commit()
    conn.close()
