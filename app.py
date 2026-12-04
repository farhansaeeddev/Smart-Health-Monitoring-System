"""
app.py — Smart Health Monitoring System (SHMS) main Flask application.

Run locally:
    python app.py

First-time ML setup (creates ML/*.pkl):
    python ML/train_models.py
"""

from __future__ import annotations

import hashlib
import os
import pickle
from datetime import datetime, timedelta
from functools import wraps
from io import BytesIO

import numpy as np
import pandas as pd
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import check_password_hash, generate_password_hash

from models import (
    add_health_record,
    count_all_health_records,
    create_user,
    delete_health_record,
    ensure_default_admin,
    get_health_records,
    get_record_by_id,
    get_user_by_username,
    init_db,
    list_users_summary,
    update_health_record,
    user_is_admin,
)

# ---------------------------------------------------------------------------
# Flask setup — explicit paths relative to this file (Linux/Vercel safe).
# ---------------------------------------------------------------------------
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
_TEMPLATE_DIR = os.path.join(_APP_DIR, "templates")
if not os.path.isdir(_TEMPLATE_DIR):
    _TEMPLATE_DIR = os.path.join(_APP_DIR, "Templates")
_STATIC_DIR = os.path.join(_APP_DIR, "static")
if not os.path.isdir(_STATIC_DIR):
    _STATIC_DIR = os.path.join(_APP_DIR, "Static")

app = Flask(__name__, template_folder=_TEMPLATE_DIR, static_folder=_STATIC_DIR)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
app.secret_key = (
    os.environ.get("SHMS_SECRET_KEY")
    or os.environ.get("SECRET_KEY")
    or "change-this-secret-in-production"
)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
if os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"):
    app.config["SESSION_COOKIE_SECURE"] = True


# ---------------------------------------------------------------------------
# Machine learning models (saved as pickle "bundles" from ML/train_models.py)
# ---------------------------------------------------------------------------
ML_DIR = os.path.join(_APP_DIR, "ML")
if not os.path.isdir(ML_DIR):
    ML_DIR = os.path.join(_APP_DIR, "ml")

# Feature order must match ML/train_models.py → FEATURE_COLUMNS
ML_FEATURE_COLUMNS = [
    "sugar_level",
    "bp_systolic",
    "bp_diastolic",
    "bmi",
    "sleep_hours",
    "exercise_minutes",
    "stress_level",
]

DIABETES_MODEL_PATH = os.path.join(ML_DIR, "diabetes_model.pkl")
HEART_MODEL_PATH = os.path.join(ML_DIR, "heart_model.pkl")
STRESS_MODEL_PATH = os.path.join(ML_DIR, "stress_model.pkl")
LIFESTYLE_MODEL_PATH = os.path.join(ML_DIR, "lifestyle_model.pkl")

diabetes_bundle = None
heart_bundle = None
stress_bundle = None
lifestyle_bundle = None


def load_ml_bundles():
    """Load pickle files if present; app still runs without them (predictions disabled)."""
    global diabetes_bundle, heart_bundle, stress_bundle, lifestyle_bundle
    diabetes_bundle = None
    heart_bundle = None
    stress_bundle = None
    lifestyle_bundle = None
    try:
        if os.path.isfile(DIABETES_MODEL_PATH):
            with open(DIABETES_MODEL_PATH, "rb") as f:
                diabetes_bundle = pickle.load(f)
        if os.path.isfile(HEART_MODEL_PATH):
            with open(HEART_MODEL_PATH, "rb") as f:
                heart_bundle = pickle.load(f)
        if os.path.isfile(STRESS_MODEL_PATH):
            with open(STRESS_MODEL_PATH, "rb") as f:
                stress_bundle = pickle.load(f)
        if os.path.isfile(LIFESTYLE_MODEL_PATH):
            with open(LIFESTYLE_MODEL_PATH, "rb") as f:
                lifestyle_bundle = pickle.load(f)
    except Exception:  # noqa: BLE001 — corrupt pickles should not crash the app
        diabetes_bundle = None
        heart_bundle = None
        stress_bundle = None
        lifestyle_bundle = None


def bmi_from_weight_height(weight_kg: float, height_m: float) -> float:
    """Calculate BMI from stored user height."""
    if height_m <= 0:
        return 0.0
    return float(weight_kg) / (height_m * height_m)


def health_row_to_feature_matrix(record, feature_names: list[str] | None = None) -> np.ndarray:
    """Build a 1×N row in the same column order as training (ML/train_models.py)."""
    names = feature_names or ML_FEATURE_COLUMNS
    bmi = bmi_from_weight_height(float(record["weight"]), float(record["height_m"]))
    values = {
        "sugar_level": float(record["sugar_level"]),
        "bp_systolic": float(record["bp_systolic"]),
        "bp_diastolic": float(record["bp_diastolic"]),
        "bmi": bmi,
        "sleep_hours": float(record["sleep_hours"]),
        "exercise_minutes": float(record["exercise_minutes"]),
        "stress_level": float(record["stress_level"]),
    }
    row = [values[c] for c in names]
    return np.array([row], dtype=float)


def predict_proba_safe(bundle, record) -> float | None:
    """Return positive-class probability in [0,1], or None if no model / mismatch / error."""
    if not bundle or "model" not in bundle:
        return None
    model = bundle["model"]
    feat_names = bundle.get("features")
    if isinstance(feat_names, list) and feat_names:
        X_arr = health_row_to_feature_matrix(record, feature_names=feat_names)
        cols = feat_names
    else:
        X_arr = health_row_to_feature_matrix(record)
        cols = ML_FEATURE_COLUMNS
    n_need = getattr(model, "n_features_in_", None)
    if n_need is not None and int(n_need) != X_arr.shape[1]:
        return None
    try:
        X = pd.DataFrame(X_arr, columns=cols)
        if "scaler" in bundle and bundle["scaler"] is not None:
            X = pd.DataFrame(
                bundle["scaler"].transform(X),
                columns=cols,
            )
        if hasattr(model, "predict_proba"):
            return float(np.clip(model.predict_proba(X)[0][1], 0.0, 1.0))
        pred = int(model.predict(X)[0])
        return float(np.clip(pred, 0.0, 1.0))
    except Exception:  # noqa: BLE001
        return None


def ml_risk_band(p: float | None) -> str | None:
    """Map probability to Low / Medium / High for UI badges."""
    if p is None:
        return None
    if p >= 0.66:
        return "High"
    if p >= 0.33:
        return "Medium"
    return "Low"


# ---------------------------------------------------------------------------
# Risk rules (educational heuristics — not medical advice)
# ---------------------------------------------------------------------------
def risk_label_for_value(kind: str, value: float) -> str:
    """Return Low / Medium / High for one metric (simple thresholds for students)."""
    if kind == "bp_systolic":
        if value >= 160:
            return "High"
        if value >= 140:
            return "Medium"
        return "Low"
    if kind == "sugar_level":
        if value >= 250:
            return "High"
        if value >= 200:
            return "Medium"
        return "Low"
    if kind == "sleep_hours":
        if value < 5:
            return "High"
        if value < 6.5:
            return "Medium"
        return "Low"
    if kind == "exercise_minutes":
        if value < 15:
            return "High"
        if value < 30:
            return "Medium"
        return "Low"
    if kind == "stress_level":
        if value >= 8:
            return "High"
        if value >= 6:
            return "Medium"
        return "Low"
    if kind == "weight":
        # Without height, flag only very low body weight as concern for demo.
        if value < 45:
            return "High"
        if value < 50:
            return "Medium"
        return "Low"
    return "Low"


def build_alerts(record) -> list[str]:
    """Immediate 'dangerous value' alerts for the dashboard."""
    alerts: list[str] = []
    if record["bp_systolic"] >= 180:
        alerts.append("Blood pressure is very high (≥180). Seek urgent medical care.")
    elif record["bp_systolic"] >= 160:
        alerts.append("Blood pressure is high (≥160). Contact a clinician soon.")

    if record["sugar_level"] >= 300:
        alerts.append("Blood sugar looks severely high (≥300). Seek urgent medical advice.")
    elif record["sugar_level"] >= 250:
        alerts.append("Blood sugar is high (≥250). Consider medical review.")

    if record["sleep_hours"] < 3:
        alerts.append("Sleep is extremely low (<3h). This can be dangerous if sustained.")

    if record["stress_level"] >= 10:
        alerts.append("Stress/mood level is maxed out. Consider rest or professional support.")

    return alerts


def build_recommendations(record) -> list[str]:
    """Simple lifestyle tips based on the latest record (educational text)."""
    tips: list[str] = []
    if record["exercise_minutes"] < 30:
        tips.append("Try at least 30 minutes of moderate activity most days (walking counts).")
    if record["sleep_hours"] < 7:
        tips.append("Aim for a consistent sleep schedule targeting ~7–9 hours.")
    if record["sugar_level"] > 140:
        tips.append("If sugar is often high, review sugary drinks/snacks with a professional.")
    if record["bp_systolic"] > 130:
        tips.append("Limit excess salt and monitor BP; follow guidance from your doctor.")
    if record["stress_level"] >= 6:
        tips.append("Try short breathing breaks, stretching, or mindfulness to lower stress.")
    if not tips:
        tips.append("Great job logging data. Keep tracking trends over time.")
    return tips


def ml_personalized_notes(
    diabetes_p: float | None,
    heart_p: float | None,
    hyp_p: float | None,
    stress_p: float | None,
) -> list[str]:
    """Short ML-informed hints (educational only; not medical advice)."""
    out: list[str] = []
    if diabetes_p is not None and diabetes_p >= 0.5:
        out.append("Model estimate suggests reviewing glucose trends with a clinician if concerns persist.")
    if heart_p is not None and heart_p >= 0.5:
        out.append("Model estimate flags elevated heart-risk pattern — discuss cardiovascular health with a professional.")
    if hyp_p is not None and hyp_p >= 0.5:
        out.append("Model estimate suggests elevated BP-related risk — keep monitoring and follow your care plan.")
    if stress_p is not None and stress_p >= 0.5:
        out.append("Model estimate suggests prioritizing sleep and stress recovery this week.")
    return out


def trend_warning(records) -> str | None:
    """
    Compare average of last 3 readings vs previous 3 for BP / sugar 'worsening trend'.
    records: newest first.
    """
    if len(records) < 6:
        return None
    recent = records[:3]
    older = records[3:6]

    def avg(key):
        return sum(float(r[key]) for r in recent) / 3.0

    def avg_old(key):
        return sum(float(r[key]) for r in older) / 3.0

    if avg("bp_systolic") >= avg_old("bp_systolic") + 10:
        return "Early warning: average blood pressure is rising compared to your prior entries."
    if avg("sugar_level") >= avg_old("sugar_level") + 25:
        return "Early warning: average sugar level is rising compared to your prior entries."
    return None


def filter_records_by_range(records, range_key: str):
    """Filter in-memory rows for charts (daily / weekly / monthly)."""
    if not records:
        return []
    now = datetime.now()
    if range_key == "daily":
        cutoff = now - timedelta(days=1)
    elif range_key == "weekly":
        cutoff = now - timedelta(days=7)
    elif range_key == "monthly":
        cutoff = now - timedelta(days=31)
    else:
        return list(records)[::-1]  # all, chronological

    out = []
    for r in records:
        try:
            ts = datetime.strptime(str(r["created_at"]), "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        if ts >= cutoff:
            out.append(r)
    return out[::-1]


def login_required(view_func):
    """Require a normal (non-admin) user session for health features."""

    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in first.", "warning")
            return redirect(url_for("login"))
        if session.get("is_admin"):
            flash("You are logged in as an administrator. Use the Admin dashboard for admin tools.", "info")
            return redirect(url_for("admin_dashboard"))
        return view_func(*args, **kwargs)

    return wrapped


def admin_required(view_func):
    """Require administrator session (see /admin/login)."""

    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user_id" not in session or not session.get("is_admin"):
            flash("Administrator login required.", "warning")
            return redirect(url_for("admin_login"))
        return view_func(*args, **kwargs)

    return wrapped


def parse_and_validate_health_form(form) -> dict | None:
    """
    Read POST fields, validate ranges, return dict of floats/ints or None on error.
    Validates systolic/diastolic BP + height, then returns normalized numeric fields.
    """
    try:
        weight = float(form.get("weight"))
        systolic = float(form.get("systolic_bp"))
        diastolic = float(form.get("diastolic_bp"))
        height_cm = float(form.get("height_cm"))
        sugar = float(form.get("sugar_level"))
        sleep = float(form.get("sleep_hours"))
        exercise = float(form.get("exercise_minutes"))
        stress = int(round(float(form.get("stress_level"))))
    except (TypeError, ValueError):
        flash("Invalid input. Please enter numeric values.", "danger")
        return None

    if weight <= 0 or weight > 400:
        flash("Weight must be greater than 0 and at most 400 kg (no negative values).", "danger")
        return None
    if height_cm <= 0 or height_cm > 250:
        flash("Height must be greater than 0 and at most 250 cm.", "danger")
        return None
    if systolic <= diastolic:
        flash("Systolic blood pressure must be greater than diastolic.", "danger")
        return None
    if systolic <= 0 or diastolic <= 0:
        flash("Blood pressure values must be greater than zero (no zeros or negatives).", "danger")
        return None
    if systolic <= 50 or systolic > 250:
        flash("Systolic blood pressure looks unrealistic (allowed range ~50–250).", "danger")
        return None
    if diastolic < 30 or diastolic > 150:
        flash("Diastolic blood pressure looks unrealistic (allowed range ~30–150).", "danger")
        return None
    if sugar <= 0 or sugar > 600:
        flash("Sugar level must be greater than 0 and at most 600 (mg/dL style).", "danger")
        return None
    if sleep < 0 or sleep > 24:
        flash("Sleep hours must be from 0 to 24 (no negative values).", "danger")
        return None
    if exercise < 0 or exercise > 1440:
        flash("Exercise minutes must be from 0 to 1440 (no negative values).", "danger")
        return None
    if stress < 1 or stress > 10:
        flash("Stress / mood level must be between 1 and 10.", "danger")
        return None

    return {
        "weight": weight,
        "bp_systolic": systolic,
        "bp_diastolic": diastolic,
        "height_m": height_cm / 100.0,
        "sugar_level": sugar,
        "sleep_hours": sleep,
        "exercise_minutes": exercise,
        "stress_level": stress,
    }


def import_row_is_valid(row) -> bool:
    """Basic checks for imported rows."""
    try:
        w = float(row["weight"])
        bp_s = float(row["bp_systolic"])
        bp_d = float(row["bp_diastolic"])
        h = float(row["height_m"])
        sugar = float(row["sugar_level"])
        sleep = float(row["sleep_hours"])
        exercise = float(row["exercise_minutes"])
        stress = int(round(float(row["stress_level"])))
    except (TypeError, ValueError):
        return False
    if w <= 0 or w > 400 or h <= 0 or h > 2.5:
        return False
    if bp_s <= 50 or bp_s > 250 or bp_d < 30 or bp_d > 150 or bp_s <= bp_d:
        return False
    if sugar <= 0 or sugar > 600:
        return False
    if sleep < 0 or sleep > 24 or exercise < 0 or exercise > 1440:
        return False
    if stress < 1 or stress > 10:
        return False
    return True


_IMPORT_DATE_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%d %H:%M",
    "%Y/%m/%d",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%m/%d/%Y",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%d/%m/%Y",
    "%d-%m-%Y %H:%M:%S",
    "%d-%m-%Y %H:%M",
    "%d-%m-%Y",
)


def parse_import_created_at(value) -> str | None:
    """Parse an imported CSV/Excel date value into '%Y-%m-%d %H:%M:%S', or None if missing/invalid."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    raw = str(value).strip()
    if not raw or raw.lower() in ("nan", "nat", "none", "null"):
        return None
    for fmt in _IMPORT_DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
    parsed = pd.to_datetime(raw, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d %H:%M:%S")


def clean_import_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Rename common aliases and drop bad rows before inserting into the database."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    colmap = {
        "bp": "blood_pressure",
        "BP": "blood_pressure",
        "systolic": "bp_systolic",
        "diastolic": "bp_diastolic",
        "height": "height_m",
        "height_cm": "height_cm",
        "glucose": "sugar_level",
        "sugar": "sugar_level",
        "sleep": "sleep_hours",
        "exercise": "exercise_minutes",
        "stress": "stress_level",
        "mood": "stress_level",
    }
    if "created_at" not in df.columns:
        for alias in ("date", "Date", "DATE", "timestamp", "Timestamp", "recorded_at"):
            if alias in df.columns:
                colmap[alias] = "created_at"
                break

    df = df.rename(columns=colmap)
    if "blood_pressure" in df.columns and "bp_systolic" not in df.columns:
        df["bp_systolic"] = df["blood_pressure"]
    if "height_cm" in df.columns and "height_m" not in df.columns:
        df["height_m"] = pd.to_numeric(df["height_cm"], errors="coerce") / 100.0
    if "bp_diastolic" not in df.columns:
        df["bp_diastolic"] = 80
    if "height_m" not in df.columns:
        df["height_m"] = 1.70

    needed = ["weight", "bp_systolic", "bp_diastolic", "height_m", "sugar_level", "sleep_hours", "exercise_minutes", "stress_level"]
    for c in needed:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")

    has_created_at = "created_at" in df.columns
    cols_to_keep = needed + (["created_at"] if has_created_at else [])
    df = df[cols_to_keep].copy()
    for c in needed:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=needed)
    df["stress_level"] = df["stress_level"].round().astype(int)
    if has_created_at:
        df["created_at"] = df["created_at"].apply(parse_import_created_at)
    else:
        df["created_at"] = None
    return df


# Initialize database and ML once at import time (Flask 3 has no before_first_request).
init_db()
ensure_default_admin(
    generate_password_hash(os.environ.get("SHMS_ADMIN_PASSWORD", "admin123"))
)
load_ml_bundles()


def _user_notif_state_key(kind: str) -> str:
    return f"notif_{kind}_{session.get('user_id', 'anon')}"


def build_user_notifications(user_id: int) -> list[dict]:
    """
    Build educational notifications from real health records, trend checks, and ML estimates.
    Uses Flask session to track read/dismissed IDs without altering the database schema.
    """
    records = get_health_records(user_id)
    latest = records[0] if records else None
    read_ids = set(session.get(_user_notif_state_key("read"), []))
    dismissed_ids = set(session.get(_user_notif_state_key("dismissed"), []))

    items: list[dict] = []

    def add_item(slug: str, category: str, title: str, message: str, level: str, timestamp: str, icon: str):
        nid = hashlib.sha1(slug.encode("utf-8")).hexdigest()[:12]
        if nid in dismissed_ids:
            return
        items.append(
            {
                "id": nid,
                "category": category,
                "title": title,
                "message": message,
                "level": level,  # danger | warning | info | success
                "timestamp": timestamp,
                "icon": icon,
                "is_read": nid in read_ids,
            }
        )

    if not latest:
        add_item(
            "reminder:empty",
            "Reminder",
            "Log your first health entry",
            "Add your blood pressure, glucose, weight, sleep, and activity readings—or import a CSV/Excel file—to unlock trend analysis and ML indicators.",
            "info",
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            "fa-clipboard-list",
        )
        return items

    latest_id = latest["id"]
    latest_ts = str(latest["created_at"])

    # 1. Health-risk alerts from latest record
    for idx, alert_text in enumerate(build_alerts(latest)):
        add_item(
            f"alert:{latest_id}:{idx}:{alert_text}",
            "Health Risk Alert",
            "Elevated Reading Detected",
            f"{alert_text} (Educational alert based on your latest log.)",
            "danger",
            latest_ts,
            "fa-triangle-exclamation",
        )

    # 2. Rising BP / glucose trend warning
    t_warn = trend_warning(records)
    if t_warn:
        add_item(
            f"trend:{latest_id}:{t_warn}",
            "Trend Update",
            "Rising Metric Trend",
            f"{t_warn} Review your recent Charts view for full context.",
            "warning",
            latest_ts,
            "fa-arrow-trend-up",
        )

    # 3. ML risk indicator updates from latest record
    d_p = predict_proba_safe(diabetes_bundle, latest)
    h_p = predict_proba_safe(heart_bundle, latest)
    l_p = predict_proba_safe(lifestyle_bundle, latest)
    s_p = predict_proba_safe(stress_bundle, latest)

    ml_entries = [
        ("Diabetes", d_p),
        ("Heart", h_p),
        ("Hypertension (BP)", l_p),
        ("Sleep / Stress", s_p),
    ]
    elevated_ml = []
    available_ml = []
    for label, prob in ml_entries:
        if prob is not None:
            band = ml_risk_band(prob)
            available_ml.append((label, prob * 100.0, band))
            if band in ("Medium", "High"):
                elevated_ml.append(f"{label}: {prob * 100.0:.1f}% ({band})")

    if elevated_ml:
        add_item(
            f"ml:elevated:{latest_id}:{','.join(elevated_ml)}",
            "ML Risk Update",
            "ML Indicators Flagged Moderate/High Estimates",
            "Latest Scikit-learn estimates (educational only, not medical diagnosis): " + "; ".join(elevated_ml) + ".",
            "warning",
            latest_ts,
            "fa-brain",
        )
    elif available_ml:
        summary = ", ".join(f"{lbl} {pct:.1f}%" for lbl, pct, _ in available_ml)
        add_item(
            f"ml:low:{latest_id}:{summary}",
            "ML Risk Update",
            "All ML Risk Indicators in Low Band",
            f"Based on your latest record, educational model estimates are currently Low ({summary}).",
            "success",
            latest_ts,
            "fa-shield-check",
        )

    # 4. General health-record reminders
    try:
        latest_dt = datetime.strptime(latest_ts, "%Y-%m-%d %H:%M:%S")
        days_since = (datetime.now() - latest_dt).days
        if days_since >= 3:
            add_item(
                f"reminder:stale:{latest_id}:{days_since}",
                "Reminder",
                "Time for a fresh check-in",
                f"Your most recent record was logged {days_since} day(s) ago. Regular entries keep charts and trend checks accurate.",
                "info",
                latest_ts,
                "fa-calendar-check",
            )
    except ValueError:
        pass

    if len(records) < 6:
        add_item(
            f"reminder:trend_unlock:{len(records)}",
            "Reminder",
            "Build a 6-entry baseline for trend detection",
            f"You currently have {len(records)} record(s). Log {6 - len(records)} more entry/entries to enable automatic 3-reading BP and glucose trend comparisons.",
            "info",
            latest_ts,
            "fa-chart-line",
        )

    return items


@app.context_processor
def inject_feature_flags():
    """
    Makes it easy for templates to show whether charts / PDF / exports exist in the app.
    (Charts use Plotly in the browser; PDF uses ReportLab on the server.)
    """
    unread_count = 0
    if "user_id" in session and not session.get("is_admin"):
        try:
            notifs = build_user_notifications(session["user_id"])
            unread_count = sum(1 for n in notifs if not n["is_read"])
        except Exception:  # noqa: BLE001
            unread_count = 0
    return {
        "charts_available": True,
        "pdf_report_available": True,
        "csv_export_available": True,
        "excel_export_available": True,
        "unread_notifications_count": unread_count,
    }


@app.route("/")
def index():
    # If a normal user or admin is already signed in, send them straight to their dashboard.
    if "user_id" in session:
        if session.get("is_admin"):
            return redirect(url_for("admin_dashboard"))
        return redirect(url_for("dashboard"))
    return render_template("index.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        email = (request.form.get("email") or "").strip()
        password = (request.form.get("password") or "").strip()

        if not username or not email or not password:
            flash("All fields are required.", "danger")
            return redirect(url_for("register"))

        if get_user_by_username(username):
            flash("Username already exists.", "danger")
            return redirect(url_for("register"))

        pw_hash = generate_password_hash(password)
        create_user(username, email, pw_hash)
        flash("Registration successful. Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    # If the user is already signed in, send them to their dashboard.
    # This avoids showing the login form again for normal users or admins.
    if "user_id" in session:
        if session.get("is_admin"):
            return redirect(url_for("admin_dashboard"))
        return redirect(url_for("dashboard"))
    
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = (request.form.get("password") or "").strip()

        user = get_user_by_username(username)
        if user and check_password_hash(user["password_hash"], password):
            if user_is_admin(user):
                flash(
                    "This account is an administrator. Please sign in on the Admin login page.",
                    "warning",
                )
                return redirect(url_for("admin_login"))
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["is_admin"] = False
            flash("Logged in successfully.", "success")
            return redirect(url_for("dashboard"))
        flash("Invalid credentials.", "danger")
        return redirect(url_for("login"))

    return render_template("login.html")


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    """Separate login page for accounts with is_admin = 1 (default: username admin)."""
    # Redirect already authenticated admins directly to the admin dashboard.
    if "user_id" in session and session.get("is_admin"):
        return redirect(url_for("admin_dashboard"))
    
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = (request.form.get("password") or "").strip()
        user = get_user_by_username(username)
        if user and check_password_hash(user["password_hash"], password) and user_is_admin(user):
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["is_admin"] = True
            flash("Administrator logged in.", "success")
            return redirect(url_for("admin_dashboard"))
        flash("Invalid admin credentials, or this user is not an administrator.", "danger")
        return redirect(url_for("admin_login"))
    return render_template("admin_login.html")


@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():
    """Simple admin hub: user list and record counts (demo / coursework)."""
    users = list_users_summary()
    total_records = count_all_health_records()
    return render_template(
        "admin_dashboard.html",
        users=users,
        total_records=total_records,
    )


@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out.", "info")
    return redirect(url_for("index"))


@app.route("/dashboard")
@login_required
def dashboard():
    records = get_health_records(session["user_id"])
    latest = records[0] if records else None

    risk_level = None
    overall_alerts: list[str] = []
    param_risks = {}
    recommendations: list[str] = []
    trend_msg = trend_warning(records)
    diabetes_prob = heart_prob = hyp_prob = stress_prob = None

    plot_slice = records[:14]

    def _chrono_key(r):
        try:
            return datetime.strptime(str(r["created_at"]), "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return datetime.min

    plot_ordered = sorted(plot_slice, key=_chrono_key)
    dash_dates = [str(r["created_at"]) for r in plot_ordered]
    dash_bp_sys = [float(r["bp_systolic"]) for r in plot_ordered]
    dash_bp_dia = [float(r["bp_diastolic"]) for r in plot_ordered]

    if latest:
        bp = float(latest["bp_systolic"])
        sugar = float(latest["sugar_level"])
        bmi = bmi_from_weight_height(float(latest["weight"]), float(latest["height_m"]))
        if bp >= 160 or sugar >= 250:
            risk_level = "High"
        elif bp >= 140 or sugar >= 200:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        param_risks = {
            "Weight": risk_label_for_value("weight", float(latest["weight"])),
            "Blood pressure": risk_label_for_value("bp_systolic", bp),
            "Sugar": risk_label_for_value("sugar_level", sugar),
            "Sleep": risk_label_for_value("sleep_hours", float(latest["sleep_hours"])),
            "Exercise": risk_label_for_value("exercise_minutes", float(latest["exercise_minutes"])),
            "Stress / mood": risk_label_for_value("stress_level", float(latest["stress_level"])),
        }
        overall_alerts = build_alerts(latest)
        recommendations = build_recommendations(latest)

        diabetes_prob = predict_proba_safe(diabetes_bundle, latest)
        heart_prob = predict_proba_safe(heart_bundle, latest)
        hyp_prob = predict_proba_safe(lifestyle_bundle, latest)
        stress_prob = predict_proba_safe(stress_bundle, latest)

        for note in ml_personalized_notes(diabetes_prob, heart_prob, hyp_prob, stress_prob):
            if note not in recommendations:
                recommendations.insert(0, note)
    else:
        bmi = None

    ml_any = (
        diabetes_prob is not None
        or heart_prob is not None
        or hyp_prob is not None
        or stress_prob is not None
    )

    return render_template(
        "dashboard.html",
        latest=latest,
        recent_records=records[:5],
        risk_level=risk_level,
        param_risks=param_risks,
        overall_alerts=overall_alerts,
        recommendations=recommendations,
        bmi=bmi,
        trend_msg=trend_msg,
        dash_dates=dash_dates,
        dash_bp_sys=dash_bp_sys,
        dash_bp_dia=dash_bp_dia,
        ml_diabetes_pct=(diabetes_prob * 100.0) if diabetes_prob is not None else None,
        ml_diabetes_band=ml_risk_band(diabetes_prob),
        ml_heart_pct=(heart_prob * 100.0) if heart_prob is not None else None,
        ml_heart_band=ml_risk_band(heart_prob),
        ml_hyp_pct=(hyp_prob * 100.0) if hyp_prob is not None else None,
        ml_hyp_band=ml_risk_band(hyp_prob),
        ml_stress_pct=(stress_prob * 100.0) if stress_prob is not None else None,
        ml_stress_band=ml_risk_band(stress_prob),
        ml_any=ml_any,
        diabetes_bundle=bool(diabetes_bundle),
        heart_bundle=bool(heart_bundle),
        stress_bundle=bool(stress_bundle),
        lifestyle_bundle=bool(lifestyle_bundle),
    )


@app.route("/add_record", methods=["GET", "POST"])
@login_required
def add_record_route():
    if request.method == "POST":
        data = parse_and_validate_health_form(request.form)
        if not data:
            return redirect(url_for("add_record_route"))
        add_health_record(
            session["user_id"],
            data["weight"],
            data["bp_systolic"],
            data["bp_diastolic"],
            data["height_m"],
            data["sugar_level"],
            data["sleep_hours"],
            data["exercise_minutes"],
            data["stress_level"],
        )
        flash("Record added successfully.", "success")
        return redirect(url_for("records"))

    return render_template("add_record.html", record=None, edit=False)


@app.route("/records")
@login_required
def records():
    rows = get_health_records(session["user_id"])
    q = (request.args.get("q") or "").strip().lower()
    if q:
        rows = [r for r in rows if q in str(r["created_at"]).lower()]
    try:
        page = max(1, int(request.args.get("page", 1)))
    except ValueError:
        page = 1
    per_page = 10
    total = len(rows)
    start = (page - 1) * per_page
    end = start + per_page
    paged = rows[start:end]
    total_pages = max(1, (total + per_page - 1) // per_page)
    return render_template("records.html", records=paged, page=page, total_pages=total_pages, q=q, total_records=total)


@app.route("/edit/<int:record_id>", methods=["GET", "POST"])
@login_required
def edit_record(record_id):
    record = get_record_by_id(record_id, session["user_id"])
    if not record:
        flash("Record not found.", "danger")
        return redirect(url_for("records"))

    if request.method == "POST":
        data = parse_and_validate_health_form(request.form)
        if not data:
            return redirect(url_for("edit_record", record_id=record_id))
        update_health_record(
            record_id,
            session["user_id"],
            data["weight"],
            data["bp_systolic"],
            data["bp_diastolic"],
            data["height_m"],
            data["sugar_level"],
            data["sleep_hours"],
            data["exercise_minutes"],
            data["stress_level"],
        )
        flash("Record updated.", "success")
        return redirect(url_for("records"))

    return render_template("add_record.html", record=record, edit=True)


@app.route("/delete/<int:record_id>")
@login_required
def delete_record_route(record_id):
    delete_health_record(record_id, session["user_id"])
    flash("Record deleted.", "info")
    return redirect(url_for("records"))


@app.route("/charts")
@login_required
def charts():
    range_key = (request.args.get("range") or "all").lower()
    if range_key not in ("all", "daily", "weekly", "monthly"):
        range_key = "all"

    records = get_health_records(session["user_id"])
    filtered = filter_records_by_range(records, range_key) if range_key != "all" else list(records)[::-1]

    dates = [r["created_at"] for r in filtered]
    weights = [float(r["weight"]) for r in filtered]
    bp_systolic = [float(r["bp_systolic"]) for r in filtered]
    bp_diastolic = [float(r["bp_diastolic"]) for r in filtered]
    sugars = [float(r["sugar_level"]) for r in filtered]
    sleeps = [float(r["sleep_hours"]) for r in filtered]
    exercise = [float(r["exercise_minutes"]) for r in filtered]
    stress = [int(r["stress_level"]) for r in filtered]

    return render_template(
        "charts.html",
        dates=dates,
        weights=weights,
        bp_systolic=bp_systolic,
        bp_diastolic=bp_diastolic,
        sugars=sugars,
        sleeps=sleeps,
        exercise=exercise,
        stress=stress,
        range_key=range_key,
    )


@app.route("/export_csv")
@login_required
def export_csv():
    rows = get_health_records(session["user_id"])
    if not rows:
        df = pd.DataFrame(
            columns=[
                "id",
                "user_id",
                "weight",
                "bp_systolic",
                "bp_diastolic",
                "height_m",
                "sugar_level",
                "sleep_hours",
                "exercise_minutes",
                "stress_level",
                "created_at",
            ]
        )
    else:
        df = pd.DataFrame([dict(r) for r in rows])[
            ["id", "user_id", "weight", "bp_systolic", "bp_diastolic", "height_m", "sugar_level", "sleep_hours", "exercise_minutes", "stress_level", "created_at"]
        ]
    output = BytesIO()
    # utf-8-sig helps Excel on Windows open CSV correctly.
    df.to_csv(output, index=False, encoding="utf-8-sig")
    output.seek(0)
    return send_file(
        output,
        mimetype="text/csv",
        as_attachment=True,
        download_name="health_records.csv",
    )


@app.route("/export_excel")
@login_required
def export_excel():
    rows = get_health_records(session["user_id"])
    cols = [
        "id",
        "user_id",
        "weight",
        "bp_systolic",
        "bp_diastolic",
        "height_m",
        "sugar_level",
        "sleep_hours",
        "exercise_minutes",
        "stress_level",
        "created_at",
    ]
    if not rows:
        df = pd.DataFrame(columns=cols)
    else:
        df = pd.DataFrame([dict(r) for r in rows])
        df = df[[c for c in cols if c in df.columns]]
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="records")
    output.seek(0)
    return send_file(
        output,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name="health_records.xlsx",
    )


@app.route("/import_data", methods=["POST"])
@login_required
def import_data():
    """Import CSV or Excel; cleans rows before inserting."""
    file = request.files.get("file")
    if not file or file.filename == "":
        flash("No file uploaded.", "danger")
        return redirect(url_for("records"))

    filename = file.filename.lower()
    try:
        if filename.endswith(".csv"):
            df = pd.read_csv(file)
        elif filename.endswith(".xlsx") or filename.endswith(".xls"):
            df = pd.read_excel(file)
        else:
            flash("Please upload a .csv or .xlsx file.", "danger")
            return redirect(url_for("records"))

        df = clean_import_dataframe(df)
        before = len(df)
        df = df[df.apply(import_row_is_valid, axis=1)]
        skipped = before - len(df)

        for _, row in df.iterrows():
            raw_ts = row.get("created_at")
            created_ts = raw_ts if isinstance(raw_ts, str) and raw_ts.strip() else None
            add_health_record(
                session["user_id"],
                float(row["weight"]),
                float(row["bp_systolic"]),
                float(row["bp_diastolic"]),
                float(row["height_m"]),
                float(row["sugar_level"]),
                float(row["sleep_hours"]),
                float(row["exercise_minutes"]),
                int(row["stress_level"]),
                created_at=created_ts,
            )

        if len(df) == 0:
            flash(
                "No valid rows to import. Use positive numbers, stress between 1 and 10, and the required columns.",
                "warning",
            )
        else:
            msg = f"Imported {len(df)} row(s) successfully."
            if skipped:
                msg += f" Skipped {skipped} invalid row(s) (negative values, stress outside 1–10, etc.)."
            flash(msg, "success")
    except Exception as exc:  # noqa: BLE001 — beginner-friendly single message
        flash(f"Import failed: {exc}", "danger")
    return redirect(url_for("records"))


@app.route("/report_pdf")
@login_required
def report_pdf():
    rows = get_health_records(session["user_id"])
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, title="SHMS Health Report")
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("<b>Smart Health Monitoring System — Health Report</b>", styles["Title"]))
    story.append(
        Paragraph(f"User: <b>{session.get('username')}</b> — generated {datetime.now():%Y-%m-%d %H:%M}", styles["Normal"])
    )
    story.append(Spacer(1, 12))

    table_data = [["Date", "Weight", "Height", "BP", "Sugar", "Sleep", "Exercise", "Stress", "BMI"]]
    for r in rows[:40]:
        table_data.append(
            [
                str(r["created_at"]),
                f"{r['weight']:.1f}",
                f"{r['height_m']*100:.0f} cm",
                f"{r['bp_systolic']:.0f}/{r['bp_diastolic']:.0f} mmHg",
                f"{r['sugar_level']:.0f}",
                f"{r['sleep_hours']:.1f}",
                f"{r['exercise_minutes']:.0f}",
                str(r["stress_level"]),
                f"{bmi_from_weight_height(float(r['weight']), float(r['height_m'])):.1f}",
            ]
        )

    t = Table(table_data, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0d6efd")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.lightgrey]),
            ]
        )
    )
    story.append(t)

    doc.build(story)
    buffer.seek(0)
    fname = f"health_report_{datetime.now().strftime('%Y%m%d')}.pdf"
    return send_file(buffer, mimetype="application/pdf", as_attachment=True, download_name=fname)


@app.route("/notifications")
@login_required
def notifications():
    items = build_user_notifications(session["user_id"])
    unread_count = sum(1 for n in items if not n["is_read"])
    dismissed_count = len(session.get(_user_notif_state_key("dismissed"), []))
    return render_template(
        "notifications.html",
        notifications=items,
        unread_count=unread_count,
        dismissed_count=dismissed_count,
    )


@app.route("/notifications/read/<notif_id>", methods=["POST"])
@login_required
def notification_mark_read(notif_id):
    key = _user_notif_state_key("read")
    read_ids = list(session.get(key, []))
    if notif_id not in read_ids:
        read_ids.append(notif_id)
        session[key] = read_ids
    return redirect(url_for("notifications"))


@app.route("/notifications/read_all", methods=["POST"])
@login_required
def notifications_mark_all_read():
    items = build_user_notifications(session["user_id"])
    key = _user_notif_state_key("read")
    read_ids = list(set(session.get(key, [])) | {n["id"] for n in items})
    session[key] = read_ids
    flash("All notifications marked as read.", "success")
    return redirect(url_for("notifications"))


@app.route("/notifications/dismiss/<notif_id>", methods=["POST"])
@login_required
def notification_dismiss(notif_id):
    key = _user_notif_state_key("dismissed")
    dismissed_ids = list(session.get(key, []))
    if notif_id not in dismissed_ids:
        dismissed_ids.append(notif_id)
        session[key] = dismissed_ids
    flash("Notification dismissed.", "info")
    return redirect(url_for("notifications"))


@app.route("/notifications/restore", methods=["POST"])
@login_required
def notifications_restore():
    session.pop(_user_notif_state_key("dismissed"), None)
    flash("Dismissed notifications restored.", "info")
    return redirect(url_for("notifications"))


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    """Reload trained bundles from disk, then show the dashboard (scores use latest record)."""
    try:
        load_ml_bundles()
        flash("ML models refreshed from disk.", "success")
    except Exception:  # noqa: BLE001
        flash("Could not reload ML models. Check that ML/*.pkl files exist.", "warning")
    return redirect(url_for("dashboard"))


if __name__ == "__main__":
    # Re-load models if user trains while server restarts.
    load_ml_bundles()
    is_vercel = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))
    debug_flag = (not is_vercel) and os.environ.get("FLASK_DEBUG", "1").lower() in ("1", "true", "yes")
    app.run(debug=debug_flag)
