"""
Train lightweight sklearn models → ml/*.pkl (used by Flask app).

Teacher CSVs (optional — place in ml/ folder, do not bloat ZIP submission):
• Pima Indians Diabetes → diabetes.csv (Kaggle: datasets/uciml/pima-indians-diabetes-database)
• Heart Disease UCI → heart.csv      (Kaggle: datasets/ronitf/heart-disease-uci)

Run:  python ML/train_models.py

Feature order MUST match app.py → ML_FEATURE_COLUMNS / health_row_to_feature_matrix().
"""

from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FEATURE_COLUMNS = [
    "sugar_level",
    "bp_systolic",
    "bp_diastolic",
    "bmi",
    "sleep_hours",
    "exercise_minutes",
    "stress_level",
]


def _synthetic_health_frame(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dias = rng.normal(78, 12, n_rows).clip(45, 110)
    sys_extra = rng.normal(45, 10, n_rows).clip(15, 90)
    systolic = (dias + sys_extra).clip(85, 220)
    weight = rng.normal(76, 14, n_rows).clip(40, 135)
    height_m = rng.normal(1.70, 0.09, n_rows).clip(1.45, 2.05)
    bmi = (weight / (height_m * height_m)).clip(15, 45)
    sugar = rng.normal(120, 32, n_rows).clip(70, 300)
    sleep = rng.normal(6.8, 1.2, n_rows).clip(3, 11)
    exercise = rng.exponential(28, n_rows).clip(0, 200)
    stress = rng.integers(1, 11, n_rows)

    df = pd.DataFrame(
        {
            "sugar_level": sugar,
            "bp_systolic": systolic,
            "bp_diastolic": dias,
            "bmi": bmi,
            "sleep_hours": sleep,
            "exercise_minutes": exercise,
            "stress_level": stress,
        }
    )
    hyper = ((df["bp_systolic"] >= 140) | (df["bp_diastolic"] >= 90)).astype(int)

    z_d = (
        0.02 * (df["sugar_level"] - 120)
        + 0.06 * (df["bmi"] - 26)
        + 0.012 * (df["bp_systolic"] - 120)
        - 0.04 * (df["sleep_hours"] - 7)
        - 0.006 * df["exercise_minutes"]
        + 0.06 * (df["stress_level"] - 5)
    )
    dia = (rng.random(n_rows) < (1 / (1 + np.exp(-z_d)))).astype(int)

    z_h = (
        0.022 * (df["bp_systolic"] - 120)
        + 0.05 * (df["bmi"] - 26)
        + 0.012 * (df["bp_diastolic"] - 80)
        - 0.006 * df["exercise_minutes"]
        + 0.08 * (df["stress_level"] - 5)
    )
    heart = (rng.random(n_rows) < (1 / (1 + np.exp(-z_h)))).astype(int)

    z_s = (
        0.35 * (df["stress_level"] - 5)
        - 0.45 * (df["sleep_hours"] - 7)
        - 0.008 * df["exercise_minutes"]
    )
    stress_bad = (rng.random(n_rows) < (1 / (1 + np.exp(-z_s)))).astype(int)

    df = df.assign(
        diabetes_like=dia,
        heart_like=heart,
        hypertension_like=hyper,
        stress_sleep_risk=stress_bad,
    )
    return df


def load_pima_into_features() -> pd.DataFrame | None:
    path = os.path.join(BASE_DIR, "diabetes.csv")
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    if not {"Glucose", "BloodPressure", "BMI", "Outcome"}.issubset(df.columns):
        print("diabetes.csv missing Glucose,BloodPressure,BMI,Outcome — skip.")
        return None
    for col in ["Glucose", "BloodPressure", "BMI"]:
        df[col] = df[col].replace(0, np.nan).fillna(df[col].median())
    dias = df["BloodPressure"].clip(40, 120)
    syst = (dias + df["Glucose"] * 0.15 + df["BMI"] * 0.45).clip(85, 200)
    dias_adj = dias.clip(upper=np.minimum(dias, syst - 10))
    return pd.DataFrame(
        {
            "sugar_level": df["Glucose"],
            "bp_systolic": syst,
            "bp_diastolic": dias_adj,
            "bmi": df["BMI"],
            "sleep_hours": np.full(len(df), 7.0),
            "exercise_minutes": np.full(len(df), 30.0),
            "stress_level": np.full(len(df), 5),
            "Outcome": df["Outcome"].astype(int),
        }
    )


def load_heart_into_features() -> pd.DataFrame | None:
    path = os.path.join(BASE_DIR, "heart.csv")
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower().replace(" ", "") for c in df.columns]

    rename_guess = {
        "restingbp": "trestbps",
        "bloodpressure": "trestbps",
    }
    for a, b in rename_guess.items():
        if a in df.columns and b not in df.columns:
            df.rename(columns={a: b}, inplace=True)

    need = {"trestbps", "chol", "age", "oldpeak", "thalach", "target"}
    if not need.issubset(df.columns):
        print("heart.csv missing UCI-like columns — skip.")
        return None

    systolic = pd.to_numeric(df["trestbps"], errors="coerce").clip(85, 220)
    chol = pd.to_numeric(df["chol"], errors="coerce")
    age = pd.to_numeric(df["age"], errors="coerce")
    oldpeak = pd.to_numeric(df["oldpeak"], errors="coerce").fillna(0)
    thalach = pd.to_numeric(df["thalach"], errors="coerce")
    y = pd.to_numeric(df["target"], errors="coerce").fillna(0)
    y = np.where(y > 0, 1, 0)

    chol_m = chol.fillna(chol.median())
    age_m = age.fillna(age.median())
    th_m = thalach.fillna(thalach.median())
    dias = np.clip(systolic - (25 + 0.06 * chol_m), 40, 115)

    return pd.DataFrame(
        {
            "sugar_level": np.clip(chol_m / 2.8, 70, 300),
            "bp_systolic": systolic,
            "bp_diastolic": dias,
            "bmi": (age_m * 0.45 + (chol_m / 250.0)).clip(18, 42),
            "sleep_hours": np.clip(8.0 - (oldpeak * 0.5), 3, 11),
            "exercise_minutes": np.clip((220 - th_m).clip(lower=0) * 2.0, 0, 240),
            "stress_level": np.clip(oldpeak * 3.0, 1, 10).round().astype(int),
            "target": y.astype(int),
        }
    )


def train_diabetes() -> None:
    synth = _synthetic_health_frame(seed=101)
    real = load_pima_into_features()
    X_syn = synth[FEATURE_COLUMNS]
    y_syn = synth["diabetes_like"]
    if real is not None:
        X = pd.concat([real[FEATURE_COLUMNS], X_syn], ignore_index=True)
        y = pd.concat([real["Outcome"].astype(int), y_syn], ignore_index=True)
        print(f"Diabetes training: Pima CSV ({len(real)} rows) + synthetic.")
    else:
        X, y = X_syn, y_syn
        print("Diabetes training: synthetic only — place ml/diabetes.csv from Kaggle for real data.")

    Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    m = LogisticRegression(max_iter=2000).fit(Xt, yt)
    print(f"Diabetes CV holdout accuracy: {m.score(Xv, yv):.3f}")
    bundle = {"model": m, "features": list(FEATURE_COLUMNS), "kind": "diabetes"}
    p = os.path.join(BASE_DIR, "diabetes_model.pkl")
    with open(p, "wb") as f:
        pickle.dump(bundle, f)
    print("Saved:", p)


def train_heart() -> None:
    synth = _synthetic_health_frame(seed=202)
    real = load_heart_into_features()
    s_part = synth[FEATURE_COLUMNS].assign(y=synth["heart_like"])
    if real is not None:
        r_part = real[FEATURE_COLUMNS].assign(y=real["target"])
        full = pd.concat([r_part, s_part], ignore_index=True)
        y = full["y"]
        X = full[FEATURE_COLUMNS]
        print(f"Heart training: blended Heart UCI CSV ({len(real)}) + synthetic.")
    else:
        X = s_part[FEATURE_COLUMNS]
        y = s_part["y"]
        print("Heart training: synthetic only — add ml/heart.csv for UCI export.")

    Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.2, random_state=43, stratify=y)
    m = DecisionTreeClassifier(max_depth=5, random_state=42).fit(Xt, yt)
    print(f"Heart CV holdout accuracy: {m.score(Xv, yv):.3f}")
    bundle = {"model": m, "features": list(FEATURE_COLUMNS), "kind": "heart"}
    p = os.path.join(BASE_DIR, "heart_model.pkl")
    with open(p, "wb") as f:
        pickle.dump(bundle, f)
    print("Saved:", p)


def train_stress() -> None:
    """Sleep / stress burden proxy from lifestyle vitals (educational demo)."""
    df = _synthetic_health_frame(seed=404)
    X = df[FEATURE_COLUMNS]
    y = df["stress_sleep_risk"]
    Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.2, random_state=45, stratify=y)
    m = LogisticRegression(max_iter=2000).fit(Xt, yt)
    print(f"Sleep/stress proxy accuracy: {m.score(Xv, yv):.3f}")
    bundle = {"model": m, "features": list(FEATURE_COLUMNS), "kind": "stress"}
    p = os.path.join(BASE_DIR, "stress_model.pkl")
    with open(p, "wb") as f:
        pickle.dump(bundle, f)
    print("Saved:", p)


def train_lifestyle() -> None:
    """
    BP / hypertension-style risk from vitals (same rule-based label as former hypertension model).
    Saved as lifestyle_model.pkl for coursework naming; dashboard shows it as Hypertension (BP) risk.
    """
    df = _synthetic_health_frame(seed=303)
    X = df[FEATURE_COLUMNS]
    y = df["hypertension_like"]
    Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.2, random_state=44, stratify=y)
    m = LogisticRegression(max_iter=2000).fit(Xt, yt)
    print(f"Lifestyle / BP-risk proxy accuracy: {m.score(Xv, yv):.3f}")
    bundle = {"model": m, "features": list(FEATURE_COLUMNS), "kind": "lifestyle"}
    p = os.path.join(BASE_DIR, "lifestyle_model.pkl")
    with open(p, "wb") as f:
        pickle.dump(bundle, f)
    print("Saved:", p)


if __name__ == "__main__":
    train_diabetes()
    train_heart()
    train_stress()
    train_lifestyle()
    print("Done. Run: python app.py")
