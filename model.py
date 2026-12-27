"""Features and model definition shared by train.py and app.py."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "laptop_battery_health_usage.csv"
MODEL_PATH = ROOT / "battery_classification_model.joblib"

LABELS = ["Excellent", "Good", "Fair", "Poor"]
CATEGORICAL_FEATURES = ["brand", "os", "usage_type", "overheating_issues"]
NUMERIC_FEATURES = [
    "model_year",
    "daily_usage_hours",
    "charging_cycles",
    "avg_charge_limit_percent",
    "battery_age_months",
    "cycles_per_month",
    "usage_score",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add usage intensity features derived from the raw columns."""
    return df.assign(
        cycles_per_month=df["charging_cycles"] / df["battery_age_months"],
        usage_score=df["daily_usage_hours"] * df["battery_age_months"],
    )


def categorize_health(percent: float) -> str:
    if percent > 90:
        return "Excellent"
    if percent > 80:
        return "Good"
    if percent > 70:
        return "Fair"
    return "Poor"


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    classifier = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])
