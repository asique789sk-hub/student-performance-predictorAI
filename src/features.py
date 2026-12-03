"""Feature engineering utilities shared between training and the live Streamlit app."""
import numpy as np
import pandas as pd

NUMERIC_BASE = [
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Physical_Activity",
]

CATEGORICAL_BASE = [
    "Parental_Involvement",
    "Access_to_Resources",
    "Motivation_Level",
    "Internet_Access",
    "Extracurricular_Activities",
    "Teacher_Quality",
    "Peer_Influence",
    "Learning_Disabilities",
]

# Protected / demographic attributes tracked for fairness auditing, excluded from default prediction
PROTECTED_COLS = ["Gender", "Family_Income", "School_Type"]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-grounded academic habit features without data leakage."""
    out = df.copy()
    out["Study_Attendance_Index"] = (
        out["Hours_Studied"].astype(float) * (out["Attendance"].astype(float) / 100.0)
    )
    out["Sleep_Deficit"] = np.maximum(0.0, 7.0 - out["Sleep_Hours"].astype(float))
    out["Effort_Momentum"] = (
        out["Hours_Studied"].astype(float) + 2.0 * out["Tutoring_Sessions"].astype(float)
    )
    return out


def get_feature_columns(include_protected: bool = False):
    """Return lists of numeric and categorical columns for the ColumnTransformer."""
    num_cols = NUMERIC_BASE + ["Study_Attendance_Index", "Sleep_Deficit", "Effort_Momentum"]
    cat_cols = list(CATEGORICAL_BASE)
    if include_protected:
        cat_cols += PROTECTED_COLS
    return num_cols, cat_cols


def score_to_risk_band(score: float) -> tuple[str, str]:
    """Map numeric score (0-100) to human-readable risk label and hex color."""
    if score < 60:
        return "At-Risk", "#B91C1C"
    if score < 80:
        return "On-Track", "#1D4ED8"
    return "High-Performer", "#0F766E"
