"""
Standalone training, benchmarking, SHAP explainability, and fairness audit script.
Run in Google Colab or locally:  python train.py
"""
import os
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import add_engineered_features, get_feature_columns, PROTECTED_COLS

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def build_preprocessor(num_cols, cat_cols):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def main():
    df = pd.read_csv(BASE_DIR / "data" / "student_performance.csv")
    df = add_engineered_features(df)

    num_cols, cat_cols = get_feature_columns(include_protected=False)
    feature_cols = num_cols + cat_cols
    X = df[feature_cols]
    y = df["Exam_Score"]

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression (Ridge)": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=1),
        "XGBoost": XGBRegressor(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            base_score=float(y_train.mean()),
            random_state=42,
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    fitted_pipes = {}

    for name, est in candidates.items():
        pipe = Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols)),
            ("model", est),
        ])
        cv_mae = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error").mean()
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0, 100)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        rows.append({
            "Model": name,
            "CV_MAE_5Fold": round(cv_mae, 3),
            "Test_MAE": round(mae, 3),
            "Test_RMSE": round(rmse, 3),
            "Test_R2": round(r2, 4),
        })
        fitted_pipes[name] = pipe

    comp_df = pd.DataFrame(rows).sort_values("Test_MAE")
    comp_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    print("\n=== MODEL COMPARISON (5-Fold CV & Test Set) ===")
    print(comp_df.to_string(index=False))

    # Save winning XGBoost pipeline
    best_pipe = fitted_pipes["XGBoost"]
    joblib.dump(best_pipe, MODELS_DIR / "student_pipeline.joblib")
    print("\nSaved winning pipeline -> models/student_pipeline.joblib")

    # Chart 1: Model comparison bar chart
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(comp_df["Model"], comp_df["Test_MAE"], color=["#1D4ED8", "#0F766E", "#64748B"])
    ax.set_xlabel("Test MAE (Lower is Better)")
    ax.set_title("Model Benchmark on Student Performance Test Set")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=180)
    plt.close()

    # Chart 2: Actual vs Predicted
    xgb_preds = np.clip(best_pipe.predict(X_test), 0, 100)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, xgb_preds, alpha=0.55, color="#1D4ED8", edgecolors="none")
    ax.plot([30, 100], [30, 100], "--", color="#0F172A", linewidth=1.2)
    ax.set_xlabel("Actual Exam Score")
    ax.set_ylabel("Predicted Exam Score")
    ax.set_title("XGBoost: Actual vs. Predicted Exam Scores")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "actual_vs_predicted.png", dpi=180)
    plt.close()

    # Chart 3: SHAP Summary Plot
    prep = best_pipe.named_steps["prep"]
    model = best_pipe.named_steps["model"]
    X_test_trans = prep.transform(X_test)
    feat_names = prep.get_feature_names_out()
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_trans)
    except ValueError:
        bg = prep.transform(X_train)[:100]
        explainer = shap.Explainer(model.predict, bg)
        shap_values = explainer(X_test_trans).values

    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X_test_trans, feature_names=feat_names, show=False, max_display=10)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "shap_summary.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Fairness / Bias Audit across protected subgroups
    audit_rows = []
    test_meta = df.loc[idx_test].copy()
    test_meta["Pred"] = xgb_preds
    for col in PROTECTED_COLS:
        if col in test_meta.columns:
            for grp, sub in test_meta.groupby(col):
                audit_rows.append({
                    "Protected_Attribute": col,
                    "Subgroup": grp,
                    "Count": len(sub),
                    "Subgroup_MAE": round(mean_absolute_error(sub["Exam_Score"], sub["Pred"]), 3),
                })
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(RESULTS_DIR / "fairness_audit.csv", index=False)
    print("\n=== FAIRNESS & SUBGROUP AUDIT (Protected Attributes Excluded from Model) ===")
    print(audit_df.to_string(index=False))
    print("\nAll charts & CSVs saved in results/ folder!")


if __name__ == "__main__":
    main()
