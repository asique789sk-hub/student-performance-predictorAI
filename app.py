"""
AI-Based Student Performance Predictor — BTech CSE (AI/ML) Final Year Project
Runs directly on Streamlit Community Cloud with zero manual setup.
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import add_engineered_features, get_feature_columns, PROTECTED_COLS, score_to_risk_band
from src.coach import generate_study_plan

st.set_page_config(
    page_title="AI Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1120px; }
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 14px 18px;
    }
    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


def build_shap_explainer(model, X_background):
    """Create TreeExplainer with a safe fallback for XGBoost >=3.0 / SHAP base_score mismatches."""
    try:
        return shap.TreeExplainer(model), "tree"
    except ValueError:
        bg = X_background[:100] if len(X_background) > 100 else X_background
        return shap.Explainer(model.predict, bg), "generic"


def compute_shap_row(explainer_tuple, X_trans):
    """Return 1D SHAP values array for a single transformed row."""
    explainer, kind = explainer_tuple
    if kind == "tree":
        return explainer.shap_values(X_trans)[0]
    return explainer(X_trans).values[0]


@st.cache_resource(show_spinner="Training explainable AI models (XGBoost + SHAP)...")
def load_and_train_models():
    """Load dataset, benchmark 3 models, fit XGBoost + SHAP explainer, and run fairness audit."""
    df = pd.read_csv(BASE_DIR / "data" / "student_performance.csv")
    df_feat = add_engineered_features(df)

    num_cols, cat_cols = get_feature_columns(include_protected=False)
    X = df_feat[num_cols + cat_cols]
    y = df_feat["Exam_Score"]

    X_train, X_test, y_train, y_test, _, idx_test = train_test_split(
        X, y, df_feat.index, test_size=0.2, random_state=42
    )

    def make_prep():
        return ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ])

    models = {
        "Linear Regression (Ridge)": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42, n_jobs=1),
        "XGBoost": XGBRegressor(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            base_score=float(y_train.mean()),
            random_state=42,
        ),
    }

    metrics = []
    fitted = {}
    for name, est in models.items():
        pipe = Pipeline([("prep", make_prep()), ("model", est)])
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0, 100)
        metrics.append({
            "Model": name,
            "Test MAE": round(mean_absolute_error(y_test, preds), 2),
            "Test RMSE": round(float(np.sqrt(mean_squared_error(y_test, preds))), 2),
            "Test R²": round(r2_score(y_test, preds), 3),
        })
        fitted[name] = pipe

    best_pipe = fitted["XGBoost"]
    X_train_trans = best_pipe.named_steps["prep"].transform(X_train)
    explainer = build_shap_explainer(best_pipe.named_steps["model"], X_train_trans)

    # Fairness Audit
    xgb_preds = np.clip(best_pipe.predict(X_test), 0, 100)
    test_meta = df_feat.loc[idx_test].copy()
    test_meta["Pred"] = xgb_preds
    fairness_rows = []
    for col in PROTECTED_COLS:
        if col in test_meta.columns:
            for grp, sub in test_meta.groupby(col):
                fairness_rows.append({
                    "Attribute": col,
                    "Subgroup": grp,
                    "Students": len(sub),
                    "MAE (pts)": round(mean_absolute_error(sub["Exam_Score"], sub["Pred"]), 2),
                })

    return best_pipe, explainer, pd.DataFrame(metrics), pd.DataFrame(fairness_rows), len(df)


def explain_single_student(pipe, explainer, row_df: pd.DataFrame):
    """Compute prediction and clean top positive/negative SHAP drivers for one student."""
    row_feat = add_engineered_features(row_df)
    num_cols, cat_cols = get_feature_columns(include_protected=False)
    X_row = row_feat[num_cols + cat_cols]

    pred = float(np.clip(pipe.predict(X_row)[0], 0, 100))
    prep = pipe.named_steps["prep"]
    X_trans = prep.transform(X_row)
    feat_names = [n.replace("num__", "").replace("cat__", "") for n in prep.get_feature_names_out()]
    shap_vals = compute_shap_row(explainer, X_trans)

    impacts = sorted(
        [{"feature": f, "impact": float(v)} for f, v in zip(feat_names, shap_vals)],
        key=lambda d: abs(d["impact"]),
        reverse=True,
    )
    pos = [d for d in impacts if d["impact"] > 0.05]
    neg = [d for d in impacts if d["impact"] < -0.05]
    return pred, impacts[:8], pos, neg


pipe, explainer, metrics_df, fairness_df, total_rows = load_and_train_models()

st.title("🎓 AI-Based Student Performance Predictor")
st.caption("Explainable Machine Learning (XGBoost + SHAP) paired with a Gemini AI Study Coach · BTech CSE (AI/ML) Final Year Project")

# Sidebar: Student Input Profile
st.sidebar.header("Student Profile")
hours_studied = st.sidebar.slider("Weekly Study Hours", 1, 44, 18)
attendance = st.sidebar.slider("Class Attendance (%)", 45, 100, 82)
sleep_hours = st.sidebar.slider("Sleep Hours / Night", 4.0, 10.0, 6.5, 0.5)
previous_scores = st.sidebar.slider("Previous Exam Score", 35, 100, 72)
tutoring_sessions = st.sidebar.slider("Tutoring Sessions / Month", 0, 8, 1)
physical_activity = st.sidebar.slider("Physical Activity (hrs/week)", 0, 6, 3)

parental_involvement = st.sidebar.selectbox("Parental Involvement", ["Low", "Medium", "High"], index=1)
access_to_resources = st.sidebar.selectbox("Access to Study Resources", ["Low", "Medium", "High"], index=1)
motivation_level = st.sidebar.selectbox("Motivation Level", ["Low", "Medium", "High"], index=1)
internet_access = st.sidebar.selectbox("Internet Access", ["Yes", "No"], index=0)
extracurricular = st.sidebar.selectbox("Extracurricular Activities", ["Yes", "No"], index=0)
teacher_quality = st.sidebar.selectbox("Teacher Quality", ["Low", "Medium", "High"], index=1)
peer_influence = st.sidebar.selectbox("Peer Influence", ["Negative", "Neutral", "Positive"], index=1)
learning_disabilities = st.sidebar.selectbox("Learning Support Needed", ["No", "Yes"], index=0)

student_dict = {
    "Hours_Studied": hours_studied,
    "Attendance": attendance,
    "Sleep_Hours": sleep_hours,
    "Previous_Scores": previous_scores,
    "Tutoring_Sessions": tutoring_sessions,
    "Physical_Activity": physical_activity,
    "Parental_Involvement": parental_involvement,
    "Access_to_Resources": access_to_resources,
    "Motivation_Level": motivation_level,
    "Internet_Access": internet_access,
    "Extracurricular_Activities": extracurricular,
    "Teacher_Quality": teacher_quality,
    "Peer_Influence": peer_influence,
    "Learning_Disabilities": learning_disabilities,
}
student_df = pd.DataFrame([student_dict])

pred_score, top_impacts, pos_drivers, neg_drivers = explain_single_student(pipe, explainer, student_df)
risk_label, risk_color = score_to_risk_band(pred_score)

tab_predict, tab_sim, tab_research = st.tabs(["📊 Prediction & AI Coach", "🔄 What-If Habit Simulator", "🔬 BTech Model & Fairness Report"])

with tab_predict:
    col_left, col_right = st.columns([1.15, 1.0], gap="large")

    with col_left:
        st.subheader("Predicted Exam Score & SHAP Drivers")
        m1, m2 = st.columns(2)
        m1.metric("Predicted Final Score", f"{pred_score:.1f} / 100")
        m2.metric("Academic Risk Tier", risk_label)

        # Horizontal SHAP impact chart
        labels = [d["feature"] for d in top_impacts][::-1]
        vals = [d["impact"] for d in top_impacts][::-1]
        colors = ["#0F766E" if v >= 0 else "#DC2626" for v in vals]

        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")
        ax.barh(labels, vals, color=colors, height=0.6)
        ax.axvline(0, color="#9CA3AF", linewidth=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#E5E7EB")
        ax.spines["bottom"].set_color("#E5E7EB")
        ax.tick_params(colors="#374151", labelsize=9)
        ax.set_xlabel("SHAP Impact on Score (points)", color="#4B5563", fontsize=9)
        ax.set_title("Top Habit Drivers (Teal = Up, Red = Down)", color="#111827", fontsize=11, pad=10)
        plt.tight_layout()
        st.pyplot(fig, transparent=True)
        plt.close(fig)

    with col_right:
        st.subheader("Gemini AI Personalized Study Coach")
        st.write("Generates a 7-day study recovery plan grounded strictly in this student's SHAP drivers.")

        api_key = ""
        try:
            api_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            pass
        if not api_key:
            api_key = os.getenv("GEMINI_API_KEY", "")

        if st.button("✨ Generate Personalized 7-Day AI Study Plan", type="primary", use_container_width=True):
            with st.spinner("Gemini is crafting a personalized plan from your SHAP drivers..."):
                plan_md = generate_study_plan(
                    api_key=api_key,
                    student_profile=student_dict,
                    predicted_score=pred_score,
                    risk_band=risk_label,
                    pos_drivers=pos_drivers,
                    neg_drivers=neg_drivers,
                )
            st.markdown(plan_md)
        else:
            st.info("Adjust the student sliders on the left, then click the button above to get a custom Gemini coaching plan.")

with tab_sim:
    st.subheader("What-If Habit Simulator")
    st.write("Test how improving specific habits changes your predicted exam score in real time.")
    c1, c2, c3 = st.columns(3)
    add_study = c1.slider("Add Weekly Study Hours", 0, 15, 4)
    add_att = c2.slider("Boost Attendance (%)", 0, 20, 5)
    target_sleep = c3.slider("Target Sleep Hours / Night", 5.0, 9.0, 7.5, 0.5)

    sim_dict = dict(student_dict)
    sim_dict["Hours_Studied"] = min(44, hours_studied + add_study)
    sim_dict["Attendance"] = min(100, attendance + add_att)
    sim_dict["Sleep_Hours"] = target_sleep

    sim_score, _, _, _ = explain_single_student(pipe, explainer, pd.DataFrame([sim_dict]))
    delta = sim_score - pred_score

    s1, s2, s3 = st.columns(3)
    s1.metric("Current Predicted Score", f"{pred_score:.1f}")
    s2.metric("Simulated New Score", f"{sim_score:.1f}", delta=f"{delta:+.1f} pts")
    s3.metric("New Risk Tier", score_to_risk_band(sim_score)[0])

with tab_research:
    st.subheader("Model Evaluation & Fairness Audit (For BTech Examiners)")
    st.write(f"Trained on **{total_rows:,} student records** with an 80/20 leakage-free split. Protected demographic attributes (`Gender`, `Family_Income`, `School_Type`) are excluded from training and audited below.")
    st.markdown("#### 1. Model Comparison Table")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    st.markdown("#### 2. Subgroup Fairness Audit (XGBoost Test MAE)")
    st.dataframe(fairness_df, use_container_width=True, hide_index=True)
