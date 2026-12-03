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
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1120px; }
    [data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 10px;
        padding: 10px 14px;
        margin-bottom: 6px;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
    }
    .stButton > button[kind="primary"] {
        background-color: #0F766E;
        border-color: #0F766E;
        color: #FFFFFF;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #115E59;
        border-color: #115E59;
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


def style_clean_ax(ax):
    """Apply minimal transparent styling readable in both dark and light mode."""
    ax.set_facecolor("none")
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#6B7280")
    ax.tick_params(colors="#9CA3AF", labelsize=9, length=0)


@st.cache_resource(show_spinner="Training models...")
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

    eval_data = {
        "y_test": y_test.to_numpy(),
        "xgb_preds": xgb_preds,
        "cohort_scores": y.to_numpy(),
        "sample_df": df.drop(columns=["Exam_Score"] + PROTECTED_COLS, errors="ignore").head(20),
    }
    return best_pipe, explainer, pd.DataFrame(metrics), pd.DataFrame(fairness_rows), len(df), eval_data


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


pipe, explainer, metrics_df, fairness_df, total_rows, eval_data = load_and_train_models()
cohort_scores = eval_data["cohort_scores"]
cohort_avg = float(np.mean(cohort_scores))

st.markdown("### Student Performance Predictor")
st.caption("XGBoost · SHAP Explainability · Gemini Study Coach")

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
risk_label, _ = score_to_risk_band(pred_score)
percentile = int(round(100.0 * np.mean(cohort_scores <= pred_score)))

tab_predict, tab_sim, tab_batch, tab_research = st.tabs([
    "Prediction & Coach",
    "What-If Simulator",
    "Batch Class Predictor",
    "Model & Fairness",
])

with tab_predict:
    col_left, col_right = st.columns([1.2, 1.0], gap="large")

    with col_left:
        st.markdown("##### Predicted Score & Habit Drivers")
        st.metric("Predicted Score", f"{pred_score:.1f} / 100", delta=f"{pred_score - cohort_avg:+.1f} vs avg")
        st.metric("Risk Tier", risk_label)
        st.metric("Class Percentile", f"{percentile}th")

        labels = [d["feature"].replace("_", " ") for d in top_impacts][::-1]
        vals = [d["impact"] for d in top_impacts][::-1]
        colors = ["#14B8A6" if v >= 0 else "#F43F5E" for v in vals]

        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        fig.patch.set_alpha(0.0)
        style_clean_ax(ax)
        ax.barh(labels, vals, color=colors, height=0.58)
        ax.axvline(0, color="#6B7280", linewidth=0.9)
        ax.set_xlabel("SHAP Impact (points)", color="#9CA3AF", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig, transparent=True)
        plt.close(fig)

        if pos_drivers or neg_drivers:
            top_pos = f"**{pos_drivers[0]['feature'].replace('_', ' ')}** ({pos_drivers[0]['impact']:+.2f} pts)" if pos_drivers else "None significant"
            top_neg = f"**{neg_drivers[0]['feature'].replace('_', ' ')}** ({neg_drivers[0]['impact']:+.2f} pts)" if neg_drivers else "None significant"
            st.caption(f"Strongest boost: {top_pos} · Biggest drag: {top_neg}")

    with col_right:
        st.markdown("##### Gemini AI Study Coach")
        st.caption("Creates a 7-day study plan from your top SHAP habit drivers.")

        api_key = ""
        try:
            api_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            pass
        if not api_key:
            api_key = os.getenv("GEMINI_API_KEY", "")

        if st.button("Generate 7-Day AI Study Plan", type="primary", use_container_width=True):
            with st.spinner("Crafting your 7-day plan..."):
                st.session_state["study_plan_md"] = generate_study_plan(
                    api_key=api_key,
                    student_profile=student_dict,
                    predicted_score=pred_score,
                    risk_band=risk_label,
                    pos_drivers=pos_drivers,
                    neg_drivers=neg_drivers,
                )

        if "study_plan_md" in st.session_state:
            st.markdown(st.session_state["study_plan_md"])
            st.download_button(
                "Download Study Plan (.md)",
                data=st.session_state["study_plan_md"],
                file_name="7_day_study_plan.md",
                mime="text/markdown",
            )
        else:
            st.caption("Adjust the sliders on the left, then click above to generate your plan.")

with tab_sim:
    st.markdown("##### What-If Habit Simulator")
    st.caption("Test how changing study habits affects your predicted score and goal gap.")

    c1, c2, c3, c4 = st.columns(4)
    add_study = c1.slider("Add Study Hours / Wk", 0, 15, 4)
    add_att = c2.slider("Boost Attendance (%)", 0, 20, 5)
    target_sleep = c3.slider("Target Sleep / Night", 5.0, 9.0, 7.5, 0.5)
    add_tutor = c4.slider("Add Tutoring / Month", 0, 4, 1)

    sim_dict = dict(student_dict)
    sim_dict["Hours_Studied"] = min(44, hours_studied + add_study)
    sim_dict["Attendance"] = min(100, attendance + add_att)
    sim_dict["Sleep_Hours"] = target_sleep
    sim_dict["Tutoring_Sessions"] = min(8, tutoring_sessions + add_tutor)

    sim_score, _, _, _ = explain_single_student(pipe, explainer, pd.DataFrame([sim_dict]))
    delta = sim_score - pred_score
    gap_to_high = max(0.0, 80.0 - sim_score)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Current Score", f"{pred_score:.1f}")
    s2.metric("Simulated Score", f"{sim_score:.1f}", delta=f"{delta:+.1f} pts")
    s3.metric("New Risk Tier", score_to_risk_band(sim_score)[0])
    s4.metric("Gap to 80+ Tier", "Reached" if gap_to_high == 0 else f"{gap_to_high:.1f} pts")

    fig_sim, ax_sim = plt.subplots(figsize=(6.8, 2.3))
    fig_sim.patch.set_alpha(0.0)
    style_clean_ax(ax_sim)
    sim_labels = ["High-Performer Goal", "Simulated", "Current"]
    sim_vals = [80.0, sim_score, pred_score]
    sim_colors = ["#6B7280", "#14B8A6", "#3B82F6"]
    bars = ax_sim.barh(sim_labels, sim_vals, color=sim_colors, height=0.5)
    ax_sim.set_xlim(0, 105)
    ax_sim.set_xlabel("Exam Score (0–100)", color="#9CA3AF", fontsize=9)
    for bar, val in zip(bars, sim_vals):
        ax_sim.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}", va="center", color="#9CA3AF", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig_sim, transparent=True)
    plt.close(fig_sim)

with tab_batch:
    st.markdown("##### Batch Class Predictor")
    st.caption("Upload a student CSV to score an entire class at once, or test with the built-in 20-student sample.")

    b_col1, b_col2 = st.columns([2, 1])
    uploaded = b_col1.file_uploader("Upload Student CSV", type=["csv"])
    use_sample = b_col2.checkbox("Use built-in 20-student sample", value=(uploaded is None))

    batch_df = None
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
    elif use_sample:
        batch_df = eval_data["sample_df"].copy()

    if batch_df is not None:
        try:
            num_cols, cat_cols = get_feature_columns(include_protected=False)
            required_base = [c for c in num_cols + cat_cols if c not in ("Study_Attendance_Index", "Sleep_Deficit", "Effort_Momentum")]
            missing = [c for c in required_base if c not in batch_df.columns]
            if missing:
                st.error(f"Missing required columns: {', '.join(missing)}")
            else:
                feat_df = add_engineered_features(batch_df)
                preds = np.clip(pipe.predict(feat_df[num_cols + cat_cols]), 0, 100)
                out_df = batch_df.copy()
                out_df["Predicted_Score"] = np.round(preds, 1)
                out_df["Risk_Tier"] = [score_to_risk_band(s)[0] for s in preds]

                at_risk_n = int((out_df["Risk_Tier"] == "At-Risk").sum())
                high_n = int((out_df["Risk_Tier"] == "High-Performer").sum())

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Students Scored", len(out_df))
                k2.metric("Class Avg Score", f"{out_df['Predicted_Score'].mean():.1f}")
                k3.metric("At-Risk", at_risk_n)
                k4.metric("High-Performers", high_n)

                tier_filter = st.multiselect(
                    "Filter by Risk Tier",
                    ["At-Risk", "On-Track", "High-Performer"],
                    default=["At-Risk", "On-Track", "High-Performer"],
                )
                filtered = out_df[out_df["Risk_Tier"].isin(tier_filter)]
                st.dataframe(filtered, use_container_width=True, hide_index=True)

                st.download_button(
                    "Download Predictions CSV",
                    data=filtered.to_csv(index=False).encode("utf-8"),
                    file_name="student_predictions.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Could not score CSV: {exc}")

with tab_research:
    st.markdown("##### Model Evaluation & Fairness Audit")
    st.caption(f"Trained on {total_rows:,} records (80/20 split). Gender, Family_Income, and School_Type are excluded from training.")

    r1, r2 = st.columns(2, gap="large")
    with r1:
        st.markdown("**Model Comparison**")
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        fig_m, ax_m = plt.subplots(figsize=(5.5, 3.0))
        fig_m.patch.set_alpha(0.0)
        style_clean_ax(ax_m)
        ax_m.barh(metrics_df["Model"], metrics_df["Test MAE"], color=["#6B7280", "#3B82F6", "#14B8A6"], height=0.5)
        ax_m.set_xlabel("Test MAE (Lower is Better)", color="#9CA3AF", fontsize=9)
        ax_m.invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig_m, transparent=True)
        plt.close(fig_m)

    with r2:
        st.markdown("**Actual vs. Predicted (XGBoost Test Set)**")
        fig_sc, ax_sc = plt.subplots(figsize=(5.5, 3.6))
        fig_sc.patch.set_alpha(0.0)
        style_clean_ax(ax_sc)
        ax_sc.scatter(eval_data["y_test"], eval_data["xgb_preds"], alpha=0.5, s=18, color="#14B8A6", edgecolors="none")
        ax_sc.plot([45, 95], [45, 95], "--", color="#9CA3AF", linewidth=1)
        ax_sc.set_xlabel("Actual Exam Score", color="#9CA3AF", fontsize=9)
        ax_sc.set_ylabel("Predicted Exam Score", color="#9CA3AF", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig_sc, transparent=True)
        plt.close(fig_sc)

    st.markdown("**Subgroup Fairness Audit (XGBoost Test MAE)**")
    st.dataframe(fairness_df, use_container_width=True, hide_index=True)
