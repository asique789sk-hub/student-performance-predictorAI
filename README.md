# 🎓 AI-Based Student Performance Predictor

**BTech CSE (AI & ML) Final Year Project** — An end-to-end, explainable machine learning web application combining **XGBoost**, **SHAP (SHapley Additive exPlanations)**, and a **Gemini AI Study Coach**.

## Key Features
- **Calibrated Score & Risk Prediction:** Benchmarks Linear Regression (Ridge), Random Forest, and XGBoost inside a leakage-free scikit-learn `Pipeline`.
- **Explainable AI (SHAP):** Shows exact per-student positive and negative habit drivers behind every predicted score.
- **What-If Habit Simulator:** Lets students simulate adding study hours, boosting attendance, or fixing sleep deficits to see live score gains.
- **Gemini AI Study Coach:** Converts top SHAP drivers into a personalized 7-day study recovery plan using Google's `google-genai` SDK (with graceful offline fallback).
- **Fairness & Bias Audit:** Excludes protected attributes (`Gender`, `Family_Income`, `School_Type`) from training and reports subgroup MAE across every demographic group.

## 1-Click Deployment on Streamlit Community Cloud (Free)
1. Upload this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/), sign in with GitHub, and select `app.py`.
3. Open **App Settings → Secrets** and paste:
   ```toml
   GEMINI_API_KEY = "your-free-google-ai-studio-key"
   ```
4. Click **Deploy** — your live web app trains and launches automatically in under 1 minute.
