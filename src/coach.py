"""Gemini API Study Coach with graceful offline fallback."""
import json
import os


def _fallback_plan(predicted_score: float, risk_band: str, neg_drivers: list, pos_drivers: list) -> str:
    """Rule-based backup plan used when GEMINI_API_KEY is not configured or rate-limited."""
    weak_lines = "\n".join(
        f"- **{d['feature']}** ({d['impact']:+.2f} pts): Focus on improving this habit first."
        for d in neg_drivers[:3]
    ) or "- Maintain your current balanced routine."
    strong_lines = "\n".join(
        f"- **{d['feature']}** ({d['impact']:+.2f} pts): Keep this strength consistent."
        for d in pos_drivers[:2]
    ) or "- Continue building steady study habits."
    return (
        f"### Quick Study Diagnosis (Offline Mode)\n"
        f"Your predicted score is **{predicted_score:.1f}/100** (**{risk_band}**). "
        f"Add your free `GEMINI_API_KEY` in Streamlit Secrets to unlock full AI-personalized coaching.\n\n"
        f"**Top Areas Holding Your Score Back:**\n{weak_lines}\n\n"
        f"**Your Biggest Strengths:**\n{strong_lines}\n\n"
        f"**Starter 7-Day Action Focus:**\n"
        f"- **Days 1–2:** Audit missed classes and lock a fixed daily study block (+30 min/day).\n"
        f"- **Days 3–5:** Target at least 7 hours of sleep and review weak subjects before bed.\n"
        f"- **Days 6–7:** Take one timed practice quiz and re-run the What-If Simulator."
    )


def generate_study_plan(
    api_key: str | None,
    student_profile: dict,
    predicted_score: float,
    risk_band: str,
    pos_drivers: list,
    neg_drivers: list,
) -> str:
    """Call Gemini Flash via the official google-genai SDK to turn SHAP drivers into a 7-day plan."""
    key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        return _fallback_plan(predicted_score, risk_band, neg_drivers, pos_drivers)

    try:
        from google import genai

        client = genai.Client(api_key=key)
        payload = {
            "predicted_exam_score": round(float(predicted_score), 1),
            "risk_category": risk_band,
            "student_habits": student_profile,
            "top_positive_shap_drivers": pos_drivers[:3],
            "top_negative_shap_drivers": neg_drivers[:3],
        }
        prompt = (
            "You are an encouraging, practical academic coach for college and high-school students.\n"
            "Below is a JSON summary from an explainable ML Student Performance Predictor (XGBoost + SHAP).\n"
            "Write a concise, actionable response in Markdown with:\n"
            "1. **2-Sentence Diagnosis** grounded strictly in the top positive and negative SHAP drivers.\n"
            "2. **3 Highest-ROI Habit Changes** ranked by impact.\n"
            "3. **7-Day Study Recovery Plan** (Day 1 to Day 7, 1 crisp bullet per day).\n"
            "Keep it realistic, empathetic, and under 280 words. Do not invent numbers outside the JSON.\n\n"
            f"JSON DATA:\n{json.dumps(payload, indent=2)}"
        )
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        text = getattr(response, "text", None)
        if text:
            return text.strip()
        return _fallback_plan(predicted_score, risk_band, neg_drivers, pos_drivers)
    except Exception as exc:
        fallback = _fallback_plan(predicted_score, risk_band, neg_drivers, pos_drivers)
        return f"> *Gemini API note: {exc}. Showing built-in offline plan instead.*\n\n{fallback}"
