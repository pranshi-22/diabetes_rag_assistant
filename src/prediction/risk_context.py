"""
Risk context: the model-based risk estimate that is passed to the assistant.

TWO ways to use it:

  * Streamlit (multi-user): build the context with build_risk_context()
    and keep it in st.session_state. Do NOT use the file functions there:
    a file on disk is shared by every visitor and survives restarts.
  * Command-line (single local user): save_risk_context() /
    load_risk_context() / clear_risk_context() use a local JSON file.
    That file is git-ignored.

This is model-generated risk information, NOT a medical diagnosis.
"""

import json
import os


RISK_CONTEXT_PATH = os.path.join(
    os.path.dirname(__file__),
    "latest_risk_context.json"
)


def save_risk_context(
    risk_result,
    shap_factors
):
    """
    Save the latest risk assessment so the conversational
    assistant can use it as context.

    This is model-generated risk information and must not
    be interpreted as a medical diagnosis.
    """

    context = {
        "risk_probability": risk_result.get(
            "risk_probability"
        ),

        "risk_percentage": risk_result.get(
            "risk_percentage"
        ),

        "risk_level": risk_result.get(
            "risk_level"
        ),

        "shap_factors": [
            {
                "feature": feature,
                "shap_value": float(value)
            }
            for feature, value in shap_factors
        ],

        "disclaimer": (
            "This is a machine-learning risk assessment "
            "and not a medical diagnosis."
        )
    }

    with open(
        RISK_CONTEXT_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            context,
            f,
            indent=4
        )


def load_risk_context():

    if not os.path.exists(
        RISK_CONTEXT_PATH
    ):
        return None

    try:

        with open(
            RISK_CONTEXT_PATH,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)

    except Exception:

        return None


def clear_risk_context():

    if os.path.exists(
        RISK_CONTEXT_PATH
    ):

        os.remove(
            RISK_CONTEXT_PATH
        )


# ============================================================
# SESSION-SAFE HELPERS (used by Streamlit)
# ============================================================

_FEATURE_LABELS = {
    "num__age": "Age",
    "num__bmi": "BMI",
    "num__HbA1c_level": "HbA1c level",
    "num__blood_glucose_level": "Blood glucose level",
    "num__hypertension": "Hypertension",
    "num__heart_disease": "Heart disease",
}


def friendly_feature_name(name):
    """Turn 'num__bmi' / 'cat__smoking_history_never' into readable text."""

    if name in _FEATURE_LABELS:
        return _FEATURE_LABELS[name]

    if name.startswith("cat__gender_"):
        return "Gender: " + name[len("cat__gender_"):]

    if name.startswith("cat__smoking_history_"):
        return "Smoking history: " + name[len("cat__smoking_history_"):]

    return name


def build_risk_context(risk_result, shap_factors):
    """
    Build a risk-context dict WITHOUT touching the disk.
    Safe to keep in st.session_state (one copy per visitor).
    """

    return {
        "risk_probability": risk_result.get("risk_probability"),
        "risk_percentage": risk_result.get("risk_percentage"),
        "risk_level": risk_result.get("risk_level"),
        "shap_factors": [
            {"feature": feature, "shap_value": float(value)}
            for feature, value in shap_factors
        ],
        "disclaimer": (
            "This is a machine-learning risk assessment "
            "and not a medical diagnosis."
        ),
    }


def format_risk_context_for_prompt(context):
    """
    Plain-language description of the risk context for the LLM prompt.

    SHAP values are in log-odds units, which are meaningless to most
    readers, so only the DIRECTION and relative strength are described.
    """

    if not context:
        return ""

    lines = [
        "MODEL-BASED USER RISK CONTEXT (not a diagnosis)",
        f"Estimated risk: {context.get("risk_percentage", 0):.2f}% "
        f"({context.get('risk_level', 'Unknown')})",
        "Main factors in this estimate (describing how the model "
        "behaved, NOT causes):",
    ]

    for factor in context.get("shap_factors", []):
        value = factor.get("shap_value", 0.0)
        direction = "raised" if value > 0 else "lowered"
        strength = (
            "strongly" if abs(value) >= 1.0
            else "moderately" if abs(value) >= 0.3
            else "slightly"
        )
        lines.append(
            f"- {friendly_feature_name(factor.get('feature', ''))}: "
            f"{strength} {direction} the estimated risk"
        )

    return "\n".join(lines)
