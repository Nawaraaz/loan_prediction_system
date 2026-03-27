"""
model/explain_engine.py

Explainable prediction engine for multiple datasets/models.

Features:
- Lazy-loads models saved with joblib
- Uses SHAP TreeExplainer for explanations
- Robust handling of SHAP shapes for classifiers
- Cleans encoded feature names into human-readable labels
- Produces a short natural language explanation summary

Usage (from project root):
    from model.explain_engine import explain_prediction
    result = explain_prediction(features_dict, dataset="germancredit")
"""

from __future__ import annotations
import joblib
import os
import re
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import shap

# -----------------------
# Configuration: model files

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

MODEL_FILES = {
    "lendingclub": os.path.join(BASE_DIR, "model", "loan_model_rf.pkl"),
    "germancredit": os.path.join(BASE_DIR, "model", "german_credit_model.pkl"),
}
# internal caches (models and explainers)
_models: Dict[str, Any] = {}
_explainers: Dict[str, Any] = {}


# -----------------------
# Helpers
# -----------------------
def _risk_category(score: float) -> str:
    if score < 0.30:
        return "Low Risk"
    elif score < 0.60:
        return "Medium Risk"
    else:
        return "High Risk"


def _load_model(dataset: str):
    """Lazy-load the joblib model for a dataset."""
    if dataset in _models:
        return _models[dataset]

    if dataset not in MODEL_FILES:
        raise ValueError(f"Unknown dataset '{dataset}'")

    path = MODEL_FILES[dataset]
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path} (run training scripts first)")

    _models[dataset] = joblib.load(path)
    return _models[dataset]


def _clean_feature_name(raw: str) -> str:
    """
    Convert encoded feature names into readable banking labels.

    Examples:
        "num__credit_amount" -> "credit amount"
        "cat__status_account_A11" -> "status account = A11"
    """
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")

    # remove common prefixes created by ColumnTransformer naming style
    name = re.sub(r"^num__|^cat__", "", str(raw))

    # split tokens
    parts = name.split("_")

    # if last token looks like an encoded category (digits or uppercase), treat as value
    if len(parts) >= 3 and (parts[-1].isupper() or any(c.isdigit() for c in parts[-1])):
        base = " ".join(parts[:-1]).lower().replace("-", " ").replace(".", " ").strip()
        value = parts[-1]
        base = re.sub(r"\s+", " ", base)
        return f"{base} = {value}"

    # otherwise, treat as normal feature name
    pretty = name.replace("_", " ").replace("-", " ").replace(".", " ").strip()
    pretty = re.sub(r"\s+", " ", pretty).lower()
    return pretty


def _nl_summary(explanations: List[Dict[str, Any]]) -> str:
    """Create a short natural-language summary from top explanations."""
    if not explanations:
        return ""

    top = explanations[:2]
    phrases = []
    for item in top:
        feat = item.get("feature", "")
        effect = item.get("effect", "")
        if effect == "increased risk":
            phrases.append(f"{feat} increases default risk")
        else:
            phrases.append(f"{feat} reduces default risk")

    if len(phrases) == 1:
        return phrases[0] + "."
    return " and ".join(phrases) + "."


def _generate_advice(explanations: List[Dict[str, Any]]) -> List[str]:
    """Simple advice sentences based on explanations."""
    advice = []
    for item in explanations[:3]:
        feat = item.get("feature", "")
        effect = item.get("effect", "")
        if effect == "increased risk":
            advice.append(f"Reducing issues related to {feat} may lower your risk.")
        else:
            advice.append(f"A longer {feat} improves your loan approval chances.")
    return advice


# -----------------------
# Main API
# -----------------------
def explain_prediction(features: Dict[str, Any], dataset: str) -> Dict[str, Any]:
    """
    Explain a single prediction.

    Args:
        features: dictionary of raw feature values expected by the model pipeline.
        dataset: one of the keys in MODEL_FILES (e.g., "lendingclub", "germancredit").

    Returns:
        Dict with: dataset, risk_score, risk_category, prediction, top_reasons, summary, advice
    """
    model_pipeline = _load_model(dataset)

    # validate pipeline shape
    if not hasattr(model_pipeline, "named_steps"):
        raise ValueError("Loaded object does not appear to be a sklearn Pipeline with named_steps")

    preprocessor = model_pipeline.named_steps.get("preprocessor")
    model = model_pipeline.named_steps.get("model")

    if preprocessor is None or model is None:
        raise ValueError("Pipeline must contain 'preprocessor' and 'model' steps")

    # prepare input
    df = pd.DataFrame([features])

    # prediction (try predict_proba, fallback to decision_function or predict)
    prob = None
    try:
        prob = float(model_pipeline.predict_proba(df)[0][1])
    except Exception:
        try:
            score = model_pipeline.decision_function(df)[0]
            prob = float(1 / (1 + np.exp(-score)))
        except Exception:
            prob = float(model_pipeline.predict(df)[0])

    pred = model_pipeline.predict(df)[0]
    pred_label = str(pred)

    # ---------- SHAP explanation ----------
    X_transformed = preprocessor.transform(df)

    if dataset not in _explainers:
        _explainers[dataset] = shap.TreeExplainer(model)
    explainer = _explainers[dataset]

    shap_values = explainer(X_transformed)

    # extract raw SHAP values robustly
    shap_raw = getattr(shap_values, "values", None)
    if shap_raw is None:
        shap_raw = np.array(shap_values)

    if isinstance(shap_raw, np.ndarray) and shap_raw.ndim == 3:
        try:
            shap_array = shap_raw[0][1]
        except Exception:
            shap_array = shap_raw[0][-1]
    elif isinstance(shap_raw, np.ndarray) and shap_raw.ndim == 2:
        shap_array = shap_raw[0]
    else:
        shap_array = np.array(shap_values).flatten()

    shap_array = np.array(shap_array).flatten()

    # get transformed feature names
    try:
        feature_names = list(preprocessor.get_feature_names_out())
    except Exception:
        feature_names = [f"f{i}" for i in range(shap_array.shape[0])]

    # align lengths safely
    min_len = min(len(feature_names), len(shap_array))
    feature_names = feature_names[:min_len]
    shap_array = shap_array[:min_len]

    # build dataframe and pick top features
    shap_df = pd.DataFrame({"feature": feature_names, "impact": shap_array})
    shap_df["abs_impact"] = shap_df["impact"].abs()
    shap_df = shap_df.sort_values(by="abs_impact", ascending=False)

    top_k = 5
    explanations: List[Dict[str, Any]] = []
    for _, row in shap_df.head(top_k).iterrows():
        raw_feat = row["feature"]
        pretty = _clean_feature_name(raw_feat)
        impact_value = float(row["impact"])
        effect = "increased risk" if impact_value > 0 else "reduced risk"
        explanations.append({
            "feature": pretty,
            "impact_value": impact_value,
            "effect": effect
        })

    summary = _nl_summary(explanations)
    advice = _generate_advice(explanations)

    return {
        "dataset": dataset,
        "risk_score": float(prob),
        "risk_category": _risk_category(prob),
        "prediction": pred_label,
        "top_reasons": explanations,
        "summary": summary,
        "advice": advice
    }


# -----------------------
# Quick self-check when run directly (from project root)
# -----------------------
if __name__ == "__main__":
    example_german = {
        "status_account": "A11",
        "month_duration": 12,
        "credit_history": "A34",
        "purpose": "A43",
        "credit_amount": 2000,
        "status_savings": "A61",
        "years_employment": "A73",
        "payment_to_income_ratio": 2,
        "status_and_sex": "A93",
        "secondary_obligor": "A101",
        "residence_since": 2,
        "collateral": "A121",
        "age": 35,
        "other_installment_plans": "A143",
        "housing": "A152",
        "n_credits": 1,
        "job": "A173",
        "n_guarantors": 1,
        "telephone": "A191",
        "is_foreign_worker": "A201"
    }

    try:
        out = explain_prediction(example_german, "germancredit")
        import json
        print(json.dumps(out, indent=2))
    except Exception as e:
        print("Self-check failed:", type(e).__name__, str(e))
        print("Make sure model files exist and run this from the project root.")