"""
Flask Web Application for Breast Cancer Classification Using Random Forest.

Provides an interactive clinical diagnostic dashboard, REST prediction API,
and model interpretability/metrics endpoints.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from train_pipeline import run_pipeline


BASE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = BASE_DIR / "artifacts" / "model_bundle.joblib"

app = Flask(__name__)


def load_bundle() -> dict[str, Any]:
    """Load trained model bundle, or run the training pipeline if missing."""
    if not BUNDLE_PATH.exists():
        run_pipeline()
    return joblib.load(BUNDLE_PATH)


BUNDLE = load_bundle()


@app.route("/")
def index() -> str:
    """Render the clinical diagnostic dashboard."""
    return render_template(
        "index.html",
        summary=BUNDLE["summary"],
        selected_features=BUNDLE["selected_features"],
        feature_stats=BUNDLE["feature_stats"],
        optimal_threshold=BUNDLE["optimal_threshold"],
        sample_cases=BUNDLE["sample_cases"],
    )


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    """Return full pipeline summary, hyperparameters, and evaluation metrics."""
    return jsonify(BUNDLE["summary"])


@app.route("/api/samples", methods=["GET"])
def get_samples():
    """Return real anonymized Benign and Malignant test-set sample cases."""
    return jsonify(BUNDLE["sample_cases"])


@app.route("/api/predict", methods=["POST"])
def predict():
    """Predict tumor malignancy probability and clinical classification."""
    payload = request.get_json(silent=True) or {}
    features_input = payload.get("features", {})
    threshold = payload.get("threshold", BUNDLE["optimal_threshold"])

    try:
        threshold = float(threshold)
        if not 0.05 <= threshold <= 0.95:
            return jsonify({"error": "Threshold must be between 0.05 and 0.95."}), 400
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid threshold value."}), 400

    selected_features: list[str] = BUNDLE["selected_features"]
    parsed_row: dict[str, float] = {}
    missing = []

    for feat in selected_features:
        if feat not in features_input:
            missing.append(feat)
            continue
        try:
            parsed_row[feat] = float(features_input[feat])
        except (TypeError, ValueError):
            return jsonify({"error": f"Invalid numeric value for '{feat}'."}), 400

    if missing:
        return jsonify({"error": f"Missing required biomarkers: {', '.join(missing)}"}), 400

    input_df = pd.DataFrame([parsed_row], columns=selected_features)
    malignancy_prob = float(BUNDLE["model"].predict_proba(input_df)[0, 1])
    is_malignant = malignancy_prob >= threshold
    diagnosis = "MALIGNANT" if is_malignant else "BENIGN"

    if malignancy_prob >= threshold:
        risk_tier = "High Risk (Positive Screen)"
    elif malignancy_prob >= max(0.15, threshold * 0.65):
        risk_tier = "Borderline — Recommend Pathologist Review"
    else:
        risk_tier = "Low Risk (Negative Screen)"

    gini_map = BUNDLE["summary"]["model"]["gini_importances"]
    stats = BUNDLE["feature_stats"]
    biomarker_breakdown = []
    for feat in selected_features:
        val = parsed_row[feat]
        benign_mean = stats[feat]["benign_mean"]
        malignant_mean = stats[feat]["malignant_mean"]
        dist_benign = abs(val - benign_mean)
        dist_malignant = abs(val - malignant_mean)
        leaning = "Malignant-leaning" if dist_malignant < dist_benign else "Benign-leaning"
        biomarker_breakdown.append(
            {
                "feature": feat,
                "value": round(val, 4),
                "gini_importance": gini_map.get(feat, 0.0),
                "benign_mean": benign_mean,
                "malignant_mean": malignant_mean,
                "leaning": leaning,
            }
        )

    biomarker_breakdown.sort(key=lambda x: x["gini_importance"], reverse=True)

    return jsonify(
        {
            "diagnosis": diagnosis,
            "is_malignant": is_malignant,
            "malignancy_probability": round(malignancy_prob, 4),
            "benign_probability": round(1.0 - malignancy_prob, 4),
            "threshold_used": round(threshold, 3),
            "risk_tier": risk_tier,
            "biomarker_breakdown": biomarker_breakdown,
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
