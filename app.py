"""
MediPredict AI — Flask Backend Server
-------------------------------------
Serves the responsive MediPredict AI web interface and exposes the
REST API endpoint `/api/analyze` that runs Python-based Bayes' Theorem
diagnostic probability calculations.
"""

import os

from flask import Flask, jsonify, render_template, request

from ai_explainer import detect_ai_provider, enhance_explanation_with_ai
from bayes_agent import parse_and_validate_percentage, run_bayes_diagnosis

app = Flask(__name__)


@app.route("/", methods=["GET"])
def index():
    """Render the main MediPredict AI landing page & diagnostic dashboard."""
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health_check():
    """Lightweight health-check endpoint to confirm Flask backend connectivity."""
    provider, _ = detect_ai_provider()
    return jsonify({
        "status": "ok",
        "service": "MediPredict AI",
        "ai_provider": provider or "local_python",
    }), 200


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """
    Accept JSON parameters (sensitivity, specificity, prevalence), validate them,
    compute Bayes' Theorem posterior probability in Python, and return structured
    intermediate calculations and AI agent explanations.
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({
            "success": False,
            "error_type": "invalid_request",
            "error": "Invalid JSON payload. Please send sensitivity, specificity, and prevalence.",
        }), 400

    try:
        # Validate all three inputs strictly within [0, 100]
        sensitivity_pct = parse_and_validate_percentage(
            data.get("sensitivity"), "Sensitivity (%)"
        )
        specificity_pct = parse_and_validate_percentage(
            data.get("specificity"), "Specificity (%)"
        )
        prevalence_pct = parse_and_validate_percentage(
            data.get("prevalence"), "Disease Prevalence (%)"
        )

        # Perform Bayes' Theorem calculation in pure Python (no math module)
        analysis = run_bayes_diagnosis(
            sensitivity_pct=sensitivity_pct,
            specificity_pct=specificity_pct,
            prevalence_pct=prevalence_pct,
        )

        # Optionally enhance natural-language insights if an AI API key is configured
        analysis = enhance_explanation_with_ai(analysis)

        return jsonify({
            "success": True,
            **analysis,
        }), 200

    except ValueError as err:
        return jsonify({
            "success": False,
            "error_type": "validation_error",
            "error": str(err),
        }), 400

    except ZeroDivisionError as err:
        return jsonify({
            "success": False,
            "error_type": "division_by_zero",
            "error": str(err),
        }), 400


if __name__ == "__main__":
    # Use Render's PORT environment variable in production, or port 5000 locally
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug_mode)
