"""
Unit and Flask API Integration Tests for MediPredict AI
"""

import ast
import os
import sys
import unittest
from unittest.mock import patch

# Ensure project root is on Python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ai_explainer import detect_ai_provider, enhance_explanation_with_ai
from app import app
from bayes_agent import parse_and_validate_percentage, run_bayes_diagnosis


class TestMediPredictAI(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.client.testing = True

    def test_no_math_module_imported(self):
        """Ensure bayes_agent.py, ai_explainer.py, and app.py never import `math`."""
        for filename in ("bayes_agent.py", "ai_explainer.py", "app.py"):
            filepath = os.path.join(PROJECT_ROOT, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=filepath)

            imported = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.append(node.module)

            self.assertNotIn("math", imported, f"`math` must not be imported in {filename}")

    def test_practical_expected_case_90_95_10(self):
        """Sensitivity=90%, Specificity=95%, Prevalence=10% must yield 66.67%."""
        result = run_bayes_diagnosis(90, 95, 10)
        calc = result["calculations"]

        self.assertAlmostEqual(calc["decimals"]["sensitivity"], 0.90, places=6)
        self.assertAlmostEqual(calc["decimals"]["specificity"], 0.95, places=6)
        self.assertAlmostEqual(calc["decimals"]["prevalence"], 0.10, places=6)
        self.assertAlmostEqual(calc["true_positive"], 0.09, places=6)
        self.assertAlmostEqual(calc["false_positive"], 0.045, places=6)
        self.assertAlmostEqual(calc["total_positive"], 0.135, places=6)
        self.assertEqual(calc["posterior_pct"], 66.67)
        self.assertIn("NOT a confirmed medical diagnosis", result["agent"]["disclaimer"])

    def test_homepage_and_health_routes(self):
        """Verify GET / returns HTML with MediPredict AI and GET /api/health returns 200."""
        home_res = self.client.get("/")
        self.assertEqual(home_res.status_code, 200)
        html = home_res.get_data(as_text=True)
        self.assertIn("MediPredict", html)
        self.assertIn("Smarter Medical Predictions Through Probability", html)
        self.assertIn("Analyze Results", html)

        health_res = self.client.get("/api/health")
        self.assertEqual(health_res.status_code, 200)
        self.assertEqual(health_res.get_json()["status"], "ok")

    def test_api_analyze_expected_case(self):
        """POST /api/analyze with 90, 95, 10 returns HTTP 200 and 66.67%."""
        res = self.client.post(
            "/api/analyze",
            json={"sensitivity": 90, "specificity": 95, "prevalence": 10},
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["calculations"]["posterior_pct"], 66.67)
        self.assertEqual(data["agent"]["likelihood_tier"], "moderate-high")

    def test_api_invalid_inputs(self):
        """Invalid inputs (out of [0, 100], empty, non-numeric, bool) return HTTP 400."""
        invalid_payloads = [
            {"sensitivity": -1, "specificity": 95, "prevalence": 10},
            {"sensitivity": 90, "specificity": 101, "prevalence": 10},
            {"sensitivity": "abc", "specificity": 95, "prevalence": 10},
            {"sensitivity": "", "specificity": 95, "prevalence": 10},
            {"sensitivity": True, "specificity": 95, "prevalence": 10},
            {"sensitivity": "NaN", "specificity": 95, "prevalence": 10},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                res = self.client.post("/api/analyze", json=payload)
                self.assertEqual(res.status_code, 400)
                data = res.get_json()
                self.assertFalse(data["success"])
                self.assertEqual(data["error_type"], "validation_error")

    def test_api_division_by_zero(self):
        """Division-by-zero cases return HTTP 400 with division_by_zero error_type."""
        zero_cases = [
            {"sensitivity": 90, "specificity": 100, "prevalence": 0},
            {"sensitivity": 0, "specificity": 100, "prevalence": 25},
            {"sensitivity": 0, "specificity": 85, "prevalence": 100},
        ]
        for payload in zero_cases:
            with self.subTest(payload=payload):
                res = self.client.post("/api/analyze", json=payload)
                self.assertEqual(res.status_code, 400)
                data = res.get_json()
                self.assertFalse(data["success"])
                self.assertEqual(data["error_type"], "division_by_zero")

    def test_ai_provider_detection_and_fallback(self):
        """Verify env var API key detection and safe Python fallback."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaTestKey123"}, clear=True):
            self.assertEqual(detect_ai_provider(), ("gemini", "AIzaTestKey123"))

        with patch.dict(os.environ, {"API_KEY": "gsk_TestGroqKey"}, clear=True):
            self.assertEqual(detect_ai_provider(), ("groq", "gsk_TestGroqKey"))

        with patch.dict(os.environ, {}, clear=True):
            analysis = run_bayes_diagnosis(90, 95, 10)
            enhanced = enhance_explanation_with_ai(analysis)
            self.assertEqual(enhanced["calculations"]["posterior_pct"], 66.67)
            self.assertEqual(enhanced["agent"]["explanation_source"], "Python Bayes Engine")


if __name__ == "__main__":
    unittest.main()
