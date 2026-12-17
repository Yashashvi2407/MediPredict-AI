"""
MediPredict AI — Optional LLM Explanation Enhancer
--------------------------------------------------
Enhances the natural-language diagnostic explanation using an AI API key
configured in environment variables (GEMINI_API_KEY, OPENAI_API_KEY,
GROQ_API_KEY, or generic API_KEY).

IMPORTANT:
- All mathematical calculations are ALWAYS performed strictly in Python
  (`bayes_agent.py`), never by the LLM.
- If no API key is set or an API call fails, the app safely falls back
  to the deterministic Python explanation.
"""

import json
import os
import urllib.error
import urllib.request


def detect_ai_provider():
    """
    Detect which AI API provider is configured via environment variables.

    Returns:
        tuple[str | None, str | None]: (provider_name, api_key)
    """
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key:
        return "gemini", gemini_key

    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if openai_key:
        return "openai", openai_key

    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key:
        return "groq", groq_key

    # Support generic API_KEY if user named their Render env var API_KEY
    generic_key = os.environ.get("API_KEY", "").strip()
    if generic_key:
        if generic_key.startswith("AIza"):
            return "gemini", generic_key
        if generic_key.startswith("gsk_"):
            return "groq", generic_key
        return "openai", generic_key

    return None, None


def _build_prompt(analysis):
    """Build a strict prompt using the already-computed Python Bayes results."""
    calc = analysis["calculations"]
    inputs = calc["inputs_pct"]
    cohort = analysis["cohort_breakdown"]

    return (
        "You are MediPredict AI, a helpful medical-probability educator.\n"
        "All Bayes' Theorem calculations below were ALREADY computed accurately in Python.\n"
        "Do NOT recalculate or change any numbers.\n"
        "Do NOT state that the user has a confirmed medical diagnosis.\n\n"
        f"Inputs:\n"
        f"- Sensitivity: {inputs['sensitivity']}%\n"
        f"- Specificity: {inputs['specificity']}%\n"
        f"- Disease Prevalence: {inputs['prevalence']}%\n\n"
        f"Python Bayes' Theorem Results:\n"
        f"- True Positive proportion: {calc['true_positive']}\n"
        f"- False Positive proportion: {calc['false_positive']}\n"
        f"- Total Positive proportion: {calc['total_positive']}\n"
        f"- Posterior Probability P(Disease | Positive Test): {calc['posterior_pct']}%\n"
        f"- Per 1,000 people: {cohort['total_positives_per_1000']} test positive "
        f"({cohort['true_positives_per_1000']} true positives, "
        f"{cohort['false_positives_per_1000']} false positives)\n\n"
        "Return ONLY valid JSON with exactly these three string keys:\n"
        '{\n'
        '  "simple_summary": "2-3 clear beginner-friendly sentences explaining the posterior probability.",\n'
        '  "positive_interpretation": "2 sentences explaining what the positive test means using the 1,000-person numbers.",\n'
        '  "prevalence_explanation": "2 sentences explaining why disease prevalence matters in this specific result."\n'
        '}'
    )


def _extract_json_object(raw_text):
    """Extract a JSON object from an LLM text response (handling markdown fences)."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        # Drop opening ``` or ```json and closing ```
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    parsed = json.loads(cleaned)
    required_keys = ("simple_summary", "positive_interpretation", "prevalence_explanation")
    if not isinstance(parsed, dict) or not all(
        isinstance(parsed.get(k), str) and parsed.get(k).strip() for k in required_keys
    ):
        raise ValueError("LLM response missing required explanation fields.")

    return {k: parsed[k].strip() for k in required_keys}


def _call_gemini(api_key, prompt, timeout=12):
    """Call Google Gemini REST API using stdlib urllib."""
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return _extract_json_object(text)


def _call_openai_compatible(url, api_key, model, prompt, timeout=12):
    """Call an OpenAI-compatible chat completions endpoint (OpenAI or Groq)."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You output only valid JSON."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    text = data["choices"][0]["message"]["content"]
    return _extract_json_object(text)


def enhance_explanation_with_ai(analysis):
    """
    If an AI API key is configured in Render/environment variables, enhance the
    natural-language explanation fields while keeping all Python calculations intact.
    Falls back safely to the deterministic Python explanation if unconfigured or on error.
    """
    provider, api_key = detect_ai_provider()
    if not provider or not api_key:
        analysis["agent"]["explanation_source"] = "Python Bayes Engine"
        return analysis

    prompt = _build_prompt(analysis)

    try:
        if provider == "gemini":
            ai_fields = _call_gemini(api_key, prompt)
            source_label = "Gemini AI + Python Math"
        elif provider == "groq":
            ai_fields = _call_openai_compatible(
                "https://api.groq.com/openai/v1/chat/completions",
                api_key,
                "llama-3.3-70b-versatile",
                prompt,
            )
            source_label = "Groq AI + Python Math"
        else:
            ai_fields = _call_openai_compatible(
                "https://api.openai.com/v1/chat/completions",
                api_key,
                "gpt-4o-mini",
                prompt,
            )
            source_label = "OpenAI + Python Math"

        analysis["agent"]["simple_summary"] = ai_fields["simple_summary"]
        analysis["agent"]["positive_interpretation"] = ai_fields["positive_interpretation"]
        analysis["agent"]["prevalence_explanation"] = ai_fields["prevalence_explanation"]
        analysis["agent"]["explanation_source"] = source_label
    except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError, ValueError, TimeoutError):
        # Never break the diagnostic calculator if the external AI API fails
        analysis["agent"]["explanation_source"] = "Python Bayes Engine (Fallback)"

    return analysis
