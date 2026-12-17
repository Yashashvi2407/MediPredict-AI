"""
MediPredict AI — Bayes' Theorem Medical Diagnosis Engine
--------------------------------------------------------
Implements the exact probabilistic reasoning logic for Practical 2
(Bayes' Theorem) using pure Python arithmetic.

IMPORTANT: Does NOT import or use Python's `math` library.
"""


def parse_and_validate_percentage(raw_value, field_name):
    """
    Parse a user-supplied percentage and validate that it is a finite
    number between 0 and 100 (inclusive).

    Args:
        raw_value: Input value (string, int, or float) from the request payload.
        field_name (str): Human-readable name for clear error messages.

    Returns:
        float: Validated percentage value in [0.0, 100.0].

    Raises:
        ValueError: If input is missing, boolean, non-numeric, non-finite, or out of range.
    """
    # Reject missing values or booleans (in Python, isinstance(True, (int, float)) is True)
    if raw_value is None or isinstance(raw_value, bool):
        raise ValueError(f"{field_name} is required and must be a number between 0 and 100.")

    if isinstance(raw_value, str):
        cleaned = raw_value.strip()
        if cleaned == "":
            raise ValueError(f"Please enter a value for {field_name}.")
        try:
            value = float(cleaned)
        except ValueError:
            raise ValueError(f"{field_name} must be a valid number (for example, 90 or 95.5).")
    elif isinstance(raw_value, (int, float)):
        value = float(raw_value)
    else:
        raise ValueError(f"{field_name} must be a number between 0 and 100.")

    # Check for NaN or Infinity without using the `math` module
    if value != value or value == float("inf") or value == float("-inf"):
        raise ValueError(f"{field_name} must be a finite number between 0 and 100.")

    # Enforce strict [0, 100] percentage bounds
    if value < 0.0 or value > 100.0:
        raise ValueError(f"{field_name} must be between 0 and 100 (received {value}).")

    return value


def run_bayes_diagnosis(sensitivity_pct, specificity_pct, prevalence_pct):
    """
    Calculate the posterior probability P(Disease | Positive Test) using Bayes' Theorem,
    and generate an AI agent natural-language interpretation.

    Formulas:
        True Positive  = Sensitivity * Prevalence
        False Positive = (1 - Specificity) * (1 - Prevalence)
        Posterior Prob = True Positive / (True Positive + False Positive)

    Args:
        sensitivity_pct (float): Sensitivity percentage (0-100).
        specificity_pct (float): Specificity percentage (0-100).
        prevalence_pct (float): Disease prevalence percentage (0-100).

    Returns:
        dict: Complete intermediate calculations, final rounded percentage,
              natural-frequency intuition, and agent explanation fields.

    Raises:
        ZeroDivisionError: When True Positive + False Positive equals 0.
    """
    # 1. Convert percentage inputs (0-100) into decimals (0.0-1.0)
    sensitivity = sensitivity_pct / 100.0
    specificity = specificity_pct / 100.0
    prevalence = prevalence_pct / 100.0

    # Complementary rates used in Bayes' Theorem
    false_positive_rate = 1.0 - specificity
    healthy_rate = 1.0 - prevalence

    # 2. Compute joint probabilities
    true_positive = sensitivity * prevalence
    false_positive = false_positive_rate * healthy_rate
    total_positive = true_positive + false_positive

    # 3. Guard against division by zero
    if total_positive == 0.0:
        raise ZeroDivisionError(
            "Division by zero: True Positive + False Positive equals 0. "
            "Under these parameters, a positive test result is mathematically impossible "
            "(for example, 0% disease prevalence with 100% specificity, or 0% sensitivity with 100% prevalence)."
        )

    # 4. Compute posterior probability and round final percentage to 2 decimal places
    posterior_decimal = true_positive / total_positive
    posterior_pct = round(posterior_decimal * 100.0, 2)

    # 5. Build structured intermediate steps for transparent display
    calculations = {
        "inputs_pct": {
            "sensitivity": round(sensitivity_pct, 4),
            "specificity": round(specificity_pct, 4),
            "prevalence": round(prevalence_pct, 4),
        },
        "decimals": {
            "sensitivity": round(sensitivity, 6),
            "specificity": round(specificity, 6),
            "prevalence": round(prevalence, 6),
            "false_positive_rate": round(false_positive_rate, 6),
            "healthy_rate": round(healthy_rate, 6),
        },
        "true_positive": round(true_positive, 6),
        "false_positive": round(false_positive, 6),
        "total_positive": round(total_positive, 6),
        "posterior_decimal": round(posterior_decimal, 6),
        "posterior_pct": posterior_pct,
    }

    # Natural frequency breakdown per 1,000 people for intuitive understanding
    cohort_size = 1000
    expected_tp_count = round(true_positive * cohort_size, 1)
    expected_fp_count = round(false_positive * cohort_size, 1)
    expected_total_pos_count = round(total_positive * cohort_size, 1)

    cohort_breakdown = {
        "cohort_size": cohort_size,
        "true_positives_per_1000": expected_tp_count,
        "false_positives_per_1000": expected_fp_count,
        "total_positives_per_1000": expected_total_pos_count,
    }

    # 6. Generate natural-language AI Agent explanation
    agent_insights = _build_agent_explanation(
        posterior_pct=posterior_pct,
        sensitivity_pct=sensitivity_pct,
        specificity_pct=specificity_pct,
        prevalence_pct=prevalence_pct,
        true_positive=true_positive,
        false_positive=false_positive,
        cohort_breakdown=cohort_breakdown,
    )

    return {
        "calculations": calculations,
        "cohort_breakdown": cohort_breakdown,
        "agent": agent_insights,
    }


def _build_agent_explanation(
    posterior_pct,
    sensitivity_pct,
    specificity_pct,
    prevalence_pct,
    true_positive,
    false_positive,
    cohort_breakdown,
):
    """
    Construct clear, non-alarmist, educational explanations of the Bayes' Theorem
    output without presenting it as a confirmed medical diagnosis.
    """
    # Classify likelihood level clearly
    if posterior_pct >= 70.0:
        likelihood_label = "High Probability"
        likelihood_tier = "high"
    elif posterior_pct >= 50.0:
        likelihood_label = "Moderately High Probability"
        likelihood_tier = "moderate-high"
    elif posterior_pct >= 20.0:
        likelihood_label = "Low-to-Moderate Probability"
        likelihood_tier = "moderate-low"
    else:
        likelihood_label = "Low Probability"
        likelihood_tier = "low"

    false_alarm_pct = round(100.0 - posterior_pct, 2)

    # Simple English summary
    if posterior_pct >= 50.0:
        simple_summary = (
            f"Based on your inputs, a positive test result corresponds to a {posterior_pct:.2f}% "
            f"chance that the disease is actually present ({likelihood_label}). "
            f"This means True Positives outweigh False Positives, though roughly {false_alarm_pct:.2f}% "
            f"of positive results in this scenario are still false alarms."
        )
    else:
        simple_summary = (
            f"Even after a positive test result, the probability that the person actually has the "
            f"disease is {posterior_pct:.2f}% ({likelihood_label}). That means about {false_alarm_pct:.2f}% "
            f"of positive test results under these conditions are false positives."
        )

    # Interpretation of the positive test result
    tp_1000 = cohort_breakdown["true_positives_per_1000"]
    fp_1000 = cohort_breakdown["false_positives_per_1000"]
    tot_1000 = cohort_breakdown["total_positives_per_1000"]

    positive_interpretation = (
        f"In a group of 1,000 people with a {prevalence_pct:.2f}% disease prevalence, "
        f"about {tot_1000} people would test positive overall: {tp_1000} would be True Positives "
        f"(correctly detected disease) and {fp_1000} would be False Positives (healthy individuals "
        f"incorrectly flagged). Dividing {tp_1000} by {tot_1000} gives {posterior_pct:.2f}%."
    )

    # Why disease prevalence matters
    if prevalence_pct < 5.0:
        prevalence_explanation = (
            f"Disease prevalence ({prevalence_pct:.2f}%) is very low, meaning the healthy population "
            f"is much larger than the affected population. Even a small false-positive rate "
            f"({round(100.0 - specificity_pct, 2):.2f}% from {specificity_pct:.2f}% specificity) "
            f"applied to a large healthy group creates a substantial number of false positives, "
            f"pulling the posterior probability down."
        )
    elif prevalence_pct <= 25.0:
        prevalence_explanation = (
            f"Disease prevalence ({prevalence_pct:.2f}%) acts as the starting 'base rate' before testing. "
            f"At this moderate prevalence, True Positives ({round(true_positive * 100, 2):.2f}% of the population) "
            f"and False Positives ({round(false_positive * 100, 2):.2f}% of the population) both strongly "
            f"shape the final probability—showing why test accuracy alone never tells the whole story."
        )
    else:
        prevalence_explanation = (
            f"Because the disease prevalence ({prevalence_pct:.2f}%) is relatively high, a large share "
            f"of the population starts with the condition. Combined with {sensitivity_pct:.2f}% sensitivity, "
            f"this boosts True Positives relative to False Positives, resulting in a higher post-test probability."
        )

    # Next-step educational recommendation (strictly non-diagnostic)
    disclaimer = (
        "Medical Disclaimer: This probabilistic estimate is for educational and decision-support "
        "demonstration only. It is NOT a confirmed medical diagnosis. Always consult a qualified "
        "healthcare professional and consider confirmatory testing and clinical evaluation."
    )

    return {
        "likelihood_label": likelihood_label,
        "likelihood_tier": likelihood_tier,
        "simple_summary": simple_summary,
        "positive_interpretation": positive_interpretation,
        "prevalence_explanation": prevalence_explanation,
        "disclaimer": disclaimer,
    }
