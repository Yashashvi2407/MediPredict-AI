/**
 * MediPredict AI — Frontend Controller
 * Handles navigation, form validation, communication with the Python Flask
 * `/api/analyze` backend, visual probability bar animation, and FAQ accordion.
 */

document.addEventListener("DOMContentLoaded", () => {
  // Navigation elements
  const navToggle = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");
  const startDiagnosisBtn = document.getElementById("startDiagnosisBtn");

  // Dashboard form & input elements
  const form = document.getElementById("diagnosisForm");
  const sensitivityInput = document.getElementById("sensitivityInput");
  const specificityInput = document.getElementById("specificityInput");
  const prevalenceInput = document.getElementById("prevalenceInput");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const resetBtn = document.getElementById("resetBtn");
  const presetButtons = document.querySelectorAll(".preset-btn");
  const errorBox = document.getElementById("errorBox");
  const backendStatus = document.getElementById("backendStatus");

  // Output display elements
  const emptyState = document.getElementById("emptyState");
  const resultsContent = document.getElementById("resultsContent");
  const likelihoodBadge = document.getElementById("likelihoodBadge");
  const posteriorPctValue = document.getElementById("posteriorPctValue");
  const posteriorDecValue = document.getElementById("posteriorDecValue");
  const probabilityBar = document.getElementById("probabilityBar");
  const simpleSummaryText = document.getElementById("simpleSummaryText");
  const positiveInterpretationText = document.getElementById("positiveInterpretationText");
  const prevalenceExplanationText = document.getElementById("prevalenceExplanationText");
  const disclaimerText = document.getElementById("disclaimerText");

  // Intermediate math breakdown elements
  const calcDecimals = document.getElementById("calcDecimals");
  const calcTruePos = document.getElementById("calcTruePos");
  const calcFalsePos = document.getElementById("calcFalsePos");
  const calcTotalPos = document.getElementById("calcTotalPos");
  const calcPosterior = document.getElementById("calcPosterior");

  // ------------------------------------------------------------------------
  // 1. Mobile Navigation Toggle
  // ------------------------------------------------------------------------
  if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => {
      const isOpen = navLinks.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(isOpen));
    });

    navLinks.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        navLinks.classList.remove("open");
        navToggle.setAttribute("aria-expanded", "false");
      });
    });
  }

  // Smooth focus when clicking "Start Diagnosis"
  if (startDiagnosisBtn) {
    startDiagnosisBtn.addEventListener("click", () => {
      setTimeout(() => {
        sensitivityInput.focus();
      }, 450);
    });
  }

  // ------------------------------------------------------------------------
  // 2. Quick Health Check against Python Flask Backend
  // ------------------------------------------------------------------------
  fetch("/api/health")
    .then((res) => res.json())
    .then((data) => {
      if (data.status === "ok" && backendStatus) {
        const providerMap = {
          gemini: "Python + Gemini AI Connected",
          openai: "Python + OpenAI Connected",
          groq: "Python + Groq AI Connected",
          local_python: "Python Flask Connected",
        };
        const label = providerMap[data.ai_provider] || "Python Flask Connected";
        backendStatus.innerHTML = `<span class="dot"></span> ${label}`;
      }
    })
    .catch(() => {
      if (backendStatus) {
        backendStatus.innerHTML = '<span class="dot" style="background:#ef4444"></span> Backend Offline';
      }
    });

  // ------------------------------------------------------------------------
  // 3. Preset Scenario Buttons & Reset Button
  // ------------------------------------------------------------------------
  presetButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      sensitivityInput.value = btn.dataset.sens;
      specificityInput.value = btn.dataset.spec;
      prevalenceInput.value = btn.dataset.prev;
      hideError();
      analyzeDiagnosticParameters();
    });
  });

  resetBtn.addEventListener("click", () => {
    sensitivityInput.value = "";
    specificityInput.value = "";
    prevalenceInput.value = "";
    hideError();
    resultsContent.hidden = true;
    emptyState.hidden = false;
    likelihoodBadge.textContent = "Awaiting Analysis";
    likelihoodBadge.className = "likelihood-badge neutral";
    probabilityBar.style.width = "0%";
    sensitivityInput.focus();
  });

  // ------------------------------------------------------------------------
  // 4. Form Submission & Python Backend Integration
  // ------------------------------------------------------------------------
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    analyzeDiagnosticParameters();
  });

  function showError(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
  }

  function hideError() {
    errorBox.textContent = "";
    errorBox.hidden = true;
  }

  function setLoadingState(isLoading) {
    const btnText = analyzeBtn.querySelector(".btn-text");
    const btnSpinner = analyzeBtn.querySelector(".btn-spinner");
    analyzeBtn.disabled = isLoading;
    if (isLoading) {
      btnText.textContent = "Analyzing...";
      btnSpinner.hidden = false;
    } else {
      btnText.textContent = "Analyze Results";
      btnSpinner.hidden = true;
    }
  }

  function validateClientInput(rawVal, label) {
    const trimmed = String(rawVal).trim();
    if (trimmed === "") {
      return `Please enter a value for ${label}.`;
    }
    const num = Number(trimmed);
    if (!Number.isFinite(num)) {
      return `${label} must be a valid number.`;
    }
    if (num < 0 || num > 100) {
      return `${label} must be between 0 and 100.`;
    }
    return null;
  }

  async function analyzeDiagnosticParameters() {
    hideError();

    // Quick client-side pre-validation (backend also enforces full validation)
    const validationErrors = [
      validateClientInput(sensitivityInput.value, "Sensitivity (%)"),
      validateClientInput(specificityInput.value, "Specificity (%)"),
      validateClientInput(prevalenceInput.value, "Disease Prevalence (%)"),
    ].filter(Boolean);

    if (validationErrors.length > 0) {
      showError(validationErrors[0]);
      return;
    }

    setLoadingState(true);

    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sensitivity: sensitivityInput.value,
          specificity: specificityInput.value,
          prevalence: prevalenceInput.value,
        }),
      });

      const data = await response.json();

      if (!response.ok || !data.success) {
        showError(data.error || "Unable to analyze the provided inputs.");
        return;
      }

      renderDiagnosisResults(data);
    } catch (err) {
      showError(
        "Could not connect to the Python Flask backend. Ensure the server is running and try again."
      );
    } finally {
      setLoadingState(false);
    }
  }

  function renderDiagnosisResults(data) {
    const { calculations, agent } = data;
    const dec = calculations.decimals;

    // Reveal results card
    emptyState.hidden = true;
    resultsContent.hidden = false;

    // Update likelihood badge styling
    likelihoodBadge.textContent = agent.likelihood_label;
    likelihoodBadge.className = `likelihood-badge ${agent.likelihood_tier}`;

    // Update probability headline & progress bar
    const pct = calculations.posterior_pct;
    posteriorPctValue.textContent = `${pct.toFixed(2)}%`;
    posteriorDecValue.textContent = `(${calculations.posterior_decimal.toFixed(4)})`;

    // Color progress bar smoothly by risk tier
    if (pct >= 70) {
      probabilityBar.style.background = "linear-gradient(90deg, #f97316, #dc2626)";
    } else if (pct >= 50) {
      probabilityBar.style.background = "linear-gradient(90deg, #0ea5e9, #f59e0b)";
    } else {
      probabilityBar.style.background = "linear-gradient(90deg, #06b6d4, #0284c7)";
    }

    // Trigger smooth CSS width transition on next frame
    requestAnimationFrame(() => {
      probabilityBar.style.width = `${Math.min(100, Math.max(0, pct))}%`;
    });

    // Populate AI Agent explanations
    simpleSummaryText.textContent = agent.simple_summary;
    positiveInterpretationText.textContent = agent.positive_interpretation;
    prevalenceExplanationText.textContent = agent.prevalence_explanation;
    disclaimerText.textContent = agent.disclaimer;

    // Populate step-by-step intermediate calculations
    calcDecimals.textContent =
      `Sens = ${dec.sensitivity} | Spec = ${dec.specificity} | Prev = ${dec.prevalence}`;

    calcTruePos.textContent =
      `${dec.sensitivity} × ${dec.prevalence} = ${calculations.true_positive}`;

    calcFalsePos.textContent =
      `(1 − ${dec.specificity}) × (1 − ${dec.prevalence}) = ${dec.false_positive_rate} × ${dec.healthy_rate} = ${calculations.false_positive}`;

    calcTotalPos.textContent =
      `${calculations.true_positive} + ${calculations.false_positive} = ${calculations.total_positive}`;

    calcPosterior.textContent =
      `${calculations.true_positive} ÷ ${calculations.total_positive} = ${calculations.posterior_decimal} → ${pct.toFixed(2)}%`;
  }

  // ------------------------------------------------------------------------
  // 5. FAQ Accordion Interactions
  // ------------------------------------------------------------------------
  const faqItems = document.querySelectorAll(".faq-item");

  faqItems.forEach((item) => {
    const questionBtn = item.querySelector(".faq-question");
    const answerBox = item.querySelector(".faq-answer");

    questionBtn.addEventListener("click", () => {
      const isCurrentlyOpen = item.classList.contains("open");

      // Close other open FAQ items for a clean accordion feel
      faqItems.forEach((other) => {
        other.classList.remove("open");
        other.querySelector(".faq-question").setAttribute("aria-expanded", "false");
        other.querySelector(".faq-answer").style.maxHeight = null;
      });

      if (!isCurrentlyOpen) {
        item.classList.add("open");
        questionBtn.setAttribute("aria-expanded", "true");
        answerBox.style.maxHeight = `${answerBox.scrollHeight}px`;
      }
    });
  });
});
