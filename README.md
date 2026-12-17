# MediPredict AI — Medical Diagnosis Probability Agent

**Practical 2: Implementation of Bayes' Theorem**  
*Tagline: Smarter Medical Predictions Through Probability*

MediPredict AI is a responsive healthcare & AI web application built with **Python Flask**, **HTML5**, **CSS3**, and **JavaScript**. It calculates the posterior probability of having a disease after receiving a positive diagnostic test result using Bayes' Theorem.

## Project Structure

```text
MediPredict_AI/
├── app.py                  # Flask server & REST API (/api/analyze, /api/health)
├── bayes_agent.py          # Pure Python Bayes' Theorem logic (no math library)
├── requirements.txt        # Python dependencies (Flask)
├── templates/
│   └── index.html          # Main landing page & interactive AI dashboard
├── static/
│   ├── css/
│   │   └── styles.css      # Modern healthcare + AI responsive stylesheet
│   └── js/
│       └── app.js          # Frontend controller & Flask API integration
└── tests/
    └── test_app.py         # Unit & Flask integration tests
```

## How to Run in VS Code (Windows)

1. Open the `MediPredict_AI` folder in **VS Code** (`File` -> `Open Folder...`).
2. Open the integrated terminal (`Ctrl + ~` or `Terminal` -> `New Terminal`).
3. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, or run `.venv\Scripts\python.exe` directly.)*
4. Run the Flask server:
   ```powershell
   python app.py
   ```
5. Open your browser to **http://127.0.0.1:5000**.

## Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

> **Disclaimer:** MediPredict AI is for educational and decision-support demonstration only. It does not provide a confirmed medical diagnosis.
