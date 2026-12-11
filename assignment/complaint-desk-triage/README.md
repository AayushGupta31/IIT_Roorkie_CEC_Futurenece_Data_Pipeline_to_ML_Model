# Halden Credit: Complaint Desk Triage

This project implements the Tier C workflow from the assignment: data audit, a stratified holdout split, a TF-IDF/logistic-regression router tracked in MLflow, an LLM router evaluated on the learner-specific eval-40, and a comparison table.

The CFPB data pack is not included in this repository. Obtain the course-provided `halden_sample.csv` and `eval_pool.csv` and place them in `data/`. The evaluation script reads `eval_pool.csv` and writes only the learner-specific `data/eval40.csv`. Do not inspect or score directly against the full pool.

## Setup

From this directory:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
mkdir -p data
```

Copy `halden_sample.csv` and `eval_pool.csv` from the course pack into `data/`. Set your learner ID:

```bash
export LEARNER_ID="your-course-learner-id"  # Windows PowerShell: $env:LEARNER_ID="..."
```

Create your own API key with a supported OpenAI-compatible provider. Copy `.env.example` to `.env`, then set `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`. Keep `.env` private; never commit keys. For Gemini, Groq, or OpenRouter, use the provider's current OpenAI-compatible base URL and model identifier shown in its documentation. Model names, limits, and endpoint formats can change.

## Run

```bash
python make_eval40.py
python run_classical.py
python run_drift.py
python run_llm.py
python compare.py
```

`make_eval40.py` deterministically samples five examples per desk using a stable hash of `LEARNER_ID`. Run it once per learner ID. `run_classical.py` reports the audit, trains only on the training split, scores the held-out split, logs parameters/metrics/confusion matrix to MLflow, and writes the model to `outputs/`. `run_drift.py` scores the saved classical model and reports desk mix and metrics on `drift_window.csv`. `run_llm.py` sends one request per eval-40 complaint with no automatic retries, stores the prompt and exact raw responses, applies the documented exact-label mapping rule, and logs its results to MLflow. The API request count is printed; count any manual retries against your course limit.

Open the experiment UI in a separate terminal with:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The generated `outputs/`, `mlflow.db*`, and all files in `data/` are ignored by Git to protect course data and personal outputs. After running the work, include the required MLflow evidence and your own results in your submission repository as permitted by your course rules.

## Desk labels and answer mapping

The model and prompt use the eight desk labels from the brief: `Credit reporting`, `Debt collection`, `Cards`, `Bank and transfers`, `Mortgage`, `Student loan`, `Vehicle loan`, and `Other lending`. LLM answers are mapped only after trimming surrounding whitespace and case-folding; the resulting full string must exactly match one label. Anything else is counted as unparseable and incorrect. No fuzzy matching or silent fallback is used.

## Results to complete

The scripts print measured values from your local course files; no results are fabricated in this repository. Add your actual scores and one-page case-study memo after running the workflow. Use the required memo headings: Situation, What I built, Results, What I would deploy, Risks, and What I would monitor. Complete the task gate with your exact original prompt/response, two specific weaknesses, and the corrected prompt/response.

This folder currently implements Tier C only. Complete Tier B and Tier A tasks from the learner brief before claiming those tiers.
