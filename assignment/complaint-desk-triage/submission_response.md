# Halden Credit: Complaint Desk Triage

> **Submission status: incomplete draft.** This project contains the Tier C implementation, but the course data, learner ID, and provider credentials were not available when this response was prepared. Do not submit the Results or Task Gate sections as completed until you replace the marked fields with outputs from your own run. No scores or model responses have been invented.

**GitHub repository:** [IIT_Roorkie_CEC_Futurenece_Data_Pipeline_to_ML_Model](https://github.com/AayushGupta31/IIT_Roorkie_CEC_Futurenece_Data_Pipeline_to_ML_Model)

**Project folder and branch:** [Complaint Desk Triage on `assignment/complaint-desk-triage`](https://github.com/AayushGupta31/IIT_Roorkie_CEC_Futurenece_Data_Pipeline_to_ML_Model/tree/assignment/complaint-desk-triage/assignment/complaint-desk-triage)

## Situation

Halden Credit needs to route each customer complaint to the appropriate service desk. A wrong route can delay resolution and keep the customer's response clock running. The project compares a conventional text classifier with an LLM-based router, using the course-provided complaint data and a learner-specific evaluation sample.

## What I built

The Tier C project provides:

- A data audit for desk distribution, majority-class accuracy, narrative lengths, masked-token share, and repeated first-60-character openings.
- A TF-IDF and logistic-regression classifier using word unigrams and bigrams, a stratified 80/20 holdout split, and random seed 42.
- A deterministic eval-40 builder that selects five examples per desk using the learner ID.
- An OpenAI-compatible LLM router that makes one request per eval-40 row, records raw responses, and accepts only a complete desk label after trimming whitespace and case-folding.
- Accuracy, macro-F1, misroutes per 1,000, confusion-matrix, and MLflow logging for the implemented runs.

The code is in the project folder linked above. Setup and commands are in [`README.md`](README.md). The provided implementation covers Tier C only; it does not claim completion of Tiers A or B.

## Results

**Results are not yet measured.** The required `halden_sample.csv`, `eval_pool.csv`, learner ID, and LLM provider configuration were not present, so neither router was run on assignment data. Fill this table from `outputs/` after running the project:

| Measure | Classical router | LLM router |
|---|---:|---:|
| Evaluation set | Held-out 20% split | Learner-specific eval-40 |
| Accuracy | `[fill from run output]` | `[fill from run output]` |
| Macro-F1 | `[fill from run output]` | `[fill from run output]` |
| Misroutes per 1,000 | `[fill from run output]` | `[fill from run output]` |
| Unparseable LLM answers | Not applicable | `[fill from run output]` |
| Majority-desk baseline accuracy | `[fill from data audit]` | N/A |

Add a short, evidence-based interpretation of the results and confusion matrix here after running the workflow. Do not infer a winner from unmeasured results.

## What I would deploy

I cannot select a winning router without the measured holdout and eval-40 results. As a provisional approach, I would run the chosen candidate in shadow mode or decision support with human review, not autonomous routing. I would consider production routing only after validating per-desk performance, reviewing errors with operational staff, and setting an agreed performance threshold and fallback process.

## Risks

- The dataset may be imbalanced, and overall accuracy can hide weak performance on less frequent desks.
- The LLM may return explanations, punctuation, or an invalid label; the implemented exact-match rule counts such responses as unparseable rather than guessing.
- Customer narratives may contain sensitive information or instructions that should not influence the routing task.
- Provider outages, changes in model behavior, latency, or API cost could affect operations.
- Historical complaints may not represent future product mix or language, so performance may drift.
- No empirical error patterns or measured guardrail costs are available until the course data and provider run are evaluated.

## What I would monitor

After deployment, I would track per-desk precision/recall or equivalent error rates, macro-F1, confusion patterns, human corrections and reroutes, unparseable LLM responses, provider failures and latency, and API cost. I would also monitor incoming desk/product mix, narrative availability and length, and changes in input data. I would review these measures regularly against agreed thresholds and route low-confidence or invalid outputs to human review.

## Task gate: exact prompt and response

This gate is **not completed** because no provider call was made and no raw model response is available. The project records exact prompts and raw responses in `outputs/llm_eval40_answers.csv` when run. Paste the actual original task-gate prompt and its raw response here:

**Original prompt:** `[paste the exact prompt you submitted]`

**Original response:** `[paste the exact unedited model response]`

**Two specific weaknesses found in that response:**

1. `[describe a concrete weakness in the actual response]`
2. `[describe a second concrete weakness in the actual response]`

**Corrected prompt:** `[paste the revised prompt you submitted]`

**Corrected response:** `[paste the exact unedited response to the revised prompt]`

Do not treat the routing prompt template in `run_llm.py` as the task-gate prompt unless it is in fact the prompt used for your required gate. Keep provider keys and other secrets out of this submission.
