# Halden Credit: Complaint Desk Triage — Submission Results

**GitHub repository:** [IIT_Roorkie_CEC_Futurenece_Data_Pipeline_to_ML_Model](https://github.com/AayushGupta31/IIT_Roorkie_CEC_Futurenece_Data_Pipeline_to_ML_Model)
**Project folder:** [`assignment/complaint-desk-triage`](https://github.com/AayushGupta31/IIT_Roorkie_CEC_Futurenece_Data_Pipeline_to_ML_Model/tree/assignment/complaint-desk-triage/assignment/complaint-desk-triage)
**Completed locally:** Tier C classical data audit and model evaluation, plus a later-period drift evaluation.
**Not completed:** Learner-specific eval-40, LLM comparison, and exact-prompt task gate. The supplied ZIP contains the data files, but no provider run or API credentials; no learner ID was configured. This response does not invent these results.

## Situation

Halden Credit needs to route complaints to one of eight service desks. Misrouting can delay resolution. I evaluated a TF-IDF/logistic-regression classifier on a fixed stratified holdout from the supplied 20,000-row sample and separately on the supplied 2,000-row later-period drift window.

## What I built

- Audited desk mix, majority-class accuracy, narrative length, masked-token share, and repeated first-60-character openings.
- Trained a TF-IDF word unigram/bigram and logistic-regression pipeline with a stratified 80/20 split and seed 42.
- Logged parameters, metrics, confusion matrix, and model artifact to local MLflow (SQLite).
- Scored the saved classifier on the later-period drift window.
- Added scripts for learner-specific eval-40 generation, OpenAI-compatible LLM evaluation, and router comparison. Those LLM-dependent steps were not run.

## Results

| Evaluation | Rows | Majority baseline | Accuracy | Macro-F1 | Misroutes per 1,000 |
|---|---:|---:|---:|---:|---:|
| Stratified holdout (20%) | 4,000 | 60.43% | 85.43% | 0.6790 | 145.75 |
| Later-period drift window | 2,000 | 53.55% | 81.65% | 0.6358 | 183.50 |
| Learner-specific eval-40 / LLM | — | — | Not run | Not run | Not run |

The source sample has 20,000 rows. Credit reporting is 60.43% of it; median narrative length is 790 characters, the 99th percentile is 4,826 characters, 84.95% of narratives contain `XXXX`, and 5,174 rows have a repeated first-60-character opening.

Holdout recall was 96.6% for Credit reporting, 58.0% for Debt collection, 73.1% for Cards, 88.6% for Bank and transfers, 69.2% for Mortgage, 78.0% for Student loan, 29.3% for Vehicle loan, and 10.2% for Other lending. The most frequent confusion was Debt collection routed as Credit reporting (160 complaints); Vehicle loan and Other lending are also weak. The later-period window has a lower Credit reporting share (53.55%) and higher Bank and transfers share (14.40%) than the source sample (9.86%). Accuracy fell by 3.78 percentage points and macro-F1 by 0.0432 from holdout to drift window.

The measured holdout accuracy (85.43%) and macro-F1 (0.6790) are below the faculty notes’ calibration values (86.2% and 0.698); those reference values are not substituted for this run’s results. The local classical MLflow run ID is `dda7f2a9d9a240cd8365c1e74e30565c`. Generated data, model, and MLflow database are local and excluded from Git.

## What I would deploy

I would not deploy this model for autonomous routing. I would begin with shadow mode or decision support plus human review, especially for Vehicle loan and Other lending. I would reconsider after improving and validating each desk’s recall and macro-F1 on an appropriately sampled evaluation set.

## Risks

Class imbalance makes aggregate accuracy conceal poor minority-desk performance. Masked narratives and repeated openings may limit generalization. Later-period performance is lower than holdout performance, and the observed desk mix has shifted. Provider outages, invalid LLM labels, latency, cost, and model behavior changes remain untested because no LLM request was made.

## What I would monitor

Track per-desk precision/recall, macro-F1, confusion patterns, human corrections and reroutes, incoming desk mix, narrative availability/masking, provider errors and latency, and API cost. Review drift-window performance regularly and send uncertain or underperforming cases to human review.

## Task gate: exact prompt and response

**Status: not completed.** The required original prompt, raw model response, two response-specific weaknesses, corrected prompt, and corrected raw response are not present in the supplied archive. No provider request was made, so I cannot truthfully fill these fields. Do not treat the routing prompt template as evidence for this separate task gate. Complete the gate with the actual prompt and unedited provider responses before submitting if it is required for your course tier.

## Remaining before a full Tier C submission

Set the exact course learner ID and configure a provider key locally in `.env` (do not commit or paste the key). Then run `make_eval40.py`, `run_llm.py`, and `compare.py`; save the actual prompt-gate inputs and raw responses required by the brief. The current implementation does not claim Tier A or Tier B completion.
