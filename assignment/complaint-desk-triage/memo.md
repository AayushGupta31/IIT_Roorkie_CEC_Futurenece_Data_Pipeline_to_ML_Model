# Halden Credit: Complaint Desk Triage

## Situation
Halden Credit needs to route customer complaints to the right service desk. A wrong route can delay resolution. I trained a text classifier on the supplied 20,000-row sample and tested it on a stratified holdout; I also evaluated it on the supplied later-period drift window.

## What I built
I audited the data, then trained a TF-IDF word-unigram/bigram and logistic-regression pipeline using a stratified 80/20 split (seed 42). I logged the model, parameters, metrics, and confusion matrix to local MLflow. I evaluated the classifier on the learner-specific eval-40; the LLM evaluation was not run because no provider credentials were configured.

## Results
The most common desk was Credit reporting (60.43%); the majority-class baseline was 60.43%. Holdout accuracy was 85.43%, macro-F1 was 0.679, and there were 145.75 misroutes per 1,000. Performance was uneven: recall was 96.6% for Credit reporting but 29.3% for Vehicle loan and 10.2% for Other lending. The largest error was Debt collection routed to Credit reporting (160 cases). On the balanced, learner-specific eval-40, the classifier achieved 50% accuracy and 0.446 macro-F1 (20 of 40 correct); this small balanced set differs from the holdout distribution.

On the 2,000-row later-period window, accuracy was 81.65%, macro-F1 was 0.636, and misroutes were 183.5 per 1,000. The Credit reporting share fell from 60.43% in the training sample to 53.55% in the drift window, while Bank and transfers rose from 9.86% to 14.40%. This is evidence of a distribution and performance shift, not proof of its cause.

## What I would deploy
I would not use this model for autonomous routing yet. I would run it in shadow mode or decision support with human review, prioritizing Vehicle loan and Other lending errors. I would reconsider only after improving and validating per-desk performance on a representative, learner-specific evaluation set.

## Risks
The class imbalance makes overall accuracy look stronger than minority-desk performance. Narratives are highly masked (84.95% contain `XXXX`) and 5,174 rows share a repeated first-60-character opening, so template language may influence results. The later-period results are worse than the holdout. The LLM comparison and task-gate prompt exercise remain unmeasured; no provider outputs are claimed.

## What I would monitor
I would track per-desk precision/recall, macro-F1, reroutes and human corrections, desk mix, missing or masked narrative rates, and the same measures on later-period data. I would set review thresholds with operations and route uncertain or low-performing desk predictions to a person.
