# Halden Credit: Complaint Desk Triage

## Situation
Halden needs to route customer complaints to one of eight desks. A misroute delays handling and keeps the customer’s response clock running. I compared a trained text classifier with an LLM router using CFPB complaint narratives.

## What I built
I audited the supplied sample and trained a TF-IDF/logistic-regression router with a fixed, stratified 80/20 split. I logged its parameters, held-out metrics, and confusion matrix to MLflow. I prompted an LLM to choose one desk and evaluated both routers on my learner-specific eval-40.

## Results
| Router | Eval-40 accuracy | Eval-40 macro-F1 | Misroutes per 1,000 |
|---|---:|---:|---:|
| TF-IDF + logistic regression | [fill from outputs/eval40_comparison.csv] | [ ] | [ ] |
| LLM ([provider/model]) | [fill from outputs/eval40_comparison.csv] | [ ] | [ ] |

The majority-desk baseline was [measured accuracy]. This shows why accuracy should be compared with a baseline and read alongside macro-F1. [Add one evidence-based observation about the re-route queue.]

## What I would deploy
I would deploy [router] as [decision-support / other justified choice], with [human review/correction process]. I would reconsider if [specific metric and threshold]. When this router fails, [who is affected and how].

## Risks
[Describe observed failures, the measured guardrail cost if completed, and dataset limitations. Do not claim tests you did not run.]

## What I would monitor
[Describe weekly checks based on your results: per-desk performance, re-routes, data/desk mix, narrative availability, and guardrail or provider failures.]
