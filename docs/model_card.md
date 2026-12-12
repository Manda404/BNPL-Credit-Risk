# Model card: CatBoost 2026-12-08_222133

> Generated on 2026-12-12 by `make model-card` from the published model. Do not edit by hand: rerun it after every new model.

## Intended use

- Estimates the probability that a BNPL purchase defaults (`application_risk`), at checkout, from what the applicant declares and their credit score.
- Decision: an application is accepted when its PD is under 0.2759. Threshold policy `best_f1`: Threshold maximizing F1 on out-of-fold train predictions (F1=0.6490).
- Used by people: a credit analyst reviews the decision, explanations (SHAP, checked by occlusion) and counterfactuals come with every score, and every agent call is logged in `audit_log`. Campaigns are drafts until a named person approves them.
- Not for: deciding alone without a possible human review and appeal (GDPR art. 22); pricing; any population other than the one below.
- Credit scoring of natural persons is a high-risk use under the EU AI Act (annex III): this card is part of its technical documentation.

## Data

- Development: 9307 applications; test: 1038, split `049a36aebb222597`, scored once.
- Synthetic public dataset, one purchase per customer, six countries; outcomes are known for every applicant, including those a lender would have refused.
- Features: `credit_score`, `monthly_income`, `debt_to_income_ratio`, `purchase_amount`, `age`, `employment_type`. Post-grant fields (`repayment_delay_days`, `missed_payments`, `risk_score`) are excluded as leakage. `location` (country) is not a feature: notebook 04 left it out.

## Performance (test set)

| metric | final test |
|---|---|
| ROC-AUC | 0.7323 |
| PR-AUC | 0.5778 |
| Precision | 0.5032 |
| Recall | 0.9587 |
| F1 score | 0.6600 |
| MCC | 0.3826 |
| Brier score | 0.1988 |
| Log loss | 0.5716 |

Acceptance rate at the threshold: 24.4% of 1038 test applicants.

## Performance by group (fairness audit)

`good_refused_rate`: good payers the model refuses (equal opportunity compares it between groups); `bad_accepted_rate`: defaulters accepted; `acceptance_rate` compares groups for demographic parity; `mean_pd` against `default_rate` shows whether a group's risk is over- or under-stated. Groups under 30 applicants are not compared.

### By age band

| group | n | default_rate | mean_pd | acceptance_rate | good_refused_rate | bad_accepted_rate | auc |
|---|---|---|---|---|---|---|---|
| 18-25 | 194 | 0.505 | 0.443 | 0.108 | 0.792 | 0.010 | 0.707 |
| 26-35 | 244 | 0.377 | 0.394 | 0.246 | 0.651 | 0.076 | 0.700 |
| 36-50 | 368 | 0.361 | 0.379 | 0.277 | 0.587 | 0.038 | 0.734 |
| 51-65 | 232 | 0.384 | 0.371 | 0.302 | 0.538 | 0.045 | 0.773 |

Largest gaps: acceptance 0.193, good payers refused 0.253, AUC 0.073; worst calibration 0.062.

### By country

| group | n | default_rate | mean_pd | acceptance_rate | good_refused_rate | bad_accepted_rate | auc |
|---|---|---|---|---|---|---|---|
| Australia | 170 | 0.453 | 0.407 | 0.218 | 0.634 | 0.039 | 0.748 |
| Canada | 191 | 0.382 | 0.412 | 0.194 | 0.720 | 0.055 | 0.675 |
| Germany | 191 | 0.403 | 0.392 | 0.251 | 0.596 | 0.026 | 0.771 |
| India | 166 | 0.319 | 0.367 | 0.301 | 0.584 | 0.057 | 0.728 |
| UK | 160 | 0.438 | 0.394 | 0.256 | 0.578 | 0.043 | 0.739 |
| USA | 160 | 0.388 | 0.380 | 0.250 | 0.612 | 0.032 | 0.720 |

Largest gaps: acceptance 0.107, good payers refused 0.143, AUC 0.096; worst calibration 0.048.

### By employment

| group | n | default_rate | mean_pd | acceptance_rate | good_refused_rate | bad_accepted_rate | auc |
|---|---|---|---|---|---|---|---|
| Salaried | 267 | 0.345 | 0.338 | 0.393 | 0.429 | 0.054 | 0.811 |
| Self-Employed | 275 | 0.287 | 0.275 | 0.535 | 0.311 | 0.152 | 0.813 |
| Student | 242 | 0.504 | 0.490 | 0.004 | 0.992 | 0.000 | 0.582 |
| Unemployed | 254 | 0.469 | 0.485 | 0.000 | 1.000 | 0.000 | 0.619 |

Largest gaps: acceptance 0.535, good payers refused 0.689, AUC 0.232; worst calibration 0.017.

## Decision on `age` and `location`

The same learner refitted without `age`, compared on the test set under the expected-profit policy of notebook 07:

| model | auc | profit | acceptance_rate |
|---|---|---|---|
| with | 0.732 | 47,332.995 | 0.165 |
| without age | 0.731 | 47,408.828 | 0.169 |

AUC without minus with `age`, 90 % paired bootstrap interval: [-0.0064, 0.0042].

Good payers refused, by age band (expected-profit policy):

| group | with | without age |
|---|---|---|
| 18-25 | 0.854 | 0.844 |
| 26-35 | 0.757 | 0.763 |
| 36-50 | 0.698 | 0.689 |
| 51-65 | 0.699 | 0.685 |

Reading and decision: docs/agent/decisions.md, D33.

## Selection bias

From notebook 11, on a SIMULATED past policy (this dataset knows every outcome, so the outcomes a lender never sees can be hidden on purpose). `judgement` is how much the past decision used information the model does not see; losses are against an oracle trained on every outcome, on the test set, averaged over seeds.

| judgement | method | auc_mean | auc_loss_mean | calibration_gap_mean | profit_loss_mean |
|---|---|---|---|---|---|
| 0.000 | oracle | 0.733 | 0.000 | -0.005 | 0.000 |
| 0.000 | accepted_only | 0.705 | 0.028 | -0.000 | -640.578 |
| 0.000 | reweighting | 0.700 | 0.032 | 0.004 | -1,350.602 |
| 0.000 | hard_cutoff | 0.670 | 0.062 | 0.122 | 32,007.383 |
| 0.000 | fuzzy | 0.705 | 0.028 | -0.001 | -2,542.910 |
| 0.000 | test_cell | 0.694 | 0.039 | -0.020 | 5,181.201 |
| 0.100 | oracle | 0.733 | 0.000 | -0.005 | 0.000 |
| 0.100 | accepted_only | 0.692 | 0.041 | -0.165 | 5,766.220 |
| 0.100 | reweighting | 0.574 | 0.159 | -0.214 | 344,367.962 |
| 0.100 | hard_cutoff | 0.494 | 0.239 | -0.246 | 436,537.771 |
| 0.100 | fuzzy | 0.690 | 0.043 | -0.167 | 4,856.369 |
| 0.100 | test_cell | 0.686 | 0.047 | -0.019 | 6,695.329 |
| 0.250 | oracle | 0.733 | 0.000 | -0.005 | 0.000 |
| 0.250 | accepted_only | 0.558 | 0.175 | -0.225 | 385,763.952 |
| 0.250 | reweighting | 0.498 | 0.235 | -0.248 | 436,924.719 |
| 0.250 | hard_cutoff | 0.488 | 0.245 | -0.259 | 458,544.502 |
| 0.250 | fuzzy | 0.565 | 0.168 | -0.226 | 382,466.711 |
| 0.250 | test_cell | 0.684 | 0.048 | -0.023 | 6,706.508 |
| 0.500 | oracle | 0.733 | 0.000 | -0.005 | 0.000 |
| 0.500 | accepted_only | 0.518 | 0.215 | -0.252 | 434,230.803 |
| 0.500 | reweighting | 0.500 | 0.233 | -0.264 | 448,485.501 |
| 0.500 | hard_cutoff | 0.485 | 0.247 | -0.273 | 469,880.513 |
| 0.500 | fuzzy | 0.521 | 0.212 | -0.254 | 437,353.203 |
| 0.500 | test_cell | 0.689 | 0.044 | -0.020 | 8,978.872 |

## Limits

- The PD ranks applicants moderately well (test AUC above); a refusal is a probability, never a certainty: 50% of the refused test applicants would have repaid.
- Students and the unemployed are almost never accepted, whatever their age: `employment_type` carries much of the risk.
- The young are refused more even without `age`: they have lower credit scores and incomes in this data, and default more. Mean by age band:

| age band | credit_score | monthly_income |
|---|---|---|
| 18-25 | 417 | 27,857 |
| 26-35 | 446 | 34,925 |
| 36-50 | 463 | 37,720 |
| 51-65 | 481 | 42,144 |

- Trained on applicants whose outcome is known. Once a model decides, only granted loans get an outcome: retraining on them biases the next model (selection bias). Keep a small random test cell of normally refused applicants.
- Synthetic data: the figures describe this dataset, not a real lender.

## Retraining and monitoring

- Monitoring (`make db-monitor`): drift and observed default rate of matured loans against the predicted PD.
- Retrain when monitoring alerts, or when the population changes (new country, product, channel); publish only through notebooks 04-06, then rerun `make model-card` and read the fairness section again before approving.
