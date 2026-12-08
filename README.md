<h1 align="center">BNPL Credit Risk</h1>

**Helping Buy Now, Pay Later teams assess repayment risk at checkout and balance credit losses with access to installment payments.**

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue)](pyproject.toml)
[![Poetry](https://img.shields.io/badge/Dependencies-Poetry-blue)](poetry.lock)
[![FastAPI](https://img.shields.io/badge/Serving-FastAPI-009688)](src/bnpl_credit_risk/api/)
[![MLflow](https://img.shields.io/badge/Tracking-MLflow-0194E2)](src/bnpl_credit_risk/tracking/)
[![CI](https://github.com/Manda404/BNPL-Credit-Risk/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

## Business problem

Buy Now, Pay Later lets customers purchase today and repay in installments. For the provider, each application creates a trade-off: accepting a customer who does not repay can create a credit loss; declining a customer who would repay can mean a lost sale and customer relationship.

This project estimates **non-repayment risk using information available at checkout**. It provides a consistent risk signal that a credit team can use alongside its lending policy.

| Business need | Project capability | Intended use |
|---|---|---|
| Assess a new application | Real-time probability and binary risk class through an API | Inform an approval or review workflow |
| Prioritize applications for review | Risk bands and a configurable decision threshold | Direct attention to higher-risk applications |
| Evaluate decisions retrospectively | Batch export comparing predictions with observed outcomes | Identify missed defaults and repayment cases incorrectly flagged |
| Measure financial value | P&L replay of a lending campaign with configurable unit economics | Compare approval policies on profit, credit losses and risk |
| Trace a risk assessment | Model version, scoring timestamp and request identifier | Identify which model produced a prediction |

These are intended uses. The repository implements scoring and evaluation; credit approval, manual review and lending rules belong to the consuming business application.

## Understanding the risk decision

The model estimates the probability that a BNPL transaction will default. A threshold saved with the model converts that probability into a binary prediction.

| Class | Display label | Rule |
|---|---|---|
| `0` | **Repayment predicted** | Default probability is below the threshold |
| `1` | **Non-repayment predicted** | Default probability reaches or exceeds the threshold |

These are model predictions, not guarantees of repayment or automatic credit approval decisions. The threshold is selected during evaluation and reused at inference time; it is not necessarily `0.5`.

### The business trade-off behind the threshold

- **Missed default:** the model predicts repayment but the customer defaults. This can expose the provider to a credit loss.
- **False alert:** the model predicts non-repayment but the customer repays. Acting on that alert could unnecessarily restrict access to credit.

Lowering the threshold flags more applications, generally catching more defaults while increasing false alerts. Raising it generally reduces alerts while allowing more defaults to go undetected.

The threshold published by notebook 06 maximizes **F1**, a statistical balance between precision and recall; it does not optimize profit. [Notebook 07](notebooks/machine_learning/07_business_value.ipynb) adds the business view: with exposure amounts, merchant fees, interest, funding cost and loss given default from [configs/business.yaml](configs/business.yaml), each loan gets a break-even default probability, and profit-based policies can be compared with the F1 threshold. See [Business value](#business-value).

## What this project delivers

The implementation connects this business question to a reproducible model-development and serving workflow:

- **Ten notebooks**, from data discovery to business value, batch scoring and real-time HTTP tests.
- **Statistical feature selection** saved to [configs/selected_features.yaml](configs/selected_features.yaml), the feature contract every trainer reads.
- **One trainer class per model** (`CatBoostTrainer`, `XGBoostTrainer`, `LightGBMTrainer`) with shared stratified folds, out-of-fold evaluation and MLflow tracking, ranked by `ModelComparison`.
- **A test-set contract** checked before the final evaluation: features, categories, value bounds, target and chronology.
- **Business value analysis**: campaign forecast, realized P&L, cost of model errors, bootstrap risk, sensitivity and yearly ROI.
- **Versioned model artifacts**, including the input schema, metrics, threshold and risk bands.
- **Batch inference**, with a detailed CSV linking predictions to observed labels on the test partition.
- **FastAPI inference**, with Pydantic validation, API-key authentication, Loguru logs and Prometheus metrics.
- **A CI quality gate** (Ruff, mypy, tests with coverage, Docker build) and API deployment files.

## Contents

- [Business problem](#business-problem)
- [Understanding the risk decision](#understanding-the-risk-decision)
- [Get started](#get-started)
- [Notebook workflow](#notebook-workflow)
- [Architecture](#architecture)
- [Data and leakage controls](#data-and-leakage-controls)
- [Published model snapshot](#published-model-snapshot)
- [Business value](#business-value)
- [Run the API](#run-the-api)
- [Batch inference and CSV export](#batch-inference-and-csv-export)
- [Configuration and MLflow](#configuration-and-mlflow)
- [Docker deployment](#docker-deployment)
- [Tests and quality checks](#tests-and-quality-checks)
- [Project structure](#project-structure)
- [Further documentation](#further-documentation)

## Get started

### 1. Install the project

Use Python **3.11 or 3.12** and Poetry. The CI workflow uses Poetry 2.1.3.

```bash
git clone https://github.com/Manda404/BNPL-Credit-Risk.git
cd BNPL-Credit-Risk
poetry install
poetry env info --executable
```

Select the Python environment returned by the last command as your notebook kernel.

### 2. Check the configuration

MLflow tracking is stored inside the project, under `mlruns/` (runs database, artifacts and model registry; ignored by Git). Its UI runs on port 5010. Both are set in `configs/training.yaml`; set `mlflow.enabled: false` to run without tracking. To log to a central server instead (for example Databricks), set `MLFLOW_TRACKING_URI` explicitly; the project never writes to a shared store otherwise.

Notebook 01 validates the raw dataset against the contract in `configs/data.yaml`.

### 3. Publish a model, then score it

Run notebooks **00 → 06** for the guided model-development workflow. Notebook **07** measures the business value of the selected model. Complete the publication cell in notebook **06** before running **08** or **09**.

Generated model artifacts are ignored by Git. A fresh clone needs a locally published model, or a trusted artifact bundle copied into `artifacts/models/`; cloning the repository alone does not provide a runnable model.

Already have an approved model? Go directly to [Run the API](#run-the-api) or open [notebook 08](notebooks/machine_learning/08_batch_inference.ipynb) for the detailed batch export.

## Notebook workflow

The notebooks call reusable Python classes from `src/bnpl_credit_risk/`. Model loading, validation and scoring live in the package.

| Notebook | Purpose | Main result |
|---|---|---|
| [00 — Data discovery](notebooks/machine_learning/00_data_discovery.ipynb) | Inspect the raw dataset | Initial data profile |
| [01 — Data validation](notebooks/machine_learning/01_data_validation.ipynb) | Audit customer IDs and date coverage, validate the contract, and export a chronological split | Train/test CSV files |
| [02 — Exploratory analysis](notebooks/machine_learning/02_exploratory_data_analysis.ipynb) | Explore distributions, drift and leakage | Data diagnostics and application-time datasets |
| [03 — Feature engineering](notebooks/machine_learning/03_feature_engineering.ipynb) | Build configured features | Prepared development/test datasets |
| [04 — Statistical feature selection](notebooks/machine_learning/04_statistical_feature_selection.ipynb) | Screen development features for association with default, temporal stability, and redundancy | `configs/selected_features.yaml` |
| [05 — Model training](notebooks/machine_learning/05_model_training.ipynb) | Train CatBoost, XGBoost and LightGBM on the selected features, each with its own trainer, then compare them | Saved benchmark and tracked runs |
| [06 — Model evaluation](notebooks/machine_learning/06_model_evaluation.ipynb) | Check calibration, choose a threshold, explain with SHAP, check the test-set contract, evaluate once and publish | Approved inference artifact |
| [07 — Business value](notebooks/machine_learning/07_business_value.ipynb) | Replay a lending campaign on the test period: decide with probabilities only, compare the forecast P&L with real outcomes, then simulate other policies, risk and yearly model ROI | Profit, risk and ROI analysis |
| [08 — Batch inference](notebooks/machine_learning/08_batch_inference.ipynb) | Score the labeled test partition | `data/output/submission.csv` with 11 columns |
| [09 — Real-time inference](notebooks/machine_learning/09_realtime_inference.ipynb) | Check the environment, launch the API and test HTTP requests | Two accepted requests, two validation errors and API/batch parity checks |

Notebook 09 starts a local server with `poetry run bnpl-api`, supplies a temporary API key and includes a shutdown cell. Run it step by step; stop any existing server on port 8000 before launching another one.

## Architecture

```mermaid
flowchart TD
    A[Raw data] --> B[Validation and train/test split]
    B --> C[Leakage controls and feature preparation]
    C --> S[Statistical selection: selected_features.yaml]
    S --> D[Per-model trainers, comparison and MLflow tracking]
    D --> E[Evaluation, threshold and test-set contract]
    E --> V[Business value: P&L, errors, ROI]
    E --> F[Approved ArtifactBundle]
    F --> G[Shared Predictor]
    G --> H[Batch pipeline: CSV export]
    G --> I[RealtimeInferenceService: FastAPI]
    I --> J[HTTP prediction response]
```

An `ArtifactBundle` groups the saved model with `metadata.json`, `metrics.json`, `threshold.json` and `feature_schema.json`. The model is the fitted boosting wrapper selected in notebook 05. Inference uses the transformations saved with that artifact and never calls `fit`.

The API loads and checks one model per process, runs a synthetic warmup prediction, then serves requests. Both serving paths use `Predictor` for probabilities, threshold decisions and risk bands.

## Data and leakage controls

The raw dataset contains **10,345 transactions and 17 columns**. Its binary target is `default_flag`.

The project separates two scopes:

| Scope | Intended use | Input restrictions |
|---|---|---|
| **`application_risk`** | Scoring at checkout | Excludes post-origination signals and undocumented target proxies |
| `behavioral_risk` | Monitoring after origination | Allows additional repayment-related signals |

For application-time scoring, the leakage guard excludes `repayment_delay_days`, `missed_payments`, `risk_score` and `customer_segment`. Repayment events are unavailable at checkout; `risk_score` and its derived segment are excluded because their provenance and pre-checkout availability are not established.

The API serves **`application_risk` only**. It rejects extra request fields, including the target and behavioral variables. Details: [data contract](docs/data_contract.md).

## Published model snapshot

The following values come from the locally published **`2026-08-28_131115`** artifact, produced by the training and evaluation notebooks before the workflow was renumbered. They describe this run, not every future model or a production performance guarantee.

| Item | Value |
|---|---|
| Selected algorithm | CatBoost |
| Scope | `application_risk` |
| Development / reserved test rows | 9,310 / 1,035 |
| Test ROC-AUC | 0.7144 |
| Test PR-AUC | 0.5842 |
| Test precision / recall | 0.4875 / 0.9208 |
| Test F1 | 0.6375 |
| Test Brier score | 0.2051 |
| Decision threshold | 0.293952 — best F1 on development out-of-fold predictions |

**Business interpretation:** on this reserved test set, the model flags about **92 out of 100 actual defaults**. Among every 100 applications flagged, about **49 actually default** and **51 repay**. This operating point catches most defaults but would create substantial unnecessary declines if every alert automatically triggered rejection.

Business impact has not been measured in a live lending workflow; notebook 07 replays the test period instead (see below).

The metrics above were measured on the former stratified notebook split, with 10 input features. The notebook workflow now uses a chronological holdout (`configs/data_split.yaml`) and the 6 features selected in notebook 04: `credit_score`, `monthly_income`, `debt_to_income_ratio`, `purchase_amount`, `age` and `employment_type`. On that setup the latest benchmark again selects CatBoost, with an out-of-fold ROC-AUC of 0.709 (LightGBM 0.704, XGBoost 0.699). Rerun notebook 06 and its publication cell to evaluate and serve this model.

Inspect the active artifact's metadata and metrics, or use authenticated `GET /v1/model` for the version and threshold currently served by the API.

## Business value

[Notebook 07](notebooks/machine_learning/07_business_value.ipynb) follows one lending campaign on the reserved test period (1,038 applications, 37 days) the way a lender lives it:

| Phase | What is known | Output |
|---|---|---|
| 0. Before the campaign | Development data only | Every policy and threshold fixed on out-of-fold predictions |
| 1. Campaign day | Applications and model probabilities, **no target** | Approvals, expected defaults, expected credit loss and expected profit |
| 2. Outcomes | Real outcome of **approved** loans | Realized P&L against the forecast, by week and plan length; money confusion matrix; the approved loans that defaulted |
| 3. Simulation | Outcome of every application | Policy comparison, control-group estimate, profit curve, bootstrap risk, sensitivity and yearly ROI |

With the assumptions of `configs/business.yaml` (4% merchant fee, 20% customer APR beyond three installments, 6% cost of funds, 75% loss given default), the replay gives:

| Policy | Approval rate | Net profit on the test period |
|---|---|---|
| Approve every application (no model) | 100% | −$760k |
| Credit score cutoff (no model) | 23% | +$34k |
| F1 threshold of notebook 06 | 24% | +$33k |
| Approve when expected profit > 0 | 16.5% | +$47k |

Approved loans defaulted half as often as forecast, so the probabilities overestimate the risk of low-risk customers and should be calibrated before pricing or provisioning. The economics are assumptions, not a company's figures: replace them before quoting results. Losses avoided on rejected customers can only be measured in production with a control group, which the notebook simulates.

## Run the API

### Start from a terminal

With an approved model available, run both commands in the **same terminal**:

```bash
export BNPL_API_API_KEY="$(poetry run python -c 'import secrets; print(secrets.token_urlsafe(32))')"
poetry run bnpl-api
```

The API key is required, including in development. Without it, startup fails with `api_key: Field required`. An existing notebook or another terminal does not automatically inherit an exported variable. Keep the same key on the server and client; do not generate a different one for each side.

In another terminal, check the public readiness endpoint:

```bash
curl --fail http://127.0.0.1:8000/health/ready
```

Expected response: `{"status":"ready"}`. Interactive documentation is available at **http://127.0.0.1:8000/docs** in development. The root URL `/` has no route and returns 404. Use **Ctrl+C** to stop the terminal server.

### Send a prediction request

Run this from a client terminal where `BNPL_API_API_KEY` contains the **same key** used by the server:

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/predict \
  -H "X-API-Key: $BNPL_API_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{
    "user_id": 123,
    "age": 35,
    "employment_type": "Salaried",
    "monthly_income": 4000,
    "credit_score": 700,
    "purchase_amount": 300,
    "product_category": "Electronics",
    "bnpl_installments": 3,
    "app_usage_frequency": 10,
    "location": "USA",
    "transaction_date": "2026-01-01",
    "debt_to_income_ratio": 0.2
  }'
```

The response includes `user_id`, `default_probability`, **`default_risk_class`**, `decision_threshold`, `risk_band`, `model_version`, a UTC `scoring_timestamp` and `request_id`. The notebook adds the readable class label when displaying this response.

| Endpoint | Access | Purpose |
|---|---|---|
| `GET /health/live` | Public | Process liveness |
| `GET /health/ready` | Public | Service loaded after successful warmup |
| `GET /v1/model` | API key | Loaded model version, threshold and input contract |
| `POST /v1/predict` | API key | One prediction per request |
| `GET /metrics` | API key | Prometheus request counts and latency histograms |

**Validation:** Pydantic checks fields and types; the project validator enforces configured bounds and categories. Invalid input returns **422**, an incorrect key **401**, an oversized body **413**, and exhausted scoring capacity **503**. The service allows one simultaneous prediction per process by default.

**Logs:** Loguru emits structured JSON with event names, request IDs and model/version context. Request bodies and API keys are not logged by the API layer. A `prediction_completed` event with `request_id=startup` is the synthetic warmup test.

## Batch inference and CSV export

### Score new applications

For a CSV without observed outcomes:

```bash
poetry run bnpl-risk predict-batch \
  --input data/processed/applications_to_score.csv \
  --output data/predictions/predictions.csv \
  --model-version latest
```

Provide your own input file at that path. Required input fields follow the configured data contract. The ordinary batch output retains the historical class name **`predicted_default`**; it applies the same threshold rule as the API's `default_risk_class`.

### Export the labeled test partition

Run **notebook 08** to create `data/output/submission.csv`. It uses the test dataset, keeps the observed target out of the model input and joins labels back by `user_id` after scoring.

| Column | Meaning |
|---|---|
| `user_id` | Identifier linking the prediction to the input |
| `default_probability` | Estimated default probability |
| `default_risk_class` | Binary prediction: 0 or 1 |
| `predicted_class` | `Repayment predicted` or `Non-repayment predicted` |
| `predicted_label` | Compatibility alias of `default_risk_class` |
| `true_label` | Observed outcome from the test dataset |
| `prediction_correct` | Whether prediction and observed outcome match |
| `decision_threshold` | Threshold saved with the model |
| `risk_band` | Probability band defined in the artifact |
| `model_version` | Version used for scoring |
| `scoring_timestamp` | Timestamp of the batch scoring run |

Column selection and output location are configured in [configs/inference.yaml](configs/inference.yaml). Writes are atomic. `true_label` and `prediction_correct` belong to this labeled evaluation export; they are not available for new applications whose outcomes are unknown.

## Configuration and MLflow

| Configuration | Controls |
|---|---|
| [configs/data.yaml](configs/data.yaml) | Data schema, bounds and allowed categories |
| [configs/data_split.yaml](configs/data_split.yaml) | Materialized split for the notebook workflow |
| [configs/features.yaml](configs/features.yaml) | Feature definitions and leakage exclusions |
| [configs/selected_features.yaml](configs/selected_features.yaml) | Features selected in notebook 04 and used by every trainer (generated) |
| [configs/model.yaml](configs/model.yaml) | Scope, cross-validation folds and per-model boosting parameters |
| [configs/training.yaml](configs/training.yaml) | Threshold policy, risk bands and MLflow |
| [configs/business.yaml](configs/business.yaml) | Unit economics for the business value analysis |
| [configs/inference.yaml](configs/inference.yaml) | Model selection, validation and export columns |
| [configs/logging.yaml](configs/logging.yaml) | Pipeline logging |
| [.env.example](.env.example) | Template of `.env`: database passwords and API settings |

General paths can be overridden through `BNPL_*` variables, such as `BNPL_ARTIFACTS_DIR`. API settings use `BNPL_API_*`, including `API_KEY`, `MODEL_VERSION`, `ENVIRONMENT`, `HOST`, `PORT` and concurrency limits. The API configures its own JSON logging through `BNPL_API_LOG_LEVEL`.

When enabled, MLflow records benchmark/model runs, metrics, predictions, diagnostic figures and publication information. Configure its storage before running notebooks 05–06. The serving API reads the local approved artifact registry; it does not require a running MLflow server to score requests.

## Docker deployment

Set the API key as shown above and pin a version present in your local artifact registry:

```bash
# Replace this with the exact approved version you want to serve.
export BNPL_API_MODEL_VERSION=2026-08-28_131115
docker compose -f docker-compose.api.yml up --build -d
```

The API image runs as a non-root user. Compose mounts `artifacts/models` read-only, supplies resource limits and exposes the service on the host's loopback interface. Model files and secrets are not bundled into the image.

Production mode requires an explicit model version and disables Swagger. TLS, external access control, secret rotation, alerting and capacity/load testing must be provided by the deployment platform. The container configuration is included; local container execution has not yet been validated because the Docker daemon was unavailable during implementation.

## Tests and quality checks

```bash
# Everything the CI checks: Ruff lint and format, mypy, tests with coverage.
make ci

# Or one check at a time.
poetry run ruff check .
poetry run ruff format --check .
poetry run python -m mypy src
MPLBACKEND=Agg poetry run python -m pytest
```

Tests cover data contracts, leakage controls, feature selection, the per-model trainers and their comparison, the test-set contract, business value formulas, batch scoring, API authentication, Pydantic errors, concurrency limits, lifecycle handling, API prediction parity and detailed CSV exports. The latest local run passed **156 tests** with 65% coverage; the CI fails below 60%.

`httpx2` is included in development dependencies for Starlette's `TestClient`; `httpx` is the HTTP client used by the live notebook requests. After updating dependencies, restart an already running notebook kernel.

The [CI workflow](.github/workflows/ci.yml) runs on every pull request and push to `main`: dependency lock check, Ruff lint and format check, mypy on the whole package, the test suite with a minimum coverage, then the API Docker build. Run the same checks locally with `make ci` before pushing.

## Project structure

```text
configs/                         Versioned data, model and pipeline configuration
notebooks/
├── machine_learning/            Model workflow: 00 through 09
└── agents/                      One folder per agent (sql_agent/: database checks)
src/bnpl_credit_risk/
├── api/                         FastAPI app, schemas, service and middleware
├── data/                        Loading, cleaning, validation, splitting and drift
├── features/                    Feature engineering, statistical selection and leakage controls
├── models/                      Boosting trainers, model comparison and persistence
├── evaluation/                  Metrics, threshold selection and diagnostics
├── inference/                   Shared Predictor and file-based batch scoring
├── pipelines/                   Feature, benchmark, evaluation and inference orchestration
├── tracking/                    MLflow tracking and model publication
├── visualization/               Analysis and reporting figures
└── cli.py                       bnpl-risk predict-batch
artifacts/models/                Local versioned artifacts and latest.json
data/                            Raw, intermediate, prepared and output datasets
tests/                           Unit and integration tests
docs/                            Data contract, batch inference and API guides
Dockerfile.api                   API container image
docker-compose.api.yml           API runtime configuration
.github/                         CI quality gate and manual batch scoring
Makefile                         make ci, test, lint, serve-api
```

## Further documentation

| Guide | Focus |
|---|---|
| [API walkthrough](README_API.md) | Classes, functions and the complete request lifecycle, in French |
| [API operations](docs/realtime_api.md) | Configuration, endpoints, monitoring and rollback |
| [Batch inference](docs/inference.md) | Input/output contracts and orchestration |
| [Data contract](docs/data_contract.md) | Validation rules and leakage analysis |

For the model you actually serve, use its versioned metadata, metrics and threshold files, the results of notebook 06 and the business analysis of notebook 07.
