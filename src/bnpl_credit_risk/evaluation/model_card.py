"""Write docs/model_card.md for the published model (sprint S18). Run: `make model-card`.

Regenerated, never edited by hand: run it after every model publication, so that
the performance, the fairness audit by group and the age decision always describe
the model in production. The selection-bias section reads the result notebook 11
saves; the card says so when it is missing.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from bnpl_credit_risk.evaluation.fairness import (
    MIN_GROUP,
    age_band,
    fairness_gaps,
    fairness_table,
    feature_ablation,
)
from bnpl_credit_risk.inference.predictor import Predictor
from bnpl_credit_risk.models import reject_inference
from bnpl_credit_risk.settings import ProjectConfig, Settings, get_settings, load_config

CARD = Path("docs/model_card.md")
REJECT_INFERENCE_RESULT = "reports/reject_inference.csv"  # under artifacts/, notebook 11
GROUPS = {"age band": "age_band", "country": "location", "employment": "employment_type"}
SENSITIVE = ["age"]  # in the model, and a protected characteristic


def markdown_table(frame: pd.DataFrame, digits: int = 3) -> str:
    frame = frame.reset_index()
    cells = frame.map(lambda v: f"{v:,.{digits}f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |"]
    lines.append("|" + "---|" * len(frame.columns))
    lines += ["| " + " | ".join(row) + " |" for row in cells.to_numpy().tolist()]
    return "\n".join(lines)


def test_frame(settings: Settings, config: ProjectConfig, name: str) -> pd.DataFrame:
    output = config.features.feature_output
    return pd.read_csv(settings.resolve(output.directory) / getattr(output, name))


def learner_params(config: ProjectConfig, metadata: dict[str, Any]) -> dict[str, Any]:
    """The approved model's learner, at the iteration count it was published with."""
    params = dict(config.model.benchmark.catboost_params)
    if "median_best_iteration" in metadata:
        params["iterations"] = int(metadata["median_best_iteration"])
    return params


def audit(settings: Settings, config: ProjectConfig) -> dict[str, Any]:
    """Everything the card states about the published model, computed now."""
    predictor = Predictor.load(settings.resolve(settings.artifacts_dir) / "models")
    bundle = predictor.bundle
    test = test_frame(settings, config, "test_filename")
    test["age_band"] = age_band(test["age"])
    threshold = float(bundle.threshold["threshold"])
    pd_ = predictor.predict_proba(test)
    accepted = pd_ < threshold
    y = test["default_flag"].to_numpy()
    tables = {
        name: fairness_table(y, pd_, accepted, test[column]) for name, column in GROUPS.items()
    }

    features = list(bundle.feature_schema["input_features"])
    categorical = list(bundle.feature_schema.get("input_categorical_features", []))
    ablation = None
    if set(SENSITIVE) & set(features) and bundle.metadata.get("algorithm") == "CatBoost":
        ablation = feature_ablation(
            test_frame(settings, config, "train_filename"),
            test,
            features,
            categorical,
            SENSITIVE,
            test["age_band"],
            config.business,
            learner_params(config, bundle.metadata),
            settings.random_seed,
        )
    return {
        "bundle": bundle,
        "threshold": threshold,
        "test_rows": len(test),
        "acceptance_rate": float(accepted.mean()),
        "refused_would_repay": float((y[~accepted] == 0).mean()),
        "by_age": test.groupby("age_band")[["credit_score", "monthly_income"]].mean(),
        "tables": tables,
        "gaps": {name: fairness_gaps(table) for name, table in tables.items()},
        "ablation": ablation,
        "features": features,
    }


def selection_bias_section(settings: Settings) -> str:
    path = settings.resolve(settings.artifacts_dir) / REJECT_INFERENCE_RESULT
    if not path.is_file():
        return "Not measured yet: run `notebooks/machine_learning/11_reject_inference.ipynb`."
    table = reject_inference.summary(pd.read_csv(path))
    shown = table[["auc_mean", "auc_loss_mean", "calibration_gap_mean", "profit_loss_mean"]]
    return (
        "From notebook 11, on a SIMULATED past policy (this dataset knows every outcome, so "
        "the outcomes a lender never sees can be hidden on purpose). `judgement` is how much "
        "the past decision used information the model does not see; losses are against an "
        "oracle trained on every outcome, on the test set, averaged over seeds.\n\n"
        + markdown_table(shown.reset_index().set_index(["judgement", "method"]))
    )


def render(result: dict[str, Any], settings: Settings) -> str:
    bundle = result["bundle"]
    meta, metrics = bundle.metadata, bundle.metrics
    test_metrics = pd.Series(metrics.get("final_test", {}), name="final test")
    lines = [
        f"# Model card: {meta.get('algorithm', 'model')} {bundle.version}",
        "",
        f"> Generated on {date.today():%Y-%m-%d} by `make model-card` from the published "
        "model. Do not edit by hand: rerun it after every new model.",
        "",
        "## Intended use",
        "",
        "- Estimates the probability that a BNPL purchase defaults (`application_risk`), at "
        "checkout, from what the applicant declares and their credit score.",
        f"- Decision: an application is accepted when its PD is under "
        f"{result['threshold']:.4f}. Threshold policy `{bundle.threshold.get('policy', '')}`: "
        f"{bundle.threshold.get('rationale', '')}",
        "- Used by people: a credit analyst reviews the decision, explanations (SHAP, checked "
        "by occlusion) and counterfactuals come with every score, and every agent call is "
        "logged in `audit_log`. Campaigns are drafts until a named person approves them.",
        "- Not for: deciding alone without a possible human review and appeal (GDPR art. 22); "
        "pricing; any population other than the one below.",
        "- Credit scoring of natural persons is a high-risk use under the EU AI Act "
        "(annex III): this card is part of its technical documentation.",
        "",
        "## Data",
        "",
        f"- Development: {meta.get('n_development_rows', '?')} applications; test: "
        f"{meta.get('n_test_rows', '?')}, split `{meta.get('split_id', '?')}`, scored once.",
        "- Synthetic public dataset, one purchase per customer, six countries; outcomes are "
        "known for every applicant, including those a lender would have refused.",
        f"- Features: {', '.join(f'`{f}`' for f in result['features'])}. Post-grant fields "
        "(`repayment_delay_days`, `missed_payments`, `risk_score`) are excluded as leakage. "
        "`location` (country) is not a feature: notebook 04 left it out.",
        "",
        "## Performance (test set)",
        "",
        markdown_table(test_metrics.rename_axis("metric").to_frame(), 4),
        "",
        f"Acceptance rate at the threshold: {result['acceptance_rate']:.1%} of "
        f"{result['test_rows']} test applicants.",
        "",
        "## Performance by group (fairness audit)",
        "",
        "`good_refused_rate`: good payers the model refuses (equal opportunity compares it "
        "between groups); `bad_accepted_rate`: defaulters accepted; `acceptance_rate` "
        "compares groups for demographic parity; `mean_pd` against `default_rate` shows "
        f"whether a group's risk is over- or under-stated. Groups under {MIN_GROUP} "
        "applicants are not compared.",
    ]
    for name, table in result["tables"].items():
        gaps = result["gaps"][name]
        lines += [
            "",
            f"### By {name}",
            "",
            markdown_table(table),
            "",
            f"Largest gaps: acceptance {gaps['acceptance_gap']:.3f}, good payers refused "
            f"{gaps['good_refused_gap']:.3f}, AUC {gaps['auc_gap']:.3f}; worst calibration "
            f"{gaps['worst_calibration']:.3f}.",
        ]
    lines += ["", "## Decision on `age` and `location`", ""]
    ablation = result["ablation"]
    if ablation is None:
        lines.append("`age` is not a feature of this model: nothing to measure.")
    else:
        low, high = ablation.auc_difference_90
        lines += [
            "The same learner refitted without `age`, compared on the test set under the "
            "expected-profit policy of notebook 07:",
            "",
            markdown_table(ablation.summary),
            "",
            f"AUC without minus with `age`, 90 % paired bootstrap interval: [{low:.4f}, "
            f"{high:.4f}].",
            "",
            "Good payers refused, by age band (expected-profit policy):",
            "",
            markdown_table(ablation.by_group),
            "",
            "Reading and decision: docs/agent/decisions.md, D33.",
        ]
    lines += [
        "",
        "## Selection bias",
        "",
        selection_bias_section(settings),
        "",
        "## Limits",
        "",
        "- The PD ranks applicants moderately well (test AUC above); a refusal is a "
        f"probability, never a certainty: {result['refused_would_repay']:.0%} of the refused "
        "test applicants would have repaid.",
        "- Students and the unemployed are almost never accepted, whatever their age: "
        "`employment_type` carries much of the risk.",
        "- The young are refused more even without `age`: they have lower credit scores and "
        "incomes in this data, and default more. Mean by age band:",
        "",
        markdown_table(result["by_age"].rename_axis("age band"), 0),
        "",
        "- Trained on applicants whose outcome is known. Once a model decides, only granted "
        "loans get an outcome: retraining on them biases the next model (selection bias). "
        "Keep a small random test cell of normally refused applicants.",
        "- Synthetic data: the figures describe this dataset, not a real lender.",
        "",
        "## Retraining and monitoring",
        "",
        "- Monitoring (`make db-monitor`): drift and observed default rate of matured loans "
        "against the predicted PD.",
        "- Retrain when monitoring alerts, or when the population changes (new country, "
        "product, channel); publish only through notebooks 04-06, then rerun "
        "`make model-card` and read the fairness section again before approving.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    settings, config = get_settings(), load_config()
    card = settings.resolve(str(CARD))
    card.write_text(render(audit(settings, config), settings))
    print(f"Model card written to {card}")


if __name__ == "__main__":
    main()
