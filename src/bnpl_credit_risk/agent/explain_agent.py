"""Explainability agent: why the approved model gives a score (sprint S12).

Two tools on the explanations of sprint S7. `explain_application` gives one
application's SHAP reasons, checked against a second local method (occlusion), and
the smallest actionable change that would bring it under the threshold.
`global_drivers` ranks the features by three methods and says whether they agree.
Applications are read with the read-only role; only those the model scored (never
seen in training) can be explained.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from bnpl_credit_risk.agent.llm import Answer, ask
from bnpl_credit_risk.agent.prompts import Prompt, load_prompt
from bnpl_credit_risk.agent.tools import Tool, ToolResult
from bnpl_credit_risk.data.cleaning import BNPLDataCleaner
from bnpl_credit_risk.data_platform.db import create_db_engine
from bnpl_credit_risk.explain.shap_explainer import (
    CAUTION,
    counterfactual,
    global_importance,
    local_contributions,
    occlusion_effects,
    permutation_importance,
    reason_sentences,
    top_agreement,
)
from bnpl_credit_risk.inference.batch import BatchPredictor
from bnpl_credit_risk.inference.predictor import Predictor
from bnpl_credit_risk.settings import ProjectConfig, Settings

AGENT = "explain_agent"
SOURCE = "v_application_features JOIN v_portfolio (agent_readonly), approved model"
TOP_FEATURES = 5

SCORED_FEATURES = """
SELECT f.*, p.pd, p.default_flag
FROM v_application_features f
JOIN v_portfolio p USING (application_id)
WHERE p.model_version = :model_version
ORDER BY application_id
"""

APPLICATION_ID = {
    "type": "object",
    "properties": {"application_id": {"type": "integer"}},
    "required": ["application_id"],
    "additionalProperties": False,
}


def load_scored(
    settings: Settings, config: ProjectConfig, engine: Engine
) -> tuple[Predictor, pd.DataFrame]:
    """The approved model and the applications it scored, indexed by application_id,
    with their features, stored PD and observed default."""
    predictor = BatchPredictor(config, settings).load_predictor()
    with engine.connect() as connection:
        rows = pd.read_sql(
            text(SCORED_FEATURES), connection, params={"model_version": predictor.bundle.version}
        )
    if rows.empty:
        raise ValueError(
            f"No application scored by model {predictor.bundle.version}: run make db-score"
        )
    return predictor, BNPLDataCleaner(config.data).clean(rows).set_index("application_id")


def scored_row(frame: pd.DataFrame, application_id: int, version: str) -> pd.Series:
    if application_id not in frame.index:
        raise ValueError(
            f"Application {application_id} was not scored by model {version}: it does not "
            "exist, or the model saw it in training"
        )
    row = frame.loc[application_id]
    assert isinstance(row, pd.Series)  # the index is unique: one row
    return row


def local_explanation(
    predictor: Predictor, frame: pd.DataFrame, application_id: int
) -> dict[str, Any]:
    """SHAP reasons of one application, the occlusion check and the counterfactual."""
    model, version = predictor.bundle.pipeline, predictor.bundle.version
    threshold = float(predictor.bundle.threshold["threshold"])
    row = scored_row(frame, application_id, version)
    features = frame[model.feature_names]
    contributions = local_contributions(model, features.loc[[application_id]])
    occlusion = occlusion_effects(model, row, features)
    shap_top = contributions.iloc[0]["feature"]
    return {
        "application_id": application_id,
        "pd": float(row["pd"]),
        "threshold": threshold,
        "model_decision": "reject" if row["pd"] >= threshold else "approve",
        "shap_contributions": _records(
            contributions[contributions["rank"] <= TOP_FEATURES][
                ["rank", "feature", "feature_value", "contribution"]
            ]
        ),
        "reasons": reason_sentences(contributions),
        "occlusion_pd_change": _records(
            occlusion.head(TOP_FEATURES).rename_axis("feature").reset_index()
        ),
        "methods_agree": {
            "shap_top": shap_top,
            "occlusion_top": occlusion.index[0],
            "same_top": shap_top == occlusion.index[0],
        },
        "counterfactual": counterfactual(model, features.loc[application_id], threshold),
    }


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Plain JSON values (no numpy types) for the tool result."""
    return json.loads(frame.to_json(orient="records"))


def explain_tools(settings: Settings, config: ProjectConfig, engine: Engine) -> list[Tool]:
    """The explainability agent's tools, reading with `engine` (the read-only role)."""
    predictor, frame = load_scored(settings, config, engine)
    model, version = predictor.bundle.pipeline, predictor.bundle.version

    def explain_application(application_id: int) -> ToolResult:
        data = local_explanation(predictor, frame, application_id)
        data["caution"] = CAUTION
        return ToolResult(data=data, source=SOURCE, model_version=version)

    def global_drivers() -> ToolResult:
        features = frame[model.feature_names]
        observed = frame["default_flag"].notna()
        rankings = {
            "mean_abs_shap": global_importance(model, features),
            "permutation_auc_drop": permutation_importance(
                model,
                features[observed],
                frame.loc[observed, "default_flag"].astype(int),
                seed=settings.random_seed,
            ),
            "native": model.feature_importances(),
        }
        table = pd.DataFrame(rankings).rename_axis("feature").reset_index()
        data = {
            "applications": len(frame),
            "importance": _records(table),
            **top_agreement(rankings),
            "caution": CAUTION,
        }
        return ToolResult(data=data, source=SOURCE, model_version=version)

    return [
        Tool(
            name="explain_application",
            description=(
                "Why the model scored one application: its PD and the threshold, its strongest "
                "SHAP contributions (log-odds) with readable reasons, the PD change when each "
                "feature is set to its typical portfolio value (occlusion, a second method), "
                "whether both methods name the same top feature, and the smallest change of an "
                "actionable lever (amount, installments) that brings the PD under the threshold."
            ),
            input_schema=APPLICATION_ID,
            run=explain_application,
        ),
        Tool(
            name="global_drivers",
            description=(
                "What drives the risk over the scored portfolio: feature importance by mean "
                "|SHAP|, permutation (ROC-AUC drop) and the model's native importance, the top 3 "
                "of each method and whether they agree."
            ),
            input_schema={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            run=global_drivers,
        ),
    ]


def explain_prompt() -> Prompt:
    text_ = "\n\n".join([load_prompt("risk_analyst").text, load_prompt(AGENT).text])
    return Prompt(AGENT, text_)


def ask_explain_agent(
    question: str,
    settings: Settings,
    config: ProjectConfig,
    user_name: str,
    engine: Engine | None = None,
    audit_engine: Engine | None = None,
    client: Any | None = None,
) -> Answer:
    """Answer a question on why the model scores the way it does."""
    return ask(
        question,
        agent=AGENT,
        prompt=explain_prompt(),
        tools=explain_tools(settings, config, engine or create_db_engine(readonly=True)),
        user_name=user_name,
        settings=settings,
        config=config,
        audit_engine=audit_engine,
        client=client,
    )
