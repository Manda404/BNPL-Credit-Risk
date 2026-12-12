"""Decision agent: propose an action and put a figure on it, never carry it out (sprint S12).

Tools: `score_application` (PD, band, the action the rules give and its economics),
`segment_analysis` and `simulate_campaign` (sprint S8), and `propose_action`, which
writes a campaign as a **draft**: the database refuses an approved campaign without
a human approver, and no tool approves one.

The action table of docs/agent/README.md (section 5.5) is `recommend_action`.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from sqlalchemy import Engine

from bnpl_credit_risk.agent.explain_agent import load_scored, local_explanation, scored_row
from bnpl_credit_risk.agent.llm import Answer, ask
from bnpl_credit_risk.agent.prompts import Prompt, load_prompt
from bnpl_credit_risk.agent.tools import Tool, ToolResult
from bnpl_credit_risk.data_platform import analytics
from bnpl_credit_risk.data_platform.analytics import AnalysisResult
from bnpl_credit_risk.data_platform.campaigns import create_draft
from bnpl_credit_risk.data_platform.db import create_db_engine
from bnpl_credit_risk.evaluation.thresholding import assign_risk_band
from bnpl_credit_risk.models import uplift as uplift_model
from bnpl_credit_risk.settings import ProjectConfig, RiskBandConfig, Settings

AGENT = "decision_agent"
# A PD this close to the threshold is too uncertain to decide without a person.
REVIEW_MARGIN = 0.02
CONTROL_SHARE = 0.10

# The action table (README 5.5) for a new application. A disagreement between SHAP
# and occlusion weakens the explanation, not the score: it is flagged, the action
# stays (docs/agent/decisions.md, D27).
ACTIONS = {
    "manual_review": "PD too close to the threshold to decide: a person reviews.",
    "accept": "PD under the threshold: accept.",
    "counter_offer": "PD over the threshold, but a lower amount or other installments brings it under.",
    "reject": "PD over the threshold and no actionable change brings it under: reject.",
}


def recommend_action(
    pd_: float,
    threshold: float,
    counterfactual_status: str,
    margin: float = REVIEW_MARGIN,
) -> str:
    """The action the README 5.5 table gives for a new application."""
    if abs(pd_ - threshold) < margin:
        return "manual_review"
    if pd_ < threshold:
        return "accept"
    if counterfactual_status == "found":
        return "counter_offer"
    return "reject"


# Who a campaign targets: the same filters for simulate_campaign and propose_action.
TARGETS = {
    "country": {"type": "array", "items": {"type": "string"}, "description": "Empty: all."},
    "category": {"type": "array", "items": {"type": "string"}, "description": "Empty: all."},
    "bnpl_installments": {
        "type": "array",
        "items": {"type": "integer"},
        "description": "Empty: all.",
    },
    "first_application_id": {"type": "integer", "description": "Lowest id kept; 0: no bound."},
    "last_application_id": {"type": "integer", "description": "Highest id kept; 0: no bound."},
    "rank_by": {
        "type": "string",
        "enum": ["pd", "uplift"],
        "description": "With top_n: keep the highest PDs, or the highest estimated uplifts.",
    },
    "top_n": {"type": "integer", "description": "Keep the n first by rank_by; 0 keeps all."},
}
CAMPAIGN = {
    "uplift_source": {
        "type": "string",
        "enum": ["model", "assumed"],
        "description": (
            "model: each target's relative PD cut from the uplift model (fitted on a "
            "SIMULATED relaunch); assumed: the same `uplift` for everyone."
        ),
    },
    "uplift": {
        "type": "number",
        "description": "Assumed relative PD cut of a contact, in [0, 1]; ignored for model.",
    },
    "cost_per_contact": {"type": "number"},
}


def select_targets(
    portfolio: pd.DataFrame,
    threshold: float,
    country: list[str],
    category: list[str],
    bnpl_installments: list[int],
    first_application_id: int,
    last_application_id: int,
    rank_by: str,
    top_n: int,
    uplift: pd.Series | None = None,
) -> list[int]:
    """Granted loans matching the filters: a relaunch is preventive, so it only
    targets loans in progress (README 5.5). Granted means the model's decision, PD
    under the threshold (`decision` in v_portfolio), not the expected-profit policy
    of notebook 07 that `segment_analysis` reports. `uplift` (PD points a contact saves,
    by application id) is needed to rank by uplift."""
    frame = portfolio[portfolio["pd"] < threshold]
    for column, accepted in (
        ("country", country),
        ("category", category),
        ("bnpl_installments", bnpl_installments),
    ):
        if accepted:
            frame = frame[frame[column].isin(accepted)]
    if first_application_id > 0:
        frame = frame[frame["application_id"] >= first_application_id]
    if last_application_id > 0:
        frame = frame[frame["application_id"] <= last_application_id]
    if top_n > 0:
        if rank_by == "uplift":
            if uplift is None:
                raise ValueError("Ranking by uplift needs the uplift model")
            frame = frame.assign(uplift=frame["application_id"].map(uplift))
        frame = frame.nlargest(top_n, rank_by)
    if frame.empty:
        raise ValueError("No granted loan matches these filters")
    return sorted(int(i) for i in frame["application_id"])


def _result(analysis: AnalysisResult, data: Any) -> ToolResult:
    return ToolResult(
        data={"figures": data, "assumptions": analysis.assumptions, "notes": analysis.notes},
        source=analysis.source,
        model_version=analysis.model_version,
    )


def decision_tools(
    settings: Settings,
    config: ProjectConfig,
    engine: Engine,
    writer: Engine,
    user_name: str,
) -> list[Tool]:
    """The decision agent's tools: they read with `engine` (the read-only role);
    only `propose_action` writes, with `writer`, and only a draft."""
    predictor, frame = load_scored(settings, config, engine)
    version = predictor.bundle.version
    threshold = float(predictor.bundle.threshold["threshold"])
    bands = [
        RiskBandConfig.model_validate(b) for b in predictor.bundle.threshold.get("risk_bands", [])
    ]
    portfolio, _ = analytics.scored_portfolio(settings, config, engine)
    economics = portfolio.set_index("application_id")
    estimated: list[pd.DataFrame] = []  # the uplift model's output, computed once

    def estimated_uplift() -> pd.DataFrame:
        if not estimated:
            model, _ = uplift_model.load(settings)
            estimated.append(model.predict(economics))
        return estimated[0]

    def score_application(application_id: int) -> ToolResult:
        explanation = local_explanation(predictor, frame, application_id)
        row = scored_row(economics, application_id, version)
        action = recommend_action(
            explanation["pd"],
            threshold,
            explanation["counterfactual"]["status"],
        )
        data = {
            "application_id": application_id,
            "pd": explanation["pd"],
            "threshold": threshold,
            "risk_band": assign_risk_band(explanation["pd"], bands),
            "recommended_action": action,
            "rule": ACTIONS[action],
            "methods_agree": explanation["methods_agree"],
            "explanation_uncertain": not explanation["methods_agree"]["same_top"],
            "counterfactual": explanation["counterfactual"],
            "expected_profit_if_granted": float(row["expected_profit"]),
            "expected_credit_loss_if_granted": float(row["expected_credit_loss"]),
            "break_even_pd": float(row["break_even_pd"]),
            "assumptions": config.business.model_dump(),
        }
        return ToolResult(data=data, source=analytics.SOURCE, model_version=version)

    def segment_analysis(by: list[str], country: list[str], category: list[str]) -> ToolResult:
        filters = {
            name: values
            for name, values in (("country", country), ("category", category))
            if values
        }
        analysis = analytics.segment_analysis(settings, config, by, filters, engine)
        assert isinstance(analysis.data, pd.DataFrame)
        # Not the platform's decision (PD under the threshold), which the relaunch targets.
        table = analysis.data.rename(columns={"approval_rate": "profit_policy_approval_rate"})
        analysis.notes.append(
            "profit_policy_approval_rate: share with a positive expected profit (notebook 07 "
            "policy), not the model's decision at the threshold; a relaunch targets the latter."
        )
        return _result(analysis, json.loads(table.reset_index().to_json(orient="records")))

    def simulate(arguments: dict[str, Any]) -> tuple[list[int], AnalysisResult]:
        model_needed = arguments["uplift_source"] == "model" or arguments["rank_by"] == "uplift"
        estimate = estimated_uplift() if model_needed else None
        targets = select_targets(
            portfolio,
            threshold,
            **{name: arguments[name] for name in TARGETS},
            uplift=None if estimate is None else estimate["uplift"],
        )
        by_target: dict[int, float] | None = None
        uplift = arguments["uplift"]
        if arguments["uplift_source"] == "model":
            assert estimate is not None
            by_target = dict(zip(targets, estimate.loc[targets, "relative_uplift"], strict=True))
            uplift = float(estimate.loc[targets, "relative_uplift"].mean())
        analysis = analytics.simulate_campaign(
            settings,
            config,
            targets,
            uplift,
            arguments["cost_per_contact"],
            control_share=CONTROL_SHARE,
            engine=engine,
            uplift_by_target=by_target,
        )
        assert isinstance(analysis.data, dict)
        analysis.assumptions["uplift_source"] = arguments["uplift_source"]
        return targets, analysis

    def simulate_campaign(**arguments: Any) -> ToolResult:
        _, analysis = simulate(arguments)
        assert isinstance(analysis.data, dict)
        return _result(analysis, {k: v for k, v in analysis.data.items() if k != "control_ids"})

    def propose_action(name: str, **arguments: Any) -> ToolResult:
        targets, analysis = simulate(arguments)
        assert isinstance(analysis.data, dict)
        campaign_id, control = create_draft(
            writer,
            name,
            targets,
            analysis.assumptions["uplift"],  # the mean per-target uplift for the model
            arguments["cost_per_contact"],
            created_by=user_name,
            seed=settings.random_seed,
            control_share=CONTROL_SHARE,
        )
        assert control == set(analysis.data["control_ids"])  # the group the simulation priced
        data = {
            "campaign_id": campaign_id,
            "status": "draft",
            "targets": len(targets),
            "control": len(control),
            "expected_gain": analysis.data["expected_gain"],
            "approval": "Draft only: a person must approve it before anyone is contacted.",
        }
        return ToolResult(data=data, source="campaign, campaign_target", model_version=version)

    def schema(properties: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }

    return [
        Tool(
            name="score_application",
            description=(
                "Score one application: PD, threshold, risk band, the action the decision rules "
                "give (accept, counter_offer, reject or manual_review) with the rule applied, the "
                "counterfactual, and the expected profit and credit loss if it is granted."
            ),
            input_schema=schema({"application_id": {"type": "integer"}}),
            run=score_application,
        ),
        Tool(
            name="segment_analysis",
            description=(
                "Per group of scored applications: count, predicted PD (mean, p10, median, p90), "
                "observed default rate, exposure, expected credit loss, expected profit and "
                "approval rate under the expected-profit policy (not the threshold decision)."
            ),
            input_schema=schema(
                {
                    "by": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(analytics.SEGMENT_COLUMNS)},
                    },
                    "country": TARGETS["country"],
                    "category": TARGETS["category"],
                }
            ),
            run=segment_analysis,
        ),
        Tool(
            name="simulate_campaign",
            description=(
                "Expected gain of a preventive relaunch of granted loans (PD under the threshold) "
                "matching the filters, "
                f"with {CONTROL_SHARE:.0%} kept as a control group: expected gain, 5-95 % "
                "interval, probability of loss and the gain for other uplifts. Writes nothing."
            ),
            input_schema=schema({**TARGETS, **CAMPAIGN}),
            run=simulate_campaign,
        ),
        Tool(
            name="propose_action",
            description=(
                "Save a preventive relaunch as a DRAFT campaign (targets and control group) for a "
                "person to approve. It does not contact anyone and cannot approve anything."
            ),
            input_schema=schema({"name": {"type": "string"}, **TARGETS, **CAMPAIGN}),
            run=propose_action,
        ),
    ]


def decision_prompt() -> Prompt:
    rules = "\n".join(f"- {action}: {rule}" for action, rule in ACTIONS.items())
    text = "\n\n".join([load_prompt("risk_analyst").text, load_prompt(AGENT).text, rules])
    return Prompt(AGENT, text)


def ask_decision_agent(
    question: str,
    settings: Settings,
    config: ProjectConfig,
    user_name: str,
    engine: Engine | None = None,
    writer: Engine | None = None,
    audit_engine: Engine | None = None,
    client: Any | None = None,
) -> Answer:
    """Answer a question on what to do, with figures and a draft at most."""
    writer = writer or create_db_engine()
    return ask(
        question,
        agent=AGENT,
        prompt=decision_prompt(),
        tools=decision_tools(
            settings, config, engine or create_db_engine(readonly=True), writer, user_name
        ),
        user_name=user_name,
        settings=settings,
        config=config,
        audit_engine=audit_engine or writer,
        client=client,
    )
