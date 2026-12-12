"""Tools of the explainability and decision agents (sprint S12). No model is called:
the tools are checked against the published model and the database."""

from __future__ import annotations

from collections.abc import Iterator

import pandas as pd
import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import ProgrammingError

from bnpl_credit_risk.agent.decision_agent import decision_tools, recommend_action
from bnpl_credit_risk.agent.explain_agent import explain_tools
from bnpl_credit_risk.data_platform.db import SCHEMA, create_db_engine
from bnpl_credit_risk.data_platform.scoring import score_database
from bnpl_credit_risk.explain.shap_explainer import ACTIONABLE_LEVERS, local_contributions
from bnpl_credit_risk.models import uplift
from bnpl_credit_risk.models.persistence import ArtifactBundle


@pytest.fixture
def published_model(fitted_model, test_settings, config) -> None:
    """The conftest model, with a threshold the sample's high PDs (about 0.6) straddle,
    so that some loans are granted."""
    ArtifactBundle(
        pipeline=fitted_model,
        metadata={"approved_for_inference": True, "algorithm": "XGBoost"},
        metrics={},
        threshold={
            "threshold": 0.6,
            "risk_bands": [band.model_dump() for band in config.training.risk_bands],
        },
        feature_schema={"input_features": fitted_model.feature_names},
        version="v1",
    ).save(test_settings.resolve(test_settings.artifacts_dir) / "models")


@pytest.fixture
def agent(loaded, readonly_url, test_settings, config) -> Iterator[Engine]:
    """The scored sample, read with the agent's read-only role."""
    score_database(test_settings, config, loaded)
    engine = create_db_engine(readonly_url)
    yield engine
    engine.dispose()


@pytest.fixture
def scored(loaded, agent) -> pd.DataFrame:
    with loaded.connect() as connection:
        return pd.read_sql(
            text(f"SELECT application_id, pd FROM {SCHEMA}.prediction ORDER BY pd DESC"),
            connection,
        )


def test_explanation_gives_the_models_shap_reasons(
    agent, scored, sample_df, fitted_model, test_settings, config
) -> None:
    application_id = int(scored["application_id"].iloc[0])
    run = {tool.name: tool.run for tool in explain_tools(test_settings, config, agent)}

    result = run["explain_application"](application_id=application_id)

    row = sample_df[sample_df["user_id"] == application_id]
    expected = local_contributions(fitted_model, row)
    top = result.data["shap_contributions"][0]
    assert top["feature"] == expected.iloc[0]["feature"]
    assert top["contribution"] == pytest.approx(expected.iloc[0]["contribution"], rel=1e-6)
    assert result.data["pd"] == pytest.approx(scored["pd"].iloc[0])
    assert result.model_version == "v1"
    assert result.data["counterfactual"]["levers_tried"] <= list(ACTIONABLE_LEVERS)


def test_an_application_the_model_did_not_score_is_refused(
    agent, split, test_settings, config
) -> None:
    run = {tool.name: tool.run for tool in explain_tools(test_settings, config, agent)}

    with pytest.raises(ValueError, match="not scored"):
        run["explain_application"](application_id=int(split["train_ids"][0]))


def test_global_drivers_rank_the_features_by_three_methods(agent, test_settings, config) -> None:
    run = {tool.name: tool.run for tool in explain_tools(test_settings, config, agent)}

    result = run["global_drivers"]()

    assert set(result.data["top"]) == {"mean_abs_shap", "permutation_auc_drop", "native"}
    assert isinstance(result.data["same_top"], bool)


def test_score_application_follows_the_action_table(
    loaded, agent, scored, test_settings, config
) -> None:
    run = {t.name: t.run for t in decision_tools(test_settings, config, agent, loaded, "analyst")}

    for application_id in scored["application_id"].iloc[[0, -1]]:
        data = run["score_application"](application_id=int(application_id)).data
        assert data["recommended_action"] == recommend_action(
            data["pd"], data["threshold"], data["counterfactual"]["status"]
        )


def test_a_proposed_campaign_is_a_draft_with_a_control_group(
    loaded, agent, test_settings, config
) -> None:
    tools = decision_tools(test_settings, config, agent, loaded, "analyst")
    run = {tool.name: tool.run for tool in tools}
    targets = {
        "country": [],
        "category": [],
        "bnpl_installments": [],
        "rank_by": "pd",
        "top_n": 0,
        "first_application_id": 0,
        "last_application_id": 0,
    }

    result = run["propose_action"](
        name="Relaunch", uplift_source="assumed", uplift=0.15, cost_per_contact=2.0, **targets
    )

    with loaded.connect() as connection:
        campaign = connection.execute(
            text(f"SELECT status, created_by, approved_by FROM {SCHEMA}.campaign")
        ).one()
        arms = dict(
            connection.execute(
                text(f"SELECT arm, count(*) FROM {SCHEMA}.campaign_target GROUP BY arm")
            ).all()
        )
    assert tuple(campaign) == ("draft", "analyst", None)
    assert arms["control"] == result.data["control"] > 0
    assert sum(arms.values()) == result.data["targets"]
    with loaded.connect() as connection:
        granted = connection.execute(
            text(f"SELECT count(*) FROM {SCHEMA}.prediction WHERE decision = 'approve'")
        ).scalar_one()
    assert result.data["targets"] == granted  # the loans the platform granted
    # No tool approves, launches or contacts: a person does.
    assert {tool.name for tool in tools} == {
        "score_application",
        "segment_analysis",
        "simulate_campaign",
        "propose_action",
    }


def test_the_read_only_role_cannot_write_a_campaign(agent) -> None:
    with pytest.raises(ProgrammingError, match="permission denied"), agent.begin() as connection:
        connection.execute(
            text(
                f"INSERT INTO {SCHEMA}.campaign (name, campaign_type, created_by) "
                "VALUES ('x', 'prevention', 'agent')"
            )
        )


def test_a_campaign_can_use_the_uplift_model(loaded, agent, test_settings, config) -> None:
    experiment = uplift.experiment_from_database(agent, test_settings.random_seed)
    uplift.save(*uplift.train(experiment, test_settings.random_seed), test_settings)
    run = {t.name: t.run for t in decision_tools(test_settings, config, agent, loaded, "analyst")}
    filters = {
        "country": [],
        "category": [],
        "bnpl_installments": [],
        "first_application_id": 0,
        "last_application_id": 0,
    }

    by_uplift = run["simulate_campaign"](
        uplift_source="model",
        uplift=0.0,
        cost_per_contact=1.0,
        rank_by="uplift",
        top_n=5,
        **filters,
    ).data
    assert by_uplift["figures"]["targets"] == 5
    assert by_uplift["assumptions"]["uplift_source"] == "model"
    assert 0 <= by_uplift["assumptions"]["uplift"] <= 1  # the mean of the targets' uplifts
    assert any("SIMULATED" in note for note in by_uplift["notes"])


def test_a_campaign_can_target_an_id_range(loaded, agent, scored, test_settings, config) -> None:
    run = {t.name: t.run for t in decision_tools(test_settings, config, agent, loaded, "analyst")}
    granted = sorted(scored.loc[scored["pd"] < 0.6, "application_id"])
    first, last = int(granted[0]), int(granted[1])

    result = run["simulate_campaign"](
        country=[],
        category=[],
        bnpl_installments=[],
        rank_by="pd",
        top_n=0,
        first_application_id=first,
        last_application_id=last,
        uplift_source="assumed",
        uplift=0.15,
        cost_per_contact=1.0,
    ).data

    assert result["figures"]["targets"] == 2
    assert result["figures"]["control"] == 0
    assert any("Too few targets for a control group" in note for note in result["notes"])
