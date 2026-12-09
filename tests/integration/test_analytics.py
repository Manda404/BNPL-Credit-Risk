"""Portfolio analyses and campaign simulation from the database (sprint S8).

Expected figures are computed the way notebook 07 does, from the source CSV and
the model, never from the database.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import Engine

from bnpl_credit_risk.data_platform.analytics import (
    portfolio_forecast,
    segment_analysis,
    simulate_campaign,
)
from bnpl_credit_risk.data_platform.db import create_db_engine
from bnpl_credit_risk.data_platform.scoring import score_database
from bnpl_credit_risk.evaluation import business_value as bv


@pytest.fixture
def agent(loaded, readonly_url, test_settings, config) -> Iterator[Engine]:
    """The scored sample, read with the agent's read-only role."""
    score_database(test_settings, config, loaded)
    engine = create_db_engine(readonly_url)
    yield engine
    engine.dispose()


@pytest.fixture
def campaign(sample_df, split, fitted_model, config) -> pd.DataFrame:
    """Notebook 07 on the same applications: test side, model probabilities, policy."""
    frame = sample_df[sample_df["user_id"].isin(split["test_ids"])].reset_index(drop=True)
    flows = bv.loan_cash_flows(frame, config.business)
    frame["probability"] = fitted_model.predict_default_probability(frame)
    frame["approved"] = frame["probability"].to_numpy() < flows["break_even_pd"].to_numpy()
    return frame


def test_forecast_matches_notebook_07(agent, test_settings, config, campaign) -> None:
    result = portfolio_forecast(test_settings, config, agent)

    expected = bv.campaign_forecast(
        bv.loan_cash_flows(campaign, config.business),
        campaign["probability"].to_numpy(),
        campaign["approved"].to_numpy(),
    )
    assert result.data == pytest.approx(expected, rel=1e-9)
    assert result.model_version == "v1"
    assert result.assumptions["policy"] == "Expected profit > 0"


def test_segment_analysis_matches_the_source_rows(agent, test_settings, config, campaign) -> None:
    result = segment_analysis(
        test_settings,
        config,
        by="employment_type",
        filters={"bnpl_installments": [6, 12]},
        engine=agent,
    )

    rows = campaign[campaign["bnpl_installments"].isin([6, 12])]
    expected = rows.groupby("employment_type").agg(
        applications=("probability", "size"),
        average_pd=("probability", "mean"),
        observed_default_rate=("default_flag", "mean"),
        exposure=("purchase_amount", "sum"),
        approval_rate=("approved", "mean"),
    )
    pd.testing.assert_frame_equal(
        result.data[expected.columns], expected, check_dtype=False, rtol=1e-6
    )


def test_segment_analysis_refuses_unknown_columns(agent, test_settings, config) -> None:
    with pytest.raises(ValueError, match="Unknown segment columns"):
        segment_analysis(test_settings, config, by="email", engine=agent)


def test_campaign_simulation(agent, test_settings, config, campaign) -> None:
    targets = campaign.nlargest(20, "probability")["user_id"].tolist()

    result = simulate_campaign(
        test_settings, config, targets, uplift=0.15, cost_per_contact=2.0, engine=agent
    )
    again = simulate_campaign(
        test_settings, config, targets, uplift=0.15, cost_per_contact=2.0, engine=agent
    )

    data = result.data
    assert data["contacted"] + data["control"] == 20 and data["control"] == 2
    assert set(data["control_ids"]) <= set(targets)
    assert data == again.data  # seeded: same control group, same interval
    gains = list(data["sensitivity"].values())
    assert gains == sorted(gains)  # a stronger effect never earns less
    assert data["sensitivity"][0.15] == data["expected_gain"]
    assert data["gain_5%"] <= data["gain_95%"]

    contacted = campaign[campaign["user_id"].isin(set(targets) - set(data["control_ids"]))]
    flows = bv.loan_cash_flows(contacted, config.business)
    pd_before = contacted["probability"].to_numpy()
    expected_gain = (
        bv.expected_profit(flows, pd_before * 0.85) - bv.expected_profit(flows, pd_before)
    ).sum() - 2.0 * len(contacted)
    assert data["expected_gain"] == pytest.approx(expected_gain)


def test_no_effect_costs_only_the_contacts(agent, test_settings, config, campaign) -> None:
    targets = campaign["user_id"].head(10).tolist()

    result = simulate_campaign(
        test_settings, config, targets, uplift=0.0, cost_per_contact=3.0, engine=agent
    )

    assert result.data["expected_gain"] == pytest.approx(-3.0 * result.data["contacted"])
    assert result.data["probability_of_loss"] == 1.0


def test_campaign_refuses_applications_never_scored(agent, test_settings, config, split) -> None:
    with pytest.raises(ValueError, match="not scored"):
        simulate_campaign(
            test_settings,
            config,
            split["train_ids"][:3],
            uplift=0.1,
            cost_per_contact=1.0,
            engine=agent,
        )


def test_results_never_change_the_probabilities(agent, test_settings, config, campaign) -> None:
    before = portfolio_forecast(test_settings, config, agent).data
    simulate_campaign(
        test_settings,
        config,
        campaign["user_id"].tolist(),
        uplift=0.3,
        cost_per_contact=1.0,
        engine=agent,
    )
    assert portfolio_forecast(test_settings, config, agent).data == before
    assert np.isfinite(list(before.values())).all()
