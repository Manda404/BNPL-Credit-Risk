"""Campaigns from draft to measurement (sprint S15): no approval without a person, a
reproducible random control group, contacts for the treated targets only."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

from bnpl_credit_risk.data_platform.campaigns import (
    approve_campaign,
    cancel_campaign,
    create_draft,
    measure_campaign,
)
from bnpl_credit_risk.data_platform.db import SCHEMA, create_db_engine

LONG_AGO = datetime(2000, 1, 1, tzinfo=UTC)  # before every outcome of the sample


@pytest.fixture
def targets(loaded) -> list[int]:
    with loaded.connect() as connection:
        return list(
            connection.execute(text(f"SELECT application_id FROM {SCHEMA}.application")).scalars()
        )


def draft(engine, targets, seed: int = 42) -> tuple[int, set[int]]:
    return create_draft(engine, "Relaunch", targets, 0.15, 2.0, created_by="analyst", seed=seed)


def query(engine, sql: str, **params) -> pd.DataFrame:
    with engine.connect() as connection:
        return pd.read_sql(text(sql), connection, params=params)


def test_the_control_group_is_random_and_reproducible(loaded, targets) -> None:
    _, first = draft(loaded, targets)
    _, again = draft(loaded, list(reversed(targets)))  # same targets, any order
    _, other = draft(loaded, targets, seed=7)

    assert first == again
    assert first != other
    assert len(first) == round(0.10 * len(targets))
    arms = query(loaded, f"SELECT arm, count(*) AS n FROM {SCHEMA}.campaign_target GROUP BY arm")
    assert dict(zip(arms["arm"], arms["n"], strict=True)) == {
        "control": 3 * len(first),
        "treated": 3 * (len(targets) - len(first)),
    }


def test_approval_contacts_the_treated_targets_on_their_channel(loaded, targets) -> None:
    campaign_id, control = draft(loaded, targets)

    result = approve_campaign(loaded, campaign_id, "Jane Doe")

    campaign = query(loaded, f"SELECT status, approved_by FROM {SCHEMA}.campaign")
    assert campaign.iloc[0].tolist() == ["approved", "Jane Doe"]
    contacts = query(
        loaded,
        f"SELECT h.customer_id, h.channel, c.preferred_channel FROM {SCHEMA}.contact_history h "
        f"JOIN {SCHEMA}.customer c USING (customer_id)",
    )
    assert result["contacted"] == len(contacts) == len(targets) - len(control)
    assert not set(contacts["customer_id"]) & control  # customer_id = application_id (D14)
    assert (contacts["channel"] == contacts["preferred_channel"]).all()


@pytest.mark.parametrize("approver", ["", "   ", "decision_agent", "Orchestrator"])
def test_a_campaign_is_approved_by_a_person_only(loaded, targets, approver) -> None:
    campaign_id, _ = draft(loaded, targets)

    with pytest.raises(PermissionError, match="by a person"):
        approve_campaign(loaded, campaign_id, approver)

    assert query(loaded, f"SELECT status FROM {SCHEMA}.campaign")["status"].tolist() == ["draft"]
    assert query(loaded, f"SELECT count(*) AS n FROM {SCHEMA}.contact_history")["n"][0] == 0


def test_only_a_draft_is_approved_or_cancelled(loaded, targets) -> None:
    approved, _ = draft(loaded, targets)
    approve_campaign(loaded, approved, "Jane Doe")
    with pytest.raises(ValueError, match="only a draft"):
        approve_campaign(loaded, approved, "Jane Doe")  # no second wave of contacts

    cancelled, _ = draft(loaded, targets)
    cancel_campaign(loaded, cancelled)
    with pytest.raises(ValueError, match="only a draft"):
        approve_campaign(loaded, cancelled, "Jane Doe")


def test_the_agents_role_cannot_approve(loaded, targets, readonly_url) -> None:
    campaign_id, _ = draft(loaded, targets)
    agent = create_db_engine(readonly_url)

    with pytest.raises(ProgrammingError, match="permission denied"), agent.begin() as connection:
        connection.execute(
            text(f"UPDATE {SCHEMA}.campaign SET status = 'approved', approved_by = 'x'")
        )
    agent.dispose()


def test_measurement_compares_contacted_and_control_outcomes(loaded, targets) -> None:
    campaign_id, control = draft(loaded, targets)
    approve_campaign(loaded, campaign_id, "Jane Doe", at=LONG_AGO)

    result = measure_campaign(loaded, campaign_id)

    outcomes = query(loaded, f"SELECT application_id, default_flag FROM {SCHEMA}.loan_outcome")
    is_control = outcomes["application_id"].isin(control)
    treated_rate = outcomes.loc[~is_control, "default_flag"].mean()
    control_rate = outcomes.loc[is_control, "default_flag"].mean()
    assert result["treated"]["observed_default_rate"] == pytest.approx(treated_rate)
    assert result["control"]["observed_default_rate"] == pytest.approx(control_rate)
    assert result["measured_uplift"] == pytest.approx(1 - treated_rate / control_rate)
    low, high = result["interval_90"]
    assert low <= result["measured_uplift"] <= high


def test_outcomes_known_before_the_contact_do_not_count(loaded, targets) -> None:
    campaign_id, _ = draft(loaded, targets)
    approve_campaign(loaded, campaign_id, "Jane Doe")  # today: every outcome is older

    result = measure_campaign(loaded, campaign_id)

    assert result["treated"]["loans_with_outcome"] == 0
    assert result["measured_uplift"] is None
