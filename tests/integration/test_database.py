"""Operational database: migrations, schema and roles (sprints S1-S2).

Runs against the throwaway database of tests/integration/conftest.py.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import IntegrityError, ProgrammingError

from bnpl_credit_risk.data_platform.db import SCHEMA, create_db_engine, server_version

EXPECTED_TABLES = {
    "country",
    "product_category",
    "employment_type",
    "merchant",
    "customer",
    "customer_profile",
    "application",
    "loan_outcome",
    "installment_schedule",
    "prediction",
    "explanation",
    "monitoring_report",
    "campaign",
    "campaign_target",
    "contact_history",
    "audit_log",
    "data_split",
    "data_split_assignment",
    "model_version",
}


def _tables(url: str) -> set[str]:
    engine = create_db_engine(url)
    try:
        return set(inspect(engine).get_table_names(schema=SCHEMA))
    finally:
        engine.dispose()


def test_server_is_postgres_17(admin_engine: Engine) -> None:
    assert server_version(admin_engine).startswith("17")


def test_migration_creates_every_table(migrated_db: str) -> None:
    assert _tables(migrated_db) == EXPECTED_TABLES


def test_models_and_migrations_are_in_sync(alembic_config: Config) -> None:
    command.check(alembic_config)  # raises if models differ from migrations


def test_downgrade_then_upgrade_round_trips(migrated_db: str, alembic_config: Config) -> None:
    config = alembic_config
    command.downgrade(config, "base")
    assert _tables(migrated_db) == set()
    command.upgrade(config, "head")
    assert _tables(migrated_db) == EXPECTED_TABLES


@pytest.mark.parametrize(
    "statement",
    [
        "CREATE TABLE public.agent_probe (id int)",
        f"CREATE TABLE {SCHEMA}.agent_probe (id int)",
        f"SELECT * FROM {SCHEMA}.customer",
        f"INSERT INTO {SCHEMA}.audit_log (user_name) VALUES ('agent')",
    ],
)
def test_agent_role_has_no_privilege(migrated_db: str, readonly_url: str, statement: str) -> None:
    engine = create_db_engine(readonly_url)
    try:
        with engine.connect() as connection, pytest.raises(ProgrammingError) as error:
            connection.execute(text(statement))
        assert "permission denied" in str(error.value)
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    ("statement", "constraint"),
    [
        # A campaign cannot be approved without a human approver.
        (
            f"INSERT INTO {SCHEMA}.campaign (name, campaign_type, status, created_by)"
            " VALUES ('c', 'prevention', 'approved', 'agent')",
            "ck_campaign_approved_by_human",
        ),
        # A probability of default lies in [0, 1].
        (
            f"INSERT INTO {SCHEMA}.prediction"
            " (application_id, model_version, pd, decision, threshold)"
            " VALUES (1, 'v1', 1.5, 'approve', 0.5)",
            "ck_prediction_pd_probability",
        ),
    ],
)
def test_business_rules_are_enforced_by_the_schema(
    migrated_db: str, statement: str, constraint: str
) -> None:
    engine = create_db_engine(migrated_db)
    try:
        with engine.connect() as connection, pytest.raises(IntegrityError) as error:
            connection.execute(text(statement))
        assert constraint in str(error.value)
    finally:
        engine.dispose()


GUARD_ROWS = f"""
INSERT INTO {SCHEMA}.country VALUES ('DE', 'Germany', 'EUR', 'Europe/Berlin');
INSERT INTO {SCHEMA}.product_category VALUES ('Home', 'Home', NULL);
INSERT INTO {SCHEMA}.merchant VALUES (1, 'Hearthly', 'Home', 'DE');
INSERT INTO {SCHEMA}.customer
SELECT u, u, 'user' || u || '@example.com', 'Name', '+49 0000 000000', 'Berlin', 'DE',
       DATE '2023-01-01', 'email'
FROM generate_series(1, 3) AS u;
INSERT INTO {SCHEMA}.application
SELECT u, u, 1, 'Home', 100, 3, 0.2, DATE '2024-06-01' FROM generate_series(1, 3) AS u;
INSERT INTO {SCHEMA}.data_split (split_id, id_column, n_train, n_test)
VALUES ('s1', 'user_id', 1, 1);
INSERT INTO {SCHEMA}.data_split_assignment VALUES ('s1', 1, 'train'), ('s1', 2, 'test');
INSERT INTO {SCHEMA}.model_version (model_version, split_id) VALUES ('v1', 's1');
"""


@pytest.fixture
def guarded_db(migrated_db: str) -> Iterator[Engine]:
    """Users 1 (train), 2 (test) and 3 (arrived after the split) for model v1."""
    engine = create_db_engine(migrated_db)
    with engine.begin() as connection:
        connection.execute(text(GUARD_ROWS))
    yield engine
    with engine.begin() as connection:
        connection.execute(
            text(
                f"TRUNCATE {SCHEMA}.prediction, {SCHEMA}.model_version, "
                f"{SCHEMA}.data_split_assignment, {SCHEMA}.data_split, {SCHEMA}.application, "
                f"{SCHEMA}.customer, {SCHEMA}.merchant, {SCHEMA}.product_category, "
                f"{SCHEMA}.country CASCADE"
            )
        )
    engine.dispose()


def _predict(engine: Engine, application_id: int) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                f"INSERT INTO {SCHEMA}.prediction"
                " (application_id, model_version, pd, decision, threshold)"
                " VALUES (:application_id, 'v1', 0.2, 'approve', 0.5)"
            ),
            {"application_id": application_id},
        )


@pytest.mark.parametrize("application_id", [2, 3], ids=["test-side", "after-the-split"])
def test_model_scores_applications_it_has_never_seen(guarded_db: Engine, application_id) -> None:
    _predict(guarded_db, application_id)


def test_model_cannot_score_an_application_it_was_trained_on(guarded_db: Engine) -> None:
    with pytest.raises(IntegrityError, match="application 1 was used to train model v1"):
        _predict(guarded_db, 1)
